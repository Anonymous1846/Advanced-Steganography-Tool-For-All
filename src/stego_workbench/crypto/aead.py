"""Headerless AEAD encryption using Argon2id + AES-256-GCM or ChaCha20-Poly1305.

Wire format: salt (16B) || nonce (12B) || ciphertext || tag (16B)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

from stego_workbench.core.security import CryptoError

SALT_SIZE = 16
NONCE_SIZE = 12
TAG_SIZE = 16
MIN_WIRE_BYTES = SALT_SIZE + NONCE_SIZE + TAG_SIZE
KEY_SIZE = 32

AeadAlgorithm = Literal["aes-256-gcm", "chacha20-poly1305"]

_CIPHERS: dict[str, type[AESGCM | ChaCha20Poly1305]] = {
    "aes-256-gcm": AESGCM,
    "chacha20-poly1305": ChaCha20Poly1305,
}


@dataclass(frozen=True, slots=True)
class Argon2Params:
    """Parameters controlling Argon2id key derivation."""

    memory_cost: int = 65_536  # 64 MiB (KiB)
    iterations: int = 3
    lanes: int = 4
    length: int = KEY_SIZE


DEFAULT_KDF_PARAMS = Argon2Params()


def _get_cipher_cls(cipher: str) -> type[AESGCM | ChaCha20Poly1305]:
    try:
        return _CIPHERS[cipher]
    except KeyError as exc:
        raise CryptoError(f"Unsupported AEAD cipher: {cipher!r}") from exc


def _derive_key(passphrase: str, salt: bytes, params: Argon2Params) -> bytes:
    if not passphrase:
        raise CryptoError("Passphrase must not be empty")
    kdf = Argon2id(
        salt=salt,
        length=params.length,
        iterations=params.iterations,
        lanes=params.lanes,
        memory_cost=params.memory_cost,
    )
    return kdf.derive(passphrase.encode("utf-8"))


def encrypt(
    plaintext: bytes,
    passphrase: str,
    cipher: AeadAlgorithm = "aes-256-gcm",
    *,
    kdf_params: Argon2Params | None = None,
    associated_data: bytes | None = None,
) -> bytes:
    """Encrypt plaintext into headerless `salt || nonce || ciphertext || tag` format."""
    if not isinstance(plaintext, (bytes, bytearray, memoryview)):
        raise TypeError("plaintext must be bytes-like")

    params = kdf_params or DEFAULT_KDF_PARAMS
    cipher_cls = _get_cipher_cls(cipher)

    salt = os.urandom(SALT_SIZE)
    nonce = os.urandom(NONCE_SIZE)
    key = _derive_key(passphrase, salt, params)
    ct_and_tag = cipher_cls(key).encrypt(nonce, bytes(plaintext), associated_data)
    return salt + nonce + ct_and_tag


def decrypt(
    blob: bytes,
    passphrase: str,
    cipher: AeadAlgorithm = "aes-256-gcm",
    *,
    kdf_params: Argon2Params | None = None,
    associated_data: bytes | None = None,
) -> bytes:
    """Decrypt headerless `salt || nonce || ciphertext || tag` payload.

    Propagates `cryptography.exceptions.InvalidTag` on authentication failure.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError("blob must be bytes-like")

    raw = bytes(blob)
    if len(raw) < MIN_WIRE_BYTES:
        raise CryptoError(
            f"Encrypted payload too short ({len(raw)} bytes; minimum {MIN_WIRE_BYTES} bytes)"
        )

    params = kdf_params or DEFAULT_KDF_PARAMS
    cipher_cls = _get_cipher_cls(cipher)

    salt = raw[:SALT_SIZE]
    nonce = raw[SALT_SIZE : SALT_SIZE + NONCE_SIZE]
    ct_and_tag = raw[SALT_SIZE + NONCE_SIZE :]

    key = _derive_key(passphrase, salt, params)
    return cipher_cls(key).decrypt(nonce, ct_and_tag, associated_data)
