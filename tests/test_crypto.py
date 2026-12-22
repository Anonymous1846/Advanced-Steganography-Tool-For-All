"""Tests for modern Argon2id + AEAD encryption layer."""

from __future__ import annotations

import math
from collections import Counter

import pytest
from cryptography.exceptions import InvalidTag

from stego_workbench.core.security import CryptoError
from stego_workbench.crypto.aead import (
    DEFAULT_KDF_PARAMS,
    NONCE_SIZE,
    SALT_SIZE,
    TAG_SIZE,
    Argon2Params,
    decrypt,
    encrypt,
)

FAST_KDF = Argon2Params(memory_cost=1024, iterations=1, lanes=1)


def _shannon_entropy(data: bytes) -> float:
    counts = Counter(data)
    total = len(data)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def test_default_kdf_params() -> None:
    assert DEFAULT_KDF_PARAMS.memory_cost == 65_536
    assert DEFAULT_KDF_PARAMS.iterations == 3
    assert DEFAULT_KDF_PARAMS.lanes == 4
    assert DEFAULT_KDF_PARAMS.length == 32


@pytest.mark.parametrize("cipher", ["aes-256-gcm", "chacha20-poly1305"])
def test_aead_round_trip_and_wire_format(cipher: str) -> None:
    plaintext = b"flag{modern_aead_stego_workbench}"
    passphrase = "correct-horse-battery-staple"

    blob = encrypt(plaintext, passphrase, cipher=cipher, kdf_params=FAST_KDF)  # type: ignore[arg-type]
    assert len(blob) == SALT_SIZE + NONCE_SIZE + len(plaintext) + TAG_SIZE

    recovered = decrypt(blob, passphrase, cipher=cipher, kdf_params=FAST_KDF)  # type: ignore[arg-type]
    assert recovered == plaintext


@pytest.mark.parametrize("cipher", ["aes-256-gcm", "chacha20-poly1305"])
@pytest.mark.parametrize("tamper_offset", [0, 16, 30, -1])
def test_one_bit_tamper_raises_invalid_tag(cipher: str, tamper_offset: int) -> None:
    plaintext = b"Sensitive Blue Team payload data"
    passphrase = "strong-passphrase"
    blob = bytearray(encrypt(plaintext, passphrase, cipher=cipher, kdf_params=FAST_KDF))  # type: ignore[arg-type]

    blob[tamper_offset] ^= 0x01

    with pytest.raises(InvalidTag):
        decrypt(bytes(blob), passphrase, cipher=cipher, kdf_params=FAST_KDF)  # type: ignore[arg-type]


@pytest.mark.parametrize("cipher", ["aes-256-gcm", "chacha20-poly1305"])
def test_wrong_passphrase_raises_invalid_tag(cipher: str) -> None:
    blob = encrypt(b"secret", "right-key", cipher=cipher, kdf_params=FAST_KDF)  # type: ignore[arg-type]
    with pytest.raises(InvalidTag):
        decrypt(blob, "wrong-key", cipher=cipher, kdf_params=FAST_KDF)  # type: ignore[arg-type]


@pytest.mark.parametrize("cipher", ["aes-256-gcm", "chacha20-poly1305"])
def test_ciphertext_shannon_entropy_above_7_90(cipher: str) -> None:
    # Low-entropy input (32 KiB of zeroes) should yield near-uniform ciphertext.
    plaintext = b"\x00" * 32_768
    blob = encrypt(plaintext, "entropy-key", cipher=cipher, kdf_params=FAST_KDF)  # type: ignore[arg-type]
    ciphertext = blob[SALT_SIZE + NONCE_SIZE : -TAG_SIZE]
    assert _shannon_entropy(ciphertext) > 7.90
    assert _shannon_entropy(blob) > 7.90


def test_short_blob_raises_crypto_error() -> None:
    with pytest.raises(CryptoError):
        decrypt(b"too-short", "passphrase", kdf_params=FAST_KDF)
