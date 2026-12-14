"""Controlled lossless spatial LSB embedder and extractor for PNG/BMP carriers."""

from __future__ import annotations

import hashlib
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from stego_workbench.core.carrier import CarrierImage, load_carrier
from stego_workbench.core.security import (
    CapacityError,
    CarrierFormat,
    MalformedCarrierError,
    UnsupportedCarrierFormatError,
)
from stego_workbench.crypto.aead import Argon2Params, decrypt, encrypt
from stego_workbench.models import EmbedConfig

LOSSLESS_FORMATS: tuple[CarrierFormat, ...] = ("PNG", "BMP")
HEADER_BYTES = 4  # Big-endian uint32 payload length prefix

_MODE_CHANNEL_MAP: dict[str, dict[str, int]] = {
    "RGB": {"R": 0, "G": 1, "B": 2},
    "RGBA": {"R": 0, "G": 1, "B": 2, "A": 3},
}

_EXT_TO_LOSSLESS_FORMAT: dict[str, CarrierFormat] = {
    ".png": "PNG",
    ".bmp": "BMP",
}


def _resolve_channel_indices(mode: str, channels: tuple[str, ...]) -> list[int]:
    channel_map = _MODE_CHANNEL_MAP.get(mode)
    if channel_map is None:
        raise UnsupportedCarrierFormatError(
            f"Spatial LSB requires RGB or RGBA image mode, got {mode!r}"
        )
    indices: list[int] = []
    for ch in channels:
        if ch not in channel_map:
            raise UnsupportedCarrierFormatError(
                f"Channel {ch!r} is not present in {mode!r} carrier image"
            )
        indices.append(channel_map[ch])
    return indices


def _encode_payload(
    payload: bytes,
    config: EmbedConfig,
    kdf_params: Argon2Params | None,
) -> bytes:
    if config.payload_mode == "plaintext":
        return payload
    if config.payload_mode == "compressed":
        return zlib.compress(payload, level=9)
    if config.payload_mode == "encrypted":
        assert config.passphrase is not None
        return encrypt(
            payload,
            config.passphrase,
            cipher=config.cipher,
            kdf_params=kdf_params,
        )
    raise ValueError(f"Unsupported payload_mode: {config.payload_mode!r}")


def _decode_payload(
    encoded: bytes,
    config: EmbedConfig,
    kdf_params: Argon2Params | None,
) -> bytes:
    if config.payload_mode == "plaintext":
        return encoded
    if config.payload_mode == "compressed":
        try:
            return zlib.decompress(encoded)
        except zlib.error as exc:
            raise MalformedCarrierError(f"Failed to decompress extracted payload: {exc}") from exc
    if config.payload_mode == "encrypted":
        assert config.passphrase is not None
        return decrypt(
            encoded,
            config.passphrase,
            cipher=config.cipher,
            kdf_params=kdf_params,
        )
    raise ValueError(f"Unsupported payload_mode: {config.payload_mode!r}")


def _generate_slot_order(
    total_slots: int,
    config: EmbedConfig,
    *,
    limit: int | None = None,
) -> np.ndarray:
    count = total_slots if limit is None else limit
    if config.strategy == "sequential":
        return np.arange(count, dtype=np.int64)
    if config.strategy == "prng":
        assert config.passphrase is not None
        digest = hashlib.sha256(config.passphrase.encode("utf-8")).digest()
        seed = int.from_bytes(digest, "big")
        perm = np.random.Generator(np.random.PCG64(seed)).permutation(total_slots)
        return perm[:count]
    raise ValueError(f"Unsupported embedding strategy: {config.strategy!r}")


def _bytes_to_slot_values(data: bytes, bpp: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="big")
    remainder = len(bits) % bpp
    if remainder:
        bits = np.concatenate([bits, np.zeros(bpp - remainder, dtype=np.uint8)])
    slots_needed = len(bits) // bpp
    weights = (1 << np.arange(bpp - 1, -1, -1, dtype=np.uint8))
    return (bits.reshape(slots_needed, bpp) * weights).sum(axis=1).astype(np.uint8)


def _slot_values_to_bytes(values: np.ndarray, bpp: int, byte_count: int) -> bytes:
    shifts = np.arange(bpp - 1, -1, -1, dtype=np.uint8)
    bits = ((values[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
    needed_bits = byte_count * 8
    return np.packbits(bits[:needed_bits], bitorder="big").tobytes()


def _resolve_output_format(output_path: Path, fallback: CarrierFormat) -> CarrierFormat:
    suffix = output_path.suffix.lower()
    if not suffix:
        return fallback
    fmt = _EXT_TO_LOSSLESS_FORMAT.get(suffix)
    if fmt is None:
        raise UnsupportedCarrierFormatError(
            f"Spatial LSB output must use a lossless format (.png or .bmp), got {suffix!r}"
        )
    return fmt


def calculate_capacity_bytes(carrier: CarrierImage, config: EmbedConfig) -> int:
    """Return maximum framed payload bytes (excluding 4B length header) at config.bpp."""
    _resolve_channel_indices(carrier.mode, config.channels)
    total_slots = carrier.width * carrier.height * len(config.channels)
    total_capacity_bytes = (total_slots * config.bpp) // 8
    return max(0, total_capacity_bytes - HEADER_BYTES)


def embed_bytes(
    carrier_path: str | Path,
    output_path: str | Path,
    payload: bytes,
    config: EmbedConfig,
    *,
    kdf_params: Argon2Params | None = None,
) -> dict[str, Any]:
    """Embed payload bytes into a lossless PNG/BMP carrier using spatial LSB."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")

    carrier = load_carrier(carrier_path, allowed_formats=LOSSLESS_FORMATS)
    channel_indices = _resolve_channel_indices(carrier.mode, config.channels)

    encoded_payload = _encode_payload(bytes(payload), config, kdf_params)
    frame = struct.pack(">I", len(encoded_payload)) + encoded_payload

    total_slots = carrier.width * carrier.height * len(channel_indices)
    total_capacity_bits = total_slots * config.bpp
    total_capacity_bytes = total_capacity_bits // 8
    required_bits = len(frame) * 8

    if required_bits > total_capacity_bits:
        raise CapacityError(
            f"Payload frame requires {len(frame)} bytes ({required_bits} bits), "
            f"exceeding carrier capacity of {total_capacity_bytes} bytes "
            f"({total_capacity_bits} bits) at bpp={config.bpp}"
        )

    slot_values = _bytes_to_slot_values(frame, config.bpp)
    needed_slots = len(slot_values)
    target_slots = _generate_slot_order(total_slots, config, limit=needed_slots)

    pixels = np.array(carrier.image, dtype=np.uint8, copy=True)
    selected = pixels[:, :, channel_indices].reshape(-1)

    clear_mask = np.uint8(0xFF ^ ((1 << config.bpp) - 1))
    selected[target_slots] = (selected[target_slots] & clear_mask) | slot_values
    pixels[:, :, channel_indices] = selected.reshape(
        carrier.height, carrier.width, len(channel_indices)
    )

    out_path = Path(output_path)
    out_format = _resolve_output_format(out_path, carrier.format)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode=carrier.mode).save(out_path, format=out_format)

    return {
        "output_path": str(out_path),
        "format": out_format,
        "strategy": config.strategy,
        "payload_mode": config.payload_mode,
        "bpp": config.bpp,
        "embedded_bytes": len(encoded_payload),
        "capacity_bytes": total_capacity_bytes - HEADER_BYTES,
    }


def extract_bytes(
    stego_path: str | Path,
    config: EmbedConfig,
    *,
    kdf_params: Argon2Params | None = None,
) -> bytes:
    """Extract and decode payload bytes from a lossless PNG/BMP stego image."""
    carrier = load_carrier(stego_path, allowed_formats=LOSSLESS_FORMATS)
    channel_indices = _resolve_channel_indices(carrier.mode, config.channels)

    total_slots = carrier.width * carrier.height * len(channel_indices)
    total_capacity_bytes = (total_slots * config.bpp) // 8
    if total_capacity_bytes < HEADER_BYTES:
        raise CapacityError("Carrier is too small to hold the 4-byte framing header")

    header_slots = math.ceil((HEADER_BYTES * 8) / config.bpp)
    lsb_mask = np.uint8((1 << config.bpp) - 1)

    pixels = np.array(carrier.image, dtype=np.uint8, copy=False)
    selected = pixels[:, :, channel_indices].reshape(-1)

    slot_order = _generate_slot_order(total_slots, config)
    header_vals = selected[slot_order[:header_slots]] & lsb_mask

    header_bytes = _slot_values_to_bytes(header_vals, config.bpp, HEADER_BYTES)
    (payload_len,) = struct.unpack(">I", header_bytes)

    max_payload_bytes = total_capacity_bytes - HEADER_BYTES
    if payload_len > max_payload_bytes:
        raise MalformedCarrierError(
            f"Decoded payload length {payload_len} bytes exceeds carrier capacity "
            f"({max_payload_bytes} bytes); wrong key/config or no valid payload"
        )

    total_frame_bytes = HEADER_BYTES + payload_len
    total_needed_slots = math.ceil((total_frame_bytes * 8) / config.bpp)

    frame_vals = selected[slot_order[:total_needed_slots]] & lsb_mask

    frame_bytes = _slot_values_to_bytes(frame_vals, config.bpp, total_frame_bytes)
    encoded_payload = frame_bytes[HEADER_BYTES : HEADER_BYTES + payload_len]
    return _decode_payload(encoded_payload, config, kdf_params)
