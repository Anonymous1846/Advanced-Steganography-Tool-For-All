"""Security constants, custom exceptions, and magic-byte detection."""

from __future__ import annotations

import struct
import zlib
from typing import Literal

from PIL import Image

MAX_FILE_BYTES: int = 50_000_000
MAX_IMAGE_PIXELS: int = 50_000_000

# Enforce global Pillow pixel cap at import time.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

CarrierFormat = Literal["PNG", "BMP", "JPEG"]

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_BMP_SIGNATURE = b"BM"
_JPEG_SIGNATURE = b"\xff\xd8\xff"


class StegoError(Exception):
    """Base exception for all stego_workbench errors."""


class CarrierSecurityError(StegoError):
    """Raised when a carrier violates file size, pixel count, or path safety limits."""


class UnsupportedCarrierFormatError(StegoError):
    """Raised when a carrier format is unknown or unsupported for an operation."""


class MalformedCarrierError(StegoError):
    """Raised when a carrier file is empty, truncated, or structurally invalid."""


class CapacityError(StegoError):
    """Raised when a payload exceeds the available embedding capacity of a carrier."""


class CryptoError(StegoError):
    """Raised on cryptographic configuration or wire-format errors."""


def detect_magic_format(data: bytes) -> CarrierFormat:
    """Identify image format from magic bytes, ignoring file extensions."""
    if not data:
        raise MalformedCarrierError("Carrier data is empty (0 bytes)")

    if data.startswith(_PNG_SIGNATURE):
        return "PNG"
    if data.startswith(_BMP_SIGNATURE):
        return "BMP"
    if data.startswith(_JPEG_SIGNATURE):
        return "JPEG"

    raise UnsupportedCarrierFormatError(
        f"Unrecognized or unsupported file magic bytes: {data[:8]!r}"
    )


def validate_png_chunks(data: bytes) -> None:
    """Verify PNG chunk framing, CRCs, and presence of an IEND terminator."""
    if not data.startswith(_PNG_SIGNATURE):
        raise MalformedCarrierError("Missing PNG signature")

    offset = len(_PNG_SIGNATURE)
    total = len(data)
    saw_ihdr = False
    saw_iend = False

    while offset < total:
        if offset + 8 > total:
            raise MalformedCarrierError("Truncated PNG chunk header")

        length, chunk_type = struct.unpack_from(">I4s", data, offset)
        offset += 8

        if offset + length + 4 > total:
            raise MalformedCarrierError(
                f"Truncated PNG chunk {chunk_type!r}: expected {length} bytes"
            )

        chunk_data = data[offset : offset + length]
        offset += length
        (expected_crc,) = struct.unpack_from(">I", data, offset)
        offset += 4

        actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise MalformedCarrierError(f"CRC mismatch in PNG chunk {chunk_type!r}")

        if chunk_type == b"IHDR":
            saw_ihdr = True
        elif chunk_type == b"IEND":
            saw_iend = True
            break

    if not saw_ihdr:
        raise MalformedCarrierError("PNG stream missing IHDR chunk")
    if not saw_iend:
        raise MalformedCarrierError("Truncated PNG stream missing IEND chunk")
