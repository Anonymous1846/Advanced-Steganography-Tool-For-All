"""Tests for hardened carrier loading, magic-byte sniffing, and bounds checks."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from stego_workbench.core import security
from stego_workbench.core.carrier import load_carrier
from stego_workbench.core.security import (
    CarrierSecurityError,
    MalformedCarrierError,
    UnsupportedCarrierFormatError,
)


def _write_synthetic_image(path: Path, fmt: str, size: tuple[int, int] = (32, 32)) -> None:
    img = Image.new("RGB", size, color=(42, 128, 200))
    img.save(path, format=fmt)


def test_spoofed_extension_uses_magic_bytes(tmp_path: Path) -> None:
    png_as_jpg = tmp_path / "spoofed.jpg"
    _write_synthetic_image(png_as_jpg, "PNG")
    carrier_png = load_carrier(png_as_jpg)
    assert carrier_png.format == "PNG"
    assert (carrier_png.width, carrier_png.height) == (32, 32)

    jpeg_as_png = tmp_path / "spoofed.png"
    _write_synthetic_image(jpeg_as_png, "JPEG")
    carrier_jpg = load_carrier(jpeg_as_png)
    assert carrier_jpg.format == "JPEG"

    text_as_png = tmp_path / "not_an_image.png"
    text_as_png.write_bytes(b"#!/bin/sh\necho pwned\n")
    with pytest.raises(UnsupportedCarrierFormatError):
        load_carrier(text_as_png)


def test_zero_byte_file_rejected(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")

    with pytest.raises(MalformedCarrierError):
        load_carrier(empty_file)


def test_truncated_png_rejected(tmp_path: Path) -> None:
    valid_png = tmp_path / "valid.png"
    _write_synthetic_image(valid_png, "PNG", size=(64, 64))
    raw = valid_png.read_bytes()

    # Strip the trailing IEND chunk (12 bytes) -> missing IEND.
    missing_iend = tmp_path / "missing_iend.png"
    missing_iend.write_bytes(raw[:-12])
    with pytest.raises(MalformedCarrierError):
        load_carrier(missing_iend)

    # Truncate mid-stream inside IDAT/chunks.
    truncated_mid = tmp_path / "truncated_mid.png"
    truncated_mid.write_bytes(raw[: len(raw) // 2])
    with pytest.raises(MalformedCarrierError):
        load_carrier(truncated_mid)


def test_max_file_bytes_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    png_path = tmp_path / "sample.png"
    _write_synthetic_image(png_path, "PNG", size=(64, 64))

    monkeypatch.setattr(security, "MAX_FILE_BYTES", 50)
    with pytest.raises(CarrierSecurityError):
        load_carrier(png_path)


def test_max_image_pixels_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    png_path = tmp_path / "pixels.png"
    _write_synthetic_image(png_path, "PNG", size=(64, 64))

    monkeypatch.setattr(security, "MAX_IMAGE_PIXELS", 1_000)
    with pytest.raises(CarrierSecurityError):
        load_carrier(png_path)
