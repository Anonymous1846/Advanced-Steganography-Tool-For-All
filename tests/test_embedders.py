"""Tests for controlled spatial LSB embedding, extraction, and capacity checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag
from PIL import Image
from pydantic import ValidationError

from stego_workbench.core.carrier import load_carrier
from stego_workbench.core.security import (
    CapacityError,
    MalformedCarrierError,
    UnsupportedCarrierFormatError,
)
from stego_workbench.crypto.aead import Argon2Params
from stego_workbench.embedders.lsb_spatial import (
    calculate_capacity_bytes,
    embed_bytes,
    extract_bytes,
)
from stego_workbench.models import EmbedConfig

FAST_KDF = Argon2Params(memory_cost=1024, iterations=1, lanes=1)


def _create_noise_image(
    path: Path,
    fmt: str,
    size: tuple[int, int] = (64, 64),
    mode: str = "RGB",
) -> Path:
    rng = np.random.default_rng(1337)
    channels = len(mode)
    arr = rng.integers(0, 256, size=(size[1], size[0], channels), dtype=np.uint8)
    Image.fromarray(arr, mode=mode).save(path, format=fmt)
    return path


@pytest.mark.parametrize("fmt,ext", [("PNG", ".png"), ("BMP", ".bmp")])
@pytest.mark.parametrize("bpp", [1, 2, 3, 4])
def test_sequential_round_trip_png_and_bmp(
    tmp_path: Path, fmt: str, ext: str, bpp: int
) -> None:
    carrier_path = _create_noise_image(tmp_path / f"cover{ext}", fmt)
    stego_path = tmp_path / f"stego{ext}"
    payload = b"Blue Team spatial LSB verification payload - " + bytes(range(64))

    config = EmbedConfig(strategy="sequential", payload_mode="plaintext", bpp=bpp)
    meta = embed_bytes(carrier_path, stego_path, payload, config)
    assert meta["format"] == fmt
    assert meta["embedded_bytes"] == len(payload)

    extracted = extract_bytes(stego_path, config)
    assert extracted == payload


@pytest.mark.parametrize("fmt,ext", [("PNG", ".png"), ("BMP", ".bmp")])
@pytest.mark.parametrize("payload_mode", ["plaintext", "compressed", "encrypted"])
def test_prng_round_trip_modes_png_and_bmp(
    tmp_path: Path, fmt: str, ext: str, payload_mode: str
) -> None:
    carrier_path = _create_noise_image(tmp_path / f"cover{ext}", fmt, size=(80, 80))
    stego_path = tmp_path / f"stego_prng{ext}"
    payload = b"CTF{prng_stego_payload_with_repetition}_" * 8

    config = EmbedConfig(
        strategy="prng",
        payload_mode=payload_mode,  # type: ignore[arg-type]
        cipher="chacha20-poly1305",
        bpp=2,
        passphrase="prng-secret-passphrase",
    )
    embed_bytes(carrier_path, stego_path, payload, config, kdf_params=FAST_KDF)
    extracted = extract_bytes(stego_path, config, kdf_params=FAST_KDF)
    assert extracted == payload

    wrong_config = EmbedConfig(
        strategy="prng",
        payload_mode=payload_mode,  # type: ignore[arg-type]
        cipher="chacha20-poly1305",
        bpp=2,
        passphrase="wrong-secret-passphrase",
    )
    with pytest.raises((MalformedCarrierError, InvalidTag)):
        extract_bytes(stego_path, wrong_config, kdf_params=FAST_KDF)


def test_capacity_overflow_raises_capacity_error(tmp_path: Path) -> None:
    # 10x10 RGB at 1 bpp = 300 bits = 37 bytes total - 4B header = 33 bytes max payload
    carrier_path = _create_noise_image(tmp_path / "tiny.png", "PNG", size=(10, 10))
    carrier = load_carrier(carrier_path)
    config = EmbedConfig(strategy="sequential", payload_mode="plaintext", bpp=1)

    max_payload = calculate_capacity_bytes(carrier, config)
    assert max_payload == 33

    # Exact capacity succeeds
    stego_ok = tmp_path / "ok.png"
    embed_bytes(carrier_path, stego_ok, b"A" * max_payload, config)
    assert extract_bytes(stego_ok, config) == b"A" * max_payload

    # 1 byte over capacity fails cleanly
    with pytest.raises(CapacityError):
        embed_bytes(carrier_path, tmp_path / "overflow.png", b"A" * (max_payload + 1), config)


def test_jpeg_carrier_rejected_for_spatial_lsb(tmp_path: Path) -> None:
    jpg_path = _create_noise_image(tmp_path / "cover.jpg", "JPEG")
    config = EmbedConfig(strategy="sequential", payload_mode="plaintext", bpp=1)

    with pytest.raises(UnsupportedCarrierFormatError):
        embed_bytes(jpg_path, tmp_path / "out.png", b"hello", config)


def test_embed_config_validation() -> None:
    with pytest.raises(ValidationError):
        EmbedConfig(strategy="prng", passphrase=None)

    with pytest.raises(ValidationError):
        EmbedConfig(payload_mode="encrypted", passphrase="")

    with pytest.raises(ValidationError):
        EmbedConfig(bpp=5)
