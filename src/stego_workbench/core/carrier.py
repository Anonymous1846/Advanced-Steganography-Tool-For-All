"""Hardened carrier image loading and validation."""

from __future__ import annotations

import io
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageFile, UnidentifiedImageError

from stego_workbench.core import security
from stego_workbench.core.security import (
    CarrierFormat,
    CarrierSecurityError,
    MalformedCarrierError,
    UnsupportedCarrierFormatError,
    detect_magic_format,
    validate_png_chunks,
)


@dataclass(frozen=True, slots=True)
class CarrierImage:
    """Validated carrier metadata paired with its decoded Pillow Image."""

    path: Path
    format: CarrierFormat
    file_size_bytes: int
    width: int
    height: int
    mode: str
    image: Image.Image


def _read_bounded_bytes(path: Path) -> bytes:
    if not path.exists():
        raise CarrierSecurityError(f"Carrier file does not exist: {path}")
    if not path.is_file():
        raise CarrierSecurityError(f"Carrier path is not a regular file: {path}")

    max_bytes = security.MAX_FILE_BYTES
    size = path.stat().st_size
    if size == 0:
        raise MalformedCarrierError(f"Carrier file is empty (0 bytes): {path}")
    if size > max_bytes:
        raise CarrierSecurityError(
            f"Carrier file size {size} bytes exceeds MAX_FILE_BYTES ({max_bytes})"
        )

    with path.open("rb") as handle:
        data = handle.read(max_bytes + 1)

    if len(data) == 0:
        raise MalformedCarrierError(f"Carrier file is empty (0 bytes): {path}")
    if len(data) > max_bytes:
        raise CarrierSecurityError(
            f"Carrier file exceeds MAX_FILE_BYTES ({max_bytes})"
        )
    return data


def _decode_and_verify(raw_bytes: bytes, expected_format: CarrierFormat) -> Image.Image:
    if expected_format == "PNG":
        validate_png_chunks(raw_bytes)

    max_pixels = security.MAX_IMAGE_PIXELS
    # Ensure Pillow rejects truncated streams and enforces pixel limit.
    Image.MAX_IMAGE_PIXELS = max_pixels
    prev_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)

            with Image.open(io.BytesIO(raw_bytes)) as probe:
                if probe.format != expected_format:
                    raise MalformedCarrierError(
                        f"Header mismatch: magic={expected_format}, decoder={probe.format}"
                    )
                width, height = probe.size
                if width <= 0 or height <= 0:
                    raise MalformedCarrierError(f"Invalid image dimensions: {width}x{height}")
                if width * height > max_pixels:
                    raise CarrierSecurityError(
                        f"Image pixel count {width * height} exceeds "
                        f"MAX_IMAGE_PIXELS ({max_pixels})"
                    )
                probe.verify()

            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                return img.copy()

    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise CarrierSecurityError(
            f"Image exceeds decompression bomb pixel limit ({max_pixels})"
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise MalformedCarrierError(
            f"Malformed or truncated {expected_format} carrier: {exc}"
        ) from exc
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_truncated


def read_carrier_bytes(path: str | Path) -> bytes:
    """Safely read raw carrier bytes within MAX_FILE_BYTES bounds."""
    return _read_bounded_bytes(Path(path))


def load_carrier(
    path: str | Path,
    *,
    allowed_formats: Iterable[CarrierFormat] | None = None,
) -> CarrierImage:
    """Safely load and validate a carrier image using magic-byte sniffing."""
    carrier_path = Path(path)
    raw_bytes = _read_bounded_bytes(carrier_path)
    detected_format = detect_magic_format(raw_bytes)

    if allowed_formats is not None:
        allowed = tuple(allowed_formats)
        if detected_format not in allowed:
            raise UnsupportedCarrierFormatError(
                f"Carrier format {detected_format} is not in allowed formats {allowed}"
            )

    decoded = _decode_and_verify(raw_bytes, detected_format)
    width, height = decoded.size
    return CarrierImage(
        path=carrier_path,
        format=detected_format,
        file_size_bytes=len(raw_bytes),
        width=width,
        height=height,
        mode=decoded.mode,
        image=decoded,
    )
