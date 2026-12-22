"""Tier 2 NumPy bit-plane and LSB sweep analyzer for lossless carriers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from stego_workbench.core.carrier import CarrierImage
from stego_workbench.models import CtfCandidate

_DEFAULT_PLANES: tuple[int, ...] = (0, 1, 2, 3)
# (suffix, column-major scan, packbits bit order). Empty suffix = original row-major MSB-first.
# ponytail: every stream is held in RAM; stream per variant if large carriers hit memory limits.
_VARIANTS: tuple[tuple[str, bool, str], ...] = (
    ("", False, "big"),
    ("col", True, "big"),
    ("lsbf", False, "little"),
)


def _format_preview(data: bytes, max_chars: int = 80) -> str:
    if not data:
        return ""
    sample = data[: max_chars * 2]
    text = "".join(chr(b) if 0x20 <= b <= 0x7E else "." for b in sample)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def _to_rgb_array(carrier: CarrierImage) -> tuple[np.ndarray, bool]:
    img = carrier.image
    if img.mode == "RGBA":
        return np.asarray(img, dtype=np.uint8), True
    if img.mode == "RGB":
        return np.asarray(img, dtype=np.uint8), False

    has_alpha = "A" in img.mode or "transparency" in img.info
    target_mode = "RGBA" if has_alpha else "RGB"
    converted = img.convert(target_mode)
    return np.asarray(converted, dtype=np.uint8), has_alpha


def _channel_specs(has_alpha: bool) -> list[tuple[str, tuple[int, ...]]]:
    specs: list[tuple[str, tuple[int, ...]]] = [
        ("R", (0,)),
        ("G", (1,)),
        ("B", (2,)),
    ]
    if has_alpha:
        specs.append(("A", (3,)))
    specs.extend(
        [
            ("RGB", (0, 1, 2)),
            ("BGR", (2, 1, 0)),
        ]
    )
    if has_alpha:
        specs.append(("RGBA", (0, 1, 2, 3)))
    return specs


def extract_lsb_streams(
    carrier: CarrierImage,
    *,
    bit_planes: tuple[int, ...] = _DEFAULT_PLANES,
) -> list[CtfCandidate]:
    """Extract packed LSB bit-plane byte streams across single and interleaved channels."""
    if carrier.format not in ("PNG", "BMP"):
        return []

    arr, has_alpha = _to_rgb_array(carrier)
    specs = _channel_specs(has_alpha)
    candidates: list[CtfCandidate] = []

    for plane in bit_planes:
        if not 0 <= plane <= 7:
            raise ValueError(f"bit_plane must be in 0..7, got {plane}")

        for vname, transpose, bitorder in _VARIANTS:
            view = arr.transpose(1, 0, 2) if transpose else arr
            for label, indices in specs:
                bits = ((view[:, :, indices] >> plane) & 1).astype(np.uint8).reshape(-1)
                packed = np.packbits(bits, bitorder=bitorder).tobytes()
                name = f"{label}:{vname}" if vname else label
                candidates.append(
                    CtfCandidate(
                        source="tier2:lsb",
                        channel=name,
                        bit_plane=plane,
                        confidence=0.25 if plane == 0 else 0.15,
                        preview=_format_preview(packed),
                        raw_bytes=packed,
                        notes=f"channels={name}; plane={plane}; bytes={len(packed)}",
                    )
                )

    return candidates


def dump_bitplanes(carrier: CarrierImage, output_dir: str | Path) -> list[Path]:
    """Render monochrome PNG images for bit planes 0..7 across each channel."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    arr, has_alpha = _to_rgb_array(carrier)
    channels = [("R", 0), ("G", 1), ("B", 2)]
    if has_alpha:
        channels.append(("A", 3))

    written: list[Path] = []
    stem = carrier.path.stem

    for ch_name, ch_idx in channels:
        channel_slice = arr[:, :, ch_idx]
        for plane in range(8):
            plane_pixels = (((channel_slice >> plane) & 1) * 255).astype(np.uint8)
            out_path = out_dir / f"{stem}_{ch_name}_plane{plane}.png"
            Image.fromarray(plane_pixels, mode="L").save(out_path, format="PNG")
            written.append(out_path)

    return written
