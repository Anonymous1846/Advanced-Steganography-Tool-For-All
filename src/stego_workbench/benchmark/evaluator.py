"""Automated TPR/FPR benchmark runner across synthetic sequential & PRNG stego payloads."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from stego_workbench.core.carrier import CarrierImage, load_carrier
from stego_workbench.core.security import StegoError
from stego_workbench.embedders.lsb_spatial import (
    HEADER_BYTES,
    LOSSLESS_FORMATS,
    calculate_capacity_bytes,
    embed_bytes,
)
from stego_workbench.models import (
    BenchmarkReport,
    BenchmarkScenario,
    EmbedConfig,
    EmbedStrategy,
)
from stego_workbench.modes.defend import defend_file, defend_scan


def _discover_lossless_covers(cover_dir: Path) -> list[CarrierImage]:
    if not cover_dir.exists():
        raise FileNotFoundError(f"Cover directory does not exist: {cover_dir}")
    if not cover_dir.is_dir():
        raise NotADirectoryError(f"Cover path is not a directory: {cover_dir}")

    covers: list[CarrierImage] = []
    for path in sorted(p for p in cover_dir.iterdir() if p.is_file()):
        try:
            carrier = load_carrier(path, allowed_formats=LOSSLESS_FORMATS)
        except (StegoError, OSError):
            continue
        if carrier.mode in ("RGB", "RGBA"):
            covers.append(carrier)

    if not covers:
        raise ValueError(f"No valid RGB/RGBA PNG or BMP cover images found in {cover_dir}")
    return covers


def run_benchmark(
    cover_dir: str | Path,
    *,
    bpps: Iterable[float] = (0.1, 0.4),
    threshold: float = 65.0,
    workers: int | None = None,
) -> BenchmarkReport:
    """Evaluate FPR on clean covers and TPR across sequential & PRNG stego scenarios."""
    cover_path = Path(cover_dir)
    bpp_list = [float(b) for b in bpps]
    if not bpp_list:
        raise ValueError("bpps must contain at least one target bpp value")
    for bpp in bpp_list:
        if not 0.0 < bpp <= 4.0:
            raise ValueError(f"Target bpp must be in (0.0, 4.0], got {bpp}")

    covers = _discover_lossless_covers(cover_path)

    # Evaluate clean cover baseline
    cover_reports = [defend_file(c.path, threshold=threshold) for c in covers]
    false_positives = sum(1 for r in cover_reports if r.risk_score >= threshold)
    fpr = round(false_positives / len(covers), 4)
    mean_cover_risk = round(
        sum(r.risk_score for r in cover_reports) / len(cover_reports), 2
    )

    scenarios: list[BenchmarkScenario] = []
    strategies: tuple[EmbedStrategy, ...] = ("sequential", "prng")

    for target_bpp in bpp_list:
        embed_bpp = max(1, min(4, math.ceil(target_bpp)))
        for strategy in strategies:
            cfg = EmbedConfig(
                strategy=strategy,
                payload_mode="plaintext",
                bpp=embed_bpp,
                channels=("R", "G", "B"),
                passphrase="benchmark-prng-seed" if strategy == "prng" else None,
            )

            with tempfile.TemporaryDirectory(prefix=f"stego_bench_{strategy}_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                for idx, carrier in enumerate(covers):
                    total_slots = carrier.width * carrier.height * 3
                    target_bits = int(round(target_bpp * total_slots))
                    max_cap = calculate_capacity_bytes(carrier, cfg)
                    payload_len = max(1, min(max_cap, (target_bits // 8) - HEADER_BYTES))
                    payload = os.urandom(payload_len)
                    ext = ".bmp" if carrier.format == "BMP" else ".png"
                    out_file = tmp_root / f"stego_{idx}{ext}"
                    embed_bytes(carrier.path, out_file, payload, cfg)

                batch = defend_scan(
                    tmp_root,
                    recursive=False,
                    threshold=threshold,
                    workers=workers,
                )

            tp = sum(1 for r in batch.reports if r.risk_score >= threshold)
            sample_count = len(batch.reports)
            tpr = round(tp / sample_count, 4) if sample_count else 0.0
            mean_score = (
                round(sum(r.risk_score for r in batch.reports) / sample_count, 2)
                if sample_count
                else 0.0
            )
            scenarios.append(
                BenchmarkScenario(
                    strategy=strategy,
                    target_bpp=target_bpp,
                    sample_count=sample_count,
                    true_positives=tp,
                    tpr=tpr,
                    mean_risk_score=mean_score,
                )
            )

    return BenchmarkReport(
        cover_dir=str(cover_path),
        cover_count=len(covers),
        threshold=threshold,
        false_positives=false_positives,
        fpr=fpr,
        mean_cover_risk_score=mean_cover_risk,
        scenarios=scenarios,
    )
