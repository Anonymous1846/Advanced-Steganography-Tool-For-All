"""Tests for Phase 3 Blue Team statistical steganalysis, exporters, and benchmark."""

from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from stego_workbench.analyzers.tier3_statistical import analyze_tier3_statistical
from stego_workbench.benchmark.evaluator import run_benchmark
from stego_workbench.cli import app
from stego_workbench.core.carrier import load_carrier
from stego_workbench.embedders.lsb_spatial import HEADER_BYTES, embed_bytes
from stego_workbench.models import BenchmarkReport, DefendBatchReport, EmbedConfig
from stego_workbench.modes.defend import defend_file, defend_scan
from stego_workbench.modes.exporters import export_csv, export_json, export_sarif


def _create_textured_cover(path: Path, size: tuple[int, int] = (128, 128), seed: int = 0) -> Path:
    """Create a realistic correlated smooth-textured RGB PNG cover image."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)

    # Smooth multi-frequency spatial waves + deterministic gentle texture
    # (mirrors natural photographic correlation without artificial white-noise LSBs).
    r = 128.0 + 60.0 * np.sin(x / 11.0 + seed) * np.cos(y / 13.0) + 18.0 * np.sin((x + y) / 7.0)
    g = 120.0 + 55.0 * np.cos(x / 9.0) * np.sin(y / 15.0 + seed) + 20.0 * np.cos((x - y) / 6.0)
    b = 135.0 + 50.0 * np.sin((x - 2 * y) / 14.0) + 22.0 * np.sin(x / 5.0 + y / 8.0)

    arr = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def _embed_at_bpp(
    cover_path: Path,
    out_path: Path,
    target_bpp: float,
    strategy: str,
) -> Path:
    carrier = load_carrier(cover_path)
    total_slots = carrier.width * carrier.height * 3
    payload_len = max(1, (int(round(target_bpp * total_slots)) // 8) - HEADER_BYTES)
    payload = os.urandom(payload_len)
    cfg = EmbedConfig(
        strategy=strategy,  # type: ignore[arg-type]
        payload_mode="plaintext",
        bpp=1,
        channels=("R", "G", "B"),
        passphrase="test-prng-seed" if strategy == "prng" else None,
    )
    embed_bytes(cover_path, out_path, payload, cfg)
    return out_path


def test_clean_textured_baseline_passes_threshold(tmp_path: Path) -> None:
    cover = _create_textured_cover(tmp_path / "clean.png")
    report = defend_file(cover, threshold=65.0)
    assert report.error is None
    assert report.risk_score < 40.0
    assert report.verdict == "clean"

    runner = CliRunner()
    res = runner.invoke(app, ["defend", "scan", str(cover)])
    assert res.exit_code == 0


def test_sequential_lsb_0_40_bpp_detected(tmp_path: Path) -> None:
    cover = _create_textured_cover(tmp_path / "cover.png")
    stego = _embed_at_bpp(cover, tmp_path / "seq_040.png", 0.40, "sequential")

    report = defend_file(stego, threshold=65.0)
    assert report.risk_score >= 70.0
    assert report.verdict == "likely_stego"
    assert any(f.analyzer.startswith("tier3:") for f in report.findings)

    runner = CliRunner()
    res = runner.invoke(app, ["defend", "scan", str(stego)])
    assert res.exit_code == 1


def test_prng_lsb_0_35_bpp_detected_via_rs_spa(tmp_path: Path) -> None:
    cover = _create_textured_cover(tmp_path / "cover.png", seed=7)
    stego = _embed_at_bpp(cover, tmp_path / "prng_035.png", 0.35, "prng")

    carrier = load_carrier(stego)
    tier3 = analyze_tier3_statistical(carrier)
    assert tier3 is not None
    assert tier3.rs_bpp >= 0.20 or tier3.spa_bpp >= 0.20

    report = defend_file(stego, threshold=65.0)
    assert report.risk_score >= 65.0
    assert report.verdict == "likely_stego"


def test_solid_single_color_png_produces_no_nan_or_errors(tmp_path: Path) -> None:
    solid_path = tmp_path / "solid.png"
    Image.new("RGB", (64, 64), color=(128, 128, 128)).save(solid_path, format="PNG")

    carrier = load_carrier(solid_path)
    tier3 = analyze_tier3_statistical(carrier)
    assert tier3 is not None
    assert tier3.rs_bpp == 0.0
    assert tier3.spa_bpp == 0.0
    assert not math.isnan(tier3.chi2.max_p_value)
    assert all(not math.isnan(v) for v in tier3.lsb_metrics.values())

    report = defend_file(solid_path, threshold=65.0)
    assert report.error is None
    assert report.risk_score < 40.0
    assert report.verdict == "clean"


def test_batch_directory_scan_and_sarif_csv_json_exports(tmp_path: Path) -> None:
    scan_dir = tmp_path / "batch"
    sub_dir = scan_dir / "nested"
    sub_dir.mkdir(parents=True)

    clean = _create_textured_cover(scan_dir / "clean.png", seed=1)
    stego = _embed_at_bpp(clean, sub_dir / "stego.png", 0.40, "sequential")
    corrupt = scan_dir / "corrupt.png"
    corrupt.write_bytes(b"not_a_real_image")

    batch = defend_scan(scan_dir, recursive=True, threshold=65.0, workers=2)
    assert batch.files_scanned == 3
    assert batch.flagged_count == 1
    assert batch.error_count == 1
    assert any(r.carrier_path == str(stego) and r.verdict == "likely_stego" for r in batch.reports)
    assert any(r.carrier_path == str(corrupt) and r.error is not None for r in batch.reports)

    # Validate SARIF v2.1.0 schema structure
    sarif_str = export_sarif(batch)
    sarif = json.loads(sarif_str)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"]) == 1
    driver = sarif["runs"][0]["tool"]["driver"]
    assert driver["name"] == "stego-workbench"
    assert len(driver["rules"]) >= 5
    results = sarif["runs"][0]["results"]
    assert any(r["ruleId"] == "STEGO-RISK-THRESHOLD" for r in results)
    assert any(r["ruleId"] == "STEGO-LOAD-ERROR" for r in results)

    # Validate JSON & CSV
    parsed_json = DefendBatchReport.model_validate_json(export_json(batch))
    assert parsed_json.files_scanned == 3

    rows = list(csv.DictReader(io.StringIO(export_csv(batch))))
    assert len(rows) == 3

    # CLI exit code 1 when any file >= threshold, writing SARIF output file
    sarif_out = tmp_path / "out.sarif"
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["defend", "scan", str(scan_dir), "--format", "sarif", "--output", str(sarif_out)],
    )
    assert res.exit_code == 1
    assert sarif_out.is_file()

    # CLI exit code 2 on missing path
    bad_res = runner.invoke(app, ["defend", "scan", str(tmp_path / "does_not_exist")])
    assert bad_res.exit_code == 2


def test_benchmark_evaluator_and_cli_json(tmp_path: Path) -> None:
    cover_dir = tmp_path / "covers"
    cover_dir.mkdir()
    _create_textured_cover(cover_dir / "c1.png", size=(96, 96), seed=10)
    _create_textured_cover(cover_dir / "c2.png", size=(96, 96), seed=20)

    report = run_benchmark(cover_dir, bpps=(0.1, 0.4), threshold=65.0, workers=2)
    assert report.cover_count == 2
    assert report.fpr == 0.0
    assert len(report.scenarios) == 4  # 2 bpps * (sequential, prng)
    high_scenarios = [s for s in report.scenarios if s.target_bpp == 0.4]
    assert all(s.tpr == 1.0 for s in high_scenarios)

    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        ["benchmark", str(cover_dir), "--bpps", "0.4", "--threshold", "65", "--json"],
    )
    assert cli_res.exit_code == 0
    parsed = BenchmarkReport.model_validate_json(cli_res.stdout)
    assert parsed.cover_count == 2
    assert len(parsed.scenarios) == 2
