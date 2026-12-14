"""Blue Team tiered steganalysis triage, ensemble risk scoring, and batch scanning."""

from __future__ import annotations

import concurrent.futures
import math
import os
from pathlib import Path

from stego_workbench.analyzers.tier1_structural import analyze_tier1_structural
from stego_workbench.analyzers.tier3_statistical import Tier3Report, analyze_tier3_statistical
from stego_workbench.core.carrier import CarrierImage, load_carrier, read_carrier_bytes
from stego_workbench.core.security import (
    MalformedCarrierError,
    StegoError,
    detect_magic_format,
)
from stego_workbench.models import (
    CtfCandidate,
    DefendBatchReport,
    Finding,
    RiskLevel,
    RiskReport,
    VerdictLevel,
)


def _tier1_to_findings(t1_candidates: list[CtfCandidate]) -> tuple[list[Finding], float]:
    findings: list[Finding] = []
    score = 0.0

    for cand in t1_candidates:
        size = len(cand.raw_bytes) if cand.raw_bytes else 0
        if cand.source.startswith("carve:"):
            sig = cand.source.split(":", 1)[1]
            findings.append(
                Finding(
                    analyzer="tier1:signature_carve",
                    title=f"Embedded {sig} Payload Detected",
                    severity="critical",
                    confidence=0.95,
                    description=f"Embedded {sig} signature discovered ({cand.notes}).",
                    evidence={"source": cand.source, "size_bytes": size, "notes": cand.notes},
                )
            )
            score += 55.0
        elif cand.source == "eof:trailing":
            sev = "high" if size >= 8 else "medium"
            findings.append(
                Finding(
                    analyzer="tier1:eof_trailing",
                    title="Trailing Bytes After Image EOF",
                    severity=sev,
                    confidence=0.90,
                    description=f"Found {size} trailing bytes appended past container EOF.",
                    evidence={"size_bytes": size, "preview": cand.preview, "notes": cand.notes},
                )
            )
            score += 50.0 if size >= 8 else 25.0
        elif cand.source.startswith("png:chunk:"):
            chunk_name = cand.source.split(":", 2)[2]
            findings.append(
                Finding(
                    analyzer="tier1:png_chunk",
                    title=f"Unknown PNG Ancillary Chunk ({chunk_name})",
                    severity="medium",
                    confidence=0.75,
                    description=f"Non-standard PNG chunk '{chunk_name}' ({size} bytes).",
                    evidence={"chunk": chunk_name, "size_bytes": size, "notes": cand.notes},
                )
            )
            score += 25.0
        elif cand.source.startswith("png:"):
            if "blocked" in cand.notes or "crc_mismatch" in cand.notes:
                findings.append(
                    Finding(
                        analyzer="tier1:png_metadata",
                        title=f"Suspicious PNG Metadata ({cand.source})",
                        severity="high",
                        confidence=0.85,
                        description=f"Anomalous PNG metadata chunk ({cand.notes}).",
                        evidence={"source": cand.source, "notes": cand.notes},
                    )
                )
                score += 40.0
            else:
                findings.append(
                    Finding(
                        analyzer="tier1:png_metadata",
                        title=f"PNG Metadata Chunk ({cand.source})",
                        severity="info",
                        confidence=0.40,
                        description=f"Metadata text chunk present ({cand.notes}).",
                        evidence={"source": cand.source, "size_bytes": size, "notes": cand.notes},
                    )
                )
                score += 5.0

    return findings, min(85.0, score)


def _score_tier3(tier3: Tier3Report) -> float:
    avg_est = 0.5 * (tier3.rs_bpp + tier3.spa_bpp)
    peak_est = max(tier3.rs_bpp, tier3.spa_bpp)

    if avg_est < 0.07 and peak_est < 0.10:
        rs_spa_score = avg_est * 120.0
    else:
        blended = 0.65 * avg_est + 0.35 * peak_est
        rs_spa_score = min(85.0, 20.0 + blended * 165.0)

    chi2_score = 0.0
    if tier3.chi2.sequential_detected:
        chi2_score = 30.0 if tier3.chi2.max_p_value >= 0.85 else 22.0

    entropy_bonus = 0.0
    trans = tier3.lsb_metrics["mean_transition_rate"]
    byte_ent = tier3.lsb_metrics["mean_byte_entropy"]
    if (tier3.rs_bpp >= 0.08 or tier3.spa_bpp >= 0.08) and trans >= 0.45 and byte_ent >= 7.80:
        entropy_bonus = 8.0

    return min(100.0, rs_spa_score + chi2_score + entropy_bonus)


def _classify_risk(risk_score: float, threshold: float) -> tuple[RiskLevel, VerdictLevel]:
    if risk_score >= threshold:
        verdict: VerdictLevel = "likely_stego"
    elif risk_score >= max(25.0, threshold * 0.5):
        verdict = "suspicious"
    else:
        verdict = "clean"

    if risk_score >= 80.0:
        overall: RiskLevel = "critical"
    elif risk_score >= threshold:
        overall = "high"
    elif risk_score >= 35.0:
        overall = "medium"
    elif risk_score >= 10.0:
        overall = "low"
    else:
        overall = "none"

    return overall, verdict


def defend_file(path: str | Path, *, threshold: float = 65.0) -> RiskReport:
    """Run two-stage (structural + statistical) Blue Team triage on a single file."""
    target = Path(path)

    try:
        raw_bytes = read_carrier_bytes(target)
        carrier_format = detect_magic_format(raw_bytes)
    except (StegoError, OSError) as exc:
        return RiskReport(
            carrier_path=str(target),
            carrier_format="UNKNOWN",
            file_size_bytes=target.stat().st_size if target.is_file() else 0,
            dimensions=None,
            overall_risk="none",
            risk_score=0.0,
            verdict="clean",
            threshold=threshold,
            findings=[
                Finding(
                    analyzer="core:loader",
                    title="Carrier Validation Error",
                    severity="info",
                    confidence=1.0,
                    description=str(exc),
                    evidence={"error": str(exc)},
                )
            ],
            error=str(exc),
        )

    carrier: CarrierImage | None = None
    decode_error: str | None = None
    try:
        carrier = load_carrier(target)
    except (MalformedCarrierError, StegoError, OSError) as exc:
        decode_error = str(exc)

    # Stage 1: Structural & metadata analysis
    t1_cands, _ = analyze_tier1_structural(raw_bytes, carrier_format)
    findings, t1_score = _tier1_to_findings(t1_cands)

    # Stage 2: Tier 3 statistical steganalysis on decoded lossless carriers
    t3_score = 0.0
    if carrier is not None:
        tier3 = analyze_tier3_statistical(carrier)
        if tier3 is not None:
            t3_score = _score_tier3(tier3)
            findings.extend(tier3.findings)
            if not tier3.findings:
                findings.append(
                    Finding(
                        analyzer="tier3:statistical_summary",
                        title="Statistical LSB Baseline Normal",
                        severity="info",
                        confidence=0.85,
                        description=(
                            f"RS={tier3.rs_bpp:.3f} bpp, SPA={tier3.spa_bpp:.3f} bpp, "
                            f"Chi2 max_p={tier3.chi2.max_p_value:.3f}."
                        ),
                        evidence={
                            "rs_bpp": tier3.rs_bpp,
                            "spa_bpp": tier3.spa_bpp,
                            "chi2_max_p": tier3.chi2.max_p_value,
                            "lsb_metrics": tier3.lsb_metrics,
                        },
                    )
                )
    elif decode_error is not None:
        findings.append(
            Finding(
                analyzer="core:loader",
                title="Image Decode Failure",
                severity="medium",
                confidence=0.90,
                description=f"Structural scan completed, but pixel decode failed: {decode_error}",
                evidence={"error": decode_error},
            )
        )
        t1_score = min(100.0, t1_score + 20.0)

    total_score = round(min(100.0, max(0.0, t1_score + t3_score)), 2)
    overall_risk, verdict = _classify_risk(total_score, threshold)
    dimensions = (carrier.width, carrier.height) if carrier is not None else None

    return RiskReport(
        carrier_path=str(target),
        carrier_format=carrier_format,
        file_size_bytes=len(raw_bytes),
        dimensions=dimensions,
        overall_risk=overall_risk,
        risk_score=total_score,
        verdict=verdict,
        threshold=threshold,
        findings=findings,
        error=decode_error,
    )


def _defend_worker(task: tuple[str, float]) -> RiskReport:
    file_path, threshold = task
    return defend_file(file_path, threshold=threshold)


def defend_scan(
    path: str | Path,
    *,
    recursive: bool = True,
    threshold: float = 65.0,
    workers: int | None = None,
) -> DefendBatchReport:
    """Scan a single file or directory of files using parallel Blue Team triage."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Scan target does not exist: {target}")

    if target.is_file():
        files = [target]
    elif target.is_dir():
        iterator = target.rglob("*") if recursive else target.iterdir()
        files = sorted(p for p in iterator if p.is_file())
    else:
        raise ValueError(f"Unsupported scan target type: {target}")

    if not files:
        return DefendBatchReport(
            target_path=str(target),
            threshold=threshold,
            files_scanned=0,
            flagged_count=0,
            error_count=0,
            reports=[],
        )

    if len(files) == 1 or workers == 1:
        reports = [defend_file(f, threshold=threshold) for f in files]
    else:
        worker_count = workers or max(1, min(os.cpu_count() or 2, len(files)))
        chunk = max(1, math.ceil(len(files) / (worker_count * 2)))
        tasks = [(str(f), threshold) for f in files]
        with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count) as executor:
            reports = list(executor.map(_defend_worker, tasks, chunksize=chunk))

    flagged = sum(1 for r in reports if r.risk_score >= threshold)
    errors = sum(1 for r in reports if r.error is not None)

    return DefendBatchReport(
        target_path=str(target),
        threshold=threshold,
        files_scanned=len(reports),
        flagged_count=flagged,
        error_count=errors,
        reports=reports,
    )
