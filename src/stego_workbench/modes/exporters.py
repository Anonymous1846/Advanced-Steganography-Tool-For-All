"""Serializers for Blue Team Defend reports (JSON, CSV, SARIF v2.1.0)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from stego_workbench import __version__
from stego_workbench.models import DefendBatchReport, Finding, RiskReport, SeverityLevel

_SARIF_SCHEMA = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/main/Schemata/sarif-schema-2.1.0.json"
)

_ANALYZER_RULE_MAP: dict[str, str] = {
    "tier1:eof_trailing": "STEGO-T1-EOF",
    "tier1:signature_carve": "STEGO-T1-CARVE",
    "tier1:png_chunk": "STEGO-T1-CHUNK",
    "tier1:png_metadata": "STEGO-T1-META",
    "tier3:chi_square_pov": "STEGO-T3-CHI2",
    "tier3:rs_analysis": "STEGO-T3-RS",
    "tier3:spa": "STEGO-T3-SPA",
    "tier3:lsb_entropy": "STEGO-T3-ENTROPY",
    "tier3:statistical_summary": "STEGO-T3-SUMMARY",
    "core:loader": "STEGO-LOAD-ERROR",
}

_SARIF_RULES: list[dict[str, Any]] = [
    {
        "id": "STEGO-T1-EOF",
        "name": "TrailingBytesAfterEOF",
        "shortDescription": {"text": "Trailing bytes detected past image EOF terminator."},
        "defaultConfiguration": {"level": "error"},
    },
    {
        "id": "STEGO-T1-CARVE",
        "name": "EmbeddedFileSignature",
        "shortDescription": {"text": "Embedded file signature detected inside carrier."},
        "defaultConfiguration": {"level": "error"},
    },
    {
        "id": "STEGO-T1-CHUNK",
        "name": "UnknownPngAncillaryChunk",
        "shortDescription": {"text": "Non-standard PNG ancillary chunk present."},
        "defaultConfiguration": {"level": "warning"},
    },
    {
        "id": "STEGO-T1-META",
        "name": "PngMetadataAnomaly",
        "shortDescription": {"text": "PNG metadata text chunk observation."},
        "defaultConfiguration": {"level": "note"},
    },
    {
        "id": "STEGO-T3-CHI2",
        "name": "ChiSquareSequentialLSB",
        "shortDescription": {"text": "Chi-Square PoV indicates sequential LSB embedding."},
        "defaultConfiguration": {"level": "error"},
    },
    {
        "id": "STEGO-T3-RS",
        "name": "RSSteganalysisAnomaly",
        "shortDescription": {"text": "Regular-Singular analysis indicates spatial LSB payload."},
        "defaultConfiguration": {"level": "error"},
    },
    {
        "id": "STEGO-T3-SPA",
        "name": "SamplePairAnalysisAnomaly",
        "shortDescription": {"text": "Sample Pair Analysis indicates spatial LSB payload."},
        "defaultConfiguration": {"level": "error"},
    },
    {
        "id": "STEGO-T3-ENTROPY",
        "name": "HighLsbEntropy",
        "shortDescription": {"text": "Elevated LSB spatial transition rate and entropy."},
        "defaultConfiguration": {"level": "note"},
    },
    {
        "id": "STEGO-T3-SUMMARY",
        "name": "StatisticalBaselineSummary",
        "shortDescription": {"text": "Baseline Tier 3 statistical metrics summary."},
        "defaultConfiguration": {"level": "note"},
    },
    {
        "id": "STEGO-RISK-THRESHOLD",
        "name": "RiskThresholdExceeded",
        "shortDescription": {"text": "Ensemble steganalysis risk score met or exceeded threshold."},
        "defaultConfiguration": {"level": "error"},
    },
    {
        "id": "STEGO-LOAD-ERROR",
        "name": "CarrierValidationError",
        "shortDescription": {"text": "Carrier failed security or structural validation."},
        "defaultConfiguration": {"level": "note"},
    },
]


def _severity_to_sarif_level(severity: SeverityLevel) -> str:
    if severity in ("critical", "high"):
        return "error"
    if severity == "medium":
        return "warning"
    return "note"


def _finding_rule_id(finding: Finding) -> str:
    return _ANALYZER_RULE_MAP.get(finding.analyzer, "STEGO-RISK-THRESHOLD")


def export_json(batch: DefendBatchReport) -> str:
    """Serialize a DefendBatchReport to formatted JSON."""
    return batch.model_dump_json(indent=2)


def export_csv(batch: DefendBatchReport) -> str:
    """Serialize a DefendBatchReport to CSV rows."""
    buffer = io.StringIO()
    fieldnames = [
        "carrier_path",
        "carrier_format",
        "file_size_bytes",
        "dimensions",
        "risk_score",
        "overall_risk",
        "verdict",
        "threshold",
        "finding_count",
        "top_finding",
        "error",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()

    for report in batch.reports:
        dims = f"{report.dimensions[0]}x{report.dimensions[1]}" if report.dimensions else ""
        top_title = report.findings[0].title if report.findings else ""
        writer.writerow(
            {
                "carrier_path": report.carrier_path,
                "carrier_format": report.carrier_format,
                "file_size_bytes": report.file_size_bytes,
                "dimensions": dims,
                "risk_score": f"{report.risk_score:.2f}",
                "overall_risk": report.overall_risk,
                "verdict": report.verdict,
                "threshold": f"{report.threshold:.2f}",
                "finding_count": len(report.findings),
                "top_finding": top_title,
                "error": report.error or "",
            }
        )

    return buffer.getvalue()


def _report_to_sarif_results(report: RiskReport) -> list[dict[str, Any]]:
    uri = Path(report.carrier_path).as_posix()
    results: list[dict[str, Any]] = []

    for finding in report.findings:
        if finding.severity == "info" and finding.analyzer == "tier3:statistical_summary":
            continue
        results.append(
            {
                "ruleId": _finding_rule_id(finding),
                "level": _severity_to_sarif_level(finding.severity),
                "message": {"text": f"{finding.title}: {finding.description}"},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri},
                        }
                    }
                ],
                "properties": {
                    "analyzer": finding.analyzer,
                    "confidence": finding.confidence,
                    "risk_score": report.risk_score,
                    "verdict": report.verdict,
                    "evidence": finding.evidence,
                },
            }
        )

    if report.risk_score >= report.threshold:
        results.append(
            {
                "ruleId": "STEGO-RISK-THRESHOLD",
                "level": "error",
                "message": {
                    "text": (
                        f"Carrier '{uri}' flagged as {report.verdict} with risk score "
                        f"{report.risk_score:.2f} (threshold {report.threshold:.2f})."
                    )
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": uri},
                        }
                    }
                ],
                "properties": {
                    "risk_score": report.risk_score,
                    "threshold": report.threshold,
                    "verdict": report.verdict,
                },
            }
        )

    return results


def export_sarif(batch: DefendBatchReport) -> str:
    """Serialize a DefendBatchReport to SARIF v2.1.0 JSON."""
    sarif_results: list[dict[str, Any]] = []
    for report in batch.reports:
        sarif_results.extend(_report_to_sarif_results(report))

    payload: dict[str, Any] = {
        "$schema": _SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "stego-workbench",
                        "version": __version__,
                        "informationUri": "https://github.com/stego-workbench",
                        "rules": _SARIF_RULES,
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(payload, indent=2)


def export_report(batch: DefendBatchReport, fmt: str) -> str:
    """Dispatch batch serialization to json, csv, or sarif."""
    normalized = fmt.lower()
    if normalized == "json":
        return export_json(batch)
    if normalized == "csv":
        return export_csv(batch)
    if normalized == "sarif":
        return export_sarif(batch)
    raise ValueError(f"Unsupported export format: {fmt!r}")
