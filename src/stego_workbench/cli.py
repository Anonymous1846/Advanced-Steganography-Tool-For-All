"""Typer CLI entrypoint for stego_workbench."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, cast

import typer
from rich.console import Console
from rich.table import Table

from stego_workbench.benchmark.evaluator import run_benchmark
from stego_workbench.core.security import StegoError
from stego_workbench.models import AeadCipher, BenchmarkReport, CtfScanReport, DefendBatchReport
from stego_workbench.modes.ctf import crack_aead_candidates, scan_ctf
from stego_workbench.modes.defend import defend_scan
from stego_workbench.modes.exporters import export_report

app = typer.Typer(
    name="stego",
    help="Dual-module steganography and steganalysis workbench.",
    no_args_is_help=True,
)
ctf_app = typer.Typer(
    name="ctf",
    help="CTF inspection, extraction, and AEAD cracking commands.",
    no_args_is_help=True,
)
defend_app = typer.Typer(
    name="defend",
    help="Blue Team statistical steganalysis and triage commands.",
    no_args_is_help=True,
)
app.add_typer(ctf_app, name="ctf")
app.add_typer(defend_app, name="defend")

_console = Console()
_err_console = Console(stderr=True)
_VALID_SUITES: frozenset[str] = frozenset({"aes-256-gcm", "chacha20-poly1305"})
_VALID_DEFEND_FORMATS: frozenset[str] = frozenset({"table", "json", "csv", "sarif"})


def _render_scan_table(report: CtfScanReport) -> None:
    dims = f"{report.dimensions[0]}x{report.dimensions[1]}" if report.dimensions else "unknown"
    _console.print(
        f"[bold]Carrier:[/bold] {report.carrier_path} "
        f"({report.carrier_format}, {dims}, {report.file_size_bytes} B) | "
        f"[bold]Candidates:[/bold] {len(report.candidates)}/{report.total_candidates}"
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("Source", style="bold")
    table.add_column("Ch", justify="center")
    table.add_column("Plane", justify="center")
    table.add_column("Score", justify="right")
    table.add_column("Preview", overflow="fold")
    table.add_column("Notes", overflow="fold")

    for idx, cand in enumerate(report.candidates, start=1):
        plane_str = str(cand.bit_plane) if cand.bit_plane is not None else "-"
        table.add_row(
            str(idx),
            cand.source,
            cand.channel or "-",
            plane_str,
            f"{cand.confidence:.2f}",
            cand.preview,
            cand.notes,
        )

    _console.print(table)

    if report.carved_files:
        _console.print(f"[green]Carved {len(report.carved_files)} file(s):[/green]")
        for carved in report.carved_files:
            _console.print(f"  - {carved}")

    if report.bitplane_files:
        _console.print(f"[green]Dumped {len(report.bitplane_files)} bit-plane PNG(s).[/green]")


def _render_defend_table(batch: DefendBatchReport, console: Console | None = None) -> None:
    target_console = console or _console
    target_console.print(
        f"[bold]Target:[/bold] {batch.target_path} | "
        f"[bold]Files:[/bold] {batch.files_scanned} | "
        f"[bold]Flagged (>= {batch.threshold:.0f}):[/bold] {batch.flagged_count} | "
        f"[bold]Errors:[/bold] {batch.error_count}"
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("File", overflow="fold")
    table.add_column("Format", justify="center")
    table.add_column("Score", justify="right")
    table.add_column("Verdict", justify="center")
    table.add_column("Findings", justify="right")
    table.add_column("Notes", overflow="fold")

    for rep in batch.reports:
        note = rep.error or (rep.findings[0].title if rep.findings else "")
        table.add_row(
            rep.carrier_path,
            rep.carrier_format,
            f"{rep.risk_score:.1f}",
            rep.verdict,
            str(len(rep.findings)),
            note,
        )

    target_console.print(table)


def _render_benchmark_table(report: BenchmarkReport) -> None:
    _console.print(
        f"[bold]Cover Dir:[/bold] {report.cover_dir} | "
        f"[bold]Covers:[/bold] {report.cover_count} | "
        f"[bold]Threshold:[/bold] {report.threshold:.1f} | "
        f"[bold]FPR:[/bold] {report.fpr:.3f} (mean cover score: {report.mean_cover_risk_score:.1f})"
    )

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Strategy")
    table.add_column("Target bpp", justify="right")
    table.add_column("Samples", justify="right")
    table.add_column("TP", justify="right")
    table.add_column("TPR", justify="right")
    table.add_column("Mean Score", justify="right")

    for sc in report.scenarios:
        table.add_row(
            sc.strategy,
            f"{sc.target_bpp:.2f}",
            str(sc.sample_count),
            str(sc.true_positives),
            f"{sc.tpr:.3f}",
            f"{sc.mean_risk_score:.1f}",
        )

    _console.print(table)


@ctf_app.command("scan")
def ctf_scan(
    file: Annotated[Path, typer.Argument(help="Path to the candidate carrier image.")],
    regex: Annotated[
        str | None,
        typer.Option("--regex", help="Regex pattern used to boost and highlight matches."),
    ] = None,
    carve_dir: Annotated[
        Path | None,
        typer.Option("--carve-dir", help="Directory to save carved payloads safely (read-only)."),
    ] = None,
    dump_planes: Annotated[
        Path | None,
        typer.Option("--dump-planes", help="Directory to render monochrome bit-plane PNGs (0..7)."),
    ] = None,
    top: Annotated[
        int,
        typer.Option("--top", min=1, help="Maximum number of ranked candidates to show."),
    ] = 10,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output Pydantic JSON instead of a Rich table."),
    ] = False,
) -> None:
    """Run Tier 1 structural and Tier 2 LSB inspection on a carrier file."""
    try:
        report = scan_ctf(
            file,
            regex=regex,
            carve_dir=carve_dir,
            dump_planes_dir=dump_planes,
            top=top,
        )
    except (StegoError, re.error, OSError) as exc:
        _err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render_scan_table(report)


@ctf_app.command("crack")
def ctf_crack(
    file: Annotated[Path, typer.Argument(help="Path to the candidate carrier image.")],
    wordlist: Annotated[
        Path,
        typer.Option("--wordlist", "-w", help="Path to passphrase wordlist file."),
    ],
    suite: Annotated[
        str,
        typer.Option(
            "--suite",
            help="AEAD cipher suite ('aes-256-gcm' or 'chacha20-poly1305').",
        ),
    ] = "aes-256-gcm",
    regex: Annotated[
        str | None,
        typer.Option("--regex", help="Optional regex that decrypted plaintext must match."),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, help="Number of worker processes."),
    ] = None,
) -> None:
    """Attempt parallel Argon2id+AEAD wordlist cracking on extracted CTF streams."""
    if suite not in _VALID_SUITES:
        _err_console.print(
            f"[red]Error:[/red] Unsupported suite {suite!r}. "
            "Choose 'aes-256-gcm' or 'chacha20-poly1305'."
        )
        raise typer.Exit(code=2)

    if not wordlist.is_file():
        _err_console.print(f"[red]Error:[/red] Wordlist file not found: {wordlist}")
        raise typer.Exit(code=1)

    cipher_suite = cast(AeadCipher, suite)
    try:
        result = crack_aead_candidates(
            file,
            wordlist,
            cipher=cipher_suite,
            regex=regex,
            workers=workers,
        )
    except (StegoError, re.error, OSError) as exc:
        _err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if result.matched:
        _console.print(f"[bold green]MATCH FOUND[/bold green] ({result.cipher})")
        _console.print(f"  [bold]Passphrase:[/bold] {result.passphrase}")
        _console.print(f"  [bold]Source:[/bold]     {result.source}")
        _console.print(f"  [bold]Preview:[/bold]    {result.preview}")
    else:
        _err_console.print(
            f"[yellow]No matching passphrase found[/yellow] "
            f"after {result.attempts} candidate passphrase(s)."
        )
        raise typer.Exit(code=1)


@defend_app.command("scan")
def defend_scan_cmd(
    path: Annotated[Path, typer.Argument(help="File or directory to inspect.")],
    recursive: Annotated[
        bool,
        typer.Option(
            "--recursive/--no-recursive",
            help="Recursively scan subdirectories when path is a directory.",
        ),
    ] = True,
    threshold: Annotated[
        float,
        typer.Option("--threshold", min=0.0, max=100.0, help="Risk score flagging threshold."),
    ] = 65.0,
    fmt: Annotated[
        str,
        typer.Option("--format", help="Output format: table | json | csv | sarif."),
    ] = "table",
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to write serialized report."),
    ] = None,
    workers: Annotated[
        int | None,
        typer.Option("--workers", min=1, help="Number of worker processes for batch scan."),
    ] = None,
) -> None:
    """Run Blue Team tiered structural + statistical steganalysis."""
    normalized_fmt = fmt.lower()
    if normalized_fmt not in _VALID_DEFEND_FORMATS:
        _err_console.print(
            f"[red]Error:[/red] Unsupported format {fmt!r}. "
            "Choose one of: table, json, csv, sarif."
        )
        raise typer.Exit(code=2)

    try:
        batch = defend_scan(
            path,
            recursive=recursive,
            threshold=threshold,
            workers=workers,
        )
    except (StegoError, OSError, ValueError) as exc:
        _err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    if path.is_file() and batch.error_count == 1 and batch.reports[0].carrier_format == "UNKNOWN":
        _err_console.print(f"[red]Error:[/red] {batch.reports[0].error}")
        raise typer.Exit(code=2)

    if normalized_fmt == "table":
        if output is not None:
            rec_console = Console(record=True)
            _render_defend_table(batch, console=rec_console)
            try:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(rec_console.export_text(), encoding="utf-8")
            except OSError as exc:
                _err_console.print(f"[red]Error:[/red] Failed to write {output}: {exc}")
                raise typer.Exit(code=2) from exc
        else:
            _render_defend_table(batch)
    else:
        rendered = export_report(batch, normalized_fmt)
        if output is not None:
            try:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(rendered, encoding="utf-8")
            except OSError as exc:
                _err_console.print(f"[red]Error:[/red] Failed to write {output}: {exc}")
                raise typer.Exit(code=2) from exc
        else:
            typer.echo(rendered)

    if batch.flagged_count > 0:
        raise typer.Exit(code=1)


@app.command("benchmark")
def benchmark_cmd(
    cover_dir: Annotated[Path, typer.Argument(help="Directory of clean PNG/BMP cover images.")],
    bpps: Annotated[
        str,
        typer.Option("--bpps", help="Comma-separated target bpp values (e.g. '0.1,0.4')."),
    ] = "0.1,0.4",
    threshold: Annotated[
        float,
        typer.Option("--threshold", min=0.0, max=100.0, help="Risk threshold for TPR/FPR."),
    ] = 65.0,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Output Pydantic JSON instead of a Rich table."),
    ] = False,
) -> None:
    """Evaluate Blue Team TPR/FPR across clean covers and generated stego payloads."""
    try:
        parsed_bpps = [float(item.strip()) for item in bpps.split(",") if item.strip()]
        report = run_benchmark(cover_dir, bpps=parsed_bpps, threshold=threshold)
    except (StegoError, OSError, ValueError) as exc:
        _err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render_benchmark_table(report)
