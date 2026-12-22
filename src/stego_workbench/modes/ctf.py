"""CTF Mode orchestrator: Tier 1 + Tier 2 ranking and parallel AEAD wordlist cracking."""

from __future__ import annotations

import base64
import binascii
import concurrent.futures
import contextlib
import hashlib
import math
import os
import re
import struct
import zlib
from collections.abc import Iterator
from pathlib import Path

from cryptography.exceptions import InvalidTag

from stego_workbench.analyzers.tier1_structural import (
    EMBEDDED_SIGNATURES,
    MAX_CARVE_BYTES,
    analyze_tier1_structural,
)
from stego_workbench.analyzers.tier2_visual import dump_bitplanes, extract_lsb_streams
from stego_workbench.core.carrier import CarrierImage, load_carrier, read_carrier_bytes
from stego_workbench.core.security import CryptoError, MalformedCarrierError, detect_magic_format
from stego_workbench.crypto.aead import MIN_WIRE_BYTES, Argon2Params, decrypt
from stego_workbench.models import AeadCipher, CrackResult, CtfCandidate, CtfScanReport

_SCAN_WINDOW = 262_144
_ASCII_RUN_RE = re.compile(rb"[ -~\t\r\n]{6,}")
_BASE64_RUN_RE = re.compile(rb"(?:[A-Za-z0-9+/]{4}){4,}(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?")
_HEX_RUN_RE = re.compile(rb"(?:[0-9a-fA-F]{2}){8,}")


def _clean_preview(data: bytes, max_chars: int = 80) -> str:
    text = "".join(chr(b) if 0x20 <= b <= 0x7E else "." for b in data[: max_chars * 2])
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def _center_preview_on_match(data: bytes, start: int, end: int, max_chars: int = 80) -> str:
    span = end - start
    if span >= max_chars:
        return _clean_preview(data[start : start + max_chars], max_chars)
    pad = (max_chars - span) // 2
    lo = max(0, start - pad)
    hi = min(len(data), lo + max_chars)
    return _clean_preview(data[lo:hi], max_chars)


def _source_prior(source: str) -> float:
    if source.startswith("decode:"):
        return 0.50
    if source.startswith("carve:"):
        return 0.70
    if source == "eof:trailing":
        return 0.65
    if source.startswith("png:"):
        return 0.55
    if source == "tier2:lsb":
        return 0.15
    return 0.25


def _score_candidate(
    candidate: CtfCandidate,
    compiled_regex: re.Pattern[bytes] | None,
) -> CtfCandidate:
    raw = candidate.raw_bytes
    if not raw:
        return candidate

    sample = raw[:_SCAN_WINDOW]
    score = _source_prior(candidate.source)
    notes_parts = [candidate.notes] if candidate.notes else []
    preview = candidate.preview

    # Check embedded file magic signatures
    for sig_name, sig_bytes in EMBEDDED_SIGNATURES:
        if sample.startswith(sig_bytes):
            score = max(score, 0.85)
            notes_parts.append(f"magic={sig_name}")
            break
        if sig_bytes in sample:
            score += 0.25
            notes_parts.append(f"contains_magic={sig_name}")
            break

    # Check contiguous printable ASCII, Base64, and hex coherence
    ascii_runs = _ASCII_RUN_RE.findall(sample)
    longest_ascii = max((len(r) for r in ascii_runs), default=0)
    if longest_ascii >= 12:
        score += min(0.25, longest_ascii / 160.0)
        best_run = max(ascii_runs, key=len)
        notes_parts.append(f"ascii_run={longest_ascii}")
        if candidate.source == "tier2:lsb":
            preview = _clean_preview(best_run)
    elif longest_ascii >= 6:
        score += 0.08

    b64_runs = _BASE64_RUN_RE.findall(sample)
    if b64_runs:
        longest_b64 = max(len(r) for r in b64_runs)
        score += min(0.15, longest_b64 / 200.0)
        notes_parts.append(f"b64_run={longest_b64}")

    hex_runs = _HEX_RUN_RE.findall(sample)
    if hex_runs:
        longest_hex = max(len(r) for r in hex_runs)
        score += min(0.10, longest_hex / 256.0)

    # User regex boost (highest priority)
    if compiled_regex is not None:
        match = compiled_regex.search(sample)
        if match is None and len(raw) > len(sample):
            match = compiled_regex.search(raw)
        if match is not None:
            score = max(score + 0.55, 0.95)
            preview = _center_preview_on_match(raw, match.start(), match.end())
            notes_parts.append("regex_match")

    clamped = round(min(1.0, max(0.0, score)), 4)
    # Deduplicate note fragments preserving order
    unique_notes = "; ".join(dict.fromkeys(p for p in notes_parts if p))

    return candidate.model_copy(
        update={
            "confidence": clamped,
            "preview": preview,
            "notes": unique_notes,
        }
    )


def _deduplicate_candidates(candidates: list[CtfCandidate]) -> list[CtfCandidate]:
    by_hash: dict[str, CtfCandidate] = {}
    no_bytes: list[CtfCandidate] = []

    for cand in candidates:
        if not cand.raw_bytes:
            no_bytes.append(cand)
            continue
        digest = hashlib.sha256(cand.raw_bytes).hexdigest()
        existing = by_hash.get(digest)
        if existing is None or cand.confidence > existing.confidence:
            by_hash[digest] = cand

    return list(by_hash.values()) + no_bytes


_MAX_DECODE_DEPTH = 3
_DECODE_PARENTS = 20


def _printable_ratio(data: bytes) -> float:
    return sum(0x20 <= b <= 0x7E or b in b"\t\r\n" for b in data) / len(data) if data else 0.0


def _longest_run(rx: re.Pattern[bytes], data: bytes) -> bytes | None:
    runs = rx.findall(data[:_SCAN_WINDOW])
    return max(runs, key=len) if runs else None


def _decode_steps(data: bytes) -> Iterator[tuple[str, bytes]]:
    """One decoding layer: base64 / hex run, zlib-or-gzip stream, and (raw data only) 1-byte XOR."""
    if run := _longest_run(_BASE64_RUN_RE, data):
        with contextlib.suppress(binascii.Error):
            yield "b64", base64.b64decode(run)
    if run := _longest_run(_HEX_RUN_RE, data):
        yield "hex", bytes.fromhex(run.decode("ascii"))
    try:
        # wbits=47 auto-detects zlib or gzip; cap output to block decompression bombs.
        out = zlib.decompressobj(47).decompress(data, MAX_CARVE_BYTES + 1)
        if 0 < len(out) <= MAX_CARVE_BYTES:
            yield "zlib", out
    except zlib.error:
        pass


def _xor_steps(data: bytes) -> Iterator[tuple[str, bytes]]:
    # Only for binary-looking data; a key must turn the head printable to count.
    if _printable_ratio(data[:64]) >= 0.5:
        return
    for key in range(1, 256):
        table = bytes(b ^ key for b in range(256))
        if _printable_ratio(data[:64].translate(table)) >= 0.95:
            yield f"xor{key:02x}", data.translate(table)


def _interesting(data: bytes, rx: re.Pattern[bytes] | None) -> bool:
    return len(data) >= 4 and (
        any(data.startswith(sig) for _, sig in EMBEDDED_SIGNATURES)
        or _printable_ratio(data[:4096]) >= 0.9
        or (rx is not None and rx.search(data) is not None)
    )


def _decode_chain(
    data: bytes,
    rx: re.Pattern[bytes] | None,
    chain: tuple[str, ...] = (),
) -> Iterator[tuple[str, bytes]]:
    """Recursively peel encoding layers; yield (chain, bytes) for each interesting result."""
    steps = list(_decode_steps(data))
    if not chain:
        steps += _xor_steps(data)
    for name, out in steps:
        if not out or out == data:
            continue
        path = (*chain, name)
        if _interesting(out, rx):
            yield "+".join(path), out
        if len(path) < _MAX_DECODE_DEPTH:
            yield from _decode_chain(out, rx, path)


def _decoded_candidates(
    parents: list[CtfCandidate], rx: re.Pattern[bytes] | None
) -> list[CtfCandidate]:
    top = sorted((c for c in parents if c.raw_bytes), key=lambda c: c.confidence, reverse=True)
    return [
        _score_candidate(
            CtfCandidate(
                source=f"decode:{chain}",
                confidence=0.0,
                preview=_clean_preview(out),
                raw_bytes=out,
                notes=f"from {p.source}",
            ),
            rx,
        )
        for p in top[:_DECODE_PARENTS]
        for chain, out in _decode_chain(p.raw_bytes or b"", rx)
    ]


def _load_for_ctf(path: Path) -> tuple[bytes, CarrierImage | None]:
    raw_bytes = read_carrier_bytes(path)
    try:
        carrier = load_carrier(path)
    except MalformedCarrierError:
        carrier = None
    return raw_bytes, carrier


def scan_ctf(
    path: str | Path,
    *,
    regex: str | None = None,
    carve_dir: str | Path | None = None,
    dump_planes_dir: str | Path | None = None,
    top: int = 10,
    max_carve_bytes: int = MAX_CARVE_BYTES,
) -> CtfScanReport:
    """Run Tier 1 + Tier 2 CTF extraction, deduplication, and candidate ranking."""
    target_path = Path(path)
    raw_bytes, carrier = _load_for_ctf(target_path)
    carrier_format = carrier.format if carrier is not None else detect_magic_format(raw_bytes)
    dimensions = (carrier.width, carrier.height) if carrier is not None else None

    compiled_regex = re.compile(regex.encode("utf-8")) if regex else None
    carve_path = Path(carve_dir) if carve_dir is not None else None

    tier1_cands, carved_paths = analyze_tier1_structural(
        raw_bytes,
        carrier_format,
        carve_dir=carve_path,
        max_carve_bytes=max_carve_bytes,
    )

    tier2_cands: list[CtfCandidate] = []
    bitplane_paths: list[Path] = []
    if carrier is not None:
        tier2_cands = extract_lsb_streams(carrier)
        if dump_planes_dir is not None:
            bitplane_paths = dump_bitplanes(carrier, dump_planes_dir)

    scored = [_score_candidate(c, compiled_regex) for c in (tier1_cands + tier2_cands)]
    scored += _decoded_candidates(scored, compiled_regex)
    deduped = _deduplicate_candidates(scored)
    # Ties (clamped at 1.0) go to the decoded layer: it is the more informative of the pair.
    deduped.sort(key=lambda c: (c.confidence, c.source.startswith("decode:")), reverse=True)

    limited = deduped[:top] if top >= 0 else deduped

    return CtfScanReport(
        carrier_path=str(target_path),
        carrier_format=carrier_format,
        file_size_bytes=len(raw_bytes),
        dimensions=dimensions,
        total_candidates=len(deduped),
        candidates=limited,
        carved_files=[str(p) for p in carved_paths],
        bitplane_files=[str(p) for p in bitplane_paths],
    )


def _extract_aead_targets(candidates: list[CtfCandidate]) -> list[tuple[str, bytes]]:
    targets: list[tuple[str, bytes]] = []
    seen: set[str] = set()

    def _add(label: str, blob: bytes) -> None:
        if len(blob) < MIN_WIRE_BYTES:
            return
        digest = hashlib.sha256(blob).hexdigest()
        if digest not in seen:
            seen.add(digest)
            targets.append((label, blob))

    for cand in candidates:
        raw = cand.raw_bytes
        if not raw or len(raw) < MIN_WIRE_BYTES:
            continue

        label = cand.source
        if cand.channel:
            label = f"{label}:{cand.channel}:plane{cand.bit_plane}"

        # Phase 1 lsb_spatial embeds `[uint32 length] || payload`.
        if len(raw) >= 4 + MIN_WIRE_BYTES:
            (framed_len,) = struct.unpack_from(">I", raw, 0)
            if MIN_WIRE_BYTES <= framed_len <= len(raw) - 4:
                _add(f"{label}[lsb_framed]", raw[4 : 4 + framed_len])

        _add(label, raw)

    return targets


def _crack_worker_batch(
    passphrases: list[str],
    targets: list[tuple[str, bytes]],
    cipher: AeadCipher,
    kdf_params: Argon2Params | None,
    regex_bytes: bytes | None,
) -> tuple[str, str, bytes, int] | None:
    compiled = re.compile(regex_bytes) if regex_bytes is not None else None
    attempts = 0
    for passphrase in passphrases:
        attempts += 1
        for source, blob in targets:
            try:
                plaintext = decrypt(blob, passphrase, cipher=cipher, kdf_params=kdf_params)
            except (InvalidTag, CryptoError):
                continue
            if compiled is not None and compiled.search(plaintext) is None:
                continue
            return (passphrase, source, plaintext, attempts)
    return None


def crack_aead_candidates(
    path: str | Path,
    wordlist_path: str | Path,
    *,
    cipher: AeadCipher = "aes-256-gcm",
    regex: str | None = None,
    workers: int | None = None,
    kdf_params: Argon2Params | None = None,
) -> CrackResult:
    """Crack AEAD-encrypted CTF candidate streams using a wordlist in parallel."""
    target_path = Path(path)
    raw_bytes, carrier = _load_for_ctf(target_path)
    carrier_format = carrier.format if carrier is not None else detect_magic_format(raw_bytes)

    tier1_cands, _ = analyze_tier1_structural(raw_bytes, carrier_format)
    tier2_cands = extract_lsb_streams(carrier) if carrier is not None else []
    targets = _extract_aead_targets(tier1_cands + tier2_cands)

    wl_path = Path(wordlist_path)
    raw_lines = wl_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    passphrases = list(
        dict.fromkeys(line.strip("\r\n") for line in raw_lines if line.strip("\r\n"))
    )

    if not targets or not passphrases:
        return CrackResult(matched=False, cipher=cipher, attempts=0)

    worker_count = workers or max(1, min(os.cpu_count() or 2, len(passphrases)))
    batch_size = max(1, math.ceil(len(passphrases) / (worker_count * 2)))
    batches = [
        passphrases[i : i + batch_size] for i in range(0, len(passphrases), batch_size)
    ]
    regex_bytes = regex.encode("utf-8") if regex else None

    with concurrent.futures.ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                _crack_worker_batch,
                batch,
                targets,
                cipher,
                kdf_params,
                regex_bytes,
            )
            for batch in batches
        ]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            if result is not None:
                passphrase, source, plaintext, _batch_attempts = result
                for pending in futures:
                    pending.cancel()
                return CrackResult(
                    matched=True,
                    passphrase=passphrase,
                    cipher=cipher,
                    source=source,
                    plaintext=plaintext,
                    preview=_clean_preview(plaintext),
                    attempts=len(passphrases),
                )

    return CrackResult(matched=False, cipher=cipher, attempts=len(passphrases))
