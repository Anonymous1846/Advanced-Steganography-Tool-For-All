"""Tier 1 structural, metadata, EOF-trailing, and signature carving analyzer."""

from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path

from stego_workbench.core.security import CarrierFormat, CarrierSecurityError
from stego_workbench.models import CtfCandidate

MAX_CARVE_BYTES: int = 10_000_000

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

_STANDARD_PNG_CHUNKS: frozenset[bytes] = frozenset(
    {
        b"IHDR",
        b"PLTE",
        b"IDAT",
        b"IEND",
        b"cHRM",
        b"gAMA",
        b"iCCP",
        b"sBIT",
        b"sRGB",
        b"bKGD",
        b"hIST",
        b"tRNS",
        b"pHYs",
        b"sPLT",
        b"tIME",
        b"eXIf",
        b"acTL",
        b"fcTL",
        b"fdAT",
    }
)

_METADATA_PNG_CHUNKS: frozenset[bytes] = frozenset({b"tEXt", b"zTXt", b"iTXt"})

EMBEDDED_SIGNATURES: tuple[tuple[str, bytes], ...] = (
    ("ZIP", b"PK\x03\x04"),
    ("PNG", _PNG_SIGNATURE),
    ("PDF", b"%PDF-"),
    ("GZIP", b"\x1f\x8b\x08"),
    ("SQLite", b"SQLite format 3\x00"),
)


def _format_preview(data: bytes, max_chars: int = 80) -> str:
    if not data:
        return ""
    sample = data[: max_chars * 2]
    text = "".join(chr(b) if 0x20 <= b <= 0x7E else "." for b in sample)
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def safe_zlib_decompress(compressed: bytes, max_bytes: int = MAX_CARVE_BYTES) -> bytes:
    """Decompress a zlib stream with a strict upper bound to prevent decompression bombs."""
    decomp = zlib.decompressobj()
    try:
        out = decomp.decompress(compressed, max_bytes + 1)
        if len(out) > max_bytes or decomp.unconsumed_tail:
            raise CarrierSecurityError(
                f"Decompressed zlib stream exceeds MAX_CARVE_BYTES ({max_bytes})"
            )
        tail = decomp.flush(max_bytes + 1 - len(out))
        if len(out) + len(tail) > max_bytes:
            raise CarrierSecurityError(
                f"Decompressed zlib stream exceeds MAX_CARVE_BYTES ({max_bytes})"
            )
        return out + tail
    except zlib.error as exc:
        raise ValueError(f"Invalid zlib stream: {exc}") from exc


def _parse_text_chunk(
    chunk_type: bytes,
    chunk_data: bytes,
    max_decompress_bytes: int,
) -> tuple[str, bytes, str]:
    """Parse PNG tEXt, zTXt, or iTXt chunk into (keyword, decoded_bytes, note)."""
    nul_idx = chunk_data.find(b"\x00")
    if nul_idx == -1:
        return ("", chunk_data, "malformed text chunk (missing NUL)")

    keyword = chunk_data[:nul_idx].decode("latin-1", errors="replace")
    rest = chunk_data[nul_idx + 1 :]

    if chunk_type == b"tEXt":
        return (keyword, rest, f"keyword={keyword}")

    if chunk_type == b"zTXt":
        if not rest:
            return (keyword, b"", f"keyword={keyword}; empty zTXt payload")
        comp_method = rest[0]
        comp_payload = rest[1:]
        if comp_method != 0:
            return (keyword, comp_payload, f"keyword={keyword}; method={comp_method}")
        decompressed = safe_zlib_decompress(comp_payload, max_bytes=max_decompress_bytes)
        return (keyword, decompressed, f"keyword={keyword}; zlib_decompressed")

    # iTXt: comp_flag(1B), comp_method(1B), lang_tag\0, translated_kw\0, text
    if len(rest) < 2:
        return (keyword, rest, f"keyword={keyword}; malformed iTXt")
    comp_flag, comp_method = rest[0], rest[1]
    cursor = 2
    lang_end = rest.find(b"\x00", cursor)
    if lang_end == -1:
        return (keyword, rest[cursor:], f"keyword={keyword}; malformed iTXt language tag")
    trans_end = rest.find(b"\x00", lang_end + 1)
    if trans_end == -1:
        return (keyword, rest[lang_end + 1 :], f"keyword={keyword}; malformed iTXt translation")
    text_payload = rest[trans_end + 1 :]
    if comp_flag == 1 and comp_method == 0:
        decompressed = safe_zlib_decompress(text_payload, max_bytes=max_decompress_bytes)
        return (keyword, decompressed, f"keyword={keyword}; iTXt zlib_decompressed")
    return (keyword, text_payload, f"keyword={keyword}")


def extract_png_chunks(
    raw_bytes: bytes,
    *,
    max_decompress_bytes: int = MAX_CARVE_BYTES,
    strict_bomb: bool = False,
) -> list[CtfCandidate]:
    """Walk PNG chunks, verify CRCs, and extract metadata/unknown ancillary chunks."""
    if not raw_bytes.startswith(_PNG_SIGNATURE):
        return []

    candidates: list[CtfCandidate] = []
    offset = len(_PNG_SIGNATURE)
    total = len(raw_bytes)

    while offset + 8 <= total:
        length, chunk_type = struct.unpack_from(">I4s", raw_bytes, offset)
        offset += 8
        if offset + length + 4 > total:
            break

        chunk_data = raw_bytes[offset : offset + length]
        offset += length
        (expected_crc,) = struct.unpack_from(">I", raw_bytes, offset)
        offset += 4

        actual_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        crc_note = "" if actual_crc == expected_crc else "crc_mismatch"
        chunk_name = chunk_type.decode("latin-1", errors="replace")

        if chunk_type in _METADATA_PNG_CHUNKS:
            try:
                _keyword, payload, parse_note = _parse_text_chunk(
                    chunk_type, chunk_data, max_decompress_bytes
                )
                notes = "; ".join(part for part in (parse_note, crc_note) if part)
                candidates.append(
                    CtfCandidate(
                        source=f"png:{chunk_name}",
                        confidence=0.65,
                        preview=_format_preview(payload),
                        raw_bytes=payload,
                        notes=notes,
                    )
                )
            except CarrierSecurityError as exc:
                if strict_bomb:
                    raise
                candidates.append(
                    CtfCandidate(
                        source=f"png:{chunk_name}",
                        confidence=0.75,
                        preview="[decompression bomb blocked]",
                        raw_bytes=None,
                        notes=f"blocked: {exc}",
                    )
                )
            except ValueError as exc:
                candidates.append(
                    CtfCandidate(
                        source=f"png:{chunk_name}",
                        confidence=0.45,
                        preview=_format_preview(chunk_data),
                        raw_bytes=chunk_data,
                        notes=f"zlib_error: {exc}",
                    )
                )
        elif chunk_type not in _STANDARD_PNG_CHUNKS:
            notes = f"unknown_ancillary_chunk ({len(chunk_data)}B)"
            if crc_note:
                notes = f"{notes}; {crc_note}"
            candidates.append(
                CtfCandidate(
                    source=f"png:chunk:{chunk_name}",
                    confidence=0.75,
                    preview=_format_preview(chunk_data),
                    raw_bytes=chunk_data,
                    notes=notes,
                )
            )

        if chunk_type == b"IEND":
            break

    return candidates


def _find_png_iend_end(raw_bytes: bytes) -> int | None:
    if not raw_bytes.startswith(_PNG_SIGNATURE):
        return None
    offset = len(_PNG_SIGNATURE)
    total = len(raw_bytes)
    while offset + 8 <= total:
        length, chunk_type = struct.unpack_from(">I4s", raw_bytes, offset)
        end = offset + 8 + length + 4
        if end > total:
            return None
        if chunk_type == b"IEND":
            return end
        offset = end
    return None


def _find_jpeg_eoi_end(raw_bytes: bytes) -> int | None:
    if not raw_bytes.startswith(b"\xff\xd8"):
        return None

    total = len(raw_bytes)
    offset = 2

    while offset + 1 < total:
        if raw_bytes[offset] != 0xFF:
            break
        while offset < total and raw_bytes[offset] == 0xFF:
            offset += 1
        if offset >= total:
            break

        marker = raw_bytes[offset]
        offset += 1

        if marker == 0xD9:  # EOI
            return offset
        if marker == 0x00 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            continue

        if offset + 2 > total:
            break
        (seg_len,) = struct.unpack_from(">H", raw_bytes, offset)
        if seg_len < 2 or offset + seg_len > total:
            break
        offset += seg_len

        if marker == 0xDA:  # SOS -> scan entropy-coded data until next non-stuffed marker
            while offset < total:
                ff_pos = raw_bytes.find(b"\xff", offset)
                if ff_pos == -1 or ff_pos + 1 >= total:
                    return None
                nxt = raw_bytes[ff_pos + 1]
                if nxt == 0x00 or 0xD0 <= nxt <= 0xD7:
                    offset = ff_pos + 2
                elif nxt == 0xFF:
                    offset = ff_pos + 1
                else:
                    offset = ff_pos
                    break

    idx = raw_bytes.rfind(b"\xff\xd9")
    return idx + 2 if idx != -1 else None


def extract_eof_trailing(raw_bytes: bytes, carrier_format: CarrierFormat) -> bytes:
    """Return bytes appended after the image container's structural end."""
    if carrier_format == "PNG":
        end = _find_png_iend_end(raw_bytes)
        return raw_bytes[end:] if end is not None and end < len(raw_bytes) else b""

    if carrier_format == "JPEG":
        end = _find_jpeg_eoi_end(raw_bytes)
        return raw_bytes[end:] if end is not None and end < len(raw_bytes) else b""

    if carrier_format == "BMP" and len(raw_bytes) >= 14 and raw_bytes.startswith(b"BM"):
        (bf_size,) = struct.unpack_from("<I", raw_bytes, 2)
        if 14 <= bf_size < len(raw_bytes):
            return raw_bytes[bf_size:]

    return b""


def scan_and_carve_signatures(
    named_blobs: list[tuple[str, bytes]],
    *,
    carve_dir: Path | None = None,
    max_carve_bytes: int = MAX_CARVE_BYTES,
) -> tuple[list[CtfCandidate], list[Path]]:
    """Scan byte streams for embedded file signatures and optionally carve read-only."""
    candidates: list[CtfCandidate] = []
    carved_paths: list[Path] = []
    seen_hashes: set[str] = set()

    if carve_dir is not None:
        carve_dir.mkdir(parents=True, exist_ok=True)

    for origin, data in named_blobs:
        if not data:
            continue
        start_offset = 1 if origin == "carrier:raw" else 0

        for sig_name, sig_bytes in EMBEDDED_SIGNATURES:
            pos = data.find(sig_bytes, start_offset)
            while pos != -1:
                carved = data[pos : pos + max_carve_bytes]
                digest = hashlib.sha256(carved).hexdigest()
                short_hash = digest[:16]

                if digest not in seen_hashes:
                    seen_hashes.add(digest)
                    carve_note = f"embedded {sig_name} at {origin}+0x{pos:x} ({len(carved)}B)"
                    if carve_dir is not None:
                        out_path = carve_dir / f"{short_hash}.bin"
                        if not out_path.exists():
                            out_path.write_bytes(carved)
                        carved_paths.append(out_path)
                        carve_note = f"{carve_note}; carved={out_path.name}"

                    candidates.append(
                        CtfCandidate(
                            source=f"carve:{sig_name}",
                            confidence=0.85,
                            preview=_format_preview(carved),
                            raw_bytes=carved,
                            notes=carve_note,
                        )
                    )

                pos = data.find(sig_bytes, pos + len(sig_bytes))

    return candidates, carved_paths


def analyze_tier1_structural(
    raw_bytes: bytes,
    carrier_format: CarrierFormat,
    *,
    carve_dir: Path | None = None,
    max_carve_bytes: int = MAX_CARVE_BYTES,
    strict_bomb: bool = False,
) -> tuple[list[CtfCandidate], list[Path]]:
    """Run all Tier 1 structural, metadata, EOF, and signature checks."""
    candidates: list[CtfCandidate] = []
    blobs_to_scan: list[tuple[str, bytes]] = [("carrier:raw", raw_bytes)]

    if carrier_format == "PNG":
        chunk_candidates = extract_png_chunks(
            raw_bytes,
            max_decompress_bytes=max_carve_bytes,
            strict_bomb=strict_bomb,
        )
        candidates.extend(chunk_candidates)
        for cand in chunk_candidates:
            if cand.raw_bytes:
                blobs_to_scan.append((cand.source, cand.raw_bytes))

    trailing = extract_eof_trailing(raw_bytes, carrier_format)
    if trailing:
        candidates.append(
            CtfCandidate(
                source="eof:trailing",
                confidence=0.80,
                preview=_format_preview(trailing),
                raw_bytes=trailing,
                notes=f"{len(trailing)} trailing bytes after {carrier_format} EOF",
            )
        )
        blobs_to_scan.append(("eof:trailing", trailing))

    carved_candidates, carved_paths = scan_and_carve_signatures(
        blobs_to_scan,
        carve_dir=carve_dir,
        max_carve_bytes=max_carve_bytes,
    )
    candidates.extend(carved_candidates)
    return candidates, carved_paths
