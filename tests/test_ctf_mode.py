"""Tests for Phase 2 CTF Mode (Tier 1, Tier 2, orchestrator, AEAD cracker, and CLI)."""

from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from stego_workbench.analyzers.tier1_structural import (
    extract_eof_trailing,
    extract_png_chunks,
    safe_zlib_decompress,
)
from stego_workbench.cli import app
from stego_workbench.core.security import CarrierSecurityError
from stego_workbench.crypto.aead import Argon2Params, encrypt
from stego_workbench.embedders.lsb_spatial import embed_bytes
from stego_workbench.models import CtfScanReport, EmbedConfig
from stego_workbench.modes.ctf import crack_aead_candidates, scan_ctf

FAST_KDF = Argon2Params(memory_cost=1024, iterations=1, lanes=1)
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I4s", len(data), chunk_type) + data + struct.pack(">I", crc)


def _inject_png_chunk_before_iend(png_bytes: bytes, chunk_type: bytes, data: bytes) -> bytes:
    # Standard PNG ends with 12-byte IEND chunk (0 length + b"IEND" + 4B CRC)
    iend_offset = png_bytes.rfind(b"\x00\x00\x00\x00IEND")
    assert iend_offset != -1
    chunk = _make_png_chunk(chunk_type, data)
    return png_bytes[:iend_offset] + chunk + png_bytes[iend_offset:]


def _create_noise_png(path: Path, size: tuple[int, int] = (64, 64)) -> Path:
    rng = np.random.default_rng(2026)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def test_spoofed_extension_and_eof_trailing_flag(tmp_path: Path) -> None:
    src_png = _create_noise_png(tmp_path / "base.png")
    spoofed_jpg = tmp_path / "challenge.jpg"
    flag_bytes = b"PADDINGflag{eof_after_spoofed_png}"
    spoofed_jpg.write_bytes(src_png.read_bytes() + flag_bytes)

    report = scan_ctf(spoofed_jpg, regex=r"flag\{[^}]+\}")
    assert report.carrier_format == "PNG"
    assert report.candidates
    top = report.candidates[0]
    assert top.source == "eof:trailing"
    assert top.raw_bytes == flag_bytes
    assert "regex_match" in top.notes
    assert "flag{eof_after_spoofed_png}" in top.preview


def test_decode_chain_b64_zlib_and_xor(tmp_path: Path) -> None:
    import base64

    png = _create_noise_png(tmp_path / "base.png").read_bytes()
    flag = b"flag{layered_decode}"

    layered = tmp_path / "b64zlib.png"
    layered.write_bytes(png + base64.b64encode(zlib.compress(flag * 3)))
    top = scan_ctf(layered, regex=r"flag\{[^}]+\}").candidates[0]
    assert top.source == "decode:b64+zlib"
    assert flag in (top.raw_bytes or b"")

    xored = tmp_path / "xor.png"
    xored.write_bytes(png + bytes(b ^ 0xA5 for b in flag * 3))
    top = scan_ctf(xored, regex=r"flag\{[^}]+\}").candidates[0]
    assert top.source == "decode:xora5"
    assert flag in (top.raw_bytes or b"")


def test_lsb_column_major_permutation_found(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
    flag = b"flag{column_major}"
    bits = np.unpackbits(np.frombuffer(flag, dtype=np.uint8))  # MSB-first, matches "col" variant
    col = arr[:, :, 0].T.copy().reshape(-1)  # column-major view of R channel
    col[: bits.size] = (col[: bits.size] & 0xFE) | bits
    arr[:, :, 0] = col.reshape(60, 40).T
    path = tmp_path / "perm.png"
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")

    report = scan_ctf(path, top=-1)
    hits = [c for c in report.candidates if c.channel == "R:col" and c.bit_plane == 0]
    assert hits and flag in (hits[0].raw_bytes or b"")
    assert all(c.channel != "R" or flag not in (c.raw_bytes or b"") for c in report.candidates)


def test_jpeg_eof_trailing_detection(tmp_path: Path) -> None:
    jpg_path = tmp_path / "photo.jpg"
    Image.new("RGB", (32, 32), color=(90, 140, 210)).save(jpg_path, format="JPEG")
    trailing = b"flag{jpeg_eoi_trailing}"
    raw = jpg_path.read_bytes() + trailing
    jpg_path.write_bytes(raw)

    assert extract_eof_trailing(raw, "JPEG") == trailing
    report = scan_ctf(jpg_path, regex=r"flag\{[^}]+\}")
    assert any(c.source == "eof:trailing" and c.raw_bytes == trailing for c in report.candidates)


def test_png_ztxt_extraction_and_bomb_cap(tmp_path: Path) -> None:
    base_png = _create_noise_png(tmp_path / "base.png")
    raw_base = base_png.read_bytes()

    # Valid zTXt chunk
    ztxt_payload = b"ctf_hint\x00\x00" + zlib.compress(b"flag{ztxt_chunk_decoded}")
    ztxt_png = tmp_path / "with_ztxt.png"
    ztxt_png.write_bytes(_inject_png_chunk_before_iend(raw_base, b"zTXt", ztxt_payload))

    report = scan_ctf(ztxt_png, regex=r"flag\{[^}]+\}")
    assert any(
        c.source == "png:zTXt" and c.raw_bytes == b"flag{ztxt_chunk_decoded}"
        for c in report.candidates
    )

    # Decompression bomb zTXt chunk exceeding cap
    bomb_compressed = zlib.compress(b"A" * 150_000, level=9)
    with pytest.raises(CarrierSecurityError):
        safe_zlib_decompress(bomb_compressed, max_bytes=20_000)

    bomb_chunk_payload = b"bomb\x00\x00" + bomb_compressed
    bomb_bytes = _inject_png_chunk_before_iend(raw_base, b"zTXt", bomb_chunk_payload)
    with pytest.raises(CarrierSecurityError):
        extract_png_chunks(bomb_bytes, max_decompress_bytes=20_000, strict_bomb=True)

    # Non-strict scan caps and blocks bomb cleanly without crashing
    bomb_png = tmp_path / "bomb.png"
    bomb_png.write_bytes(bomb_bytes)
    bomb_report = scan_ctf(bomb_png, max_carve_bytes=20_000)
    assert any("decompression bomb" in c.preview for c in bomb_report.candidates)


def test_embedded_signature_carving_and_bitplane_dump(tmp_path: Path) -> None:
    base_png = _create_noise_png(tmp_path / "carrier.png", size=(24, 24))
    embedded_zip = b"PK\x03\x04\x14\x00\x00\x00fake_zip_archive_bytes"
    stego_path = tmp_path / "polyglot.png"
    stego_path.write_bytes(base_png.read_bytes() + embedded_zip)

    carve_dir = tmp_path / "carved"
    planes_dir = tmp_path / "planes"
    report = scan_ctf(stego_path, carve_dir=carve_dir, dump_planes_dir=planes_dir)

    expected_name = f"{hashlib.sha256(embedded_zip).hexdigest()[:16]}.bin"
    carved_file = carve_dir / expected_name
    assert carved_file.is_file()
    assert carved_file.read_bytes() == embedded_zip
    assert str(carved_file) in report.carved_files

    # 3 channels (R, G, B) * 8 bit planes = 24 monochrome PNGs
    assert len(report.bitplane_files) == 24
    assert len(list(planes_dir.glob("*.png"))) == 24


def test_phase1_lsb_embed_to_phase2_ctf_scan_and_cli_json(tmp_path: Path) -> None:
    cover_path = _create_noise_png(tmp_path / "cover.png", size=(64, 64))
    stego_path = tmp_path / "stego_lsb.png"
    secret = b"flag{phase1_lsb_recovered_by_phase2}"

    embed_bytes(
        cover_path,
        stego_path,
        secret,
        EmbedConfig(strategy="sequential", payload_mode="plaintext", bpp=1),
    )

    report = scan_ctf(stego_path, regex=r"flag\{[^}]+\}")
    assert report.candidates
    top = report.candidates[0]
    assert top.source == "tier2:lsb"
    assert top.channel == "RGB"
    assert top.bit_plane == 0
    assert secret in (top.raw_bytes or b"")
    assert "flag{phase1_lsb_recovered_by_phase2}" in top.preview

    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        ["ctf", "scan", str(stego_path), "--regex", r"flag\{[^}]+\}", "--json"],
    )
    assert cli_res.exit_code == 0
    parsed = CtfScanReport.model_validate_json(cli_res.stdout)
    assert parsed.candidates[0].channel == "RGB"
    assert parsed.candidates[0].bit_plane == 0


def test_ctf_crack_aead_wordlist_lsb_and_cli(tmp_path: Path) -> None:
    # 1. Phase 1 AEAD-encrypted LSB payload -> crack_aead_candidates with FAST_KDF
    cover_path = _create_noise_png(tmp_path / "cover.png", size=(64, 64))
    stego_path = tmp_path / "encrypted_lsb.png"
    secret = b"flag{cracked_aead_lsb_stream}"

    embed_bytes(
        cover_path,
        stego_path,
        secret,
        EmbedConfig(
            strategy="sequential",
            payload_mode="encrypted",
            cipher="aes-256-gcm",
            bpp=1,
            passphrase="correct_password",
        ),
        kdf_params=FAST_KDF,
    )

    wordlist = tmp_path / "wordlist.txt"
    wordlist.write_text("alpha\nbeta\ncorrect_password\ngamma\n", encoding="utf-8")

    result = crack_aead_candidates(
        stego_path,
        wordlist,
        cipher="aes-256-gcm",
        regex=r"flag\{",
        workers=2,
        kdf_params=FAST_KDF,
    )
    assert result.matched is True
    assert result.passphrase == "correct_password"
    assert result.plaintext == secret
    assert "lsb_framed" in (result.source or "")

    # 2. CLI `stego ctf crack` with ChaCha20-Poly1305 EOF blob using default Argon2id KDF
    eof_png = tmp_path / "eof_chacha.png"
    aead_blob = encrypt(b"flag{cli_chacha_eof}", "my_secret_pw", cipher="chacha20-poly1305")
    eof_png.write_bytes(cover_path.read_bytes() + aead_blob)

    small_wl = tmp_path / "small_wl.txt"
    small_wl.write_text("wrong_pw\nmy_secret_pw\n", encoding="utf-8")

    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "ctf",
            "crack",
            str(eof_png),
            "--wordlist",
            str(small_wl),
            "--suite",
            "chacha20-poly1305",
            "--regex",
            r"flag\{",
            "--workers",
            "1",
        ],
    )
    assert cli_res.exit_code == 0
    assert "MATCH FOUND" in cli_res.stdout
    assert "my_secret_pw" in cli_res.stdout
    assert "flag{cli_chacha_eof}" in cli_res.stdout
