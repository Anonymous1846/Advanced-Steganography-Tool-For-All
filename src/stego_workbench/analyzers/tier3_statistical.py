"""Tier 3 statistical steganalysis suite (Chi-Square PoV, RS, SPA, LSB entropy)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from stego_workbench.core.carrier import CarrierImage
from stego_workbench.models import Finding

_CHI2_PREFIXES: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)


def _gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x) for a > 0, x >= 0."""
    if x <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0

    try:
        log_prefix = -x + a * math.log(x) - math.lgamma(a)
        if log_prefix < -745.0:
            return 0.0 if x >= a + 1.0 else 1.0
        prefactor = math.exp(log_prefix)
    except (OverflowError, ValueError):
        return 0.0 if x >= a + 1.0 else 1.0

    if x < a + 1.0:
        # Series representation for P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(500):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-13:
                break
        p_val = min(1.0, max(0.0, total * prefactor))
        return min(1.0, max(0.0, 1.0 - p_val))

    # Modified Lentz continued fraction for Q(a, x)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / (b if abs(b) > fpmin else fpmin)
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return min(1.0, max(0.0, prefactor * h))


def chi2_sf(chi2_stat: float, df: int) -> float:
    """Survival function (p-value) for Pearson chi-square statistic."""
    if df <= 0 or math.isnan(chi2_stat) or math.isinf(chi2_stat):
        return 0.0
    if chi2_stat <= 0.0:
        return 1.0
    return _gammaincc(df / 2.0, chi2_stat / 2.0)


def _to_rgb_array(carrier: CarrierImage) -> np.ndarray:
    img = carrier.image
    if img.mode in ("RGB", "RGBA"):
        return np.asarray(img, dtype=np.uint8)[:, :, :3]
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _is_degenerate(arr: np.ndarray) -> bool:
    if arr.size < 16:
        return True
    if int(np.ptp(arr)) == 0:
        return True
    return int(np.unique(arr).size) < 4


@dataclass(frozen=True, slots=True)
class ChiSquareResult:
    """Chi-Square PoV attack result across cumulative prefixes."""

    prefix_p_values: dict[float, float]
    max_p_value: float
    estimated_boundary: float | None
    sequential_detected: bool


def _chi_square_stream_pov(
    stream: np.ndarray,
    prefixes: tuple[float, ...] = _CHI2_PREFIXES,
) -> ChiSquareResult:
    n_total = len(stream)
    p_values: dict[float, float] = {}

    for frac in prefixes:
        n = max(1, int(n_total * frac))
        sub = stream[:n]
        if _is_degenerate(sub):
            p_values[frac] = 0.0
            continue

        hist = np.bincount(sub, minlength=256).astype(np.float64)
        even = hist[0::2]
        odd = hist[1::2]
        pair_sum = even + odd
        mask = pair_sum >= 10.0  # expected >= 5.0 per PoV bin
        if int(np.count_nonzero(mask)) < 2:
            mask = pair_sum > 0.0

        df = int(np.count_nonzero(mask))
        if df < 2:
            p_values[frac] = 0.0
            continue

        chi2_stat = float(np.sum(((even[mask] - odd[mask]) ** 2) / pair_sum[mask]))
        p_values[frac] = round(chi2_sf(chi2_stat, df), 6)

    max_p = max(p_values.values(), default=0.0)
    high_prefixes = [frac for frac, pv in p_values.items() if pv >= 0.85]
    boundary = max(high_prefixes) if high_prefixes else None

    # Sequential PoV signature:
    # - very strong early PoV equalization (>= 0.95) that drops later, OR
    # - sustained equalization across >= 2 cumulative prefixes before dropping, OR
    # - full-image PoV saturation (>= 0.90 at 1.0).
    p_first = p_values.get(prefixes[0], 0.0)
    p_second = p_values.get(prefixes[1], 0.0) if len(prefixes) > 1 else 0.0
    p_last = p_values.get(prefixes[-1], 0.0)
    sequential_detected = (
        (p_first >= 0.95 and p_last < 0.15)
        or (p_first >= 0.75 and p_second >= 0.50 and p_last < 0.25)
        or p_last >= 0.90
        or (max_p >= 0.95 and p_last < 0.15)
    )
    if sequential_detected and boundary is None:
        boundary = max(
            (frac for frac, pv in p_values.items() if pv >= 0.75),
            default=prefixes[0],
        )
    return ChiSquareResult(
        prefix_p_values=p_values,
        max_p_value=max_p,
        estimated_boundary=boundary,
        sequential_detected=sequential_detected,
    )


def chi_square_pov(
    arr: np.ndarray,
    prefixes: tuple[float, ...] = _CHI2_PREFIXES,
) -> tuple[ChiSquareResult, dict[str, ChiSquareResult]]:
    """Run vectorized Chi-Square PoV across interleaved RGB and single channels."""
    interleaved = _chi_square_stream_pov(arr[:, :, :3].reshape(-1), prefixes=prefixes)
    per_channel: dict[str, ChiSquareResult] = {}
    for idx, ch_name in enumerate(("R", "G", "B")):
        per_channel[ch_name] = _chi_square_stream_pov(
            arr[:, :, idx].reshape(-1), prefixes=prefixes
        )

    # Pick strongest signal across interleaved RGB and single channels
    best = interleaved
    for res in per_channel.values():
        if (res.sequential_detected and not best.sequential_detected) or (
            res.max_p_value > best.max_p_value and not best.sequential_detected
        ):
            best = res
    return best, per_channel


def _rs_channel_estimate(channel: np.ndarray) -> float:
    if _is_degenerate(channel) or channel.shape[1] < 4:
        return 0.0

    usable_w = (channel.shape[1] // 4) * 4
    groups = channel[:, :usable_w].astype(np.int32).reshape(-1, 4)
    n_groups = len(groups)
    if n_groups == 0:
        return 0.0

    def _smoothness(g: np.ndarray) -> np.ndarray:
        return (
            np.abs(g[:, 1] - g[:, 0])
            + np.abs(g[:, 2] - g[:, 1])
            + np.abs(g[:, 3] - g[:, 2])
        )

    def _rs_diff(g: np.ndarray) -> tuple[float, float]:
        f_orig = _smoothness(g)

        g_pos = g.copy()
        g_pos[:, 1:3] = g_pos[:, 1:3] ^ 1
        f_pos = _smoothness(g_pos)

        g_neg = g.copy()
        g_neg[:, 1:3] = ((g_neg[:, 1:3] - 1) ^ 1) + 1
        f_neg = _smoothness(g_neg)

        rm = float(np.count_nonzero(f_pos > f_orig)) / n_groups
        sm = float(np.count_nonzero(f_pos < f_orig)) / n_groups
        r_neg = float(np.count_nonzero(f_neg > f_orig)) / n_groups
        s_neg = float(np.count_nonzero(f_neg < f_orig)) / n_groups
        return (rm - sm, r_neg - s_neg)

    d0, d_neg0 = _rs_diff(groups)
    d1, d_neg1 = _rs_diff(groups ^ 1)

    a = 2.0 * (d1 + d0)
    b = d_neg0 - d_neg1 - d1 - 3.0 * d0
    c = d0 - d_neg0

    if abs(a) < 1e-12:
        x = (-c / b) if abs(b) > 1e-12 else 0.0
    else:
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            x = -b / (2.0 * a)
        else:
            sqrt_d = math.sqrt(disc)
            x1 = (-b + sqrt_d) / (2.0 * a)
            x2 = (-b - sqrt_d) / (2.0 * a)
            x = x1 if abs(x1) <= abs(x2) else x2

    denom = x - 0.5
    if abs(denom) < 1e-12:
        return 0.0
    p = x / denom
    if math.isnan(p) or math.isinf(p):
        return 0.0
    return float(min(1.0, max(0.0, p)))


def rs_analysis(arr: np.ndarray) -> tuple[float, dict[str, float]]:
    """Run Fridrich RS steganalysis across RGB channels, returning mean and per-channel bpp."""
    per_channel: dict[str, float] = {}
    for idx, ch_name in enumerate(("R", "G", "B")):
        per_channel[ch_name] = round(_rs_channel_estimate(arr[:, :, idx]), 4)
    mean_bpp = round(sum(per_channel.values()) / len(per_channel), 4)
    return mean_bpp, per_channel


def _spa_channel_estimate(channel: np.ndarray) -> float:
    if _is_degenerate(channel) or channel.shape[1] < 2:
        return 0.0

    u = channel[:, :-1].reshape(-1).astype(np.int32)
    v = channel[:, 1:].reshape(-1).astype(np.int32)
    n = float(len(u))
    if n <= 0.0:
        return 0.0

    v_even = (v & 1) == 0
    x_count = float(np.count_nonzero((v_even & (u < v)) | ((~v_even) & (u > v))))
    y_count = float(np.count_nonzero((v_even & (u > v)) | ((~v_even) & (u < v))))
    z_count = float(np.count_nonzero(u == v))
    w_count = float(np.count_nonzero((u ^ 1) == v))

    a = 0.5 * (w_count + z_count)
    b = 2.0 * x_count - n
    c = y_count - x_count

    if a < 1e-12:
        p = (-c / b) if abs(b) > 1e-12 else 0.0
    else:
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            p = -b / (2.0 * a)
        else:
            # In Dumitrescu SPA (a > 0), the smaller root is the true embedding rate;
            # the larger root is the spurious near-1.0 root when c fluctuates negative.
            sqrt_d = math.sqrt(disc)
            p = (-b - sqrt_d) / (2.0 * a)

    if math.isnan(p) or math.isinf(p):
        return 0.0
    return float(min(1.0, max(0.0, p)))


def sample_pair_analysis(arr: np.ndarray) -> tuple[float, dict[str, float]]:
    """Run Dumitrescu Sample Pair Analysis across RGB channels."""
    per_channel: dict[str, float] = {}
    for idx, ch_name in enumerate(("R", "G", "B")):
        per_channel[ch_name] = round(_spa_channel_estimate(arr[:, :, idx]), 4)
    mean_bpp = round(sum(per_channel.values()) / len(per_channel), 4)
    return mean_bpp, per_channel


def _shannon_entropy_probs(probs: np.ndarray) -> float:
    nz = probs[probs > 0.0]
    if nz.size == 0:
        return 0.0
    ent = float(-np.sum(nz * np.log2(nz)))
    return 0.0 if (math.isnan(ent) or math.isinf(ent)) else ent


def lsb_plane_metrics(arr: np.ndarray) -> dict[str, float]:
    """Compute bit-plane 0 spatial transition rates and Shannon entropy across RGB."""
    horiz_rates: list[float] = []
    vert_rates: list[float] = []
    bit_entropies: list[float] = []
    byte_entropies: list[float] = []

    for idx in range(3):
        ch = arr[:, :, idx]
        if _is_degenerate(ch):
            horiz_rates.append(0.0)
            vert_rates.append(0.0)
            bit_entropies.append(0.0)
            byte_entropies.append(0.0)
            continue

        plane0 = (ch & 1).astype(np.uint8)
        horiz = float(np.mean(plane0[:, :-1] != plane0[:, 1:])) if ch.shape[1] >= 2 else 0.0
        vert = float(np.mean(plane0[:-1, :] != plane0[1:, :])) if ch.shape[0] >= 2 else 0.0
        horiz_rates.append(horiz)
        vert_rates.append(vert)

        p1 = float(np.mean(plane0))
        bit_entropies.append(_shannon_entropy_probs(np.array([1.0 - p1, p1], dtype=np.float64)))

        packed = np.packbits(plane0.reshape(-1), bitorder="big")
        if packed.size > 0:
            counts = np.bincount(packed, minlength=256).astype(np.float64)
            byte_entropies.append(_shannon_entropy_probs(counts / float(packed.size)))
        else:
            byte_entropies.append(0.0)

    return {
        "mean_transition_rate": round(
            (sum(horiz_rates) + sum(vert_rates)) / max(1, len(horiz_rates) + len(vert_rates)), 4
        ),
        "mean_bit_entropy": round(sum(bit_entropies) / len(bit_entropies), 4),
        "mean_byte_entropy": round(sum(byte_entropies) / len(byte_entropies), 4),
    }


@dataclass(frozen=True, slots=True)
class Tier3Report:
    """Bundled Tier 3 statistical metrics and generated Finding objects."""

    chi2: ChiSquareResult
    chi2_channels: dict[str, ChiSquareResult]
    rs_bpp: float
    rs_channels: dict[str, float]
    spa_bpp: float
    spa_channels: dict[str, float]
    lsb_metrics: dict[str, float]
    findings: list[Finding]


def analyze_tier3_statistical(carrier: CarrierImage) -> Tier3Report | None:
    """Run all Tier 3 statistical estimators on a lossless PNG/BMP carrier."""
    if carrier.format not in ("PNG", "BMP"):
        return None

    arr = _to_rgb_array(carrier)
    chi2_best, chi2_channels = chi_square_pov(arr)
    rs_bpp, rs_channels = rs_analysis(arr)
    spa_bpp, spa_channels = sample_pair_analysis(arr)
    metrics = lsb_plane_metrics(arr)

    findings: list[Finding] = []

    if chi2_best.sequential_detected:
        sev = "high" if chi2_best.max_p_value >= 0.85 else "medium"
        findings.append(
            Finding(
                analyzer="tier3:chi_square_pov",
                title="Sequential LSB PoV Equalization Detected",
                severity=sev,
                confidence=round(min(1.0, max(0.5, chi2_best.max_p_value)), 4),
                description=(
                    f"Chi-Square Pairs-of-Values p-value reached {chi2_best.max_p_value:.3f} "
                    f"(estimated sequential boundary: {chi2_best.estimated_boundary})."
                ),
                evidence={
                    "prefix_p_values": chi2_best.prefix_p_values,
                    "max_p_value": chi2_best.max_p_value,
                    "estimated_boundary": chi2_best.estimated_boundary,
                },
            )
        )

    if rs_bpp >= 0.08:
        sev = "high" if rs_bpp >= 0.25 else "medium"
        findings.append(
            Finding(
                analyzer="tier3:rs_analysis",
                title="RS Steganalysis LSB Anomaly",
                severity=sev,
                confidence=round(min(1.0, rs_bpp / 0.5), 4),
                description=(
                    f"RS analysis estimated spatial LSB payload rate of {rs_bpp:.3f} bpp."
                ),
                evidence={"estimated_bpp": rs_bpp, "per_channel": rs_channels},
            )
        )

    if spa_bpp >= 0.08:
        sev = "high" if spa_bpp >= 0.25 else "medium"
        findings.append(
            Finding(
                analyzer="tier3:spa",
                title="Sample Pair Analysis LSB Anomaly",
                severity=sev,
                confidence=round(min(1.0, spa_bpp / 0.5), 4),
                description=(
                    f"Sample Pair Analysis estimated spatial LSB payload rate of {spa_bpp:.3f} bpp."
                ),
                evidence={"estimated_bpp": spa_bpp, "per_channel": spa_channels},
            )
        )

    trans_rate = metrics["mean_transition_rate"]
    byte_ent = metrics["mean_byte_entropy"]
    if trans_rate >= 0.45 and byte_ent >= 7.80 and (rs_bpp >= 0.08 or spa_bpp >= 0.08):
        findings.append(
            Finding(
                analyzer="tier3:lsb_entropy",
                title="High LSB Bit-Plane Transition & Entropy",
                severity="low",
                confidence=round(min(1.0, byte_ent / 8.0), 4),
                description=(
                    f"Bit-plane 0 shows transition rate {trans_rate:.3f} and byte entropy "
                    f"{byte_ent:.2f} bits/byte."
                ),
                evidence=metrics,
            )
        )

    return Tier3Report(
        chi2=chi2_best,
        chi2_channels=chi2_channels,
        rs_bpp=rs_bpp,
        rs_channels=rs_channels,
        spa_bpp=spa_bpp,
        spa_channels=spa_channels,
        lsb_metrics=metrics,
        findings=findings,
    )
