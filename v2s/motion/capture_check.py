"""Slo-mo capture checks (wired into Stage 0): true frame rate, light/noise, bulb flicker, and flag visibility.

Catches the common failure modes of phone Slo-mo clips before any heavy reconstruction or tracking runs:
  - Re-timed ~30 fps exports (iPhone AirDrop without Options -> All Photos Data turned on) or non-constant / duplicated
    frame rates.
  - Dim light or excessive sensor noise.
  - AC bulb flicker: global frame-to-frame brightness pulsing near 100 Hz (50 Hz mains) or 120 Hz (60 Hz mains), or
    rolling-shutter horizontal brightness bands.
  - Missing or invisible tape flag on the chain.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from v2s import video
from v2s.motion.flag import detect_flag_in_frame, locate_flag, seed_flag_from_pick

SLOMO_DEFAULTS = dict(
    slomo_min_fps=120.0,
    slomo_max_jitter_share=0.05,
    slomo_max_dup_share=0.15,
    slomo_min_luma=40.0,
    slomo_max_luma=235.0,
    slomo_max_noise_sigma=15.0,
    slomo_flicker_mod=0.025,       # 2.5% amplitude (5% peak-to-peak) modulation flags bulb flicker
    slomo_flicker_snr=5.0,         # spectral peak vs off-mains median floor
    slomo_band_mod=0.03,           # 3% amplitude vertical rolling-shutter banding
    slomo_band_snr=6.0,
    slomo_flicker_frames=480,      # up to 2 s at 240 fps for flicker & noise analysis
    slomo_flag_samples=8,
)


def analyze_timestamps(pts: list[int] | np.ndarray, time_base: str | Fraction | float,
                       min_fps: float = 120.0, max_jitter_share: float = 0.05) -> dict:
    """Measure the clip's true capture rate and frame-interval constancy from container PTS.

    Handles single-tick timestamp quantization (e.g. 240 fps in Apple's 1/600 timebase alternates 2 and 3 ticks).
    Distinguishes an iPhone Slo-mo shared without 'All Photos Data' (~30 fps re-timed) from true high-speed capture.
    """
    pts_arr = np.asarray(pts, dtype=np.int64)
    tb = float(Fraction(time_base)) if isinstance(time_base, str) else float(time_base)
    n = len(pts_arr)
    if n < 2:
        return dict(
            ok=False, n_frames=n, duration_s=0.0, true_fps=0.0, median_fps=0.0,
            constant_rate=False, retimed_30fps=False, jitter_share=1.0,
            dt_min_ms=None, dt_median_ms=None, dt_max_ms=None,
            reason="fewer than 2 frames",
        )

    deltas_ticks = np.diff(pts_arr)
    dt = deltas_ticks * tb
    duration_s = float((pts_arr[-1] - pts_arr[0]) * tb)
    dt_mean = duration_s / (n - 1)
    dt_med = float(np.median(dt))
    true_fps = (n - 1) / duration_s if duration_s > 0 else 0.0
    median_fps = 1.0 / dt_med if dt_med > 0 else 0.0

    # Allow 1-tick quantization (like 2,3,2,3 in 1/600 timebase) as well as ±10% tolerance.
    tol_s = max(0.10 * dt_mean, 1.5 * tb)
    jitter_share = float(np.mean(np.abs(dt - dt_mean) > tol_s))

    # Also check multi-frame windowed rate constancy (catches Slo-mo ramp: 30 fps ends + 240 fps middle).
    win = min(10, n - 1)
    rate_ratio = 1.0
    if n > win + 1:
        dt_win = (pts_arr[win:] - pts_arr[:-win]) * tb / win
        w_min = float(np.percentile(dt_win, 5))
        w_max = float(np.percentile(dt_win, 95))
        rate_ratio = w_max / max(w_min, 1e-9)

    constant_rate = (jitter_share <= max_jitter_share) and (rate_ratio <= 1.25)
    retimed_30fps = true_fps < 65.0

    reasons = []
    if retimed_30fps:
        reasons.append(
            f"true rate is {true_fps:.1f} fps (looks like an iPhone Slo-mo re-timed to ~30 fps; "
            "AirDrop the original with Options -> All Photos Data turned on)"
        )
    elif true_fps < min_fps:
        reasons.append(f"true rate is {true_fps:.1f} fps (need ≥ {min_fps:.0f} fps)")
    if not constant_rate:
        reasons.append(
            f"frame rate is not constant ({jitter_share:.0%} uneven intervals, {rate_ratio:.2f}× windowed rate spread)"
        )

    return dict(
        ok=not reasons,
        n_frames=n,
        duration_s=round(duration_s, 4),
        true_fps=round(true_fps, 2),
        median_fps=round(median_fps, 2),
        constant_rate=bool(constant_rate),
        retimed_30fps=bool(retimed_30fps),
        jitter_share=round(jitter_share, 4),
        windowed_rate_ratio=round(rate_ratio, 3),
        dt_min_ms=round(float(dt.min() * 1000.0), 3),
        dt_median_ms=round(float(dt_med * 1000.0), 3),
        dt_max_ms=round(float(dt.max() * 1000.0), 3),
        reason="; ".join(reasons),
    )


def _sinusoid_amplitude(y: np.ndarray, t: np.ndarray, freq_hz: float) -> float:
    """Amplitude of a sinusoid at `freq_hz` in signal `y(t)` via least squares.

    Works consistently for interior frequencies AND exact Nyquist (where sin(pi*n) == 0):
    returns A for y(t) = A * cos(2*pi*f*t + phi). Uses rcond=0.1 to prevent near-Nyquist collinearity noise blowup.
    """
    w = 2.0 * np.pi * freq_hz * t
    c = np.cos(w)
    s = np.sin(w)
    X = np.column_stack([c, s])
    coef, *_ = np.linalg.lstsq(X, y, rcond=0.1)
    return float(np.hypot(coef[0], coef[1]))


def _sinusoid_amplitude_matrix(Y: np.ndarray, t: np.ndarray, freq_hz: float) -> np.ndarray:
    """Sinusoid amplitude at `freq_hz` for each column of `Y` (shape T x R)."""
    w = 2.0 * np.pi * freq_hz * t
    X = np.column_stack([np.cos(w), np.sin(w)])
    coef, *_ = np.linalg.lstsq(X, Y, rcond=0.1)   # (2, R)
    return np.hypot(coef[0], coef[1])


def detect_flicker(row_profiles: np.ndarray, times: np.ndarray, median_luma: float,
                   noise_sigma: float = 0.0, target_freqs: tuple[float, ...] = (100.0, 120.0),
                   mod_threshold: float = 0.025, snr_threshold: float = 5.0,
                   band_mod_threshold: float = 0.03, band_snr_threshold: float = 6.0) -> dict:
    """Detect AC bulb flicker: temporal brightness oscillation near 100/120 Hz or rolling-shutter horizontal bands.

    `row_profiles` has shape (T, R): each entry is the horizontal median luma of horizontal band r at frame t
    (horizontal median makes it immune to a moving disc or chain occupying < 40% of frame width).
    """
    row_profiles = np.asarray(row_profiles, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if row_profiles.ndim != 2 or len(times) < 24 or len(row_profiles) != len(times):
        return dict(
            detected=False, kind="none", frequency_hz=None, modulation=0.0,
            peak_to_peak_pct=0.0, snr=0.0, global_modulation=0.0, band_modulation=0.0,
            rolling_band_modulation=0.0, detail="too few frames to check flicker",
        )

    t = times - times[0]
    dt_med = float(np.median(np.diff(t)))
    if dt_med <= 0:
        return dict(
            detected=False, kind="none", frequency_hz=None, modulation=0.0,
            peak_to_peak_pct=0.0, snr=0.0, global_modulation=0.0, band_modulation=0.0,
            rolling_band_modulation=0.0, detail="non-increasing timestamps",
        )
    fs = 1.0 / dt_med
    nyquist = 0.5 * fs
    span = float(t[-1])
    luma_ref = max(float(median_luma), 1.0)

    # Remove static vertical scene brightness profile and linear exposure drift.
    B = row_profiles - np.median(row_profiles, axis=0, keepdims=True)
    # Linear detrend each band over time.
    tc = t - t.mean()
    denom = float(tc @ tc)
    if denom > 1e-12:
        slope = (tc @ B) / denom
        B = B - np.outer(tc, slope)
    B = B - B.mean(axis=0, keepdims=True)
    L = np.mean(B, axis=1)

    # ---- 1. Temporal mains frequency check (100 Hz and 120 Hz)
    best_temporal = None
    if nyquist >= 92.0 and span >= 0.15:
        # Off-mains baseline frequencies (above physical motion ~15 Hz, avoiding 100 ± 8 and 120 ± 8 Hz).
        bg_freqs = []
        for f in np.linspace(18.0, min(nyquist - 5.0, 140.0), 36):
            if all(abs(f - f0) > 8.0 for f0 in target_freqs):
                bg_freqs.append(float(f))
        if bg_freqs:
            bg_global = [_sinusoid_amplitude(L, t, f) for f in bg_freqs]
            bg_row = [float(np.percentile(_sinusoid_amplitude_matrix(B, t, f), 90)) for f in bg_freqs]
            floor_global = float(np.median(bg_global))
            floor_row = float(np.median(bg_row))
        else:
            floor_global = floor_row = max(noise_sigma / np.sqrt(len(t) * 50.0), 1e-3)

        df = max(0.2, min(0.5, 0.25 / max(span, 0.25)))
        for f0 in target_freqs:
            if f0 - 5.0 > nyquist:
                continue
            f_hi = min(f0 + 4.0, nyquist)
            f_lo = max(15.0, f0 - 4.0)
            grid = list(np.arange(f_lo, f_hi + 1e-9, df))
            if abs(nyquist - f0) <= 4.0 and (not grid or abs(grid[-1] - nyquist) > 1e-3):
                grid.append(nyquist)
            for f in grid:
                a_glob = _sinusoid_amplitude(L, t, float(f))
                a_rows = _sinusoid_amplitude_matrix(B, t, float(f))
                a_row90 = float(np.percentile(a_rows, 90))
                mod_g = a_glob / luma_ref
                mod_r = a_row90 / luma_ref
                snr_g = a_glob / max(floor_global, 1e-4)
                snr_r = a_row90 / max(floor_row, 1e-4)
                # Use the stronger of global and per-row (catches rolling-shutter 120 Hz even when global cancels).
                if mod_r >= mod_g:
                    cand = (mod_r, snr_r, float(f), mod_g, mod_r, "rolling" if mod_r > 1.8 * max(mod_g, 1e-4) else "global")
                else:
                    cand = (mod_g, snr_g, float(f), mod_g, mod_r, "global")
                if best_temporal is None or cand[0] > best_temporal[0]:
                    best_temporal = cand

    # ---- 2. Spatial rolling-shutter horizontal banding check (works at ANY fps, including 30/60/120 fps)
    S = B - np.mean(B, axis=1, keepdims=True)   # strip out frame-global luma, leaving vertical bands only
    R = S.shape[1]
    band_amp = 0.0
    band_snr = 0.0
    if R >= 12:
        # Spatial FFT across the R horizontal bands: rolling shutter flicker lives in low spatial cycles (1..6).
        F_sp = np.abs(np.fft.rfft(S, axis=1)) * (2.0 / R)   # amplitude in grey levels per spatial bin
        max_low = min(6, F_sp.shape[1] - 2)
        if max_low >= 1 and F_sp.shape[1] > max_low + 3:
            # Peak low-frequency sinusoidal band amplitude per frame, aggregated robustly across frames (median).
            low_amp = float(np.median(np.max(F_sp[:, 1:max_low + 1], axis=1)))
            high_floor = float(np.median(F_sp[:, max_low + 2:]))
            band_amp = low_amp
            band_snr = low_amp / max(high_floor, 1e-4)
    rolling_mod = band_amp / luma_ref

    temporal_hit = (
        best_temporal is not None
        and best_temporal[0] >= mod_threshold
        and best_temporal[1] >= snr_threshold
    )
    rolling_hit = (rolling_mod >= band_mod_threshold) and (band_snr >= band_snr_threshold)

    if temporal_hit:
        mod, snr, f_hz, mod_g, mod_r, kind = best_temporal
        if rolling_hit and kind == "global":
            kind = "global+rolling"
        detail = (
            f"bulb flicker at {f_hz:.1f} Hz ({kind}, {mod * 100:.1f}% amplitude / "
            f"{mod * 200:.1f}% peak-to-peak, SNR {snr:.1f}×)"
        )
        return dict(
            detected=True, kind=kind, frequency_hz=round(f_hz, 2),
            modulation=round(mod, 4), peak_to_peak_pct=round(mod * 200.0, 2),
            snr=round(snr, 2), global_modulation=round(mod_g, 4),
            band_modulation=round(mod_r, 4), rolling_band_modulation=round(rolling_mod, 4),
            detail=detail,
        )

    if rolling_hit:
        detail = (
            f"rolling-shutter flicker bands ({rolling_mod * 100:.1f}% amplitude / "
            f"{rolling_mod * 200:.1f}% peak-to-peak, spatial SNR {band_snr:.1f}×)"
        )
        return dict(
            detected=True, kind="rolling_bands", frequency_hz=None,
            modulation=round(rolling_mod, 4), peak_to_peak_pct=round(rolling_mod * 200.0, 2),
            snr=round(band_snr, 2),
            global_modulation=round(best_temporal[3], 4) if best_temporal else 0.0,
            band_modulation=round(best_temporal[4], 4) if best_temporal else 0.0,
            rolling_band_modulation=round(rolling_mod, 4),
            detail=detail,
        )

    mod_best = best_temporal[0] if best_temporal else rolling_mod
    snr_best = best_temporal[1] if best_temporal else band_snr
    f_best = best_temporal[2] if best_temporal else None
    return dict(
        detected=False, kind="none",
        frequency_hz=None if f_best is None else round(f_best, 2),
        modulation=round(mod_best, 4), peak_to_peak_pct=round(mod_best * 200.0, 2),
        snr=round(snr_best, 2),
        global_modulation=round(best_temporal[3], 4) if best_temporal else 0.0,
        band_modulation=round(best_temporal[4], 4) if best_temporal else 0.0,
        rolling_band_modulation=round(rolling_mod, 4),
        detail=f"no bulb flicker (max {mod_best * 100:.2f}% amplitude, rolling {rolling_mod * 100:.2f}%)",
    )


def _row_band_medians(gray: np.ndarray, n_bands: int = 32) -> np.ndarray:
    """Horizontal median luma in `n_bands` evenly spaced strips across frame height."""
    h = gray.shape[0]
    edges = np.linspace(0, h, n_bands + 1, dtype=int)
    out = np.empty(n_bands, dtype=np.float64)
    for r in range(n_bands):
        strip = gray[edges[r]:max(edges[r] + 1, edges[r + 1]), :]
        out[r] = float(np.median(strip))
    return out


def _temporal_noise_step(prev_gray: np.ndarray, curr_gray: np.ndarray) -> tuple[float, float]:
    """Robust per-pair sensor noise sigma and raw mean absolute diff (for duplicate detection).

    Subtracts row-wise median of the frame difference before taking MAD so neither global flicker nor rolling
    horizontal bands inflate the noise estimate, and moving objects occupying < 50% of the frame don't bias it.
    """
    diff = curr_gray.astype(np.float32) - prev_gray.astype(np.float32)
    raw_mad = float(np.mean(np.abs(diff)))
    clean = diff - np.median(diff, axis=1, keepdims=True)
    med = float(np.median(clean))
    mad = float(np.median(np.abs(clean - med)))
    sigma = 1.4826 * mad / np.sqrt(2.0)
    return sigma, raw_mad


def check_slomo_frames(frames: Iterable[tuple[int, int, Fraction, np.ndarray]],
                       settings: dict | None = None, flag_spec: dict | None = None,
                       total_frames_hint: int | None = None) -> dict:
    """Run all Slo-mo capture checks in a single streaming pass over `(ordinal, pts, time_base, bgr)`."""
    cfg = {**SLOMO_DEFAULTS, **(settings or {})}
    flag_spec = flag_spec or {}
    color = str(flag_spec.get("color", "auto"))
    roi = flag_spec.get("roi")
    pick = flag_spec.get("pick")

    pts_list: list[int] = []
    tb_seen: Fraction | None = None
    flicker_profiles: list[np.ndarray] = []
    flicker_times: list[float] = []
    luma_samples: list[float] = []
    p10_samples: list[float] = []
    p90_samples: list[float] = []
    noise_samples: list[float] = []
    dup_count = 0
    diff_pairs = 0

    sharp_samples: list[float] = []
    exp_luma_samples: list[float] = []
    flag_hits: list[dict] = []
    flag_checked = 0
    pick_model = None

    max_flicker = int(cfg["slomo_flicker_frames"])
    n_flag_target = int(cfg["slomo_flag_samples"])
    flag_step = max(1, (total_frames_hint or max_flicker) // max(n_flag_target, 1))
    samples_per_s = float(cfg.get("samples_per_s", 4))
    prev_small: np.ndarray | None = None
    pts0: int | None = None
    next_sharp_t = 0.0
    count = 0

    for ordinal, p, tb, bgr in frames:
        count += 1
        pts_list.append(int(p))
        if tb_seen is None:
            tb_seen = tb if isinstance(tb, Fraction) else Fraction(tb)
        if pts0 is None:
            pts0 = int(p)
        t_s = float((int(p) - pts0) * tb_seen)

        # Downscale once for fast flicker/light/noise/duplicate checks (width 320 preserves all bands & noise stats).
        h, w = bgr.shape[:2]
        sw = min(320, w)
        sh = max(32, round(h * sw / w))
        small_bgr = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if w > sw else bgr
        small_g = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

        if len(flicker_profiles) < max_flicker:
            flicker_profiles.append(_row_band_medians(small_g, n_bands=32))
            flicker_times.append(t_s)
            if len(flicker_profiles) % 4 == 1:
                luma_samples.append(float(np.median(small_g)))
                p10_samples.append(float(np.percentile(small_g, 10)))
                p90_samples.append(float(np.percentile(small_g, 90)))
            if prev_small is not None:
                sig, raw_mad = _temporal_noise_step(prev_small, small_g)
                noise_samples.append(sig)
                diff_pairs += 1
                if raw_mad < 0.12:
                    dup_count += 1
            prev_small = small_g

        # Sharpness and exposure jumps (at samples_per_s, matching regular Stage 0 scoring).
        if t_s >= next_sharp_t - 1e-6:
            sharp_samples.append(video.sharpness(bgr))
            exp_luma_samples.append(float(small_g.mean()))
            next_sharp_t = t_s + (1.0 / max(samples_per_s, 0.5))

        # Flag visibility check on evenly spaced frames (and on the exact pick frame if given).
        if pick is not None and isinstance(pick, dict) and "xy" in pick:
            pick_ord = int(pick.get("frame", 0))
            if ordinal == pick_ord:
                px, py = float(pick["xy"][0]), float(pick["xy"][1])
                pick_model = seed_flag_from_pick(bgr, px, py, seed_frame=pick_ord)
                loc = locate_flag(bgr, pick_model, predict_xy=(px, py), search_radius=45.0, roi=roi)
                flag_checked += 1
                if loc["valid"]:
                    flag_hits.append(dict(ordinal=ordinal, xy=(loc["x"], loc["y"]), area_px=loc["area_px"],
                                          confidence=loc["confidence"]))
            elif pick_model is not None and ordinal % flag_step == 0 and flag_checked < n_flag_target:
                loc = locate_flag(bgr, pick_model, predict_xy=None, roi=roi)
                flag_checked += 1
                if loc["valid"]:
                    flag_hits.append(dict(ordinal=ordinal, xy=(loc["x"], loc["y"]), area_px=loc["area_px"],
                                          confidence=loc["confidence"]))
        elif ordinal % flag_step == 0 and flag_checked < n_flag_target:
            det = detect_flag_in_frame(bgr, color=color, roi=roi)
            flag_checked += 1
            if det.get("found"):
                flag_hits.append(dict(ordinal=ordinal, xy=det["xy"], area_px=det["area_px"],
                                      contrast=det["contrast"]))

    ts_info = analyze_timestamps(
        pts_list, tb_seen or Fraction(1, 240),
        min_fps=float(cfg["slomo_min_fps"]),
        max_jitter_share=float(cfg["slomo_max_jitter_share"]),
    )
    dup_share = dup_count / max(diff_pairs, 1)
    if dup_share > float(cfg["slomo_max_dup_share"]):
        ts_info["ok"] = False
        ts_info["duplicated_frames"] = True
        msg = f"{dup_share:.0%} consecutive frames are identical (upsampled/duplicated, not true high-speed capture)"
        ts_info["reason"] = f"{ts_info['reason']}; {msg}" if ts_info["reason"] else msg
    else:
        ts_info["duplicated_frames"] = False
    ts_info["duplicate_frame_share"] = round(dup_share, 4)

    med_luma = float(np.median(luma_samples)) if luma_samples else 0.0
    p10_luma = float(np.median(p10_samples)) if p10_samples else 0.0
    p90_luma = float(np.median(p90_samples)) if p90_samples else 0.0
    noise_sigma = float(np.median(noise_samples)) if noise_samples else 0.0
    light_reasons = []
    if med_luma < float(cfg["slomo_min_luma"]):
        light_reasons.append(f"too dark (median brightness {med_luma:.0f}/255 < {cfg['slomo_min_luma']:.0f})")
    if med_luma > float(cfg["slomo_max_luma"]):
        light_reasons.append(f"overexposed (median brightness {med_luma:.0f}/255 > {cfg['slomo_max_luma']:.0f})")
    if noise_sigma > float(cfg["slomo_max_noise_sigma"]):
        light_reasons.append(f"high sensor noise (sigma {noise_sigma:.1f} > {cfg['slomo_max_noise_sigma']:.1f})")
    light_info = dict(
        ok=not light_reasons,
        median_luma=round(med_luma, 1),
        p10_luma=round(p10_luma, 1),
        p90_luma=round(p90_luma, 1),
        noise_sigma=round(noise_sigma, 2),
        reason="; ".join(light_reasons),
    )

    flicker_info = detect_flicker(
        np.stack(flicker_profiles) if flicker_profiles else np.zeros((0, 32)),
        np.asarray(flicker_times, dtype=np.float64),
        median_luma=med_luma,
        noise_sigma=noise_sigma,
        mod_threshold=float(cfg["slomo_flicker_mod"]),
        snr_threshold=float(cfg["slomo_flicker_snr"]),
        band_mod_threshold=float(cfg["slomo_band_mod"]),
        band_snr_threshold=float(cfg["slomo_band_snr"]),
    )

    flag_found = len(flag_hits) >= max(1, (flag_checked + 1) // 3)
    flag_info = dict(
        found=bool(flag_found),
        frames_found=len(flag_hits),
        frames_checked=flag_checked,
        color=color,
        median_xy=(
            [round(float(np.median([h["xy"][0] for h in flag_hits])), 1),
             round(float(np.median([h["xy"][1] for h in flag_hits])), 1)]
            if flag_hits else None
        ),
        median_area_px=round(float(np.median([h["area_px"] for h in flag_hits])), 1) if flag_hits else None,
        reason="" if flag_found else f"flag found in only {len(flag_hits)}/{flag_checked} sampled frames",
    )

    med_sharp = float(np.median(sharp_samples)) if sharp_samples else 0.0
    blur_ratio = float(cfg.get("blur_ratio", 0.35))
    blurred = float(np.mean([s < blur_ratio * med_sharp for s in sharp_samples])) if sharp_samples else 1.0
    exp_jump = float(cfg.get("exposure_jump", 0.12))
    jumps = int(sum(abs(b - a) / max(a, 1.0) > exp_jump for a, b in zip(exp_luma_samples, exp_luma_samples[1:])))
    deltas = np.diff(pts_list) if len(pts_list) > 1 else np.array([1])

    return dict(
        decoded_frames=count,
        variable_frame_rate=not ts_info["constant_rate"],
        frame_interval_ticks=dict(min=int(deltas.min()), median=float(np.median(deltas)), max=int(deltas.max())),
        sharpness=dict(samples=len(sharp_samples), median=round(med_sharp, 1),
                       p10=round(float(np.percentile(sharp_samples, 10)), 1) if sharp_samples else None),
        blurred_share=round(blurred, 3),
        exposure_jumps=jumps,
        slomo=dict(
            rate=ts_info,
            light=light_info,
            flicker=flicker_info,
            flag=flag_info,
        ),
    )


def check_slomo_clip(path: Path | str, settings: dict | None = None, flag_spec: dict | None = None,
                     max_size: int = 960) -> dict:
    """Probe and score a Slo-mo video file on disk in a single ffmpeg decode pass."""
    path = Path(path)
    info = video.probe(path)
    # If flag_spec has native-resolution pick/roi, scale coordinates to the decoded proxy resolution.
    scaled_spec = dict(flag_spec or {})
    disp_w, disp_h = info["display_size"]
    pw, ph = video.proxy_size(info["display_size"], max_size)
    sx, sy = pw / max(disp_w, 1), ph / max(disp_h, 1)
    if scaled_spec.get("roi") is not None:
        x0, y0, x1, y1 = scaled_spec["roi"]
        scaled_spec["roi"] = [int(round(x0 * sx)), int(round(y0 * sy)), int(round(x1 * sx)), int(round(y1 * sy))]
    if isinstance(scaled_spec.get("pick"), dict) and "xy" in scaled_spec["pick"]:
        px, py = scaled_spec["pick"]["xy"]
        scaled_spec["pick"] = {**scaled_spec["pick"], "xy": [px * sx, py * sy]}

    res = check_slomo_frames(
        video.frames(path, max_size=max_size),
        settings=settings,
        flag_spec=scaled_spec,
        total_frames_hint=info.get("declared_frames"),
    )
    # Convert reported flag median_xy back to native display coordinates.
    if res["slomo"]["flag"]["median_xy"] is not None:
        mx, my = res["slomo"]["flag"]["median_xy"]
        res["slomo"]["flag"]["median_xy"] = [round(mx / sx, 1), round(my / sy, 1)]
        if res["slomo"]["flag"]["median_area_px"] is not None:
            res["slomo"]["flag"]["median_area_px"] = round(res["slomo"]["flag"]["median_area_px"] / (sx * sy), 1)
    info.update(res)
    return info
