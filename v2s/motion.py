"""Measuring how fast a part turns, from footage of it running.

The part's plane of rotation (from the model: its joint's axis and point, and the radial band its parts occupy) is
sampled in every frame as a polar strip: angle across, radius down, through the solved camera and its lens. What stands
still (the background, a fan's cage) is the same in every strip, so the per-pixel median over time is subtracted;
what's left turns. The angle a frame's strip has turned since the last is the peak of their circular correlation.

Identical blades or spokes repeat every 360/N degrees, so a turn of s and of s + 360/N look the same from one frame to
the next. A mark on one of them (a tab of tape, a valve) breaks the tie: the correct peak then beats every alias. If
nothing does, the speed is reported as known only up to that ambiguity, never as measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import pycolmap as pc

from v2s.parts.library import basis


def polar_maps(camera: pc.Camera, cam_from_world: pc.Rigid3d, center, normal, r_in: float, r_out: float,
               n_theta: int = 720, n_r: int = 48, ref=(0.0, 0.0, 1.0)):
    """cv2.remap maps sampling the plane through `center` normal to `normal`, from r_in to r_out (metres), at n_theta
    angles (from u of basis(normal, ref), right-handed about normal), and where each sample is inside the frame."""
    u, v, _ = basis(np.asarray(normal, float), ref)
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    r = np.linspace(r_in, r_out, n_r)
    dirs = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v                       # [n_theta, 3]
    P = np.asarray(center, float) + r[:, None, None] * dirs[None]                 # [n_r, n_theta, 3]
    Pc = cam_from_world * P.reshape(-1, 3)
    front = Pc[:, 2] > 1e-3
    px = np.full((len(Pc), 2), -1e6)
    if front.any():
        px[front] = camera.img_from_cam(Pc[front])
    px -= 0.5                                                                     # COLMAP pixel centres → cv2's
    valid = front & (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] <= camera.width - 1) & (px[:, 1] <= camera.height - 1)
    mx = px[:, 0].reshape(n_r, n_theta).astype(np.float32)
    my = px[:, 1].reshape(n_r, n_theta).astype(np.float32)
    return mx, my, valid.reshape(n_r, n_theta)


def strip(gray: np.ndarray, maps) -> np.ndarray:
    mx, my, valid = maps
    s = cv2.remap(gray.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    s[~valid] = 0
    return s


def turning(strips: np.ndarray, valid: np.ndarray, still: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """What turns: each strip minus the per-pixel median over time, each radius row scaled to unit spread; and the
    bins that see it (inside the frame, and not behind something that stands still, like a fan's cage)."""
    R = strips - np.median(strips, axis=0, keepdims=True)
    sd_t = R.std(axis=0)
    sees = valid & (sd_t > still * np.median(sd_t[valid])) if valid.any() else valid
    # every bin scaled by how much it varies over time: what stands still in front (a cage's bars, glare, blur where
    # the plane is seen edge-on) dims the turning pattern by a fixed amount per bin, and this undoes it
    R = R / np.maximum(sd_t, 1e-6)[None]
    R[:, ~sees] = 0
    return R, sees


def _masked_autocorr(R: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """A[s]: correlation of the strips with themselves turned by s bins, over the bins seen at both angles."""
    n = R.shape[2]
    F = np.fft.rfft(R, axis=2)
    num = np.fft.irfft(np.conj(F) * F, n=n, axis=2).sum(axis=(0, 1))
    Fw = np.fft.rfft(valid.astype(np.float32), axis=1)
    overlap = np.fft.irfft(np.conj(Fw) * Fw, n=n, axis=1).sum(axis=0) * len(R)
    A = num / np.maximum(overlap, 1.0)
    A[overlap < 0.05 * overlap.max()] = np.nan    # turned that far, too little of the ring is seen twice
    return A / A[0]


def _turn(m: np.ndarray, bins: float) -> np.ndarray:
    """m(θ + bins), fractional, along the last axis (circular)."""
    k = int(np.floor(bins))
    f = bins - k
    return (1 - f) * np.roll(m, -k, axis=-1) + f * np.roll(m, -(k + 1), axis=-1)


def symmetry(R: np.ndarray, valid: np.ndarray | None = None, max_n: int = 64, min_peak: float = 0.3,
             tol_deg: float = 1.5) -> tuple[int, float]:
    """The pattern's repeat count N and how alike its copies look. N comes from the first clear peak of the strips'
    masked autocorrelation (turned by 360/N the pattern looks like itself). Seen at an angle, parts off the sampled
    plane shift a little with the angle, so copies further round agree less: only the nearest one is relied on."""
    valid = np.ones(R.shape[1:], bool) if valid is None else valid
    A = _masked_autocorr(R, valid)
    n = R.shape[2]
    deg = 360.0 / n
    lo, hi = int(np.ceil((360.0 / max_n - tol_deg) / deg)), n // 2 + 1
    peaks = []
    for i in range(max(lo, 2), hi):
        w = A[i - 2:i + 3]
        if np.all(np.isfinite(w)) and A[i] == w.max() and A[i] >= min_peak:
            peaks.append((float(A[i]), i))
    if not peaks:
        return 1, 0.0
    top = max(p[0] for p in peaks)
    for val, i in sorted(peaks, key=lambda p: p[1]):   # the shortest turn that looks nearly as alike as the best
        if val >= 0.8 * top:
            N = int(round(360.0 / (i * deg)))
            if N >= 2 and abs(360.0 / N - i * deg) <= tol_deg:
                return N, val
    return 1, 0.0


def correlations(R: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """c[t, s]: normalised circular correlation of strip t with strip t+1 shifted by s bins (s ≥ 0 wraps)."""
    n = R.shape[2]
    X = np.conj(np.fft.rfft(R[:-1], axis=2)) * np.fft.rfft(R[1:], axis=2)
    w = valid.astype(np.float32)
    Fw = np.fft.rfft(w, axis=1)
    overlap = np.maximum(np.fft.irfft(np.conj(Fw) * Fw, n=n, axis=1).sum(axis=0), 1.0)[None]
    return np.fft.irfft(X, n=n, axis=2).sum(axis=1) / overlap


def steadiness(S: np.ndarray, inside: np.ndarray, base: np.ndarray, repeat: int, min_seen: int = 4,
               part_share: float = 0.5) -> tuple[list[float], float]:
    """For each look-alike turn k (k·360/N more a frame than `base`), undo it and measure how much each bin of the
    part varies over time. Identical blades land on blades under every k; a mark only under the true one, and under
    the others its bins flicker between the mark and a plain blade. Only bins that hold a part steadily under some k
    count (what's seen through the gaps moves under every k, and would favour the slowest one).
    Returns each k's excess variance over the per-bin best (in k order 0..N-1), and the mean best variance."""
    n = S.shape[-1]
    T = len(S)
    frames = np.arange(T)
    P = 360.0 / repeat
    V = []
    for j in range(repeat):
        k = j if j <= repeat // 2 else j - repeat
        sh = np.round((base + frames * k * P) / (360.0 / n)).astype(int)
        D = np.stack([np.roll(S[t], -sh[t], axis=1) for t in range(T)])
        M = np.stack([np.roll(inside, -sh[t], axis=1) for t in range(T)]).astype(np.float32)
        cnt = M.sum(0)
        mean = (D * M).sum(0) / np.maximum(cnt, 1)
        var = (((D - mean) ** 2) * M).sum(0) / np.maximum(cnt - 1, 1)
        var[cnt < min_seen] = np.nan
        V.append(var)
    V = np.stack(V)
    vmin = np.nanmin(V, axis=0) if np.isfinite(V).any() else np.full(V.shape[1:], np.nan)
    keep = np.isfinite(V).all(0)
    if keep.sum() < 20:
        return [0.0] * repeat, 0.0
    keep &= vmin < part_share * np.nanmedian(vmin[keep])
    if keep.sum() < 20:
        return [0.0] * repeat, 0.0
    return [float(np.mean(V[j][keep] - vmin[keep])) for j in range(repeat)], float(np.mean(vmin[keep]))


def _peak(c: np.ndarray, i: int) -> float:
    """Sub-bin peak position by a parabola through bins i-1, i, i+1 (circular)."""
    n = len(c)
    a, b, d = c[(i - 1) % n], c[i], c[(i + 1) % n]
    den = a - 2 * b + d
    return i + (0.5 * (a - d) / den if abs(den) > 1e-12 else 0.0)


def _wrap(x, period=360.0):
    return (np.asarray(x) + period / 2) % period - period / 2


@dataclass
class Speed:
    ok: bool
    rpm: float                       # mean over the window, signed: + is right-handed about the axis
    rpm_start: float
    rpm_end: float
    deg_per_frame: float
    repeat: int                      # N: identical blades/spokes
    mark: float                      # the mark's signature: how much steadier the part is under this turn than the
                                     # next look-alike, against the part's own frame-to-frame noise (0: none)
    fit_rms_deg: float               # angle track about its fit
    times: np.ndarray = field(repr=False, default=None)
    angles: np.ndarray = field(repr=False, default=None)
    why: str = ""
    candidates_rpm: list = field(default_factory=list)
    mark_lead: float = 0.0           # the next look-alike's unsteadiness over this turn's (×)
    basis: str = ""                  # why this turn: no repeat, confirmed by the part, a mark, or assumed


def measure(R: np.ndarray, valid: np.ndarray, times: np.ndarray, window: int = 15, confirm_lead: float = 1.5,
            override_lead: float = 5.0, max_deg_per_frame: float = 120.0, strips: np.ndarray | None = None,
            inside: np.ndarray | None = None) -> Speed:
    """Track the turning pattern through a run of frames with one camera (R, valid from turning()).

    With N identical blades, the turn per frame is known only up to 360/N. The speed reported is the smallest turn
    that fits (right whenever the part turns less than half a blade gap a frame), unless the part itself says
    otherwise: undoing each look-alike turn, the one under which it holds steadiest is the one a mark backs
    (steadiness(), on the raw strips: `strips`, in the frame where `inside`). It counts as measured (ok) when the
    pattern doesn't repeat, or when the steadiest turn is the smallest one (lead ≥ confirm_lead), or when a mark leads
    so clearly (≥ override_lead) that it overrides the smallest. Anything else is reported with its look-alikes."""
    n_theta = R.shape[2]
    bin_deg = 360.0 / n_theta
    N, _ = symmetry(R, valid)
    c = correlations(R, valid)
    P = 360.0 / N
    shifts = np.zeros(len(c))
    prev = None
    for w0 in range(0, len(c), window):
        C = c[w0:w0 + window].sum(axis=0)
        s0 = float(_wrap(int(np.argmax(C)) * bin_deg))
        if N > 1:   # the smallest look-alike, or the one nearest the last window's (speed changes smoothly)
            s0 = float(_wrap(s0, P)) if prev is None else s0 + P * np.round((prev - s0) / P)
        i = int(round(s0 / bin_deg)) % n_theta
        reach = max(2, int(min(P / 2, 30) / bin_deg))
        for t in range(w0, min(w0 + window, len(c))):
            idx = (i + np.arange(-reach, reach + 1)) % n_theta
            j = idx[int(np.argmax(c[t, idx]))]
            shifts[t] = s0 + float(_wrap(_peak(c[t], j) * bin_deg - s0))
        prev = float(np.median(shifts[w0:min(w0 + window, len(c))]))
    basis_ = "the pattern doesn't repeat"
    mark, lead, ok = 1.0, np.inf, True
    if N > 1:
        if strips is not None:
            ins = inside if inside is not None else np.ones(strips.shape[1:], bool)
            S = strips if strips.shape != R.shape else \
                (strips - strips[:, ins].mean()) / max(float(strips[:, ins].std()), 1e-6)
        else:
            S, ins = R, valid
        base = np.concatenate([[0.0], np.cumsum(shifts)])
        excess, base_var = steadiness(S, ins, base, N)
        order = np.argsort(excess)
        jb = int(order[0])
        kb = jb if jb <= N // 2 else jb - N
        eps = 0.02 * max(base_var, 1e-9)
        lead = float((excess[order[1]] + eps) / (excess[jb] + eps))
        mark = float((excess[order[1]] - excess[jb]) / max(base_var, 1e-9))
        if kb == 0 and lead >= confirm_lead:
            basis_ = f"the smallest turn that fits, and the part holds steadiest under it (×{lead:.1f})"
        elif kb != 0 and lead >= override_lead:
            shifts = shifts + kb * P
            basis_ = (f"a mark: the part holds ×{lead:.1f} steadier under this turn than any other, "
                      f"{kb:+d}×{P:.1f}° a frame from the smallest")
        else:
            ok = False
            basis_ = (f"assumed: the smallest turn that fits {N} identical blades or spokes; nothing on the part "
                      f"confirms it (steadiest under {kb:+d}×{P:.1f}° from it, ×{lead:.1f})")
    angles = np.concatenate([[0.0], np.cumsum(shifts)])
    T = times - times[0]
    lin = np.polyfit(T, angles, 1)
    quad = np.polyfit(T, angles, 2) if len(T) > 5 else lin
    rl = angles - np.polyval(lin, T)
    rq = angles - np.polyval(quad, T)
    use_q = len(quad) == 3 and np.sqrt(np.mean(rq ** 2)) < 0.5 * np.sqrt(np.mean(rl ** 2))
    fit = quad if use_q else lin
    rms = float(np.sqrt(np.mean((rq if use_q else rl) ** 2)))
    d = np.polyder(fit)
    rpm_s, rpm_e = float(np.polyval(d, T[0]) / 6), float(np.polyval(d, T[-1]) / 6)
    rpm = float((angles[-1] - angles[0]) / max(T[-1], 1e-9) / 6)
    dpf = float(np.median(np.abs(shifts)))
    why = "" if ok else basis_
    if ok and dpf > max_deg_per_frame:
        ok, why = False, f"{dpf:.0f}° a frame is too close to half a turn to tell its direction"
    dt = float(np.median(np.diff(times)))
    cands = sorted({round(float(np.median(shifts) + j * P), 3) for j in range(-(N // 2), N - N // 2)}, key=abs)
    return Speed(ok, rpm, rpm_s, rpm_e, dpf, N, mark, rms, times, angles, why,
                 [round(x / dt / 6, 2) for x in cands][:8] if N > 1 else [], lead, basis_)
