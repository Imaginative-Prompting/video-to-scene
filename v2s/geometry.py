"""Measuring with solved cameras: triangulated points, circles fitted across views, level planes.

Everything here works in the reconstruction's own units; the caller turns the answers into metres. Picks are pixel
positions on frames the solve registered (proxy pixels here; capture.json stores native pixels and the stage converts).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class View:
    """One solved frame: its camera (pycolmap.Camera) and pose (world → camera)."""
    name: str
    camera: object
    R: np.ndarray  # 3×3, camera from world
    t: np.ndarray  # 3

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels of world points X (N×3), and which of them are in front of the camera."""
        Xc = X @ self.R.T + self.t
        front = Xc[:, 2] > 1e-9
        px = np.full((len(X), 2), np.nan)
        if front.any():
            px[front] = self.camera.img_from_cam(Xc[front])
        return px, front

    def ray(self, px: np.ndarray) -> np.ndarray:
        """World directions (N×3, unit) through pixels px (N×2)."""
        xy = self.camera.cam_from_img(np.asarray(px, float))
        d = np.c_[xy, np.ones(len(xy))] @ self.R  # R.T @ d for each row
        return d / np.linalg.norm(d, axis=1, keepdims=True)


def views_from_reconstruction(rec) -> dict[str, View]:
    out = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        cfw = im.cam_from_world()
        m = cfw.matrix()
        out[im.name] = View(im.name, rec.cameras[im.camera_id], m[:, :3].copy(), m[:, 3].copy())
    return out


# ---------------------------------------------------------------- points

def triangulate(obs: list[tuple[View, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """One point seen in several views: linear start (midpoint of rays, least squares), then reprojection refinement.
    Returns the point and each view's reprojection error in pixels."""
    if len(obs) < 2:
        raise ValueError("a point needs picks in at least two solved frames")
    A, b = np.zeros((3, 3)), np.zeros(3)
    for v, px in obs:
        d = v.ray(px[None])[0]
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ v.center
    X0 = np.linalg.solve(A, b)

    def res(X):
        out = []
        for v, px in obs:
            q, front = v.project(X[None])
            out.append(q[0] - px if front[0] else np.full(2, 1e4))  # behind the camera: a large, finite penalty
        return np.concatenate(out)

    sol = least_squares(res, X0, method="trf")
    errs = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    return sol.x, errs


# ---------------------------------------------------------------- circles

def _basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _circle_points(c, n, r, k=720):
    u, v = _basis(n)
    a = np.linspace(0, 2 * np.pi, k + 1)
    return c + r * (np.outer(np.cos(a), u) + np.outer(np.sin(a), v))


def _dist_to_polyline(p: np.ndarray, poly: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Distance of each pick (M×2) to a projected closed curve (K+1 × 2), using only segments in front of the camera."""
    a, b = poly[:-1], poly[1:]
    seg = ok[:-1] & ok[1:]
    a, b = a[seg], b[seg]
    if not len(a):
        return np.full(len(p), 1e4)
    ab = b - a
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    q = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - q, axis=-1).min(1)


def _fibonacci_hemisphere(n=600):
    i = np.arange(n) + 0.5
    z = i / n
    phi = np.pi * (1 + 5 ** 0.5) * i
    r = np.sqrt(1 - z * z)
    return np.c_[r * np.cos(phi), r * np.sin(phi), z]


def _ellipse_center_2d(px: np.ndarray) -> np.ndarray | None:
    """Centre of the conic through ≥5 points (algebraic fit, normalised); a starting value only. None if the picks
    don't make an ellipse."""
    m, sc = px.mean(0), px.std() or 1.0
    x, y = ((px - m) / sc).T
    D = np.c_[x * x, x * y, y * y, x, y, np.ones_like(x)]
    _, _, vt = np.linalg.svd(D)
    A, B, C, Dd, E, _ = vt[-1]
    if B * B - 4 * A * C >= 0:
        return None
    M = np.array([[2 * A, B], [B, 2 * C]])
    return np.linalg.solve(M, [-Dd, -E]) * sc + m


def circle_residuals(obs, c, n, r) -> np.ndarray:
    pts = _circle_points(c, n, r)
    out = []
    for v, p in obs:
        poly, front = v.project(pts)
        out.append(_dist_to_polyline(p, poly, front))
    return np.concatenate(out) if out else np.zeros(0)


def fit_circle_robust(obs: list[tuple[View, np.ndarray]], cut_px: float = 4.0, points: np.ndarray | None = None,
                      subsets: int = 6, size: int = 7, refine: int = 2) -> dict:
    """fit_circle, safe against bad starting points and bad picks.

    Starting points, each scored by its median pixel residual over ALL picks:
      - from 3D points (if the solve's points are given): the solved points that land on the picks (a rim's rivets and
        edges) and lie on one 3D circle (RANSAC);
      - the ray-midpoint start on all picks;
      - fits on spread subsets of the frames.
    The best `refine` are refined on all picks and the lowest median residual wins. (When the camera barely moves, the
    rays through the frames' ellipse centres nearly meet at the camera and the midpoint start lands far off; the
    points start doesn't depend on that.) Then picks further than max(cut_px, 5 × median) are left out once and the
    circle refitted. Adds 'dropped', 'start_median_px' and 'starts' (label and median residual of each start)."""
    obs = [(v, np.asarray(p, float)) for v, p in obs if len(p)]

    def score(c, n, r):
        return float(np.median(circle_residuals(obs, c, n, r)))

    cands = []
    if points is not None:
        st = _circle_from_points(obs, points)
        if st is not None:
            cands.append(("3D points on the picks", st, None))
    try:
        cands.append(("ray midpoint", _circle_start(obs), None))
    except ValueError:
        pass
    if len(obs) > size:
        step = len(obs) / size
        for off in range(subsets):
            sub = [obs[int(i * step + off * step / subsets) % len(obs)] for i in range(size)]
            try:
                f = fit_circle(sub)
            except ValueError:
                continue
            cands.append((f"frames subset {off + 1}", (f["center"], f["normal"], f["radius"]), None))
    scored = sorted(((score(*st), label, st) for label, st, _ in cands), key=lambda t: t[0])
    if not scored:
        raise ValueError("no starting point gave a circle")
    best, tried = None, [(label, round(m, 2)) for m, label, _ in scored]
    for m0, label, st in scored[:refine]:
        cut0 = max(cut_px, 5 * m0)  # refine on the picks this start already explains, so bad picks can't pull it off
        kept = []
        for v, p in obs:
            r = circle_residuals([(v, p)], *st)
            if (r <= cut0).any():
                kept.append((v, p[r <= cut0]))
        try:
            f = fit_circle(kept, init=st)
        except ValueError:
            continue
        med = score(f["center"], f["normal"], f["radius"])
        if best is None or med < best[0]:
            best = (med, f, label)
    if best is None:
        raise ValueError("no starting point refined to a circle")
    med, f, label = best
    cut = max(cut_px, 5 * med)
    kept, dropped = [], 0
    for v, p in obs:
        r = circle_residuals([(v, p)], f["center"], f["normal"], f["radius"])
        kept.append((v, p[r <= cut]))
        dropped += int((r > cut).sum())
    final = fit_circle([(v, p) for v, p in kept if len(p)], init=(f["center"], f["normal"], f["radius"]))
    final.update(dropped=dropped, start_median_px=med, starts=tried, start=label)
    return final


def _circle_from_points(obs, X: np.ndarray, near_px: float = 3.0, iters: int = 3000, seed: int = 0):
    """A 3D circle through the solved points that project onto the picks (within near_px in some frame)."""
    on = np.zeros(len(X), bool)
    for v, p in obs:
        px, front = v.project(X)
        idx = np.where(front)[0]
        if not len(idx):
            continue
        q = px[idx]
        d2 = ((q[:, None, :] - p[None, :, :]) ** 2).sum(-1)  # points × picks
        on[idx[d2.min(1) <= near_px ** 2]] = True
    P = X[on]
    if len(P) < 12:
        return None
    rng = np.random.default_rng(seed)
    scale = float(np.median(np.linalg.norm(P - np.median(P, 0), axis=1))) or 1.0
    best = (0, None)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        ab, ac = b - a, c - a
        n = np.cross(ab, ac)
        nn = np.linalg.norm(n)
        if nn < 1e-9 * scale ** 2:
            continue
        # circumcentre of the triangle
        cc = a + (np.cross(n, ab) * (ac @ ac) + np.cross(ac, n) * (ab @ ab)) / (2 * nn ** 2)
        r = np.linalg.norm(a - cc)
        n = n / nn
        if not np.isfinite(r) or r > 20 * scale:
            continue
        off = (P - cc) @ n
        rad = np.linalg.norm((P - cc) - off[:, None] * n, axis=1)
        k = int(((np.abs(rad - r) < 0.02 * r) & (np.abs(off) < 0.02 * r)).sum())
        if k > best[0]:
            best = (k, (cc, n, r))
    if best[1] is None or best[0] < 10:
        return None
    return best[1]


def fit_circle(obs: list[tuple[View, np.ndarray]], init: tuple | None = None) -> dict:
    """A 3D circle from picks on its edge in several views (the picks need not be the same physical points).

    Start: each view's picks give a conic whose centre, triangulated, is near the circle's centre; the plane's normal is
    searched over a hemisphere for the one that makes the picks' rays meet the plane at one radius. Then centre, normal
    and radius are refined together on the picks' pixel distance to the projected circle. Returns centre, normal, radius,
    per-view pixel residuals, and the radius's 1-sigma from the fit."""
    if init is not None:
        c0, n0, r0 = (np.asarray(init[0], float), np.asarray(init[1], float), float(init[2]))
    else:
        c0, n0, r0 = _circle_start(obs)
    u0, v0 = _basis(n0)

    def unpack(x):
        n = n0 + x[3] * u0 + x[4] * v0
        return x[:3], n / np.linalg.norm(n), np.exp(x[5])

    def residuals(x):
        c, n, r = unpack(x)
        return circle_residuals(obs, c, n, r)

    x0 = np.r_[c0, 0, 0, np.log(r0)]
    sol = least_squares(residuals, x0, loss="soft_l1", f_scale=2.0, x_scale="jac")
    c, n, r = unpack(sol.x)
    res = sol.fun
    dof = max(1, len(res) - 6)
    J = sol.jac
    try:
        cov = np.linalg.inv(J.T @ J) * (res @ res) / dof
        sigma_log_r = float(np.sqrt(max(cov[5, 5], 0)))
    except np.linalg.LinAlgError:
        sigma_log_r = float("nan")
    per_view, i = {}, 0
    for v, p in obs:
        per_view[v.name] = res[i:i + len(p)].tolist()
        i += len(p)
    return dict(center=c, normal=n, radius=r, radius_sigma=r * sigma_log_r, residuals_px=res, per_view=per_view)


def _circle_start(obs):
    """Starting values: the rays through each frame's pick-ellipse centre nearly meet at the circle's centre; the
    plane's normal is the hemisphere direction that puts the picks' rays at one distance from it."""
    centres = []
    for v, p in obs:
        q = _ellipse_center_2d(p) if len(p) >= 5 else None
        w, h = v.camera.width, v.camera.height
        if q is not None and -w <= q[0] <= 2 * w and -h <= q[1] <= 2 * h:
            centres.append((v, q))
    if len(centres) < 2:
        raise ValueError("a circle needs at least 5 rim picks, making an ellipse, in each of at least two solved frames")
    A, b = np.zeros((3, 3)), np.zeros(3)
    for v, q in centres:  # the rays through the ellipse centres nearly meet at the circle's centre
        d = v.ray(q[None])[0]
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ v.center
    c0 = np.linalg.solve(A, b)
    origins = np.concatenate([np.repeat(v.center[None], len(p), 0) for v, p in obs])
    dirs = np.concatenate([v.ray(p) for v, p in obs])
    best = None
    for n in _fibonacci_hemisphere():
        denom = dirs @ n
        ok = np.abs(denom) > 1e-6
        s = ((c0 - origins) @ n)[ok] / denom[ok]
        P = origins[ok] + s[:, None] * dirs[ok]
        d = np.linalg.norm(P - c0, axis=1)[s > 0]
        if len(d) < 0.5 * len(dirs):
            continue
        r = np.median(d)
        cost = np.median(np.abs(d - r)) / r
        if best is None or cost < best[0]:
            best = (cost, n, r)
    if best is None:
        raise ValueError("no plane puts the picks in front of the cameras")
    return c0, best[1], best[2]


# ---------------------------------------------------------------- horizon

def up_from_horizon(obs: list[tuple[View, np.ndarray]], up_prior: np.ndarray) -> dict:
    """Up from points picked on the far horizon in one or more frames: their rays all lie (nearly) in the level plane
    through the camera, so up is the direction most perpendicular to every ray. Returns up and each pick's elevation
    above the fitted horizon in degrees."""
    rays = np.concatenate([v.ray(np.asarray(p, float)) for v, p in obs])
    if len(rays) < 2:
        raise ValueError("the horizon needs at least two picks")
    w, vec = np.linalg.eigh(rays.T @ rays)
    up = vec[:, 0]
    if up @ up_prior < 0:
        up = -up
    elev = np.degrees(np.arcsin(np.clip(rays @ up, -1, 1)))
    span = float(np.degrees(np.arccos(np.clip(np.min(rays @ rays.T), -1, 1))))
    return dict(up=up, elevation_deg=elev, rms_deg=float(np.sqrt((elev ** 2).mean())), span_deg=span)


# ---------------------------------------------------------------- planes

def level_plane(X: np.ndarray, up_prior: np.ndarray, threshold: float, max_tilt_deg: float = 30.0,
                iters: int = 3000, seed: int = 0) -> dict | None:
    """The plane with most points within threshold whose normal is within max_tilt of up_prior (RANSAC, then a
    least-squares refit on its inliers). None if no such plane holds at least 3% of the points."""
    rng = np.random.default_rng(seed)
    cos_max = np.cos(np.deg2rad(max_tilt_deg))
    best_n, best_d, best_in = None, None, 0
    for _ in range(iters):
        a, b, c = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        if n @ up_prior < 0:
            n = -n
        if n @ up_prior < cos_max:
            continue
        d = -n @ a
        k = int((np.abs(X @ n + d) < threshold).sum())
        if k > best_in:
            best_n, best_d, best_in = n, d, k
    if best_n is None or best_in < 0.03 * len(X):
        return None
    inl = X[np.abs(X @ best_n + best_d) < threshold]
    m = inl.mean(0)
    _, sv, vt = np.linalg.svd(inl - m)
    n = vt[-1] if vt[-1] @ up_prior > 0 else -vt[-1]
    d = -n @ m
    dist = inl @ n + d
    return dict(normal=n, offset=d, point=m, inliers=len(inl), share=len(inl) / len(X), rms=float(np.sqrt((dist ** 2).mean())),
                spread=float(sv[1] / np.sqrt(len(inl))),  # the inliers' extent across their narrower side: a line is ~0
                tilt_to_prior_deg=float(np.degrees(np.arccos(np.clip(n @ up_prior, -1, 1)))))
