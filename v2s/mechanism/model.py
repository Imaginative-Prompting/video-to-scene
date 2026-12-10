"""General kinematic mechanism model: bodies on prismatic/revolute joints, couplings,
2D channels in body frames, followers (pins), and continuous state/segment validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from .channels import Channel2D


def _unit3(v: Sequence[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    if n < 1e-15:
        raise ValueError("Axis vector cannot be zero")
    return arr / n


def _rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """3x3 Rodrigues rotation matrix for unit axis and angle (radians)."""
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class JointSpec:
    """Single-DOF kinematic joint (`prismatic` or `revolute`)."""

    id: str
    kind: str  # "prismatic" | "revolute"
    axis: tuple[float, float, float]
    limits: tuple[float, float]
    point: tuple[float, float, float] = (0.0, 0.0, 0.0)  # pivot for revolute (in parent frame)
    default: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("prismatic", "revolute"):
            raise ValueError(f"Joint {self.id}: kind must be 'prismatic' or 'revolute', got {self.kind!r}")
        if self.limits[0] > self.limits[1]:
            raise ValueError(f"Joint {self.id}: limits min {self.limits[0]} > max {self.limits[1]}")
        _unit3(self.axis)


@dataclass(frozen=True)
class CouplingSpec:
    """Linear coupling: q[joint] = scale * q[master] + offset."""

    joint: str
    master: str
    scale: float = 1.0
    offset: float = 0.0


@dataclass(frozen=True)
class BodySpec:
    """Rigid body attached to `parent` (None = world frame) with an optional joint."""

    id: str
    parent: str | None = None
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint: JointSpec | None = None


@dataclass(frozen=True)
class ChannelBinding:
    """Binds a 2D channel onto a host body's frame."""

    channel: Channel2D
    host_body: str
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    u_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    v_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)


@dataclass(frozen=True)
class FollowerSpec:
    """A physical follower (pin/peg) mounted on `body` that must remain inside all `channels`."""

    id: str
    body: str
    local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 0.0
    channels: tuple[str, ...] = ()


@dataclass(frozen=True)
class Violation:
    follower_id: str
    channel_id: str
    wall_name: str
    reason: str  # "wall" | "out_of_bounds" | "unseen" | "joint_limit"
    clearance: float
    local_pos: tuple[float, float] = (0.0, 0.0)

    def describe(self) -> str:
        if self.reason == "joint_limit":
            return f"joint {self.channel_id} outside limits (margin {self.clearance:+.4g})"
        return (
            f"follower '{self.follower_id}' blocked by '{self.wall_name}' "
            f"(channel '{self.channel_id}', {self.reason}, clearance={self.clearance:+.4g} "
            f"at ({self.local_pos[0]:.3f}, {self.local_pos[1]:.3f}))"
        )


@dataclass(frozen=True)
class StateCheck:
    allowed: bool
    violations: tuple[Violation, ...] = ()
    in_unseen: tuple[tuple[str, str], ...] = ()  # (follower_id, channel_id) pairs in unseen regions


@dataclass(frozen=True)
class SegmentCheck:
    allowed: bool
    first_violation: Violation | None = None
    t_fail: float | None = None


class Mechanism:
    """General constrained mechanism with bodies, prismatic/revolute joints, couplings,
    body-local 2D channels, and followers.
    """

    def __init__(
        self,
        bodies: Sequence[BodySpec],
        channels: Sequence[ChannelBinding],
        followers: Sequence[FollowerSpec],
        couplings: Sequence[CouplingSpec] = (),
        *,
        tol: float = 1e-9,
    ) -> None:
        self.tol = float(tol)
        self.bodies: dict[str, BodySpec] = {}
        self.joints: dict[str, JointSpec] = {}
        self._joint_axis: dict[str, np.ndarray] = {}
        self._joint_point: dict[str, np.ndarray] = {}
        self._body_origin: dict[str, np.ndarray] = {}

        for b in bodies:
            if b.id in self.bodies:
                raise ValueError(f"Duplicate body id {b.id!r}")
            self.bodies[b.id] = b
            self._body_origin[b.id] = np.asarray(b.origin, dtype=np.float64)
            if b.joint is not None:
                if b.joint.id in self.joints:
                    raise ValueError(f"Duplicate joint id {b.joint.id!r}")
                self.joints[b.joint.id] = b.joint
                self._joint_axis[b.joint.id] = _unit3(b.joint.axis)
                self._joint_point[b.joint.id] = np.asarray(b.joint.point, dtype=np.float64)

        # Topological order of bodies (root to leaf)
        self._body_order: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(bid: str) -> None:
            if bid in visited:
                return
            if bid in visiting:
                raise ValueError(f"Cyclic body hierarchy involving {bid!r}")
            visiting.add(bid)
            parent = self.bodies[bid].parent
            if parent is not None:
                if parent not in self.bodies:
                    raise ValueError(f"Body {bid!r} references unknown parent {parent!r}")
                visit(parent)
            visiting.remove(bid)
            visited.add(bid)
            self._body_order.append(bid)

        for bid in self.bodies:
            visit(bid)

        # Couplings & independent DOFs
        self.couplings: dict[str, CouplingSpec] = {}
        for c in couplings:
            if c.joint not in self.joints:
                raise ValueError(f"Coupling references unknown joint {c.joint!r}")
            if c.master not in self.joints:
                raise ValueError(f"Coupling references unknown master joint {c.master!r}")
            if c.joint == c.master:
                raise ValueError(f"Coupling cannot couple joint {c.joint!r} to itself")
            self.couplings[c.joint] = c

        # Ensure couplings don't chain ambiguously (resolve to root master)
        for jid, c in list(self.couplings.items()):
            if c.master in self.couplings:
                raise ValueError(f"Chained coupling on {jid!r} -> {c.master!r}; couple directly to root master")

        self.dof_ids: tuple[str, ...] = tuple(jid for jid in self.joints if jid not in self.couplings)
        self.dof_index: dict[str, int] = {jid: i for i, jid in enumerate(self.dof_ids)}

        # Channels
        self.channels: dict[str, ChannelBinding] = {}
        self._ch_frame: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for cb in channels:
            cid = cb.channel.id
            if cid in self.channels:
                raise ValueError(f"Duplicate channel id {cid!r}")
            if cb.host_body not in self.bodies:
                raise ValueError(f"Channel {cid!r} references unknown host body {cb.host_body!r}")
            self.channels[cid] = cb
            self._ch_frame[cid] = (
                np.asarray(cb.origin, dtype=np.float64),
                _unit3(cb.u_axis),
                _unit3(cb.v_axis),
            )

        # Followers
        self.followers: dict[str, FollowerSpec] = {}
        self._follower_pos: dict[str, np.ndarray] = {}
        for f in followers:
            if f.id in self.followers:
                raise ValueError(f"Duplicate follower id {f.id!r}")
            if f.body not in self.bodies:
                raise ValueError(f"Follower {f.id!r} references unknown body {f.body!r}")
            for cid in f.channels:
                if cid not in self.channels:
                    raise ValueError(f"Follower {f.id!r} references unknown channel {cid!r}")
            self.followers[f.id] = f
            self._follower_pos[f.id] = np.asarray(f.local_pos, dtype=np.float64)

        # Precompute ancestor DOFs for each body so we know which constraints depend on which DOFs!
        self._body_dofs: dict[str, frozenset[int]] = {}
        for bid in self._body_order:
            dofs: set[int] = set()
            cur: str | None = bid
            while cur is not None:
                b = self.bodies[cur]
                if b.joint is not None:
                    jid = b.joint.id
                    master = self.couplings[jid].master if jid in self.couplings else jid
                    dofs.add(self.dof_index[master])
                cur = b.parent
            self._body_dofs[bid] = frozenset(dofs)

        # Precompute flat list of (follower, channel_binding, active_dof_set, has_revolute)
        self._checks: list[tuple[FollowerSpec, ChannelBinding, frozenset[int], bool]] = []
        self._checks_by_dof: list[list[int]] = [[] for _ in self.dof_ids]
        for f in self.followers.values():
            f_dofs = self._body_dofs[f.body]
            for cid in f.channels:
                cb = self.channels[cid]
                active = f_dofs | self._body_dofs[cb.host_body]
                has_rev = any(self.joints[self.dof_ids[d]].kind == "revolute" for d in active)
                # Also check coupled joints driven by active DOFs
                for c in self.couplings.values():
                    if self.dof_index[c.master] in active and self.joints[c.joint].kind == "revolute":
                        has_rev = True
                idx = len(self._checks)
                self._checks.append((f, cb, active, has_rev))
                for d in active:
                    self._checks_by_dof[d].append(idx)

    @property
    def ndof(self) -> int:
        return len(self.dof_ids)

    def default_state(self) -> np.ndarray:
        return np.array([self.joints[jid].default for jid in self.dof_ids], dtype=np.float64)

    def state_from_dict(self, mapping: Mapping[str, float]) -> np.ndarray:
        q = self.default_state()
        for k, v in mapping.items():
            if k in self.dof_index:
                q[self.dof_index[k]] = float(v)
            elif k in self.couplings:
                c = self.couplings[k]
                q[self.dof_index[c.master]] = (float(v) - c.offset) / c.scale
            else:
                raise KeyError(f"Unknown joint id {k!r}")
        return q

    def expand_joints(self, q: Sequence[float] | np.ndarray) -> dict[str, float]:
        """Expand independent DOF vector `q` into all joint values (including coupled joints)."""
        out: dict[str, float] = {}
        for i, jid in enumerate(self.dof_ids):
            out[jid] = float(q[i])
        for jid, c in self.couplings.items():
            out[jid] = c.scale * out[c.master] + c.offset
        return out

    def body_poses(self, q: Sequence[float] | np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Compute `(R, t)` world pose for every body at independent DOF state `q`."""
        jvals = self.expand_joints(q)
        poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        eye = np.eye(3, dtype=np.float64)
        for bid in self._body_order:
            b = self.bodies[bid]
            if b.parent is None:
                pR, pt = eye, np.zeros(3, dtype=np.float64)
            else:
                pR, pt = poses[b.parent]

            loc_R = eye
            loc_t = self._body_origin[bid]
            if b.joint is not None:
                j = b.joint
                val = jvals[j.id]
                ax = self._joint_axis[j.id]
                if j.kind == "prismatic":
                    loc_t = loc_t + val * ax
                else:
                    piv = self._joint_point[j.id]
                    loc_R = _rot_axis_angle(ax, val)
                    loc_t = piv + loc_R @ (loc_t - piv)

            poses[bid] = (pR @ loc_R, pt + pR @ loc_t)
        return poses

    def follower_local_uv(
        self,
        poses: Mapping[str, tuple[np.ndarray, np.ndarray]],
        follower: FollowerSpec,
        cb: ChannelBinding,
    ) -> tuple[float, float]:
        fR, ft = poses[follower.body]
        p_world = ft + fR @ self._follower_pos[follower.id]
        hR, ht = poses[cb.host_body]
        p_host = hR.T @ (p_world - ht)
        orig, u_ax, v_ax = self._ch_frame[cb.channel.id]
        rel = p_host - orig
        return float(np.dot(rel, u_ax)), float(np.dot(rel, v_ax))

    def check_state(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        check_indices: Iterable[int] | None = None,
    ) -> StateCheck:
        """Check whether state `q` satisfies all joint limits and follower-channel constraints."""
        jvals = self.expand_joints(q)
        violations: list[Violation] = []
        in_unseen: list[tuple[str, str]] = []

        # Joint limits (both independent and coupled joints!)
        for jid, j in self.joints.items():
            val = jvals[jid]
            if val < j.limits[0] - self.tol:
                violations.append(Violation("", jid, f"{jid}_limit_min", "joint_limit", val - j.limits[0]))
            elif val > j.limits[1] + self.tol:
                violations.append(Violation("", jid, f"{jid}_limit_max", "joint_limit", j.limits[1] - val))

        poses = self.body_poses(q)
        indices = range(len(self._checks)) if check_indices is None else check_indices
        for idx in indices:
            follower, cb, _, _ = self._checks[idx]
            u, v = self.follower_local_uv(poses, follower, cb)
            res = cb.channel.query(u, v, follower.radius, self.tol)
            if res.in_unseen:
                in_unseen.append((follower.id, cb.channel.id))
            if not res.allowed:
                violations.append(
                    Violation(
                        follower_id=follower.id,
                        channel_id=cb.channel.id,
                        wall_name=cb.channel.wall_name,
                        reason=res.reason,
                        clearance=res.clearance,
                        local_pos=(u, v),
                    )
                )

        return StateCheck(len(violations) == 0, tuple(violations), tuple(in_unseen))

    def check_segment(
        self,
        q_a: Sequence[float] | np.ndarray,
        q_b: Sequence[float] | np.ndarray,
        *,
        check_indices: Iterable[int] | None = None,
        max_step_fraction: float = 0.25,
    ) -> SegmentCheck:
        """Continuously verify that the linear path `(1 - t) * q_a + t * q_b` for `t in [0, 1]`
        stays collision-free for every follower and joint limit.

        Uses adaptive sub-stepping bounded by each channel's feature size / follower radius
        so a follower can never tunnel through a thin wall between grid vertices.
        """
        qa = np.asarray(q_a, dtype=np.float64)
        qb = np.asarray(q_b, dtype=np.float64)

        ca = self.check_state(qa, check_indices=check_indices)
        if not ca.allowed:
            return SegmentCheck(False, ca.violations[0], 0.0)
        cb_end = self.check_state(qb, check_indices=check_indices)
        if not cb_end.allowed:
            return SegmentCheck(False, cb_end.violations[0], 1.0)

        dq = qb - qa
        if float(np.max(np.abs(dq))) < 1e-12:
            return SegmentCheck(True)

        # Estimate upper bound on follower travel distance in each relevant channel
        poses_a = self.body_poses(qa)
        poses_b = self.body_poses(qb)
        indices = list(range(len(self._checks)) if check_indices is None else check_indices)

        n_samples = 2
        for idx in indices:
            follower, cb, active, has_rev = self._checks[idx]
            ua, va = self.follower_local_uv(poses_a, follower, cb)
            ub, vb = self.follower_local_uv(poses_b, follower, cb)
            dist = math.hypot(ub - ua, vb - va)
            if has_rev:
                # Account for curved arc chord-to-arc ratio when a revolute joint moves
                max_ang = max(
                    abs(float(dq[d]))
                    for d in active
                    if self.joints[self.dof_ids[d]].kind == "revolute"
                )
                dist = max(dist * 1.5, max_ang * (float(np.linalg.norm(self._follower_pos[follower.id])) + 1e-3))
            step_lim = max_step_fraction * min(
                cb.channel.min_feature_size,
                follower.radius if follower.radius > 0 else cb.channel.min_feature_size,
            )
            step_lim = max(step_lim, 1e-5)
            needed = int(math.ceil(dist / step_lim))
            if needed > n_samples:
                n_samples = needed

        # Check interior points t = k / n_samples (k = 1 .. n_samples - 1)
        for k in range(1, n_samples):
            t = k / n_samples
            qt = qa + t * dq
            chk = self.check_state(qt, check_indices=indices)
            if not chk.allowed:
                return SegmentCheck(False, chk.violations[0], t)

        return SegmentCheck(True)

    def check_trajectory(self, states: Sequence[Sequence[float] | np.ndarray]) -> list[tuple[int, StateCheck]]:
        """Validate a sequence of measured states (e.g. from video tracking).
        Returns a list of `(frame_index, StateCheck)` for every disallowed state.
        """
        blocked: list[tuple[int, StateCheck]] = []
        for i, q in enumerate(states):
            chk = self.check_state(q)
            if not chk.allowed:
                blocked.append((i, chk))
        return blocked
