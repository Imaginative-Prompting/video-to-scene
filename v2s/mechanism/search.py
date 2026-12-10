"""Grid-based continuous-checked state-space search over a Mechanism's independent DOFs."""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import itertools
import math
from typing import Callable, Mapping, Sequence

import numpy as np

from .model import Mechanism, StateCheck


@dataclass
class SearchResult:
    found: bool
    path: list[np.ndarray]
    path_length: float
    reachable_count: int
    reachable_states: np.ndarray  # shape (M, D)
    dof_ids: tuple[str, ...]
    dof_bounds_reached: dict[str, tuple[float, float]]
    grid_shape: tuple[int, ...]
    total_grid_states: int
    start_check: StateCheck
    goal_check: StateCheck | None = None
    visited_unseen: bool = False


class StateSpaceSearch:
    """Deterministic shortest-path and reachable-set search over a Mechanism's DOF grid.

    Every grid edge between neighboring states is verified continuously via
    `mechanism.check_segment`, so followers can never tunnel through walls thinner than
    the grid step.
    """

    def __init__(
        self,
        mechanism: Mechanism,
        resolution: float | Mapping[str, float],
        *,
        connectivity: str = "orthogonal",
    ) -> None:
        if connectivity not in ("orthogonal", "diagonal"):
            raise ValueError("connectivity must be 'orthogonal' or 'diagonal'")
        self.mechanism = mechanism
        self.connectivity = connectivity

        # Build exact 1D grid coordinates per independent DOF
        self.grid_axes: list[np.ndarray] = []
        self.resolutions: list[float] = []
        for jid in mechanism.dof_ids:
            j = mechanism.joints[jid]
            res = float(resolution[jid]) if isinstance(resolution, Mapping) else float(resolution)
            if res <= 0:
                raise ValueError(f"Resolution for DOF {jid!r} must be > 0")
            lo, hi = j.limits
            span = hi - lo
            if span <= 1e-12:
                axis = np.array([lo], dtype=np.float64)
            else:
                n_steps = max(1, int(round(span / res)))
                axis = np.linspace(lo, hi, n_steps + 1, dtype=np.float64)
            self.grid_axes.append(axis)
            self.resolutions.append(res)

        self.grid_shape: tuple[int, ...] = tuple(len(ax) for ax in self.grid_axes)
        total = 1
        for n in self.grid_shape:
            total *= n
        self.total_grid_states = total

        # Precompute neighbor offsets and step lengths
        nd = mechanism.ndof
        self._offsets: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        if connectivity == "orthogonal":
            for d in range(nd):
                if self.grid_shape[d] <= 1:
                    continue
                for sgn in (-1, 1):
                    off = [0] * nd
                    off[d] = sgn
                    self._offsets.append((tuple(off), (d,)))
        else:
            ranges = [(-1, 0, 1) if self.grid_shape[d] > 1 else (0,) for d in range(nd)]
            for off in itertools.product(*ranges):
                if all(o == 0 for o in off):
                    continue
                changed = tuple(d for d, o in enumerate(off) if o != 0)
                self._offsets.append((off, changed))

    def coords_of(self, idx: tuple[int, ...]) -> np.ndarray:
        return np.array([self.grid_axes[d][idx[d]] for d in range(self.mechanism.ndof)], dtype=np.float64)

    def nearest_index(self, q: Sequence[float] | np.ndarray) -> tuple[int, ...]:
        out: list[int] = []
        for d, ax in enumerate(self.grid_axes):
            i = int(np.argmin(np.abs(ax - float(q[d]))))
            out.append(i)
        return tuple(out)

    def _find_connecting_grid_node(self, q: np.ndarray) -> tuple[int, ...] | None:
        """Snap continuous state `q` to the nearest grid vertex that is continuously connected to `q`."""
        base = self.nearest_index(q)
        qb = self.coords_of(base)
        if self.mechanism.check_segment(q, qb).allowed:
            return base
        # Check immediate surrounding grid corners in case nearest vertex falls across a boundary
        nd = self.mechanism.ndof
        candidates: list[tuple[float, tuple[int, ...]]] = []
        ranges = [
            [i for i in (base[d] - 1, base[d], base[d] + 1) if 0 <= i < self.grid_shape[d]]
            for d in range(nd)
        ]
        for idx in itertools.product(*ranges):
            if idx == base:
                continue
            qi = self.coords_of(idx)
            candidates.append((float(np.linalg.norm(qi - q)), idx))
        candidates.sort(key=lambda x: x[0])
        for _, idx in candidates:
            if self.mechanism.check_segment(q, self.coords_of(idx)).allowed:
                return idx
        return None

    def search(
        self,
        start: Sequence[float] | np.ndarray,
        *,
        goal: Sequence[float] | np.ndarray | None = None,
        goal_fn: Callable[[np.ndarray], bool] | None = None,
        explore_all: bool = False,
        max_states: int = 500_000,
    ) -> SearchResult:
        """Run Dijkstra / A* over the state-space grid from `start`.

        - If `goal` or `goal_fn` is given and `explore_all=False`, stops as soon as the shortest
          path to the goal is proven (exact optimal path by Euclidean joint-space distance).
        - If `goal is None and goal_fn is None` (or `explore_all=True`), explores the entire
          reachable connected component from `start` (up to `max_states`).
        """
        q_start = np.asarray(start, dtype=np.float64)
        start_check = self.mechanism.check_state(q_start)
        goal_arr = np.asarray(goal, dtype=np.float64) if goal is not None else None
        goal_check = self.mechanism.check_state(goal_arr) if goal_arr is not None else None

        empty_bounds = {jid: (float(q_start[i]), float(q_start[i])) for i, jid in enumerate(self.mechanism.dof_ids)}
        if not start_check.allowed:
            return SearchResult(
                found=False,
                path=[],
                path_length=float("inf"),
                reachable_count=0,
                reachable_states=np.zeros((0, self.mechanism.ndof), dtype=np.float64),
                dof_ids=self.mechanism.dof_ids,
                dof_bounds_reached=empty_bounds,
                grid_shape=self.grid_shape,
                total_grid_states=self.total_grid_states,
                start_check=start_check,
                goal_check=goal_check,
            )

        # Direct straight-line check if goal is specified
        if goal_arr is not None and not explore_all and goal_check is not None and goal_check.allowed:
            if self.mechanism.check_segment(q_start, goal_arr).allowed and float(np.linalg.norm(goal_arr - q_start)) <= min(self.resolutions) * 0.5:
                path = [q_start.copy()] if np.allclose(q_start, goal_arr) else [q_start.copy(), goal_arr.copy()]
                dist = float(np.linalg.norm(goal_arr - q_start))
                arr = np.vstack(path)
                bounds = {jid: (float(np.min(arr[:, i])), float(np.max(arr[:, i]))) for i, jid in enumerate(self.mechanism.dof_ids)}
                return SearchResult(
                    found=True,
                    path=path,
                    path_length=dist,
                    reachable_count=len(path),
                    reachable_states=arr,
                    dof_ids=self.mechanism.dof_ids,
                    dof_bounds_reached=bounds,
                    grid_shape=self.grid_shape,
                    total_grid_states=self.total_grid_states,
                    start_check=start_check,
                    goal_check=goal_check,
                )

        start_idx = self._find_connecting_grid_node(q_start)
        if start_idx is None:
            return SearchResult(
                found=False,
                path=[],
                path_length=float("inf"),
                reachable_count=1,
                reachable_states=q_start.reshape(1, -1),
                dof_ids=self.mechanism.dof_ids,
                dof_bounds_reached=empty_bounds,
                grid_shape=self.grid_shape,
                total_grid_states=self.total_grid_states,
                start_check=start_check,
                goal_check=goal_check,
            )

        goal_idx: tuple[int, ...] | None = None
        if goal_arr is not None:
            if goal_check is not None and goal_check.allowed:
                goal_idx = self._find_connecting_grid_node(goal_arr)
            # If goal itself is blocked and we aren't asked to explore_all, we can still report immediately
            if (goal_check is not None and not goal_check.allowed) and not explore_all:
                return SearchResult(
                    found=False,
                    path=[],
                    path_length=float("inf"),
                    reachable_count=0,
                    reachable_states=np.zeros((0, self.mechanism.ndof), dtype=np.float64),
                    dof_ids=self.mechanism.dof_ids,
                    dof_bounds_reached=empty_bounds,
                    grid_shape=self.grid_shape,
                    total_grid_states=self.total_grid_states,
                    start_check=start_check,
                    goal_check=goal_check,
                )

        use_heuristic = (goal_arr is not None) and (not explore_all) and (goal_idx is not None)
        goal_coords = self.coords_of(goal_idx) if goal_idx is not None else None

        def h_fn(q_cur: np.ndarray) -> float:
            if not use_heuristic or goal_coords is None:
                return 0.0
            return float(np.linalg.norm(goal_coords - q_cur))

        # Precompute check-index subsets per changed-DOF tuple to avoid redundant checks
        checks_cache: dict[tuple[int, ...], tuple[int, ...]] = {}
        for _, changed in self._offsets:
            if changed not in checks_cache:
                cset: set[int] = set()
                for d in changed:
                    cset.update(self.mechanism._checks_by_dof[d])
                checks_cache[changed] = tuple(sorted(cset))

        node_valid_cache: dict[tuple[int, ...], bool] = {start_idx: True}
        g_score: dict[tuple[int, ...], float] = {start_idx: 0.0}
        parent: dict[tuple[int, ...], tuple[int, ...] | None] = {start_idx: None}
        closed: set[tuple[int, ...]] = set()
        reachable_list: list[np.ndarray] = []
        visited_unseen = bool(start_check.in_unseen)

        q0 = self.coords_of(start_idx)
        # Priority queue entries: (f_score, g_score, idx)
        pq: list[tuple[float, float, tuple[int, ...]]] = [(h_fn(q0), 0.0, start_idx)]

        best_goal_idx: tuple[int, ...] | None = None
        best_goal_dist = float("inf")
        nd = self.mechanism.ndof
        shape = self.grid_shape

        while pq and len(closed) < max_states:
            _, cur_g, idx = heapq.heappop(pq)
            if idx in closed:
                continue
            closed.add(idx)
            q_cur = self.coords_of(idx)
            reachable_list.append(q_cur)

            # Check goal hit
            is_goal = False
            if goal_idx is not None and idx == goal_idx:
                is_goal = True
            elif goal_fn is not None and goal_fn(q_cur):
                is_goal = True

            if is_goal and cur_g < best_goal_dist:
                best_goal_idx = idx
                best_goal_dist = cur_g
                if not explore_all:
                    break

            for off, changed in self._offsets:
                nxt_list = [idx[d] + off[d] for d in range(nd)]
                in_bounds = True
                for d in changed:
                    if nxt_list[d] < 0 or nxt_list[d] >= shape[d]:
                        in_bounds = False
                        break
                if not in_bounds:
                    continue
                nxt = tuple(nxt_list)
                if nxt in closed:
                    continue

                q_nxt = self.coords_of(nxt)
                c_indices = checks_cache[changed]

                # Fast vertex check cached
                ok_v = node_valid_cache.get(nxt)
                if ok_v is None:
                    chk = self.mechanism.check_state(q_nxt, check_indices=c_indices)
                    ok_v = chk.allowed
                    node_valid_cache[nxt] = ok_v
                    if ok_v and chk.in_unseen:
                        visited_unseen = True
                if not ok_v:
                    continue

                # Step cost
                step_cost = float(np.linalg.norm(q_nxt - q_cur))
                cand_g = cur_g + step_cost
                if cand_g >= g_score.get(nxt, float("inf")) - 1e-12:
                    continue

                # Continuous segment check (prevents tunneling through thin walls!)
                if not self.mechanism.check_segment(q_cur, q_nxt, check_indices=c_indices).allowed:
                    continue

                g_score[nxt] = cand_g
                parent[nxt] = idx
                heapq.heappush(pq, (cand_g + h_fn(q_nxt), cand_g, nxt))

        # Assemble reachable array and bounds
        reach_arr = np.vstack(reachable_list) if reachable_list else np.zeros((0, nd), dtype=np.float64)
        bounds = {
            jid: (float(np.min(reach_arr[:, i])), float(np.max(reach_arr[:, i])))
            if len(reach_arr) > 0
            else (float(q_start[i]), float(q_start[i]))
            for i, jid in enumerate(self.mechanism.dof_ids)
        }

        if best_goal_idx is None:
            return SearchResult(
                found=False,
                path=[],
                path_length=float("inf"),
                reachable_count=len(reach_arr),
                reachable_states=reach_arr,
                dof_ids=self.mechanism.dof_ids,
                dof_bounds_reached=bounds,
                grid_shape=self.grid_shape,
                total_grid_states=self.total_grid_states,
                start_check=start_check,
                goal_check=goal_check,
                visited_unseen=visited_unseen,
            )

        # Reconstruct path
        grid_path: list[np.ndarray] = []
        cur: tuple[int, ...] | None = best_goal_idx
        while cur is not None:
            grid_path.append(self.coords_of(cur))
            cur = parent[cur]
        grid_path.reverse()

        # Prepend exact start and append exact goal if they differ from grid vertices,
        # avoiding redundant overshoot/backtrack when the adjacent grid vertex connects directly.
        full_path: list[np.ndarray] = list(grid_path)
        if float(np.linalg.norm(q_start - full_path[0])) > 1e-12:
            if len(full_path) >= 2 and self.mechanism.check_segment(q_start, full_path[1]).allowed:
                full_path[0] = q_start.copy()
            else:
                full_path.insert(0, q_start.copy())
        if goal_arr is not None and float(np.linalg.norm(goal_arr - full_path[-1])) > 1e-12:
            if len(full_path) >= 2 and self.mechanism.check_segment(full_path[-2], goal_arr).allowed:
                full_path[-1] = goal_arr.copy()
            else:
                full_path.append(goal_arr.copy())

        total_len = sum(float(np.linalg.norm(full_path[i + 1] - full_path[i])) for i in range(len(full_path) - 1))

        return SearchResult(
            found=True,
            path=full_path,
            path_length=total_len,
            reachable_count=len(reach_arr),
            reachable_states=reach_arr,
            dof_ids=self.mechanism.dof_ids,
            dof_bounds_reached=bounds,
            grid_shape=self.grid_shape,
            total_grid_states=self.total_grid_states,
            start_check=start_check,
            goal_check=goal_check,
            visited_unseen=visited_unseen,
        )

    def simplify_path(self, path: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Compress consecutive collinear/line-of-sight segments while verifying every
        shortcut continuously via `mechanism.check_segment`.
        """
        if len(path) <= 2:
            return [np.asarray(p, dtype=np.float64) for p in path]
        pts = [np.asarray(p, dtype=np.float64) for p in path]
        out = [pts[0]]
        i = 0
        while i < len(pts) - 1:
            # Find farthest j > i reachable via continuous straight segment
            best = i + 1
            for j in range(len(pts) - 1, i + 1, -1):
                if self.mechanism.check_segment(pts[i], pts[j]).allowed:
                    best = j
                    break
            out.append(pts[best])
            i = best
        return out
