#!/usr/bin/env python3
"""
Independent Zero-Tolerance Verifier for Official Monash MovingAI MAPF Solutions.

Verifies standard stay-at-target Multi-Agent Path Finding (MAPF) on 4-connected grids:
  1. Exact map parsing (.map, passable cells '.' and 'G').
  2. Exact scenario parsing (.scen, 0-indexed (x, y) starts/goals for first k agents).
  3. Exact 4-neighbor BFS lower bounds (LB_SoC = sum_i h_i(s_i), LB_Makespan = max_i h_i(s_i)).
  4. Exact path validation:
     - Every agent 0..k-1 present once, non-empty path.
     - Exact start pos_i(0) == start_i and exact final goal pos_i(T_i) == goal_i.
     - Every cell in bounds and passable (0 obstacle hits).
     - Every step satisfies |dx| + |dy| <= 1 (4-neighbor move or wait; 0 diagonal/teleport).
     - Stay-at-target semantics: after len(path[i]) - 1, agent i occupies goal_i permanently.
     - Zero vertex collisions across all timesteps t = 0..T_max.
     - Zero edge-swap collisions across all transitions t -> t+1.
  5. Exact Sum-of-Costs (SoC) excluding trailing waits at goal_i (stay-at-target standard):
     c_i = earliest t such that pos_i(t') == goal_i for all t' >= t.
     SoC = sum_i c_i, Makespan = max_i c_i.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PASSABLE_CHARS = {".", "G"}
COORD_RE = re.compile(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)")
AGENT_HEADER_RE = re.compile(r"^\s*Agent\s+(\d+)\s*:(.*)$")


@dataclass(frozen=True)
class GridMap:
    name: str
    width: int
    height: int
    passable: List[bool]  # row-major y * width + x

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_passable(self, x: int, y: int) -> bool:
        return self.in_bounds(x, y) and self.passable[y * self.width + x]


@dataclass(frozen=True)
class AgentTask:
    agent_id: int
    sx: int
    sy: int
    gx: int
    gy: int


def load_map(map_path: Path) -> GridMap:
    lines = map_path.read_text(encoding="utf-8").splitlines()
    height = None
    width = None
    map_start = None
    for idx, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("height"):
            height = int(s.split()[1])
        elif s.startswith("width"):
            width = int(s.split()[1])
        elif s == "map":
            map_start = idx + 1
            break
    if height is None or width is None or map_start is None:
        raise ValueError(f"Malformed MovingAI .map header in {map_path}")
    grid_lines = lines[map_start : map_start + height]
    if len(grid_lines) != height:
        raise ValueError(f"Expected {height} map rows in {map_path}, got {len(grid_lines)}")
    passable = [False] * (width * height)
    for y, row in enumerate(grid_lines):
        if len(row) < width:
            raise ValueError(f"Row {y} in {map_path} shorter than width {width}: {len(row)}")
        base = y * width
        for x in range(width):
            passable[base + x] = row[x] in PASSABLE_CHARS
    return GridMap(name=map_path.stem, width=width, height=height, passable=passable)


def load_scen(scen_path: Path, k: int) -> List[AgentTask]:
    lines = scen_path.read_text(encoding="utf-8").splitlines()
    tasks: List[AgentTask] = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("version"):
            continue
        parts = s.split()
        if len(parts) < 8:
            raise ValueError(f"Malformed .scen row in {scen_path}: {raw!r}")
        sx = int(parts[4])
        sy = int(parts[5])
        gx = int(parts[6])
        gy = int(parts[7])
        tasks.append(AgentTask(agent_id=len(tasks), sx=sx, sy=sy, gx=gx, gy=gy))
        if len(tasks) >= k:
            break
    if len(tasks) < k:
        raise ValueError(f"Scenario {scen_path} has only {len(tasks)} agents, requested k={k}")
    return tasks


def bfs_shortest_distance(gmap: GridMap, sx: int, sy: int, gx: int, gy: int) -> int:
    if not gmap.is_passable(sx, sy) or not gmap.is_passable(gx, gy):
        return -1
    if sx == gx and sy == gy:
        return 0
    w, h = gmap.width, gmap.height
    start = sy * w + sx
    goal = gy * w + gx
    dist = [-1] * (w * h)
    dist[start] = 0
    q = collections.deque([start])
    passable = gmap.passable
    while q:
        u = q.popleft()
        du = dist[u] + 1
        ux = u % w
        uy = u // w
        if ux > 0:
            v = u - 1
            if passable[v] and dist[v] == -1:
                if v == goal:
                    return du
                dist[v] = du
                q.append(v)
        if ux + 1 < w:
            v = u + 1
            if passable[v] and dist[v] == -1:
                if v == goal:
                    return du
                dist[v] = du
                q.append(v)
        if uy > 0:
            v = u - w
            if passable[v] and dist[v] == -1:
                if v == goal:
                    return du
                dist[v] = du
                q.append(v)
        if uy + 1 < h:
            v = u + w
            if passable[v] and dist[v] == -1:
                if v == goal:
                    return du
                dist[v] = du
                q.append(v)
    return -1


def compute_lower_bounds(gmap: GridMap, tasks: List[AgentTask]) -> Tuple[int, int, List[int]]:
    dists: List[int] = []
    for t in tasks:
        d = bfs_shortest_distance(gmap, t.sx, t.sy, t.gx, t.gy)
        if d < 0:
            raise ValueError(f"Agent {t.agent_id} goal unreachable from start on {gmap.name}")
        dists.append(d)
    return sum(dists), (max(dists) if dists else 0), dists


def parse_paths_text(text: str) -> Dict[int, List[Tuple[int, int]]]:
    paths: Dict[int, List[Tuple[int, int]]] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = AGENT_HEADER_RE.match(s)
        if not m:
            raise ValueError(f"Malformed path line {line_no}: {raw[:80]!r}")
        aid = int(m.group(1))
        if aid in paths:
            raise ValueError(f"Duplicate agent {aid} in paths file at line {line_no}")
        body = m.group(2)
        coords = [(int(x), int(y)) for x, y in COORD_RE.findall(body)]
        if not coords:
            raise ValueError(f"Agent {aid} has empty trajectory at line {line_no}")
        paths[aid] = coords
    return paths


def parse_paths_file(paths_path: Path) -> Dict[int, List[Tuple[int, int]]]:
    return parse_paths_text(paths_path.read_text(encoding="utf-8"))


def compute_agent_cost(path: List[Tuple[int, int]], goal: Tuple[int, int]) -> int:
    """Earliest timestep t such that path[t'] == goal for all t' >= t."""
    if not path or path[-1] != goal:
        raise ValueError("Path does not terminate at goal")
    idx = len(path) - 1
    while idx > 0 and path[idx - 1] == goal:
        idx -= 1
    return idx


def verify_solution(
    gmap: GridMap,
    tasks: List[AgentTask],
    paths: Dict[int, List[Tuple[int, int]]],
    claimed_soc: Optional[int] = None,
    claimed_makespan: Optional[int] = None,
    compute_lb: bool = True,
) -> Dict[str, object]:
    k = len(tasks)
    errors: List[str] = []

    if len(paths) != k:
        errors.append(f"Agent count mismatch: expected {k}, got {len(paths)}")

    starts_seen = set()
    goals_seen = set()
    for t in tasks:
        if not gmap.is_passable(t.sx, t.sy):
            errors.append(f"Agent {t.agent_id} start ({t.sx},{t.sy}) is not passable")
        if not gmap.is_passable(t.gx, t.gy):
            errors.append(f"Agent {t.agent_id} goal ({t.gx},{t.gy}) is not passable")
        if (t.sx, t.sy) in starts_seen:
            errors.append(f"Duplicate start ({t.sx},{t.sy}) for agent {t.agent_id}")
        starts_seen.add((t.sx, t.sy))
        if (t.gx, t.gy) in goals_seen:
            errors.append(f"Duplicate goal ({t.gx},{t.gy}) for agent {t.agent_id}")
        goals_seen.add((t.gx, t.gy))

    if errors:
        return {"valid": False, "errors": errors}

    ordered_paths: List[List[Tuple[int, int]]] = []
    agent_costs: List[int] = []
    t_max = 0

    for t in tasks:
        if t.agent_id not in paths:
            errors.append(f"Missing trajectory for agent {t.agent_id}")
            continue
        p = paths[t.agent_id]
        if not p:
            errors.append(f"Empty trajectory for agent {t.agent_id}")
            continue
        if p[0] != (t.sx, t.sy):
            errors.append(f"Agent {t.agent_id} start mismatch: path[0]={p[0]} != {(t.sx, t.sy)}")
        if p[-1] != (t.gx, t.gy):
            errors.append(f"Agent {t.agent_id} goal mismatch: path[-1]={p[-1]} != {(t.gx, t.gy)}")
        for step, (x, y) in enumerate(p):
            if not gmap.in_bounds(x, y):
                errors.append(f"Agent {t.agent_id} out of bounds at t={step}: ({x},{y})")
                break
            if not gmap.is_passable(x, y):
                errors.append(f"Agent {t.agent_id} obstacle hit at t={step}: ({x},{y})")
                break
            if step > 0:
                px, py = p[step - 1]
                if abs(x - px) + abs(y - py) > 1:
                    errors.append(
                        f"Agent {t.agent_id} invalid move at t={step-1}->{step}: ({px},{py})->({x},{y})"
                    )
                    break
        ordered_paths.append(p)
        if len(p) - 1 > t_max:
            t_max = len(p) - 1
        if p[-1] == (t.gx, t.gy):
            agent_costs.append(compute_agent_cost(p, (t.gx, t.gy)))

    if errors:
        return {"valid": False, "errors": errors}

    # Check vertex and edge-swap collisions over t = 0..t_max with stay-at-target semantics
    vertex_collisions = 0
    edge_collisions = 0
    prev_pos = [p[0] for p in ordered_paths]

    # t = 0 vertex check
    occ0: Dict[Tuple[int, int], int] = {}
    for i, pos in enumerate(prev_pos):
        if pos in occ0:
            vertex_collisions += 1
            errors.append(f"Vertex collision at t=0 cell {pos} between agents {occ0[pos]} and {i}")
            break
        occ0[pos] = i

    if not errors:
        for step in range(1, t_max + 1):
            curr_pos: List[Tuple[int, int]] = []
            occ: Dict[Tuple[int, int], int] = {}
            moves: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
            for i, p in enumerate(ordered_paths):
                pos = p[step] if step < len(p) else p[-1]
                curr_pos.append(pos)
                if pos in occ:
                    vertex_collisions += 1
                    errors.append(
                        f"Vertex collision at t={step} cell {pos} between agents {occ[pos]} and {i}"
                    )
                    break
                occ[pos] = i
                u = prev_pos[i]
                if u != pos:
                    rev = (pos, u)
                    if rev in moves:
                        edge_collisions += 1
                        errors.append(
                            f"Edge-swap collision at t={step-1}->{step} edge {u}<->{pos} "
                            f"between agents {moves[rev]} and {i}"
                        )
                        break
                    moves[(u, pos)] = i
            if errors:
                break
            prev_pos = curr_pos

    soc = sum(agent_costs)
    makespan = max(agent_costs) if agent_costs else 0

    lb_soc = None
    lb_makespan = None
    if compute_lb and not errors:
        lb_soc, lb_makespan, dists = compute_lower_bounds(gmap, tasks)
        for i, (c_i, d_i) in enumerate(zip(agent_costs, dists)):
            if c_i < d_i:
                errors.append(f"Agent {i} cost {c_i} < exact BFS shortest path {d_i}")
                break
        if soc < lb_soc:
            errors.append(f"SoC {soc} < exact LB_SoC {lb_soc}")
        if makespan < lb_makespan:
            errors.append(f"Makespan {makespan} < exact LB_Makespan {lb_makespan}")

    if claimed_soc is not None and soc != claimed_soc:
        errors.append(f"Claimed SoC {claimed_soc} != exact verified SoC {soc}")
    if claimed_makespan is not None and makespan != claimed_makespan:
        errors.append(f"Claimed Makespan {claimed_makespan} != exact verified Makespan {makespan}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "agents": k,
        "soc": soc,
        "makespan": makespan,
        "lb_soc": lb_soc,
        "lb_makespan": lb_makespan,
        "delay": (soc - lb_soc) if lb_soc is not None else None,
        "soc_ratio": round(soc / lb_soc, 6) if (lb_soc and lb_soc > 0) else None,
        "vertex_collisions": vertex_collisions,
        "edge_collisions": edge_collisions,
        "t_max": t_max,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent zero-tolerance MovingAI MAPF verifier.")
    ap.add_argument("--map", required=True, type=Path)
    ap.add_argument("--scen", required=True, type=Path)
    ap.add_argument("--agents", required=True, type=int)
    ap.add_argument("--paths", required=True, type=Path)
    ap.add_argument("--claimed-soc", type=int, default=None)
    ap.add_argument("--claimed-makespan", type=int, default=None)
    ap.add_argument("--no-lb", action="store_true")
    args = ap.parse_args()

    gmap = load_map(args.map)
    tasks = load_scen(args.scen, args.agents)
    paths = parse_paths_file(args.paths)
    res = verify_solution(
        gmap,
        tasks,
        paths,
        claimed_soc=args.claimed_soc,
        claimed_makespan=args.claimed_makespan,
        compute_lb=not args.no_lb,
    )
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
