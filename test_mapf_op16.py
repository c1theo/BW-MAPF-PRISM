#!/usr/bin/env python3
"""
Hostile OP-16 Independent Verification Suite for BW-MAPF-PRISM
(Official Monash MovingAI MAPF Benchmarks).
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
from scipy.stats import wilcoxon

from verify_mapf import (
    AgentTask,
    GridMap,
    compute_agent_cost,
    compute_lower_bounds,
    load_map,
    load_scen,
    parse_paths_file,
    verify_solution,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MAPS_DIR = DATA_DIR / "maps"
SCEN_DIR = DATA_DIR / "scen" / "scen-random"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"
EXE = ROOT / ("bw_mapf_prism.exe" if (ROOT / "bw_mapf_prism.exe").exists() else "bw_mapf_prism")

OFFICIAL_MAPS = {
    "warehouse-10-20-10-2-1": (161, 63),
    "warehouse-20-40-10-2-1": (321, 123),
    "random-32-32-20": (32, 32),
    "random-64-64-20": (64, 64),
    "room-64-64-8": (64, 64),
    "den520d": (256, 257),
    "Berlin_1_256": (256, 256),
    "maze-128-128-10": (128, 128),
}


def _make_toy_grid() -> GridMap:
    # 5x3 grid with an obstacle at (2, 1)
    # Row 0: . . . . .
    # Row 1: . . @ . .
    # Row 2: . . . . .
    rows = [".....", "..@..", "....."]
    passable = [c == "." for r in rows for c in r]
    return GridMap(name="toy", width=5, height=3, passable=passable)


def test_01_official_maps_and_scens_integrity() -> None:
    for m, (ew, eh) in OFFICIAL_MAPS.items():
        mp = MAPS_DIR / f"{m}.map"
        assert mp.exists(), f"Missing official map {mp}"
        gmap = load_map(mp)
        assert (gmap.width, gmap.height) == (ew, eh), f"Dimension mismatch on {m}"
        for sid in range(1, 6):
            sp = SCEN_DIR / f"{m}-random-{sid}.scen"
            assert sp.exists(), f"Missing official scenario {sp}"
            tasks = load_scen(sp, 50)
            assert len(tasks) == 50
            starts = {(t.sx, t.sy) for t in tasks}
            goals = {(t.gx, t.gy) for t in tasks}
            assert len(starts) == 50 and len(goals) == 50
            for t in tasks:
                assert gmap.is_passable(t.sx, t.sy)
                assert gmap.is_passable(t.gx, t.gy)


def test_02_hostile_negative_controls_and_soc_semantics() -> None:
    gmap = _make_toy_grid()
    tasks = [
        AgentTask(0, 0, 0, 3, 0),
        AgentTask(1, 3, 0, 0, 0),
    ]
    # Valid baseline where Agent 1 routes around row 2 while Agent 0 goes along row 0
    valid_paths = {
        0: [(0, 0), (1, 0), (2, 0), (3, 0)],
        1: [(3, 0), (3, 1), (3, 2), (2, 2), (1, 2), (0, 2), (0, 1), (0, 0)],
    }
    res = verify_solution(gmap, tasks, valid_paths, claimed_soc=10, claimed_makespan=7)
    assert res["valid"], f"Baseline valid plan failed: {res['errors']}"
    assert res["soc"] == 10 and res["makespan"] == 7 and res["lb_soc"] == 6

    # Trailing wait at goal does NOT inflate SoC; leaving goal and returning DOES count
    assert compute_agent_cost([(0, 0), (1, 0), (1, 0), (1, 0)], (1, 0)) == 1
    assert compute_agent_cost([(0, 0), (1, 0), (0, 0), (1, 0), (1, 0)], (1, 0)) == 3

    # NC1: Vertex collision at t=1
    nc1 = {0: [(0, 0), (1, 0), (2, 0), (3, 0)], 1: [(3, 0), (1, 0), (0, 0)]}
    assert not verify_solution(gmap, tasks, nc1)["valid"]

    # NC2: Edge-swap collision (0,0)<->(1,0) at t=0->1
    t_swap = [AgentTask(0, 0, 0, 1, 0), AgentTask(1, 1, 0, 0, 0)]
    nc2 = {0: [(0, 0), (1, 0)], 1: [(1, 0), (0, 0)]}
    r2 = verify_solution(gmap, t_swap, nc2)
    assert not r2["valid"] and r2["edge_collisions"] == 1

    # NC3: Stay-at-target late vertex collision (agent 1 passes through agent 0's goal AFTER agent 0 finished)
    t_stay = [AgentTask(0, 0, 0, 1, 0), AgentTask(1, 3, 0, 0, 0)]
    nc3 = {
        0: [(0, 0), (1, 0)],  # finishes at t=1, stays at (1,0) forever!
        1: [(3, 0), (2, 0), (1, 0), (0, 0)],  # hits (1,0) at t=2 -> MUST FAIL!
    }
    r3 = verify_solution(gmap, t_stay, nc3)
    assert not r3["valid"] and r3["vertex_collisions"] == 1

    # NC4: Diagonal move
    nc4 = {0: [(0, 0), (1, 1), (2, 0), (3, 0)], 1: valid_paths[1]}
    assert not verify_solution(gmap, tasks, nc4)["valid"]

    # NC5: Teleport move
    nc5 = {0: [(0, 0), (3, 0)], 1: valid_paths[1]}
    assert not verify_solution(gmap, tasks, nc5)["valid"]

    # NC6: Obstacle hit at (2, 1)
    nc6 = {0: [(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 0)], 1: valid_paths[1]}
    assert not verify_solution(gmap, tasks, nc6)["valid"]

    # NC7: Out of bounds
    nc7 = {0: [(0, 0), (0, -1), (0, 0), (1, 0), (2, 0), (3, 0)], 1: valid_paths[1]}
    assert not verify_solution(gmap, tasks, nc7)["valid"]

    # NC8: Wrong start cell
    nc8 = {0: [(1, 0), (2, 0), (3, 0)], 1: valid_paths[1]}
    assert not verify_solution(gmap, tasks, nc8)["valid"]

    # NC9: Wrong goal cell (stops early)
    nc9 = {0: [(0, 0), (1, 0), (2, 0)], 1: valid_paths[1]}
    assert not verify_solution(gmap, tasks, nc9)["valid"]

    # NC10: Claimed SoC off-by-1 drift
    r10 = verify_solution(gmap, tasks, valid_paths, claimed_soc=9, claimed_makespan=7)
    assert not r10["valid"]


def test_03_live_cpp_all_4_modes_roundtrip(tmp_path: Path) -> None:
    assert EXE.exists(), f"Compiled solver binary missing: {EXE}"
    mp = MAPS_DIR / "random-32-32-20.map"
    sp = SCEN_DIR / "random-32-32-20-random-1.scen"
    gmap = load_map(mp)
    tasks = load_scen(sp, 60)
    lb_soc, lb_mk, _ = compute_lower_bounds(gmap, tasks)

    socs: Dict[str, int] = {}
    for mode in ["pibt", "lacam", "lns_random", "bw_mapf_prism"]:
        out_p = tmp_path / f"rt_{mode}.paths"
        cmd = [
            str(EXE),
            "--map", str(mp),
            "--scen", str(sp),
            "--agents", "60",
            "--mode", mode,
            "--time", "1.0",
            "--threads", "1",
            "--seed", "42",
            "--out-paths", str(out_p),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        d = json.loads(proc.stdout.strip())
        assert d["solved"], f"Mode {mode} failed to solve easy 60-agent roundtrip"
        assert d["lb_soc"] == lb_soc and d["lb_makespan"] == lb_mk
        v = verify_solution(
            gmap, tasks, parse_paths_file(out_p),
            claimed_soc=d["soc"], claimed_makespan=d["makespan"], compute_lb=True,
        )
        assert v["valid"], f"Roundtrip verification failed for {mode}: {v['errors']}"
        socs[mode] = int(d["soc"])
    assert socs["bw_mapf_prism"] <= socs["pibt"]
    assert socs["bw_mapf_prism"] <= socs["lacam"]


def test_04_saved_disk_certificates_zero_drift() -> None:
    summary_path = RESULTS_DIR / "mapf_prism_summary.json"
    assert summary_path.exists(), "Missing results/mapf_prism_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    cert_files = sorted(CERTS_DIR.glob("*.paths"))
    assert len(cert_files) >= 24, f"Expected >=24 saved .paths certificates, found {len(cert_files)}"

    # Build lookup from raw records
    raw_records = []
    for fn in ["ablation_all.json", "dense_all.json"]:
        p = RESULTS_DIR / fn
        assert p.exists(), f"Missing {p}"
        raw_records.extend(json.loads(p.read_text(encoding="utf-8"))["records"])
    by_cert = {r["cert_file"]: r for r in raw_records if r.get("cert_file")}

    verified_count = 0
    for cf in cert_files:
        assert cf.name in by_cert, f"Unindexed cert file on disk: {cf.name}"
        rec = by_cert[cf.name]
        mp = MAPS_DIR / f"{rec['map']}.map"
        sp = SCEN_DIR / f"{rec['map']}-random-{rec['scen_id']}.scen"
        gmap = load_map(mp)
        tasks = load_scen(sp, int(rec["agents"]))
        v = verify_solution(
            gmap,
            tasks,
            parse_paths_file(cf),
            claimed_soc=int(rec["soc"]),
            claimed_makespan=int(rec["makespan"]),
            compute_lb=True,
        )
        assert v["valid"], f"Disk cert {cf.name} failed verification: {v['errors']}"
        assert v["lb_soc"] == int(rec["lb_soc"])
        verified_count += 1

    assert verified_count == len(cert_files)
    assert summary["certs_verified_on_disk"] == verified_count


def test_05_summary_statistics_exact_replay() -> None:
    summary = json.loads((RESULTS_DIR / "mapf_prism_summary.json").read_text(encoding="utf-8"))
    abl = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))["records"]
    assert len(abl) == 480, f"Expected 480 ablation runs, got {len(abl)}"

    # Replay paired Wilcoxon bw_mapf_prism vs lns_random on all mutually solved instances
    by_key: Dict[Tuple[str, int, int, str], dict] = {
        (r["map"], int(r["agents"]), int(r["scen_id"]), r["mode"]): r for r in abl
    }
    inst_keys = sorted({(r["map"], int(r["agents"]), int(r["scen_id"])) for r in abl})
    assert len(inst_keys) == 120

    diffs = []
    wins = ties = losses = 0
    for k in inst_keys:
        rp = by_key[(*k, "bw_mapf_prism")]
        rl = by_key[(*k, "lns_random")]
        if rp["solved"] and rl["solved"]:
            d = int(rl["soc"]) - int(rp["soc"])
            diffs.append(d)
            if d > 0:
                wins += 1
            elif d == 0:
                ties += 1
            else:
                losses += 1
    assert summary["ablation_paired"]["bw_vs_lns_random"]["wins"] == wins
    assert summary["ablation_paired"]["bw_vs_lns_random"]["ties"] == ties
    assert summary["ablation_paired"]["bw_vs_lns_random"]["losses"] == losses
    nonzero = [x for x in diffs if x != 0]
    if nonzero:
        stat = wilcoxon(nonzero, alternative="two-sided")
        assert abs(float(stat.pvalue) - float(summary["ablation_paired"]["bw_vs_lns_random"]["wilcoxon_p"])) < 1e-12


def test_06_zero_em_dash_and_zero_leak_hygiene() -> None:
    forbidden = [
        "op" + "al",
        "per" + "sa",
        "tally" + "up",
        "reserved" + "up",
        "bespok" + "ey",
        "fb " + "holdings",
        "si-" + "foundry",
        "red" + "team",
    ]
    checked = 0
    for ext in ("*.cpp", "*.py", "*.md", "*.json"):
        for p in ROOT.rglob(ext):
            if p.name == Path(__file__).name:
                continue
            if "data" in p.parts:
                continue
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {p}"
            low = txt.lower()
            for term in forbidden:
                if term == "op" + "al":
                    # Avoid false positives on substrings if any
                    assert not re.search(r"\b" + re.escape(term) + r"\b", low), f"Leak {term!r} in {p}"
                else:
                    assert term not in low, f"Leak {term!r} in {p}"
            checked += 1
    assert checked >= 6

    report = ROOT / "BW_MAPF_PRISM_REPORT.md"
    dash = RESULTS_DIR / "bw_mapf_prism_dashboard.png"
    assert report.exists() and report.stat().st_size > 4000
    assert dash.exists() and dash.stat().st_size > 100000
