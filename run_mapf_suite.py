#!/usr/bin/env python3
"""
Parallel Controlled Benchmark & Independent Verification Runner for BW-MAPF-PRISM.
Runs identically on local Windows/Linux CPU and remote Colab High-RAM CPU.
Every single solved run is independently verified by verify_mapf.py (zero collisions,
zero obstacle hits, zero edge-swaps, zero SoC/Makespan/LB drift).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

from verify_mapf import load_map, load_scen, parse_paths_file, verify_solution

ABLATION_CONFIG: Dict[str, List[int]] = {
    "random-32-32-20": [50, 125, 200],
    "random-64-64-20": [100, 250, 400],
    "room-64-64-8": [50, 125, 200],
    "warehouse-10-20-10-2-1": [50, 100, 150],
    "warehouse-20-40-10-2-1": [100, 300, 500],
    "den520d": [100, 300, 500],
    "Berlin_1_256": [100, 300, 500],
    "maze-128-128-10": [50, 100, 200],
}

DENSE_CONFIG: Dict[str, int] = {
    "random-32-32-20": 275,
    "random-64-64-20": 600,
    "room-64-64-8": 250,
    "warehouse-10-20-10-2-1": 200,
    "warehouse-20-40-10-2-1": 700,
    "den520d": 1000,
    "Berlin_1_256": 1000,
    "maze-128-128-10": 250,
}

ABLATION_MODES = ["pibt", "lacam", "lns_random", "bw_mapf_prism"]
DENSE_MODES = ["lns_random", "bw_mapf_prism"]


def run_one_job(job: Dict[str, object]) -> Dict[str, object]:
    exe = str(job["exe"])
    map_path = Path(str(job["map_path"]))
    scen_path = Path(str(job["scen_path"]))
    map_name = str(job["map_name"])
    scen_id = int(job["scen_id"])
    agents = int(job["agents"])
    mode = str(job["mode"])
    time_limit = float(job["time_limit"])
    threads = int(job["threads"])
    seed = int(job["seed"])
    keep_path = job.get("keep_path")

    if keep_path:
        out_p = Path(str(keep_path))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        fd, tmp_name = tempfile.mkstemp(prefix=f"mapf_{map_name}_{agents}_{mode}_", suffix=".paths")
        os.close(fd)
        out_p = Path(tmp_name)
        cleanup = True

    try:
        cmd = [
            exe,
            "--map",
            str(map_path),
            "--scen",
            str(scen_path),
            "--agents",
            str(agents),
            "--mode",
            mode,
            "--time",
            f"{time_limit:.3f}",
            "--threads",
            str(threads),
            "--seed",
            str(seed),
            "--out-paths",
            str(out_p),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(60, int(time_limit * 6 + 45)))
        if proc.returncode != 0:
            raise RuntimeError(
                f"Solver failed rc={proc.returncode} on {map_name} k={agents} scen={scen_id} mode={mode}: "
                f"{proc.stderr.strip()}"
            )
        raw = json.loads(proc.stdout.strip())
        verified = False
        verify_err: List[str] = []
        if raw["solved"]:
            gmap = load_map(map_path)
            tasks = load_scen(scen_path, agents)
            paths = parse_paths_file(out_p)
            v = verify_solution(
                gmap,
                tasks,
                paths,
                claimed_soc=int(raw["soc"]),
                claimed_makespan=int(raw["makespan"]),
                compute_lb=True,
            )
            if not v["valid"]:
                raise RuntimeError(
                    f"INDEPENDENT VERIFICATION FAILED on {map_name} k={agents} scen={scen_id} mode={mode}: "
                    f"{v['errors']}"
                )
            if int(v["lb_soc"]) != int(raw["lb_soc"]):
                raise RuntimeError(
                    f"LB_SoC mismatch on {map_name} k={agents} scen={scen_id}: "
                    f"verifier={v['lb_soc']} solver={raw['lb_soc']}"
                )
            verified = True
        elif keep_path and out_p.exists():
            out_p.unlink(missing_ok=True)

        return {
            "map": map_name,
            "scen_id": scen_id,
            "agents": agents,
            "mode": mode,
            "time_limit": time_limit,
            "threads": threads,
            "seed": seed,
            "solved": bool(raw["solved"]),
            "verified": verified,
            "verify_errors": verify_err,
            "lb_soc": int(raw["lb_soc"]),
            "lb_makespan": int(raw["lb_makespan"]),
            "init_soc": int(raw["init_soc"]),
            "soc": int(raw["soc"]),
            "makespan": int(raw["makespan"]),
            "delay": int(raw["delay"]),
            "soc_ratio": round(raw["soc"] / raw["lb_soc"], 6) if (raw["solved"] and raw["lb_soc"] > 0) else None,
            "lns_iters": int(raw["lns_iters"]),
            "lns_accepts": int(raw["lns_accepts"]),
            "cbs_calls": int(raw["cbs_calls"]),
            "cbs_wins": int(raw["cbs_wins"]),
            "op_calls": raw["op_calls"],
            "op_wins": raw["op_wins"],
            "prep_s": float(raw["prep_s"]),
            "solve_s": float(raw["solve_s"]),
            "total_s": float(raw["total_s"]),
            "cert_file": str(out_p.name) if (keep_path and verified) else None,
        }
    finally:
        if cleanup and out_p.exists():
            out_p.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Parallel MovingAI MAPF Benchmark Runner")
    ap.add_argument("--exe", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--certs-dir", type=Path, default=None)
    ap.add_argument("--suite", choices=["ablation", "dense"], required=True)
    ap.add_argument("--maps", required=True, help="Comma-separated list of official map names")
    ap.add_argument("--scens", type=int, default=5)
    ap.add_argument("--time", type=float, default=5.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--host-label", type=str, default="local")
    args = ap.parse_args()

    exe = args.exe.resolve()
    maps_dir = args.data_dir / "maps"
    scen_dir = args.data_dir / "scen" / "scen-random"
    if not scen_dir.exists():
        scen_dir = args.data_dir / "scen"

    map_list = [m.strip() for m in args.maps.split(",") if m.strip()]
    jobs: List[Dict[str, object]] = []

    if args.suite == "ablation":
        for m in map_list:
            mp = maps_dir / f"{m}.map"
            ks = ABLATION_CONFIG[m]
            max_k = max(ks)
            for k in ks:
                for sid in range(1, args.scens + 1):
                    sp = scen_dir / f"{m}-random-{sid}.scen"
                    for mode in ABLATION_MODES:
                        keep = None
                        if args.certs_dir and mode == "bw_mapf_prism" and sid == 1 and k == max_k:
                            keep = str(args.certs_dir / f"abl_{m}_k{k}_s{sid}_{mode}.paths")
                        jobs.append(
                            {
                                "exe": str(exe),
                                "map_path": str(mp),
                                "scen_path": str(sp),
                                "map_name": m,
                                "scen_id": sid,
                                "agents": k,
                                "mode": mode,
                                "time_limit": args.time,
                                "threads": args.threads,
                                "seed": args.seed,
                                "keep_path": keep,
                            }
                        )
    else:
        for m in map_list:
            mp = maps_dir / f"{m}.map"
            k = DENSE_CONFIG[m]
            for sid in range(1, args.scens + 1):
                sp = scen_dir / f"{m}-random-{sid}.scen"
                for mode in DENSE_MODES:
                    keep = None
                    if args.certs_dir and mode == "bw_mapf_prism":
                        keep = str(args.certs_dir / f"dense_{m}_k{k}_s{sid}_{mode}.paths")
                    jobs.append(
                        {
                            "exe": str(exe),
                            "map_path": str(mp),
                            "scen_path": str(sp),
                            "map_name": m,
                            "scen_id": sid,
                            "agents": k,
                            "mode": mode,
                            "time_limit": args.time,
                            "threads": args.threads,
                            "seed": args.seed,
                            "keep_path": keep,
                        }
                    )

    t0 = time.time()
    print(
        f"[{args.host_label}] Starting suite={args.suite} jobs={len(jobs)} workers={args.workers} "
        f"time={args.time}s threads={args.threads} maps={map_list}",
        flush=True,
    )

    records: List[Dict[str, object]] = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_job, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            rec = f.result()
            rec["host"] = args.host_label
            records.append(rec)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(
                    f"[{args.host_label}] {done}/{len(jobs)} ({time.time() - t0:.1f}s) "
                    f"last={rec['map']} k={rec['agents']} s{rec['scen_id']} {rec['mode']} "
                    f"solved={rec['solved']} soc={rec['soc']} delay={rec['delay']}",
                    flush=True,
                )

    records.sort(key=lambda r: (str(r["map"]), int(r["agents"]), int(r["scen_id"]), str(r["mode"])))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "suite": args.suite,
        "host": args.host_label,
        "maps": map_list,
        "time_limit": args.time,
        "threads": args.threads,
        "seed": args.seed,
        "wall_s": round(time.time() - t0, 2),
        "total_runs": len(records),
        "verified_solved_runs": sum(1 for r in records if r["solved"] and r["verified"]),
        "records": records,
    }
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
    print(
        f"[{args.host_label}] DONE suite={args.suite}: {payload['verified_solved_runs']}/{payload['total_runs']} "
        f"verified solved in {payload['wall_s']}s -> {args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
