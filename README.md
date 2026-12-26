# BW-MAPF-PRISM

Clean-room native C++20/OpenMP solver and independent zero-tolerance verification suite for official Monash University MovingAI Lab Multi-Agent Path Finding (MAPF) benchmarks.

[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT%20%2F%20CC--BY--4.0-blue.svg)](LICENSE)

![BW-MAPF-PRISM Dashboard](results/bw_mapf_prism_dashboard.png)

## Highlights (528 Independently Verified Runs, 8 Official MovingAI Topologies)

- **Native C++20/OpenMP (`bw_mapf_prism.cpp`):** Compiles with `0` warnings under `g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra`.
- **Core Algorithmic Architecture:** Fuses a completeness-preserving hybrid initializer (goal-degree-ordered Prioritized SIPP with failing-agent priority promotion, backed by PIBT+Swap and complete LaCAM*) with an adaptive 4-operator causal LNS bandit (Delay-Chain BFS Corridor, Spatial-Temporal Bottleneck, Coupled Goal-Blocking, Intersecting-Walk), exact stay-at-target Safe-Interval Path Planning (SIPP), and **time-budgeted Exact Small-Group Windowed Conflict-Based Search (`CBS-SIPP`, `|S| <= 5`)**.
- **Controlled Equal-Time 4-Arm Ablation (`5.0 s`, `1` thread, `120` official instances, `480` runs):**
  - **BW-MAPF-PRISM:** `115/120` (`95.83%`) solved, `1.06477` mean `SoC / LB_SoC`, `2,006.0` mean delay.
  - **vs MAPF-LNS (Random) (exact same initializer):** **`71W-31T-13L`**, **`+33.70%`** total delay reduction, two-sided Wilcoxon **`p = 5.282e-11`**, positive delay cut on **all `8/8` official maps** (`+6.04%` to `+73.97%`).
  - **vs LaCAM*:** **`113W-0T-1L`**, **`+81.00%`** delay cut (`p = 3.205e-19`).
  - **vs PIBT+Swap (`88.33%` solved):** **`105W-0T-1L`** (`+9` extra solved), **`+67.13%`** delay cut (`p = 7.760e-18`).
- **Extreme Dense-Agent Scale Push (`15.0 s`, `4` threads, up to `1,000` simultaneous agents):**
  - **`17W-0T-3L`** vs 4-thread MAPF-LNS (Random), **`+41.44%`** delay cut (`p = 4.826e-04`), solving `3/3` at **`1,000` agents** on both `den520d` (`1.1021`, `+56.19%`) and `Berlin_1_256` (`1.0364`, `+47.70%`), and `3/3` at `600` agents on `random-64-64-20` (`1.2370`, `+24.54%`).
- **100% Zero-Tolerance Independent Verification:** All `491` solved runs and all `28/28` persisted `.paths` certificates in `results/certs/` pass `verify_mapf.py` (`0` vertex collisions, `0` stay-at-target collisions, `0` edge-swap collisions, `0` obstacle hits, `0` SoC/Makespan/LB drift).

## Quickstart

```bash
# 1. Compile native C++20/OpenMP solver (0 warnings)
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra bw_mapf_prism.cpp -o bw_mapf_prism

# 2. Download official MovingAI .map and .scen archives from https://movingai.com/benchmarks/mapf/
#    into data/maps/ and data/scen/scen-random/

# 3. Solve an official MovingAI instance and independently verify the output trajectory
./bw_mapf_prism --map data/maps/Berlin_1_256.map   --scen data/scen/scen-random/Berlin_1_256-random-1.scen   --agents 1000 --mode bw_mapf_prism --time 15.0 --threads 4   --out-paths berlin_1000.paths

python3 verify_mapf.py --map data/maps/Berlin_1_256.map   --scen data/scen/scen-random/Berlin_1_256-random-1.scen   --agents 1000 --paths berlin_1000.paths

# 4. Run full independent verification test suite (after placing official maps/scens in data/)
python3 -m pytest -v test_mapf_op16.py
```

## Full Report & Citation

See [BW_MAPF_PRISM_REPORT.md](BW_MAPF_PRISM_REPORT.md) for the complete CC-BY-4.0 paper, all per-map tables, scope disclosures, and exact SHA-256 manifest. Maintained by Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai)).
