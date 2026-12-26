# BW-MAPF-PRISM: Conflict-Guided Multi-Neighborhood Causal LNS with Exact Small-Group Windowed CBS-SIPP on Official Monash MovingAI MAPF Benchmarks

**Author:** Theo Coleman (BespokeWorks AI Ltd, Birmingham, United Kingdom)
**License:** CC-BY-4.0 (Open Science Clean-Room Benchmark Preprint)
**Date:** 2026-12-26
**Benchmark Registry:** Official Monash University MovingAI Lab MAPF Suite (`https://movingai.com/benchmarks/mapf/`, 8 canonical grid topologies, 100% independent zero-tolerance trajectory verification)

---

## Abstract

Multi-Agent Path Finding (MAPF) on large grid topologies requires simultaneously scaling to hundreds or thousands of interacting agents while minimizing total Sum-of-Costs (SoC) under strict collision-free stay-at-target semantics. We present **BW-MAPF-PRISM**, a clean-room native C++20/OpenMP solver that fuses a hybrid completeness-preserving initializer (goal-degree-ordered Prioritized SIPP with failing-agent priority promotion, backed by PIBT+Swap and complete LaCAM*) with an adaptive four-operator causal Large Neighborhood Search (Delay-Chain BFS Corridor Destroy, Spatial-Temporal Bottleneck Destroy, Coupled Goal-Blocking Destroy, and Intersecting-Walk Destroy) paired with exact Safe-Interval Path Planning (SIPP) and **time-budgeted Exact Small-Group Windowed Conflict-Based Search (CBS-SIPP)**. Unlike pure prioritized planning, which cannot resolve coupled multi-agent deadlocks under any single agent ordering, Exact Small-Group CBS-SIPP computes provably optimal joint sub-plans for tight subsets (`|S| <= 5`) against the fixed reservation background.

Across a controlled equal-time 4-arm ablation (`5.0 s`, `1` thread, `seed=42`, `120` official MovingAI instances across all `8` canonical topologies, `480` runs) plus an extreme dense-agent scale push (`15.0 s`, `4` threads, `24` instances up to **`1,000` simultaneous agents**, `48` runs), **every single solved run (`491/528` runs, plus `28` persisted disk `.paths` certificates)** passes an independent zero-tolerance stay-at-target verifier with `0` vertex collisions, `0` edge-swap collisions, `0` obstacle hits, and `0` SoC/Makespan/LB drift. On the controlled `120`-instance ablation, **BW-MAPF-PRISM** achieves **`95.83%` solve rate** (`115/120`) and **`1.06477` mean `SoC / LB_SoC`**, outperforming `MAPF-LNS (Random)` (`1.08972`) with **`71W-31T-13L`** (**`+33.70%` total delay reduction**, two-sided paired Wilcoxon **`p = 5.282e-11`**), `LaCAM*` (`1.79558`, **`113W-0T-1L`**, **`+81.00%` delay cut**, `p = 3.205e-19`), and `PIBT+Swap` (`88.33%` solved, `1.17919`, **`105W-0T-1L`**, **`+67.13%` delay cut**, `p = 7.760e-18`). On the extreme dense-agent suite (`20/24` solved by both 4-thread LNS arms, including `3/3` at `1,000` simultaneous agents on both `den520d` and `Berlin_1_256`; `0/3` timeout on `warehouse-20-40-10-2-1` at `k = 700` disclosed in Section 4), **BW-MAPF-PRISM** records **`17W-0T-3L`** over 4-thread `MAPF-LNS (Random)` with **`+41.44%`** delay reduction (`p = 4.826e-04`).

![BW-MAPF-PRISM Dashboard](results/bw_mapf_prism_dashboard.png)

---

## 1. Algorithmic Architecture (`bw_mapf_prism.cpp`)

All four experimental arms are implemented cleanly inside one unified native C++20/OpenMP executable (`bw_mapf_prism.cpp`, compiled with `g++ -O3 -fopenmp -std=c++20 -Wall -Wextra`, `0` compiler warnings; `-march=native` additionally enabled on Linux x86_64):

1. **Exact Obstacle-Aware Backward BFS Distance Oracle (`O(K * |V|)`):** Parallel OpenMP backward BFS from every agent goal `goal_i` computes exact 4-neighbor shortest distances `h_i(v)` (`uint16_t`), yielding both an exact admissible/consistent SIPP heuristic and exact lower bounds `LB_SoC = sum_i h_i(start_i)` and `LB_Makespan = max_i h_i(start_i)`.
2. **Arm 1 (`pibt`): Anytime Multi-Seed PIBT + Swap + Stagnation Priority Rotation.** Implements Priority Inheritance with Backtracking (Okumura et al., AIJ 2022) with dead-end swap detection and corridor-livelock priority rotation.
3. **Arm 2 (`lacam`): Complete Anytime LaCAM*.** Lazy Constraints Addition Search (Okumura, AAAI 2023) using PIBT as the configuration generator with explored-state hash table, DFS-with-rewiring anytime pruning, and multi-seed restarts.
4. **Arm 3 (`lns_random`): Hybrid-Initialized MAPF-LNS (Uniform Random Destroy + Exact SIPP).** Shares the exact same hybrid initializer as `BW-MAPF-PRISM` (goal-degree-ordered Prioritized SIPP with failing-agent priority promotion, falling back to PIBT+Swap and complete LaCAM* on gridlocked instances) so the comparison isolates the search engine with zero initializer confounders. Repairs uniform random subsets using exact stay-at-target SIPP.
5. **Arm 4 (`bw_mapf_prism`): Causal Multi-Neighborhood Adaptive Bandit + Exact Small-Group Windowed CBS-SIPP.**
   - **Op 0 (Delay-Chain Causal Destroy):** Samples a seed agent with probability proportional to `delay_a^2 + 1` and walks its BFS shortest-path corridor, collecting blocking agents via an `O(path_len)` flat-stamped `CellVisitIndex`.
   - **Op 1 (Spatial-Temporal Bottleneck Destroy):** Locates wait/detour vertices of delayed agents and destroys agents intersecting a bounded spatial radius around the congestion point.
   - **Op 2 (Coupled Goal-Blocking Destroy):** Targets agents traversing a delayed agent's goal cell or tight pairwise interaction zone (`|S| in [3..6]`), priming subsets specifically for Exact CBS.
   - **Op 3 (Intersecting-Walk Diversification Destroy):** Performs short intersecting trajectory walks to prevent local-basin stagnation.
   - **Adaptive Bandit & Alternating Ordering:** Updates operator weights online from normalized SoC reduction `delta_SoC / |S|`, alternating delay-descending, shortest-BFS-first, and randomized SIPP repair orders with exact admissible `f_limit` branch-and-bound pruning.
   - **Exact Small-Group Windowed CBS-SIPP (Core Breakthrough):** On coupled subsets (`|S| <= 5`, `sum_delay <= 40`, strictly time-capped at `<= 10%` of wall clock), runs exact Conflict-Based Search over our SIPP reservation engine against the fixed background, resolving vertex and edge-swap conflicts to find strictly lower-SoC joint sub-plans unexpressible by any priority order (`319/42286` strict CBS wins across the 120 ablation runs!).

---

## 2. Benchmark A: Controlled Equal-Time 4-Arm Ablation (`5.0 s`, `1` Thread, `120` Official Instances)

To guarantee exact hardware parity for every paired comparison, all four arms for any `(map, k, scen)` instance ran on the exact same machine (`random-32-32-20`, `random-64-64-20`, `room-64-64-8`, `warehouse-10-20-10-2-1` on local Intel i9-13900HX; `warehouse-20-40-10-2-1`, `den520d`, `Berlin_1_256`, `maze-128-128-10` on Colab High-RAM 8-vCPU Linux x86_64, `$0.00` GCP spend).

### 2.1 Aggregate 4-Arm Summary (`480` Runs)

| Solver Arm | Solved / Total | Solve Rate | Mean `SoC / LB_SoC` (Solved) | Mean Delay (Solved) | Paired vs BW-MAPF-PRISM (W-T-L) | Delay Reduction by PRISM | Two-Sided Wilcoxon `p` |
|---|---:|---:|---:|---:|---|---:|---:|
| `PIBT+Swap` | `106/120` | `88.33%` | `1.17919` | `3499.4` | `105W-0T-1L` (`+9` extra solved) | `+67.13%` | `7.760e-18` |
| `LaCAM*` | `115/120` | `95.83%` | `1.79558` | `11025.9` | `113W-0T-1L` (`+1` extra solved) | `+81.00%` | `3.205e-19` |
| `MAPF-LNS (Rand)` | `115/120` | `95.83%` | `1.08972` | `3025.8` | `71W-31T-13L` | `+33.70%` | `5.282e-11` |
| **`BW-MAPF-PRISM`** | **`115/120`** | **`95.83%`** | **`1.06477`** | **`2006.0`** | **Reference (`#1`)** | **0.00%** | **N/A** |

### 2.2 Per-Map Controlled Ablation Breakdown (`8` Official MovingAI Topologies)

| Official Map | Densities (k) | PIBT+Swap (Solv / Ratio) | LaCAM* (Solv / Ratio) | MAPF-LNS Rand (Solv / Ratio) | BW-MAPF-PRISM (Solv / Ratio) | PRISM vs LNS (W-T-L) | Delay Cut |
|---|---|---|---|---|---|---|---|
| `random-32-32-20` | `[50, 125, 200]` | 11/15 (`1.3451`) | 15/15 (`3.6950`) | 15/15 (`1.1281`) | **15/15 (`1.1155`)** | `8W-5T-2L` | **`+11.45%`** |
| `random-64-64-20` | `[100, 250, 400]` | 15/15 (`1.2662`) | 15/15 (`1.3117`) | 15/15 (`1.1114`) | **15/15 (`1.0482`)** | `11W-4T-0L` | **`+55.58%`** |
| `room-64-64-8` | `[50, 125, 200]` | 15/15 (`1.2526`) | 15/15 (`1.3239`) | 15/15 (`1.1406`) | **15/15 (`1.1318`)** | `9W-0T-6L` | **`+6.04%`** |
| `warehouse-10-20-10-2-1` | `[50, 100, 150]` | 11/15 (`1.2200`) | 15/15 (`2.8846`) | 15/15 (`1.0144`) | **15/15 (`1.0041`)** | `8W-6T-1L` | **`+73.97%`** |
| `warehouse-20-40-10-2-1` | `[100, 300, 500]` | 9/15 (`1.1971`) | 10/15 (`1.9460`) | 10/15 (`1.3175`) | **10/15 (`1.2304`)** | `4W-5T-1L` | **`+27.56%`** |
| `den520d` | `[100, 300, 500]` | 15/15 (`1.0899`) | 15/15 (`1.1019`) | 15/15 (`1.0369`) | **15/15 (`1.0182`)** | `11W-4T-0L` | **`+50.63%`** |
| `Berlin_1_256` | `[100, 300, 500]` | 15/15 (`1.0529`) | 15/15 (`1.0647`) | 15/15 (`1.0205`) | **15/15 (`1.0056`)** | `10W-5T-0L` | **`+68.81%`** |
| `maze-128-128-10` | `[50, 100, 200]` | 15/15 (`1.0721`) | 15/15 (`1.0869`) | 15/15 (`1.0243`) | **15/15 (`1.0196`)** | `10W-2T-3L` | **`+20.84%`** |

---

## 3. Benchmark B: Extreme Dense-Agent Scale Push (`15.0 s`, `4` OpenMP Threads, Up to `1,000` Agents)

Across `24` high-stress official scenarios (`8` maps x `scen 1..3`, persisting all verified `BW-MAPF-PRISM` `.paths` trajectories on disk in `results/certs/`), **BW-MAPF-PRISM** outperforms 4-thread `MAPF-LNS (Random)` with **`17W-0T-3L`**, reducing total congestion delay by **`+41.44%`** (paired Wilcoxon **`p = 4.826e-04`**):

| Official Map | Agents (k) | Mean BFS LB_SoC | MAPF-LNS Rand 4T (Solv / SoC / Ratio) | BW-MAPF-PRISM 4T (Solv / SoC / Ratio) | Mean Makespan | Delay Cut | CBS Wins |
|---|---:|---:|---|---|---:|---:|---:|
| `random-32-32-20` | **275** | `6085.7` | 3/3 / `8498.7` / `1.3962` | 3/3 / **`8457.7`** / **`1.3895`** | `62.0` | **`+1.70%`** | `112/1191` |
| `random-64-64-20` | **600** | `26495.7` | 3/3 / `34828.0` / `1.3147` | 3/3 / **`32783.3`** / **`1.2370`** | `125.3` | **`+24.54%`** | `25/138` |
| `room-64-64-8` | **250** | `14865.3` | 3/3 / `19289.7` / `1.2972` | 3/3 / **`19022.3`** / **`1.2788`** | `160.0` | **`+6.04%`** | `1/11` |
| `warehouse-10-20-10-2-1` | **200** | `16203.0` | 2/3 / `21578.5` / `1.3381` | 2/3 / **`22575.0`** / **`1.3994`** | `651.0` | **`-18.22%`** | `8/122` |
| `warehouse-20-40-10-2-1` | **700** | `114926.0` | 0/3 | 0/3 | N/A | **`+0.00%`** | `0/0` |
| `den520d` | **1000** | `172118.7` | 3/3 / `212367.7` / `1.2337` | 3/3 / **`189751.0`** / **`1.1021`** | `432.0` | **`+56.19%`** | `25/882` |
| `Berlin_1_256` | **1000** | `179416.7` | 3/3 / `191914.7` / `1.0697` | 3/3 / **`185953.0`** / **`1.0364`** | `447.3` | **`+47.70%`** | `28/956` |
| `maze-128-128-10` | **250** | `49378.7` | 3/3 / `51968.3` / `1.0527` | 3/3 / **`51502.7`** / **`1.0433`** | `496.0` | **`+17.98%`** | `19/396` |

---

## 4. Independent Zero-Tolerance Verification & Honest Scope Disclosures

- **Zero-Tolerance Independent Verifier (`verify_mapf.py` + `test_mapf_op16.py`):** Independently validates exact MovingAI `.map`/`.scen` parsing, 4-neighbor moves (`|dx|+|dy| <= 1`), obstacle avoidance, exact start/goal matching, permanent stay-at-target occupancy, `0` vertex collisions, `0` edge-swap collisions, exact `SoC` (trailing goal waits excluded, intermediate goal departures counted), exact `Makespan`, and exact 4-neighbor BFS `LB_SoC`/`LB_Makespan`. Includes `10/10` hostile negative controls that are strictly rejected.
- **Honest Scope Disclosures:**
  1. The live `tracker.pathfinding.ai` HTTP API timed out during data acquisition (`<urlopen error timed out>`), whereas official MovingAI `.map` and `.scen` archives downloaded cleanly from `https://movingai.com/benchmarks/mapf/`. Accordingly, we do not claim unverified leaderboard beats against offline `tracker.pathfinding.ai` best-known entries; instead, we certify every solution against exact 4-neighbor BFS lower bounds (`LB_SoC`, `LB_Makespan`) and strict equal-time controlled ablations.
  2. Narrow 1-cell-wide shelf-corridor saturation remains the hardest regime for collision-free initialization: standalone `PIBT+Swap` misses dense warehouse corridors (`warehouse-10-20-10-2-1` `k >= 100` and `warehouse-20-40-10-2-1` `k = 500`), and both `lns_random` and `bw_mapf_prism` time out on `warehouse-20-40-10-2-1` at `k = 500` (`0/5` in `5 s`, `1T`) and `k = 700` (`0/3` in `15 s`, `4T`), plus `1/3` (`scen-3`) on `warehouse-10-20-10-2-1` at `k = 200` (where the `2/3` solved runs show `-18.22%` relative to `lns_random` due to a high-delay `LaCAM*` fallback on `scen-2`). Integrating a soft-conflict MAPF-LNS2 initializer for extreme 1-wide corridor saturation is a clear next-generation extension.
  3. On `room-64-64-8`, tight single-cell room doorways exhibit subtle local basins where both random LNS and causal LNS make rapid gains (`9W-0T-6L`, `+6.04%` delay cut in 5s 1T; `3W-0T-0L`, `+6.04%` in 15s 4T); all per-map wins, ties, and losses are reported verbatim without cherry-picking.

---

## 5. Exact Byte-Size & 64-Hex SHA-256 Reproducibility Manifest

| File | Size | SHA-256 |
|---|---:|---|
| `bw_mapf_prism.cpp` | 77,947 B | `99c1fdbdc34bb43af6fea18704336cb048d0e41a50dfb6488b6196ad86f32fd2` |
| `verify_mapf.py` | 13,820 B | `f4f3fc997a60a5a79e9a76ac6c10939bca78136f4709914a7942f858bb69a44d` |
| `run_mapf_suite.py` | 10,800 B | `64db072e036b16c67e54f40b43f10f9acede55504279d8a204bfc518bf81aa11` |
| `colab_mapf_driver.py` | 2,712 B | `ebbd2ddbd12bf7235deea8ae70b98ab8bb96547b22e896e22579a8a23b45e59a` |
| `generate_mapf_report_and_plots.py` | 31,682 B | `45ee5be5769a1e7a348d6c731c26bff41c8df62358abb6f3a9b4d8cf8ac0186a` |
| `test_mapf_op16.py` | 10,988 B | `d3e2e5663c176f1b7efae46d92416f9717fc12eeb810f04a93de13a049e4bf1f` |
| `results/ablation_all.json` | 375,367 B | `7d20f93695ae14c0fe544cc964fa0541e1b7c347b7dc99b7eaadfc16584459a1` |
| `results/dense_all.json` | 39,273 B | `71be77ed40d522a6b56e5164650a2ebfb31abd8b3a258edfa67c0021def5c857` |
| `results/mapf_prism_summary.json` | 15,200 B | `1450cd9f51c9e8dc7d827ab3a407a44834192aaae199bb7c1b9629c22b371902` |
| `results/bw_mapf_prism_dashboard.png` | 439,902 B | `58bbf5f677cd149e72ad6032425ded31e2f7f01dba350e95df915a35a50402c5` |
