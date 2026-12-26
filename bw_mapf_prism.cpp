// BW-MAPF-PRISM: Native C++20 OpenMP Solver for Official Monash MovingAI MAPF
// Modes:
//   pibt          - Anytime Multi-Seed PIBT with Swap Deadlock Escape (Okumura 2022)
//   lacam         - Complete LaCAM / Anytime LaCAM* with PIBT Generator (Okumura 2023)
//   lns_random    - LaCAM Initializer + MAPF-LNS Uniform Random Destroy + Exact SIPP
//   bw_mapf_prism - Multi-Seed Anytime LaCAM* + Adaptive Bandit Multi-Neighborhood Causal
//                   MAPF-LNS2 (Delay-Chain, Bottleneck, Goal-Blocking, Intersect-Walk) +
//                   Multi-Order Admissible-Pruned SIPP + Exact Small-Group Windowed CBS-SIPP
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra bw_mapf_prism.cpp -o bw_mapf_prism

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mapf {

constexpr uint16_t INF_DIST = 65535;
constexpr int INF_T = 1'000'000'000;

using Clock = std::chrono::steady_clock;

inline double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 0x9e3779b97f4a7c15ULL)
        : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct Grid {
    int W = 0;
    int H = 0;
    int N = 0;
    std::vector<uint8_t> passable;
    // Direction indices: 0:(-1,0), 1:(+1,0), 2:(0,-1), 3:(0,+1); opposite is d ^ 1
    std::vector<std::array<int32_t, 4>> dir_nbr;
    std::vector<std::array<int32_t, 4>> adj;
    std::vector<uint8_t> deg;

    bool load_map(const std::string& path) {
        std::ifstream in(path);
        if (!in) return false;
        std::string line;
        H = W = 0;
        bool in_map = false;
        std::vector<std::string> rows;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (!in_map) {
                if (line.rfind("height", 0) == 0) {
                    std::istringstream iss(line);
                    std::string tag;
                    iss >> tag >> H;
                } else if (line.rfind("width", 0) == 0) {
                    std::istringstream iss(line);
                    std::string tag;
                    iss >> tag >> W;
                } else if (line == "map") {
                    in_map = true;
                }
            } else {
                if (static_cast<int>(rows.size()) < H) rows.push_back(line);
            }
        }
        if (W <= 0 || H <= 0 || static_cast<int>(rows.size()) != H) return false;
        N = W * H;
        passable.assign(N, 0);
        for (int y = 0; y < H; ++y) {
            if (static_cast<int>(rows[y].size()) < W) return false;
            for (int x = 0; x < W; ++x) {
                char c = rows[y][x];
                passable[y * W + x] = (c == '.' || c == 'G') ? 1 : 0;
            }
        }
        dir_nbr.assign(N, {-1, -1, -1, -1});
        adj.assign(N, {-1, -1, -1, -1});
        deg.assign(N, 0);
        static constexpr int dx[4] = {-1, 1, 0, 0};
        static constexpr int dy[4] = {0, 0, -1, 1};
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                int u = y * W + x;
                if (!passable[u]) continue;
                for (int d = 0; d < 4; ++d) {
                    int nx = x + dx[d];
                    int ny = y + dy[d];
                    if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                        int v = ny * W + nx;
                        if (passable[v]) {
                            dir_nbr[u][d] = v;
                            adj[u][deg[u]++] = v;
                        }
                    }
                }
            }
        }
        return true;
    }

    inline int dir_between(int u, int v) const {
        for (int d = 0; d < 4; ++d) {
            if (dir_nbr[u][d] == v) return d;
        }
        return -1;
    }
};

struct Instance {
    Grid grid;
    int K = 0;
    std::vector<int32_t> starts;
    std::vector<int32_t> goals;
    std::vector<uint16_t> dist_flat; // K * grid.N
    int64_t lb_soc = 0;
    int lb_makespan = 0;

    inline uint16_t dist(int a, int v) const {
        return dist_flat[static_cast<size_t>(a) * grid.N + v];
    }

    bool load_scen(const std::string& path, int k_req) {
        std::ifstream in(path);
        if (!in) return false;
        std::string line;
        starts.clear();
        goals.clear();
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line.rfind("version", 0) == 0) continue;
            std::istringstream iss(line);
            int bucket = 0, w = 0, h = 0, sx = 0, sy = 0, gx = 0, gy = 0;
            std::string map_name;
            double opt_len = 0.0;
            if (!(iss >> bucket >> map_name >> w >> h >> sx >> sy >> gx >> gy >> opt_len)) continue;
            int s = sy * grid.W + sx;
            int g = gy * grid.W + gx;
            if (sx < 0 || sx >= grid.W || sy < 0 || sy >= grid.H || !grid.passable[s]) return false;
            if (gx < 0 || gx >= grid.W || gy < 0 || gy >= grid.H || !grid.passable[g]) return false;
            starts.push_back(s);
            goals.push_back(g);
            if (static_cast<int>(starts.size()) >= k_req) break;
        }
        if (static_cast<int>(starts.size()) < k_req) return false;
        K = k_req;
        return true;
    }

    bool precompute_distances(int threads) {
        const int N = grid.N;
        dist_flat.assign(static_cast<size_t>(K) * N, INF_DIST);
        bool ok = true;
#ifdef _OPENMP
        if (threads > 1) omp_set_num_threads(threads);
#else
        (void)threads;
#endif
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (threads > 1)
#endif
        for (int a = 0; a < K; ++a) {
            uint16_t* darr = dist_flat.data() + static_cast<size_t>(a) * N;
            std::vector<int32_t> q;
            q.reserve(N / 2);
            int g = goals[a];
            darr[g] = 0;
            q.push_back(g);
            size_t head = 0;
            while (head < q.size()) {
                int u = q[head++];
                uint16_t du = static_cast<uint16_t>(darr[u] + 1);
                const auto& nb = grid.adj[u];
                uint8_t dg = grid.deg[u];
                for (uint8_t i = 0; i < dg; ++i) {
                    int v = nb[i];
                    if (darr[v] == INF_DIST) {
                        darr[v] = du;
                        q.push_back(v);
                    }
                }
            }
            if (darr[starts[a]] == INF_DIST) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                ok = false;
            }
        }
        if (!ok) return false;
        lb_soc = 0;
        lb_makespan = 0;
        for (int a = 0; a < K; ++a) {
            int d = static_cast<int>(dist(a, starts[a]));
            lb_soc += d;
            if (d > lb_makespan) lb_makespan = d;
        }
        return true;
    }
};

using Path = std::vector<int32_t>;
using Paths = std::vector<Path>;

inline int compute_agent_cost(const Path& p, int32_t goal) {
    int idx = static_cast<int>(p.size()) - 1;
    while (idx > 0 && p[idx - 1] == goal) --idx;
    return idx;
}

inline void trim_path(Path& p, int32_t goal) {
    int c = compute_agent_cost(p, goal);
    p.resize(static_cast<size_t>(c) + 1);
}

struct SolutionStats {
    bool valid = false;
    int64_t soc = INF_T;
    int makespan = INF_T;
    std::string error;
};

SolutionStats verify_solution_internal(const Instance& inst, const Paths& paths) {
    SolutionStats st;
    if (static_cast<int>(paths.size()) != inst.K) {
        st.error = "Agent count mismatch";
        return st;
    }
    int t_max = 0;
    int64_t soc = 0;
    int mk = 0;
    for (int a = 0; a < inst.K; ++a) {
        const auto& p = paths[a];
        if (p.empty()) {
            st.error = "Empty path";
            return st;
        }
        if (p.front() != inst.starts[a] || p.back() != inst.goals[a]) {
            st.error = "Start or goal mismatch";
            return st;
        }
        for (size_t t = 0; t < p.size(); ++t) {
            int v = p[t];
            if (v < 0 || v >= inst.grid.N || !inst.grid.passable[v]) {
                st.error = "Obstacle or OOB";
                return st;
            }
            if (t > 0 && p[t] != p[t - 1]) {
                int u = p[t - 1];
                int dx = std::abs((v % inst.grid.W) - (u % inst.grid.W));
                int dy = std::abs((v / inst.grid.W) - (u / inst.grid.W));
                if (dx + dy != 1) {
                    st.error = "Invalid move";
                    return st;
                }
            }
        }
        int c = compute_agent_cost(p, inst.goals[a]);
        if (c < static_cast<int>(inst.dist(a, inst.starts[a]))) {
            st.error = "Cost below BFS LB";
            return st;
        }
        soc += c;
        if (c > mk) mk = c;
        if (static_cast<int>(p.size()) - 1 > t_max) t_max = static_cast<int>(p.size()) - 1;
    }

    std::vector<int32_t> occ(inst.grid.N, -1);
    std::vector<int32_t> prev_pos(inst.K);
    for (int a = 0; a < inst.K; ++a) {
        int v = paths[a][0];
        if (occ[v] != -1) {
            st.error = "Vertex collision at t=0";
            return st;
        }
        occ[v] = a;
        prev_pos[a] = v;
    }
    for (int a = 0; a < inst.K; ++a) occ[prev_pos[a]] = -1;

    std::vector<int32_t> curr_pos(inst.K);
    std::vector<int32_t> prev_occ(inst.grid.N, -1);
    for (int t = 1; t <= t_max; ++t) {
        for (int a = 0; a < inst.K; ++a) prev_occ[prev_pos[a]] = a;
        for (int a = 0; a < inst.K; ++a) {
            const auto& p = paths[a];
            int v = (t < static_cast<int>(p.size())) ? p[t] : p.back();
            curr_pos[a] = v;
            if (occ[v] != -1) {
                st.error = "Vertex collision at t=" + std::to_string(t);
                return st;
            }
            occ[v] = a;
            int u = prev_pos[a];
            if (u != v) {
                int other = prev_occ[v];
                if (other != -1 && other < a && curr_pos[other] == u) {
                    st.error = "Edge-swap collision at t=" + std::to_string(t);
                    return st;
                }
            }
        }
        for (int a = 0; a < inst.K; ++a) {
            occ[curr_pos[a]] = -1;
            prev_occ[prev_pos[a]] = -1;
            prev_pos[a] = curr_pos[a];
        }
    }

    st.valid = true;
    st.soc = soc;
    st.makespan = mk;
    return st;
}

// ============================================================================
// PIBT with Swap Deadlock Escape (Okumura et al., AIJ 2022)
// ============================================================================
class PIBTEngine {
public:
    const Instance& inst;
    XorShift64 rng;
    std::vector<int32_t> occ_now;
    std::vector<int32_t> occ_next;
    std::vector<int32_t> Q_to;
    std::vector<int> touched_now;
    std::vector<int> touched_next;

    PIBTEngine(const Instance& instance, uint64_t seed)
        : inst(instance),
          rng(seed),
          occ_now(instance.grid.N, -1),
          occ_next(instance.grid.N, -1),
          Q_to(instance.K, -1) {
        touched_now.reserve(instance.K);
        touched_next.reserve(instance.K);
    }

    bool is_swap_required(int pusher, int puller, int vp_orig, int vq_orig) const {
        int vp = vp_orig;
        int vq = vq_orig;
        int steps = 0;
        const auto& g = inst.grid;
        while (steps < 64) {
            ++steps;
            int n_other = 0;
            int nxt = -1;
            uint8_t d = g.deg[vq];
            for (uint8_t i = 0; i < d; ++i) {
                int u = g.adj[vq][i];
                if (u != vp) {
                    nxt = u;
                    ++n_other;
                }
            }
            if (n_other == 0) return true;   // true dead-end ahead: must swap!
            if (n_other > 1) return false;   // junction/exit ahead: push through instead of looping!
            if (inst.dist(pusher, vq) >= inst.dist(pusher, vp)) {
                // Past pusher's goal in a corridor; only swap if puller cannot exit ahead
                // Continue walking to check if corridor exits or dead-ends!
            }
            vp = vq;
            vq = nxt;
            if (vq == vp_orig) return false;
        }
        return (inst.dist(puller, vp) < inst.dist(puller, vq)) && (g.deg[vq] <= 2);
    }

    bool is_swap_possible(int vp_orig, int vq_orig) const {
        int vp = vp_orig;
        int vq = vq_orig;
        int steps = 0;
        const auto& g = inst.grid;
        while (vq != vp_orig && steps < 64) {
            ++steps;
            int n_other = 0;
            int nxt = -1;
            uint8_t d = g.deg[vq];
            for (uint8_t i = 0; i < d; ++i) {
                int u = g.adj[vq][i];
                if (u != vp) {
                    nxt = u;
                    ++n_other;
                }
            }
            if (n_other == 0) return false;
            if (n_other > 1) return true;
            vp = vq;
            vq = nxt;
        }
        return false;
    }

    int swap_required_and_possible(int i, const std::vector<int32_t>& Q_from, int u_best) const {
        if (u_best == Q_from[i]) return -1;
        int j = occ_now[u_best];
        if (j == -1 || j == i || Q_to[j] != -1) return -1;
        if (is_swap_required(i, j, Q_from[i], Q_from[j]) &&
            is_swap_possible(Q_from[j], Q_from[i])) {
            return j;
        }
        return -1;
    }

    bool func_pibt(int i, const std::vector<int32_t>& Q_from, bool allow_swap = true) {
        const auto& g = inst.grid;
        int v_from = Q_from[i];
        std::array<int32_t, 5> cands;
        int nc = 0;
        uint8_t dg = g.deg[v_from];
        for (uint8_t idx = 0; idx < dg; ++idx) {
            cands[nc++] = g.adj[v_from][idx];
        }
        cands[nc++] = v_from;

        // Precompute sort keys (strict weak ordering guaranteed!)
        struct CandKey {
            int32_t v;
            uint16_t d;
            uint8_t occ_pen;
            uint32_t tie;
        };
        std::array<CandKey, 5> keys;
        for (int c = 0; c < nc; ++c) {
            int v = cands[c];
            uint8_t pen = (occ_now[v] != -1 && occ_now[v] != i) ? 1 : 0;
            keys[c] = {v, inst.dist(i, v), pen, static_cast<uint32_t>(rng.next_u64())};
        }
        std::sort(keys.begin(), keys.begin() + nc, [](const CandKey& a, const CandKey& b) {
            if (a.d != b.d) return a.d < b.d;
            if (a.occ_pen != b.occ_pen) return a.occ_pen < b.occ_pen;
            return a.tie < b.tie;
        });
        for (int c = 0; c < nc; ++c) cands[c] = keys[c].v;

        int swap_j = allow_swap ? swap_required_and_possible(i, Q_from, cands[0]) : -1;
        if (swap_j != -1) {
            std::reverse(cands.begin(), cands.begin() + nc);
        }

        for (int c = 0; c < nc; ++c) {
            int u = cands[c];
            if (occ_next[u] != -1) continue;
            int j = occ_now[u];
            if (j != -1 && j != i && Q_to[j] == v_from) continue; // edge-swap conflict

            Q_to[i] = u;
            occ_next[u] = i;
            touched_next.push_back(u);

            if (j != -1 && j != i && Q_to[j] == -1) {
                if (!func_pibt(j, Q_from, false)) {
                    Q_to[i] = -1;
                    if (occ_next[u] == i) occ_next[u] = -1;
                    continue;
                }
            }
            if (swap_j != -1 && u != v_from && u != Q_from[swap_j] &&
                Q_to[swap_j] == -1 && occ_next[v_from] == -1) {
                Q_to[swap_j] = v_from;
                occ_next[v_from] = swap_j;
                touched_next.push_back(v_from);
            }
            return true;
        }
        Q_to[i] = v_from;
        occ_next[v_from] = i;
        touched_next.push_back(v_from);
        return false;
    }

    // Generate next configuration from Q_from given fixed constraints (who, where) and priority order
    bool step_with_constraints(
        const std::vector<int32_t>& Q_from,
        const std::vector<int>& order,
        const std::vector<std::pair<int, int32_t>>& fixed,
        std::vector<int32_t>& Q_out) {
        const int K = inst.K;
        touched_now.clear();
        touched_next.clear();
        for (int a = 0; a < K; ++a) {
            occ_now[Q_from[a]] = a;
            touched_now.push_back(Q_from[a]);
            Q_to[a] = -1;
        }

        bool ok = true;
        for (const auto& [who, where] : fixed) {
            if (occ_next[where] != -1) {
                ok = false;
                break;
            }
            int occ_a = occ_now[where];
            if (occ_a != -1 && occ_a != who && Q_to[occ_a] == Q_from[who]) {
                ok = false;
                break;
            }
            Q_to[who] = where;
            occ_next[where] = who;
            touched_next.push_back(where);
        }

        if (ok) {
            for (int a : order) {
                if (Q_to[a] != -1) continue;
                if (!func_pibt(a, Q_from)) {
                    // Check if fallback collided with already assigned fixed constraint
                    // func_pibt always writes Q_to[a]=Q_from[a], check validity below
                }
            }
            // Final fast verification of step validity (handles any fixed-constraint conflict)
            for (int a = 0; a < K; ++a) {
                int u = Q_from[a];
                int v = Q_to[a];
                if (v == -1 || occ_next[v] != a) {
                    ok = false;
                    break;
                }
                if (u != v) {
                    int other = occ_now[v];
                    if (other != -1 && Q_to[other] == u) {
                        ok = false;
                        break;
                    }
                }
            }
        }

        if (ok) {
            Q_out = Q_to;
        }
        for (int v : touched_now) occ_now[v] = -1;
        for (int v : touched_next) occ_next[v] = -1;
        return ok;
    }

    bool solve_single_run(int max_steps, Paths& out_paths, int64_t& out_soc, int& out_mk) {
        const int K = inst.K;
        std::vector<int32_t> Q = inst.starts;
        std::vector<int32_t> Q_next(K);
        std::vector<int> elapsed(K, 0);
        std::vector<uint32_t> tie(K);
        for (int a = 0; a < K; ++a) tie[a] = static_cast<uint32_t>(rng.next_u64());
        std::vector<int> order(K);
        std::iota(order.begin(), order.end(), 0);

        Paths tr(K);
        for (int a = 0; a < K; ++a) {
            tr[a].reserve(inst.lb_makespan + 64);
            tr[a].push_back(Q[a]);
        }

        std::vector<std::pair<int, int32_t>> empty_fixed;
        int64_t best_h_sum = INF_T;
        int stall_steps = 0;
        for (int step = 0; step < max_steps; ++step) {
            bool all_goal = true;
            int64_t h_sum = 0;
            for (int a = 0; a < K; ++a) {
                uint16_t da = inst.dist(a, Q[a]);
                h_sum += da;
                if (Q[a] == inst.goals[a]) {
                    elapsed[a] = 0;
                } else {
                    elapsed[a] += 1;
                    all_goal = false;
                }
            }
            if (all_goal) {
                int64_t soc = 0;
                int mk = 0;
                for (int a = 0; a < K; ++a) {
                    trim_path(tr[a], inst.goals[a]);
                    int c = static_cast<int>(tr[a].size()) - 1;
                    soc += c;
                    if (c > mk) mk = c;
                }
                out_paths = std::move(tr);
                out_soc = soc;
                out_mk = mk;
                return true;
            }
            if (h_sum < best_h_sum) {
                best_h_sum = h_sum;
                stall_steps = 0;
            } else {
                ++stall_steps;
                if (stall_steps >= 45) {
                    // Break corridor livelock by rotating priorities among non-goal agents
                    for (int a = 0; a < K; ++a) {
                        tie[a] = static_cast<uint32_t>(rng.next_u64());
                        if (Q[a] != inst.goals[a]) {
                            elapsed[a] = 1 + rng.next_int(16);
                        }
                    }
                    stall_steps = 0;
                }
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (elapsed[a] != elapsed[b]) return elapsed[a] > elapsed[b];
                return tie[a] < tie[b];
            });
            if (!step_with_constraints(Q, order, empty_fixed, Q_next)) return false;
            Q.swap(Q_next);
            for (int a = 0; a < K; ++a) tr[a].push_back(Q[a]);
        }
        return false;
    }
};

// ============================================================================
// Complete LaCAM / Anytime LaCAM* (Okumura, AAAI 2023 / IJCAI 2024)
// ============================================================================
struct ConfigHash {
    size_t operator()(const std::vector<int32_t>& q) const noexcept {
        uint64_t h = 1469598103934665603ULL;
        for (int32_t v : q) {
            h ^= static_cast<uint64_t>(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        return static_cast<size_t>(h);
    }
};

struct LNode {
    int parent = -1;
    int who = -1;
    int32_t where = -1;
    int depth = 0;
};

struct HNode {
    std::vector<int32_t> Q;
    int parent = -1;
    int64_t g = 0;
    int64_t h = 0;
    std::vector<int> order;
    std::vector<int> priorities;
    std::deque<int> tree; // indices into lnodes pool
};

class LaCAMSolver {
public:
    const Instance& inst;
    XorShift64 rng;

    LaCAMSolver(const Instance& instance, uint64_t seed)
        : inst(instance), rng(seed) {}

    bool solve_once(
        Clock::time_point t0,
        double time_limit,
        bool anytime_refine,
        int max_hnodes,
        Paths& best_paths,
        int64_t& best_soc,
        int& best_mk) {
        const int K = inst.K;
        PIBTEngine pibt(inst, rng.next_u64());

        std::vector<HNode> hnodes;
        hnodes.reserve(4096);
        std::vector<LNode> lnodes;
        lnodes.reserve(16384);

        std::vector<uint32_t> static_tie(K);
        for (int a = 0; a < K; ++a) static_tie[a] = static_cast<uint32_t>(rng.next_u64());

        auto make_hnode = [&](const std::vector<int32_t>& Q, int parent_idx, int64_t g_val) -> int {
            int idx = static_cast<int>(hnodes.size());
            hnodes.emplace_back();
            HNode& H = hnodes.back();
            H.Q = Q;
            H.parent = parent_idx;
            H.g = g_val;
            int64_t hv = 0;
            H.priorities.resize(K);
            for (int a = 0; a < K; ++a) {
                uint16_t d = inst.dist(a, Q[a]);
                hv += d;
                if (parent_idx == -1) {
                    H.priorities[a] = (Q[a] == inst.goals[a]) ? 0 : 1;
                } else {
                    H.priorities[a] = (Q[a] == inst.goals[a]) ? 0 : (hnodes[parent_idx].priorities[a] + 1);
                }
            }
            H.h = hv;
            H.order.resize(K);
            std::iota(H.order.begin(), H.order.end(), 0);
            std::sort(H.order.begin(), H.order.end(), [&](int a, int b) {
                if (H.priorities[a] != H.priorities[b]) return H.priorities[a] > H.priorities[b];
                return static_tie[a] < static_tie[b];
            });
            int root_l = static_cast<int>(lnodes.size());
            lnodes.push_back({-1, -1, -1, 0});
            H.tree.push_back(root_l);
            return idx;
        };

        auto edge_cost = [&](const std::vector<int32_t>& Qa, const std::vector<int32_t>& Qb) -> int64_t {
            int64_t c = 0;
            for (int a = 0; a < K; ++a) {
                if (!(Qa[a] == inst.goals[a] && Qb[a] == inst.goals[a])) ++c;
            }
            return c;
        };

        auto extract_solution = [&](int goal_idx) {
            std::vector<int> chain;
            for (int cur = goal_idx; cur != -1; cur = hnodes[cur].parent) {
                chain.push_back(cur);
            }
            std::reverse(chain.begin(), chain.end());
            Paths tr(K);
            for (int a = 0; a < K; ++a) {
                tr[a].reserve(chain.size());
                for (int hi : chain) tr[a].push_back(hnodes[hi].Q[a]);
                trim_path(tr[a], inst.goals[a]);
            }
            int64_t soc = 0;
            int mk = 0;
            for (int a = 0; a < K; ++a) {
                int c = static_cast<int>(tr[a].size()) - 1;
                soc += c;
                if (c > mk) mk = c;
            }
            if (soc < best_soc) {
                best_soc = soc;
                best_mk = mk;
                best_paths = std::move(tr);
            }
        };

        std::unordered_map<std::vector<int32_t>, int, ConfigHash> explored;
        explored.reserve(4096);
        std::vector<int> open_stack;
        open_stack.reserve(4096);

        int root_h = make_hnode(inst.starts, -1, 0);
        explored.emplace(hnodes[root_h].Q, root_h);
        open_stack.push_back(root_h);

        bool found = false;
        std::vector<std::pair<int, int32_t>> fixed;
        fixed.reserve(K);
        std::vector<int32_t> Q_new(K);

        int iters = 0;
        int64_t best_seen_h = INF_T;
        int h_stall = 0;
        while (!open_stack.empty()) {
            if ((++iters & 63) == 0) {
                if (elapsed_sec(t0) >= time_limit) break;
                if (static_cast<int>(hnodes.size()) >= max_hnodes) break;
            }
            int h_idx = open_stack.back();
            if (hnodes[h_idx].h < best_seen_h) {
                best_seen_h = hnodes[h_idx].h;
                h_stall = 0;
            } else if (++h_stall >= 60) {
                for (int a = 0; a < K; ++a) static_tie[a] = static_cast<uint32_t>(rng.next_u64());
                h_stall = 0;
            }
            if (hnodes[h_idx].Q == inst.goals) {
                extract_solution(h_idx);
                found = true;
                if (!anytime_refine) return true;
                open_stack.pop_back();
                continue;
            }
            if (found && hnodes[h_idx].g + hnodes[h_idx].h >= best_soc) {
                open_stack.pop_back();
                continue;
            }
            if (hnodes[h_idx].tree.empty()) {
                open_stack.pop_back();
                continue;
            }

            int l_idx = hnodes[h_idx].tree.front();
            hnodes[h_idx].tree.pop_front();

            int depth = lnodes[l_idx].depth;
            if (depth < K) {
                int a = hnodes[h_idx].order[depth];
                int v = hnodes[h_idx].Q[a];
                std::array<int32_t, 5> cands;
                int nc = 0;
                uint8_t dg = inst.grid.deg[v];
                for (uint8_t i = 0; i < dg; ++i) cands[nc++] = inst.grid.adj[v][i];
                cands[nc++] = v;
                std::sort(cands.begin(), cands.begin() + nc, [&](int32_t u1, int32_t u2) {
                    return inst.dist(a, u1) < inst.dist(a, u2);
                });
                for (int c = 0; c < nc; ++c) {
                    int child_l = static_cast<int>(lnodes.size());
                    lnodes.push_back({l_idx, a, cands[c], depth + 1});
                    hnodes[h_idx].tree.push_back(child_l);
                }
            }

            fixed.clear();
            for (int cur = l_idx; cur != -1 && lnodes[cur].who != -1; cur = lnodes[cur].parent) {
                fixed.emplace_back(lnodes[cur].who, lnodes[cur].where);
            }

            if (!pibt.step_with_constraints(hnodes[h_idx].Q, hnodes[h_idx].order, fixed, Q_new)) {
                continue;
            }

            int64_t new_g = hnodes[h_idx].g + edge_cost(hnodes[h_idx].Q, Q_new);
            auto it = explored.find(Q_new);
            if (it == explored.end()) {
                int child_h = make_hnode(Q_new, h_idx, new_g);
                if (!found || hnodes[child_h].g + hnodes[child_h].h < best_soc) {
                    explored.emplace(hnodes[child_h].Q, child_h);
                    open_stack.push_back(child_h);
                }
            } else {
                int exist_h = it->second;
                if (anytime_refine && new_g < hnodes[exist_h].g) {
                    hnodes[exist_h].parent = h_idx;
                    hnodes[exist_h].g = new_g;
                    if (hnodes[exist_h].Q == inst.goals) {
                        extract_solution(exist_h);
                    } else if (!found || hnodes[exist_h].g + hnodes[exist_h].h < best_soc) {
                        open_stack.push_back(exist_h);
                    }
                }
            }
        }
        return found;
    }
};

// ============================================================================
// Exact Safe-Interval Path Planning (SIPP) + Dynamic Reservation Table
// Supports stay-at-target semantics, edge-swap avoidance, and CBS constraints.
// ============================================================================
struct SafeInterval {
    int lo;
    int hi;
};

struct ExtraConstraints {
    std::unordered_map<int32_t, std::vector<int>> v_forbid;
    std::unordered_map<int64_t, std::vector<int>> e_forbid; // key = (int64_t(u) << 2) | dir

    void add_vertex(int32_t v, int t) { v_forbid[v].push_back(t); }
    void add_edge(int32_t u, int dir, int t) {
        e_forbid[(static_cast<int64_t>(u) << 2) | dir].push_back(t);
    }
};

class SIPPEngine {
public:
    const Instance& inst;
    std::vector<std::vector<int>> v_occ;
    std::vector<int> v_perm;
    std::vector<std::array<std::vector<int>, 4>> e_occ;

    // Lazy safe-interval cache for base reservations (without CBS extra constraints)
    std::vector<std::vector<SafeInterval>> si_cache;
    std::vector<uint8_t> si_valid;

    // Reusable A* scratch (sparse reset over touched_verts)
    std::vector<std::vector<int>> best_g;
    std::vector<std::vector<int>> best_node;
    std::vector<int> touched_verts;

    struct SearchNode {
        int32_t v;
        int16_t si_idx;
        int g;
        int parent;
    };
    struct PQItem {
        int f;
        int h;
        int node_idx;
        bool operator>(const PQItem& o) const {
            if (f != o.f) return f > o.f;
            if (h != o.h) return h > o.h;
            return node_idx > o.node_idx;
        }
    };

    std::vector<SearchNode> nodes;
    std::vector<SafeInterval> tmp_s_buf;
    std::vector<SafeInterval> tmp_v_buf;
    std::vector<PQItem> pq_buf;

    explicit SIPPEngine(const Instance& instance)
        : inst(instance),
          v_occ(instance.grid.N),
          v_perm(instance.grid.N, INF_T),
          e_occ(instance.grid.N),
          si_cache(instance.grid.N),
          si_valid(instance.grid.N, 0),
          best_g(instance.grid.N),
          best_node(instance.grid.N) {
        touched_verts.reserve(2048);
        nodes.reserve(8192);
        tmp_s_buf.reserve(64);
        tmp_v_buf.reserve(64);
        pq_buf.reserve(4096);
    }

    void clear_all() {
        for (int v = 0; v < inst.grid.N; ++v) {
            v_occ[v].clear();
            v_perm[v] = INF_T;
            for (int d = 0; d < 4; ++d) e_occ[v][d].clear();
            si_valid[v] = 0;
        }
    }

    static inline void erase_one(std::vector<int>& vec, int val) {
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i] == val) {
                vec[i] = vec.back();
                vec.pop_back();
                return;
            }
        }
    }

    void add_path(const Path& p) {
        int L = static_cast<int>(p.size());
        for (int t = 0; t + 1 < L; ++t) {
            int u = p[t];
            int v = p[t + 1];
            v_occ[u].push_back(t);
            si_valid[u] = 0;
            if (u != v) {
                int d = inst.grid.dir_between(u, v);
                if (d >= 0) {
                    e_occ[v][d ^ 1].push_back(t);
                }
            }
        }
        int g = p.back();
        v_perm[g] = L - 1;
        si_valid[g] = 0;
    }

    void remove_path(const Path& p) {
        int L = static_cast<int>(p.size());
        for (int t = 0; t + 1 < L; ++t) {
            int u = p[t];
            int v = p[t + 1];
            erase_one(v_occ[u], t);
            si_valid[u] = 0;
            if (u != v) {
                int d = inst.grid.dir_between(u, v);
                if (d >= 0) {
                    erase_one(e_occ[v][d ^ 1], t);
                }
            }
        }
        int g = p.back();
        v_perm[g] = INF_T;
        si_valid[g] = 0;
    }

    void build_intervals_for_vertex(int v, const ExtraConstraints* extra, std::vector<SafeInterval>& out) {
        out.clear();
        int perm = v_perm[v];
        const auto& base = v_occ[v];
        const std::vector<int>* ext = nullptr;
        if (extra != nullptr) {
            auto it = extra->v_forbid.find(v);
            if (it != extra->v_forbid.end()) ext = &it->second;
        }
        if (base.empty() && ext == nullptr) {
            if (perm > 0) {
                out.push_back({0, (perm == INF_T) ? INF_T : (perm - 1)});
            }
            return;
        }
        thread_local std::vector<int> blocked;
        blocked.clear();
        for (int t : base) {
            if (t < perm) blocked.push_back(t);
        }
        if (ext != nullptr) {
            for (int t : *ext) {
                if (t < perm) blocked.push_back(t);
            }
        }
        std::sort(blocked.begin(), blocked.end());
        blocked.erase(std::unique(blocked.begin(), blocked.end()), blocked.end());

        int cur = 0;
        for (int b : blocked) {
            if (b > cur) {
                out.push_back({cur, b - 1});
            }
            cur = b + 1;
        }
        if (cur < perm) {
            out.push_back({cur, (perm == INF_T) ? INF_T : (perm - 1)});
        }
    }

    const std::vector<SafeInterval>& get_intervals(int v, const ExtraConstraints* extra, std::vector<SafeInterval>& tmp) {
        if (extra != nullptr && extra->v_forbid.find(v) != extra->v_forbid.end()) {
            build_intervals_for_vertex(v, extra, tmp);
            return tmp;
        }
        if (!si_valid[v]) {
            build_intervals_for_vertex(v, nullptr, si_cache[v]);
            si_valid[v] = 1;
        }
        return si_cache[v];
    }

    inline bool is_edge_blocked(int u, int dir, int t_dep, const ExtraConstraints* extra) const {
        for (int bt : e_occ[u][dir]) {
            if (bt == t_dep) return true;
        }
        if (extra != nullptr && !extra->e_forbid.empty()) {
            auto it = extra->e_forbid.find((static_cast<int64_t>(u) << 2) | dir);
            if (it != extra->e_forbid.end()) {
                for (int bt : it->second) {
                    if (bt == t_dep) return true;
                }
            }
        }
        return false;
    }

    // Exact SIPP planning for agent `a`. Returns true if valid path with cost <= f_limit found.
    bool plan(
        int a,
        int f_limit,
        Path& out_path,
        int& out_cost,
        const ExtraConstraints* extra = nullptr,
        int max_expansions = 120000) {
        int s = inst.starts[a];
        int goal = inst.goals[a];
        int h0 = static_cast<int>(inst.dist(a, s));
        if (h0 > f_limit) return false;

        const auto& si_s = get_intervals(s, extra, tmp_s_buf);
        if (si_s.empty() || si_s[0].lo > 0) return false;

        nodes.clear();
        touched_verts.clear();

        auto ensure_vert = [&](int v, size_t n_si) {
            if (best_g[v].empty()) {
                touched_verts.push_back(v);
            }
            if (best_g[v].size() < n_si) {
                best_g[v].resize(n_si, INF_T);
                best_node[v].resize(n_si, -1);
            }
        };

        ensure_vert(s, si_s.size());
        best_g[s][0] = 0;
        best_node[s][0] = 0;
        nodes.push_back({s, 0, 0, -1});

        pq_buf.clear();
        pq_buf.push_back({h0, h0, 0});
        auto pq_cmp = std::greater<PQItem>{};

        int goal_node = -1;
        int expansions = 0;

        while (!pq_buf.empty()) {
            std::pop_heap(pq_buf.begin(), pq_buf.end(), pq_cmp);
            PQItem top = pq_buf.back();
            pq_buf.pop_back();
            if (top.f > f_limit) break;

            const SearchNode cur = nodes[top.node_idx];
            if (cur.g != best_g[cur.v][cur.si_idx]) continue;

            const auto& si_u = get_intervals(cur.v, extra, tmp_s_buf);
            const SafeInterval iu = si_u[cur.si_idx];

            if (cur.v == goal && iu.hi == INF_T) {
                goal_node = top.node_idx;
                break;
            }
            if (++expansions > max_expansions) break;

            int u = cur.v;
            int t_u = cur.g;
            int max_dep = std::min(iu.hi, f_limit - 1);

            for (int d = 0; d < 4; ++d) {
                int v = inst.grid.dir_nbr[u][d];
                if (v < 0) continue;
                int hv = static_cast<int>(inst.dist(a, v));
                if (hv == INF_DIST) continue;
                int max_arr = f_limit - hv;
                if (max_arr < t_u + 1) continue;

                const auto& si_v = get_intervals(v, extra, tmp_v_buf);
                if (si_v.empty()) continue;

                int max_reach_arr = (max_dep == INF_T) ? max_arr : std::min(max_arr, max_dep + 1);
                for (int si_i = 0; si_i < static_cast<int>(si_v.size()); ++si_i) {
                    const SafeInterval iv = si_v[si_i];
                    if (iv.hi < t_u + 1) continue;
                    if (iv.lo > max_reach_arr) break;

                    int t_arr = std::max(t_u + 1, iv.lo);
                    int t_dep = t_arr - 1;
                    int lim_arr = std::min(iv.hi, max_reach_arr);

                    while (t_arr <= lim_arr && is_edge_blocked(u, d, t_dep, extra)) {
                        ++t_arr;
                        ++t_dep;
                    }
                    if (t_arr > lim_arr) continue;

                    ensure_vert(v, si_v.size());
                    if (t_arr < best_g[v][si_i]) {
                        best_g[v][si_i] = t_arr;
                        int nid = static_cast<int>(nodes.size());
                        best_node[v][si_i] = nid;
                        nodes.push_back({v, static_cast<int16_t>(si_i), t_arr, top.node_idx});
                        pq_buf.push_back({t_arr + hv, hv, nid});
                        std::push_heap(pq_buf.begin(), pq_buf.end(), pq_cmp);
                    }
                }
            }
        }

        bool found = (goal_node != -1);
        if (found) {
            std::vector<std::pair<int32_t, int>> chain;
            for (int cur = goal_node; cur != -1; cur = nodes[cur].parent) {
                chain.emplace_back(nodes[cur].v, nodes[cur].g);
            }
            std::reverse(chain.begin(), chain.end());
            int total_t = chain.back().second;
            out_path.assign(static_cast<size_t>(total_t) + 1, -1);
            for (size_t i = 0; i < chain.size(); ++i) {
                int v = chain[i].first;
                int t_start = chain[i].second;
                int t_end = (i + 1 < chain.size()) ? (chain[i + 1].second - 1) : total_t;
                for (int t = t_start; t <= t_end; ++t) out_path[t] = v;
            }
            trim_path(out_path, goal);
            out_cost = static_cast<int>(out_path.size()) - 1;
        }

        for (int v : touched_verts) {
            best_g[v].clear();
            best_node[v].clear();
        }
        touched_verts.clear();
        return found;
    }
};

// ============================================================================
// Exact Small-Group Windowed Conflict-Based Search (CBS over SIPP)
// Finds strictly lower-SoC joint plans for coupled subsets S (|S| <= 6)
// that NO single priority ordering can represent!
// ============================================================================
struct CBSConflict {
    bool is_edge = false;
    int a1 = -1;
    int a2 = -1;
    int32_t v1 = -1;
    int32_t v2 = -1;
    int t = -1;
};

static bool find_first_group_conflict(
    const std::vector<Path>& sub_paths,
    CBSConflict& out_conf) {
    const int M = static_cast<int>(sub_paths.size());
    int t_max = 0;
    for (int i = 0; i < M; ++i) {
        int len = static_cast<int>(sub_paths[i].size()) - 1;
        if (len > t_max) t_max = len;
    }
    for (int t = 1; t <= t_max; ++t) {
        for (int i = 0; i < M; ++i) {
            int pi_prev = (t - 1 < static_cast<int>(sub_paths[i].size())) ? sub_paths[i][t - 1] : sub_paths[i].back();
            int pi_curr = (t < static_cast<int>(sub_paths[i].size())) ? sub_paths[i][t] : sub_paths[i].back();
            for (int j = i + 1; j < M; ++j) {
                int pj_prev = (t - 1 < static_cast<int>(sub_paths[j].size())) ? sub_paths[j][t - 1] : sub_paths[j].back();
                int pj_curr = (t < static_cast<int>(sub_paths[j].size())) ? sub_paths[j][t] : sub_paths[j].back();
                if (pi_curr == pj_curr) {
                    out_conf = {false, i, j, pi_curr, -1, t};
                    return true;
                }
                if (pi_prev == pj_curr && pi_curr == pj_prev) {
                    out_conf = {true, i, j, pi_prev, pi_curr, t - 1};
                    return true;
                }
            }
        }
    }
    return false;
}

static bool solve_small_group_cbs(
    const Instance& inst,
    SIPPEngine& sipp,
    const std::vector<int>& subset,
    int64_t best_sub_soc,
    std::vector<Path>& best_sub_paths,
    int64_t& out_new_soc,
    int max_ct_nodes = 40) {
    const int M = static_cast<int>(subset.size());
    struct CTNode {
        std::vector<ExtraConstraints> cons;
        std::vector<Path> paths;
        std::vector<int> costs;
        int64_t soc = 0;
    };

    CTNode root;
    root.cons.resize(M);
    root.paths.resize(M);
    root.costs.resize(M, 0);
    int64_t sum_lb = 0;
    for (int i = 0; i < M; ++i) sum_lb += inst.dist(subset[i], inst.starts[subset[i]]);

    int64_t cur_soc = 0;
    for (int i = 0; i < M; ++i) {
        int a = subset[i];
        int64_t rem_exact = 0;
        for (int j = i + 1; j < M; ++j) rem_exact += inst.dist(subset[j], inst.starts[subset[j]]);
        int flim = static_cast<int>(best_sub_soc - 1 - cur_soc - rem_exact);
        if (flim < static_cast<int>(inst.dist(a, inst.starts[a]))) return false;
        if (!sipp.plan(a, flim, root.paths[i], root.costs[i], nullptr, 12000)) return false;
        cur_soc += root.costs[i];
    }
    root.soc = cur_soc;
    if (root.soc >= best_sub_soc) return false;

    std::vector<CTNode> pool;
    pool.reserve(max_ct_nodes + 4);
    pool.push_back(std::move(root));

    struct CTPQ {
        int64_t soc;
        int idx;
        bool operator>(const CTPQ& o) const { return soc > o.soc; }
    };
    std::priority_queue<CTPQ, std::vector<CTPQ>, std::greater<CTPQ>> pq;
    pq.push({pool[0].soc, 0});

    int expanded = 0;
    while (!pq.empty() && expanded < max_ct_nodes) {
        CTPQ top = pq.top();
        pq.pop();
        if (top.soc >= best_sub_soc) break;

        CBSConflict conf;
        if (!find_first_group_conflict(pool[top.idx].paths, conf)) {
            // Exact optimal conflict-free joint plan found!
            best_sub_paths = std::move(pool[top.idx].paths);
            out_new_soc = pool[top.idx].soc;
            return true;
        }
        ++expanded;

        for (int branch = 0; branch < 2; ++branch) {
            if (static_cast<int>(pool.size()) >= max_ct_nodes * 2 + 2) break;
            CTNode child = pool[top.idx];
            int local_a = (branch == 0) ? conf.a1 : conf.a2;
            int global_a = subset[local_a];
            if (!conf.is_edge) {
                child.cons[local_a].add_vertex(conf.v1, conf.t);
            } else {
                int u = (branch == 0) ? conf.v1 : conf.v2;
                int v = (branch == 0) ? conf.v2 : conf.v1;
                int d = inst.grid.dir_between(u, v);
                if (d >= 0) child.cons[local_a].add_edge(u, d, conf.t);
            }

            int64_t other_soc = child.soc - child.costs[local_a];
            int flim = static_cast<int>(best_sub_soc - 1 - other_soc);
            Path new_p;
            int new_c = 0;
            if (sipp.plan(global_a, flim, new_p, new_c, &child.cons[local_a], 10000)) {
                child.paths[local_a] = std::move(new_p);
                child.costs[local_a] = new_c;
                child.soc = other_soc + new_c;
                if (child.soc < best_sub_soc) {
                    int cid = static_cast<int>(pool.size());
                    pool.push_back(std::move(child));
                    pq.push({pool[cid].soc, cid});
                }
            }
        }
    }
    return false;
}

// ============================================================================
// MAPF-LNS / BW-MAPF-PRISM Optimizer
// ============================================================================
struct RunMetrics {
    bool solved = false;
    int64_t init_soc = INF_T;
    int64_t best_soc = INF_T;
    int best_makespan = INF_T;
    int lns_iters = 0;
    int lns_accepts = 0;
    int cbs_calls = 0;
    int cbs_wins = 0;
    std::array<int, 4> op_calls = {0, 0, 0, 0};
    std::array<int, 4> op_wins = {0, 0, 0, 0};
    double elapsed_s = 0.0;
    Paths best_paths;
};

struct CellVisitIndex {
    // Maps cell v -> list of agents currently visiting v (O(path_len) flat stamp updates)
    std::vector<std::vector<int>> cell_agents;
    std::vector<int> mark;
    int cur_mark = 0;

    explicit CellVisitIndex(int N, int /*K*/) : cell_agents(N), mark(N, 0) {}

    void rebuild(const Paths& paths) {
        for (auto& vec : cell_agents) vec.clear();
        const int K = static_cast<int>(paths.size());
        for (int a = 0; a < K; ++a) {
            add_agent(a, paths[a]);
        }
    }

    void remove_agent(int a, const Path& p) {
        ++cur_mark;
        for (int v : p) {
            if (mark[v] != cur_mark) {
                mark[v] = cur_mark;
                SIPPEngine::erase_one(cell_agents[v], a);
            }
        }
    }

    void add_agent(int a, const Path& p) {
        ++cur_mark;
        for (int v : p) {
            if (mark[v] != cur_mark) {
                mark[v] = cur_mark;
                cell_agents[v].push_back(a);
            }
        }
    }
};

// Fast Prioritized Planning with exact SIPP + Failing-Agent Priority Promotion
// (orders open-bay goals first and corridor goals last to prevent corridor sealing,
//  and promotes any blocked agent to the front if a conflict occurs).
static bool try_prioritized_sipp(
    const Instance& inst,
    XorShift64& rng,
    Clock::time_point t0,
    double deadline_s,
    Paths& out_paths,
    int64_t& out_soc,
    int& out_mk) {
    const int K = inst.K;
    std::vector<int> order(K);
    std::iota(order.begin(), order.end(), 0);
    std::vector<uint32_t> tie(K);
    for (int a = 0; a < K; ++a) tie[a] = static_cast<uint32_t>(rng.next_u64());

    // Initial order: high goal degree first (never seal 1-wide corridors early!), then shorter BFS
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        uint8_t dga = inst.grid.deg[inst.goals[a]];
        uint8_t dgb = inst.grid.deg[inst.goals[b]];
        if (dga != dgb) return dga > dgb;
        uint16_t da = inst.dist(a, inst.starts[a]);
        uint16_t db = inst.dist(b, inst.starts[b]);
        if (da != db) return da > db;
        return tie[a] < tie[b];
    });

    SIPPEngine sipp(inst);
    const int max_exp = (inst.grid.N >= 12000) ? 20000 : 25000;

    for (int attempt = 0; attempt < 15; ++attempt) {
        if (elapsed_sec(t0) >= deadline_s) return false;
        if (attempt > 0) sipp.clear_all();
        Paths cand(K);
        int64_t soc = 0;
        int mk = 0;
        int fail_pos = -1;
        for (int idx = 0; idx < K; ++idx) {
            if ((idx & 15) == 0 && elapsed_sec(t0) >= deadline_s) return false;
            int a = order[idx];
            int h_a = static_cast<int>(inst.dist(a, inst.starts[a]));
            int flim = h_a + std::min(400, std::max(80, h_a));
            int c = 0;
            if (!sipp.plan(a, flim, cand[a], c, nullptr, max_exp)) {
                fail_pos = idx;
                break;
            }
            sipp.add_path(cand[a]);
            soc += c;
            if (c > mk) mk = c;
        }
        if (fail_pos == -1) {
            out_paths = std::move(cand);
            out_soc = soc;
            out_mk = mk;
            return true;
        }
        // Promote failing agent to front so earlier agents route around it
        int fa = order[fail_pos];
        order.erase(order.begin() + fail_pos);
        order.insert(order.begin(), fa);
    }
    return false;
}

static RunMetrics run_worker(
    const Instance& inst,
    const std::string& mode,
    double time_limit,
    uint64_t seed) {
    RunMetrics res;
    auto t0 = Clock::now();
    XorShift64 rng(seed);
    const int K = inst.K;

    // ------------------------------------------------------------------------
    // Mode 1: PIBT (Anytime Multi-Seed PIBT with Swap Escape)
    // ------------------------------------------------------------------------
    if (mode == "pibt") {
        int max_steps = std::min(3000, std::max(400, 4 * inst.lb_makespan + 250));
        int restarts = 0;
        while (elapsed_sec(t0) < time_limit) {
            PIBTEngine pibt(inst, rng.next_u64());
            Paths cand;
            int64_t soc = INF_T;
            int mk = INF_T;
            if (pibt.solve_single_run(max_steps, cand, soc, mk)) {
                if (!res.solved) res.init_soc = soc;
                res.solved = true;
                if (soc < res.best_soc) {
                    res.best_soc = soc;
                    res.best_makespan = mk;
                    res.best_paths = std::move(cand);
                }
            }
            ++restarts;
            if (res.solved && res.best_soc == inst.lb_soc) break;
            if (restarts >= 256) break;
        }
        res.lns_iters = restarts;
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    // ------------------------------------------------------------------------
    // Mode 2: LaCAM (Complete LaCAM / Anytime LaCAM*)
    // ------------------------------------------------------------------------
    if (mode == "lacam") {
        int restarts = 0;
        while (elapsed_sec(t0) < time_limit) {
            LaCAMSolver lacam(inst, rng.next_u64());
            bool ok = lacam.solve_once(t0, time_limit, true, 120000, res.best_paths, res.best_soc, res.best_makespan);
            if (ok && !res.solved) {
                res.solved = true;
                res.init_soc = res.best_soc;
            }
            ++restarts;
            if (res.solved && res.best_soc == inst.lb_soc) break;
            if (!ok && elapsed_sec(t0) >= time_limit * 0.95) break;
            // After first anytime pass, spend remaining budget on diverse seeds
            if (restarts >= 64) break;
        }
        res.lns_iters = restarts;
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    // ------------------------------------------------------------------------
    // Unified Fair Hybrid Initializer for BOTH lns_random and bw_mapf_prism:
    // 1. Fast Prioritized Planning (PP-SIPP) with tight time cap (excels on
    //    warehouses/cities/mazes with near-LB starting SoC)
    // 2. Fallback: Fast PIBT + Swap (excels on dense random/room maps)
    // 3. Fallback: Complete LaCAM (guarantees completeness on gridlocked maps)
    // Both arms share the exact same seed & initializer for 100% fair ablation!
    // ------------------------------------------------------------------------
    int pibt_max_steps = std::min(2500, std::max(400, 4 * inst.lb_makespan + 250));
    double pp_deadline = std::min(time_limit * 0.40, 1.50);
    {
        Paths cand;
        int64_t soc = INF_T;
        int mk = INF_T;
        if (try_prioritized_sipp(inst, rng, t0, pp_deadline, cand, soc, mk)) {
            res.solved = true;
            res.init_soc = soc;
            res.best_soc = soc;
            res.best_makespan = mk;
            res.best_paths = std::move(cand);
        }
    }
    if (!res.solved && elapsed_sec(t0) < time_limit) {
        PIBTEngine pibt0(inst, rng.next_u64());
        Paths cand;
        int64_t soc = INF_T;
        int mk = INF_T;
        if (pibt0.solve_single_run(pibt_max_steps, cand, soc, mk)) {
            res.solved = true;
            res.init_soc = soc;
            res.best_soc = soc;
            res.best_makespan = mk;
            res.best_paths = std::move(cand);
        }
    }
    if (!res.solved && elapsed_sec(t0) < time_limit) {
        LaCAMSolver lacam(inst, rng.next_u64());
        if (lacam.solve_once(t0, time_limit, false, 200000, res.best_paths, res.best_soc, res.best_makespan)) {
            res.solved = true;
            res.init_soc = res.best_soc;
        }
    }
    if (!res.solved && elapsed_sec(t0) < time_limit) {
        LaCAMSolver lacam2(inst, rng.next_u64());
        if (lacam2.solve_once(t0, time_limit, false, 250000, res.best_paths, res.best_soc, res.best_makespan)) {
            res.solved = true;
            res.init_soc = res.best_soc;
        }
    }
    if (!res.solved) {
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    if (res.best_soc == inst.lb_soc || elapsed_sec(t0) >= time_limit) {
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    // ------------------------------------------------------------------------
    // Build SIPP Reservation Table + Cell Visit Index
    // ------------------------------------------------------------------------
    Paths cur_paths = res.best_paths;
    std::vector<int> cur_costs(K);
    std::vector<int> cur_delays(K);
    int64_t cur_soc = 0;
    for (int a = 0; a < K; ++a) {
        trim_path(cur_paths[a], inst.goals[a]);
        cur_costs[a] = static_cast<int>(cur_paths[a].size()) - 1;
        cur_delays[a] = cur_costs[a] - static_cast<int>(inst.dist(a, inst.starts[a]));
        cur_soc += cur_costs[a];
    }

    SIPPEngine sipp(inst);
    for (int a = 0; a < K; ++a) sipp.add_path(cur_paths[a]);

    CellVisitIndex cidx(inst.grid.N, K);
    if (mode == "bw_mapf_prism") cidx.rebuild(cur_paths);

    // Adaptive Bandit Weights for the 4 PRISM Destroy Operators
    std::array<double, 4> op_weight = {1.5, 1.3, 1.1, 1.0};
    std::vector<int> subset;
    subset.reserve(24);
    std::vector<uint8_t> in_sub(K, 0);
    std::vector<int> order;
    order.reserve(24);

    auto pick_delayed_seed = [&]() -> int {
        double total_w = 0.0;
        for (int a = 0; a < K; ++a) {
            double d = static_cast<double>(cur_delays[a]);
            total_w += (d > 0.0) ? (d * d + 1.0) : 0.05;
        }
        double r = rng.uniform01() * total_w;
        double acc = 0.0;
        for (int a = 0; a < K; ++a) {
            double d = static_cast<double>(cur_delays[a]);
            acc += (d > 0.0) ? (d * d + 1.0) : 0.05;
            if (acc >= r) return a;
        }
        return rng.next_int(K);
    };

    auto add_to_subset = [&](int a) {
        if (!in_sub[a]) {
            in_sub[a] = 1;
            subset.push_back(a);
        }
    };

    auto clear_subset = [&]() {
        for (int a : subset) in_sub[a] = 0;
        subset.clear();
    };

    // Helper: pick random neighbor agent sharing cells with agent a
    auto collect_blocking_on_bfs_corridor = [&](int seed_a, int target_m) {
        add_to_subset(seed_a);
        int v = inst.starts[seed_a];
        int g = inst.goals[seed_a];
        int steps = 0;
        int max_walk = static_cast<int>(inst.dist(seed_a, v)) + 4;
        while (v != g && steps < max_walk && static_cast<int>(subset.size()) < target_m) {
            const auto& ags = cidx.cell_agents[v];
            if (!ags.empty()) {
                int start_idx = rng.next_int(static_cast<int>(ags.size()));
                for (size_t k = 0; k < ags.size() && static_cast<int>(subset.size()) < target_m; ++k) {
                    int b = ags[(start_idx + k) % ags.size()];
                    if (!in_sub[b]) {
                        // Prefer agents that actually pass v near seed_a's ideal time or hold goal v
                        add_to_subset(b);
                        if (rng.uniform01() < 0.55) break;
                    }
                }
            }
            // Step along shortest BFS gradient with slight random tie-break
            uint16_t best_d = INF_DIST;
            std::array<int32_t, 4> best_ns;
            int nb_cnt = 0;
            uint8_t dg = inst.grid.deg[v];
            for (uint8_t i = 0; i < dg; ++i) {
                int u = inst.grid.adj[v][i];
                uint16_t du = inst.dist(seed_a, u);
                if (du < best_d) {
                    best_d = du;
                    nb_cnt = 0;
                    best_ns[nb_cnt++] = u;
                } else if (du == best_d) {
                    best_ns[nb_cnt++] = u;
                }
            }
            if (nb_cnt == 0) break;
            v = best_ns[rng.next_int(nb_cnt)];
            ++steps;
        }
    };

    auto build_destroy_subset = [&](int op, int target_m) {
        clear_subset();
        target_m = std::min(target_m, K);
        if (mode == "lns_random") {
            while (static_cast<int>(subset.size()) < target_m) {
                add_to_subset(rng.next_int(K));
            }
            return;
        }

        int seed_a = pick_delayed_seed();
        if (op == 0) {
            // Op 0: Delay-Chain Causal Destroy along BFS corridor + transitive expansion
            collect_blocking_on_bfs_corridor(seed_a, target_m);
            int expand_idx = 1;
            while (static_cast<int>(subset.size()) < target_m && expand_idx < static_cast<int>(subset.size())) {
                collect_blocking_on_bfs_corridor(subset[expand_idx], target_m);
                ++expand_idx;
            }
        } else if (op == 1) {
            // Op 1: Spatial-Temporal Bottleneck / Wait-Point Destroy
            add_to_subset(seed_a);
            const auto& p = cur_paths[seed_a];
            int wait_v = p[rng.next_int(static_cast<int>(p.size()))];
            for (size_t t = 1; t < p.size(); ++t) {
                if (p[t] == p[t - 1] || inst.dist(seed_a, p[t]) >= inst.dist(seed_a, p[t - 1])) {
                    wait_v = p[t];
                    if (rng.uniform01() < 0.45) break;
                }
            }
            // BFS around wait_v (radius up to 3) collecting visiting agents
            std::deque<std::pair<int, int>> q;
            std::unordered_set<int> vis;
            q.emplace_back(wait_v, 0);
            vis.insert(wait_v);
            while (!q.empty() && static_cast<int>(subset.size()) < target_m) {
                auto [u, rad] = q.front();
                q.pop_front();
                const auto& ags = cidx.cell_agents[u];
                if (!ags.empty()) {
                    int off = rng.next_int(static_cast<int>(ags.size()));
                    for (size_t k = 0; k < ags.size() && static_cast<int>(subset.size()) < target_m; ++k) {
                        add_to_subset(ags[(off + k) % ags.size()]);
                    }
                }
                if (rad < 3) {
                    uint8_t dg = inst.grid.deg[u];
                    for (uint8_t i = 0; i < dg; ++i) {
                        int nxt = inst.grid.adj[u][i];
                        if (vis.insert(nxt).second) q.emplace_back(nxt, rad + 1);
                    }
                }
            }
        } else if (op == 2) {
            // Op 2: Coupled Goal-Blocking & Tight Pairwise Interaction Destroy (CBS-friendly!)
            add_to_subset(seed_a);
            int ga = inst.goals[seed_a];
            for (int b : cidx.cell_agents[ga]) {
                if (static_cast<int>(subset.size()) >= target_m) break;
                add_to_subset(b);
            }
            const auto& pa = cur_paths[seed_a];
            for (int tries = 0; tries < 12 && static_cast<int>(subset.size()) < target_m; ++tries) {
                int v = pa[rng.next_int(static_cast<int>(pa.size()))];
                const auto& ags = cidx.cell_agents[v];
                if (!ags.empty()) add_to_subset(ags[rng.next_int(static_cast<int>(ags.size()))]);
            }
        } else {
            // Op 3: Intersecting Random-Walk Destroy
            add_to_subset(seed_a);
            int cur_a = seed_a;
            int guard = 0;
            while (static_cast<int>(subset.size()) < target_m && guard < 40) {
                ++guard;
                const auto& p = cur_paths[cur_a];
                int v = p[rng.next_int(static_cast<int>(p.size()))];
                const auto& ags = cidx.cell_agents[v];
                if (!ags.empty()) {
                    int nxt_a = ags[rng.next_int(static_cast<int>(ags.size()))];
                    add_to_subset(nxt_a);
                    cur_a = nxt_a;
                }
            }
        }

        // Fill remaining slots with delayed agents if graph neighborhood was sparse
        int fill_guard = 0;
        while (static_cast<int>(subset.size()) < target_m && fill_guard < 30) {
            ++fill_guard;
            add_to_subset(pick_delayed_seed());
        }
    };

    // Adaptive LNS neighborhood & SIPP expansion budgets scaled to map size
    const bool large_map = (inst.grid.N >= 12000 || inst.lb_makespan >= 180);
    const int sipp_max_exp = large_map ? 9000 : 25000;
    const int cbs_max_ct = large_map ? 14 : 28;
    const double cbs_time_cap = time_limit * 0.10; // Never spend >10% wall time in CBS
    double cbs_time_used = 0.0;

    // Main LNS Loop
    int stagnant_iters = 0;
    std::vector<Path> best_cand_paths;
    std::vector<Path> trial_paths;
    std::vector<int> trial_costs;

    while (elapsed_sec(t0) < time_limit) {
        if (cur_soc <= inst.lb_soc) break;

        int op = 0;
        int target_m = 8;
        if (mode == "lns_random") {
            target_m = large_map ? (5 + rng.next_int(7)) : (8 + rng.next_int(9));
        } else {
            // Softmax / proportional sampling over adaptive bandit weights
            double wsum = op_weight[0] + op_weight[1] + op_weight[2] + op_weight[3];
            double r = rng.uniform01() * wsum;
            double acc = 0.0;
            for (int i = 0; i < 4; ++i) {
                acc += op_weight[i];
                if (acc >= r) {
                    op = i;
                    break;
                }
            }
            if (op == 2) {
                target_m = large_map ? (3 + rng.next_int(3)) : (4 + rng.next_int(3)); // [3..5] or [4..6], CBS-ready!
            } else if (large_map) {
                int boost = (stagnant_iters > 120) ? 3 : 0;
                target_m = 4 + rng.next_int(6) + boost; // [4..9] or [7..12]
            } else {
                int boost = (stagnant_iters > 200) ? 4 : 0;
                target_m = 6 + rng.next_int(9) + boost; // [6..14] or [10..18]
            }
        }
        target_m = std::min(target_m, K);
        if (target_m < 2) break;

        build_destroy_subset(op, target_m);
        const int M = static_cast<int>(subset.size());

        int64_t old_sub_soc = 0;
        int64_t sub_lb = 0;
        for (int a : subset) {
            old_sub_soc += cur_costs[a];
            sub_lb += inst.dist(a, inst.starts[a]);
        }
        if (old_sub_soc <= sub_lb) {
            ++res.lns_iters;
            continue;
        }

        // Remove subset from SIPP reservation table
        for (int a : subset) sipp.remove_path(cur_paths[a]);

        int64_t best_sub_soc = old_sub_soc;
        bool improved_or_tie = false;
        bool strict_improved = false;
        best_cand_paths.clear();

        // Fast 1-order SIPP per iter (alternating delay-desc / shortest-BFS / random)
        // with optional 2nd order ONLY on small subsets (M <= 6) when 1st didn't strictly improve!
        int max_orders = (mode == "bw_mapf_prism" && !large_map && M <= 6) ? 2 : 1;
        order = subset;

        for (int ord_try = 0; ord_try < max_orders; ++ord_try) {
            if (elapsed_sec(t0) >= time_limit) break;
            int ord_mode = (ord_try == 0) ? (res.lns_iters % 3) : 2;
            if (mode == "bw_mapf_prism" && ord_mode == 0) {
                // Highest delay first (gives bottlenecked agents first pick)
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    if (cur_delays[a] != cur_delays[b]) return cur_delays[a] > cur_delays[b];
                    return cur_costs[a] > cur_costs[b];
                });
            } else if (mode == "bw_mapf_prism" && ord_mode == 1) {
                // Shortest BFS path first (gets short blockers out of corridors)
                std::sort(order.begin(), order.end(), [&](int a, int b) {
                    uint16_t da = inst.dist(a, inst.starts[a]);
                    uint16_t db = inst.dist(b, inst.starts[b]);
                    if (da != db) return da < db;
                    return cur_delays[a] > cur_delays[b];
                });
            } else {
                // Randomized order
                for (int i = M - 1; i > 0; --i) {
                    std::swap(order[i], order[rng.next_int(i + 1)]);
                }
            }

            trial_paths.assign(M, Path{});
            trial_costs.assign(M, 0);
            int64_t rem_lb = sub_lb;
            int64_t acc_soc = 0;
            int planned = 0;
            bool ok = true;

            for (int i = 0; i < M; ++i) {
                if (elapsed_sec(t0) >= time_limit) {
                    ok = false;
                    break;
                }
                int a = order[i];
                int h_a = static_cast<int>(inst.dist(a, inst.starts[a]));
                rem_lb -= h_a;
                int64_t cap = strict_improved ? (best_sub_soc - 1) : best_sub_soc;
                int flim = static_cast<int>(cap - acc_soc - rem_lb);
                if (large_map && mode == "bw_mapf_prism") {
                    flim = std::min(flim, cur_costs[a] + 16);
                }
                if (flim < h_a) {
                    ok = false;
                    break;
                }
                int c = 0;
                if (!sipp.plan(a, flim, trial_paths[i], c, nullptr, sipp_max_exp)) {
                    ok = false;
                    break;
                }
                trial_costs[i] = c;
                acc_soc += c;
                sipp.add_path(trial_paths[i]);
                ++planned;
            }

            // Rollback temporary reservations from this order trial
            for (int i = planned - 1; i >= 0; --i) {
                sipp.remove_path(trial_paths[i]);
            }

            if (ok && (acc_soc < best_sub_soc || (!strict_improved && acc_soc == best_sub_soc && ord_try == 0))) {
                best_cand_paths.assign(M, Path{});
                for (int i = 0; i < M; ++i) {
                    int a = order[i];
                    for (int j = 0; j < M; ++j) {
                        if (subset[j] == a) {
                            best_cand_paths[j] = std::move(trial_paths[i]);
                            break;
                        }
                    }
                }
                if (acc_soc < best_sub_soc) strict_improved = true;
                best_sub_soc = acc_soc;
                improved_or_tie = true;
                if (best_sub_soc == sub_lb) break;
            }
            if (strict_improved) break;
        }

        // Exact Small-Group Windowed CBS-SIPP (Time-Budgeted <= 10% wall time!)
        if (mode == "bw_mapf_prism" && M <= 5 && best_sub_soc > sub_lb &&
            (best_sub_soc - sub_lb) <= 40 && cbs_time_used < cbs_time_cap &&
            (op == 2 || (res.lns_iters % 11 == 0)) && elapsed_sec(t0) < time_limit * 0.96) {
            auto t_cbs = Clock::now();
            ++res.cbs_calls;
            std::vector<Path> cbs_paths;
            int64_t cbs_soc = INF_T;
            if (solve_small_group_cbs(inst, sipp, subset, best_sub_soc, cbs_paths, cbs_soc, cbs_max_ct)) {
                ++res.cbs_wins;
                best_sub_soc = cbs_soc;
                best_cand_paths = std::move(cbs_paths);
                strict_improved = true;
                improved_or_tie = true;
            }
            cbs_time_used += elapsed_sec(t_cbs);
        }

        // Commit or Rollback
        ++res.lns_iters;
        if (mode == "bw_mapf_prism") ++res.op_calls[op];

        if (improved_or_tie && !best_cand_paths.empty()) {
            int64_t delta = old_sub_soc - best_sub_soc;
            if (mode == "bw_mapf_prism") {
                for (int i = 0; i < M; ++i) cidx.remove_agent(subset[i], cur_paths[subset[i]]);
            }
            for (int i = 0; i < M; ++i) {
                int a = subset[i];
                cur_paths[a] = std::move(best_cand_paths[i]);
                cur_costs[a] = static_cast<int>(cur_paths[a].size()) - 1;
                cur_delays[a] = cur_costs[a] - static_cast<int>(inst.dist(a, inst.starts[a]));
                sipp.add_path(cur_paths[a]);
                if (mode == "bw_mapf_prism") cidx.add_agent(a, cur_paths[a]);
            }
            cur_soc -= delta;
            if (delta > 0) {
                ++res.lns_accepts;
                stagnant_iters = 0;
                if (mode == "bw_mapf_prism") {
                    ++res.op_wins[op];
                    double rwd = std::min(5.0, static_cast<double>(delta) / std::max(1, M));
                    op_weight[op] = 0.90 * op_weight[op] + 0.10 * (1.0 + 2.5 * rwd);
                }
                if (cur_soc < res.best_soc) {
                    res.best_soc = cur_soc;
                    int mk = 0;
                    for (int a = 0; a < K; ++a) {
                        if (cur_costs[a] > mk) mk = cur_costs[a];
                    }
                    res.best_makespan = mk;
                    res.best_paths = cur_paths;
                }
            } else {
                ++stagnant_iters;
            }
        } else {
            // Rollback original paths into SIPP reservation table
            for (int a : subset) sipp.add_path(cur_paths[a]);
            ++stagnant_iters;
            if (mode == "bw_mapf_prism") {
                op_weight[op] = std::max(0.25, op_weight[op] * 0.992);
            }
        }
    }

    res.elapsed_s = elapsed_sec(t0);
    return res;
}

bool write_paths_file(const Instance& inst, const Paths& paths, const std::string& out_path) {
    std::ofstream out(out_path);
    if (!out) return false;
    const int W = inst.grid.W;
    for (int a = 0; a < inst.K; ++a) {
        out << "Agent " << a << ": ";
        const auto& p = paths[a];
        for (size_t t = 0; t < p.size(); ++t) {
            if (t > 0) out << "->";
            int x = p[t] % W;
            int y = p[t] / W;
            out << "(" << x << "," << y << ")";
        }
        out << "\n";
    }
    return true;
}

} // namespace mapf

int main(int argc, char** argv) {
    std::string map_path;
    std::string scen_path;
    std::string out_paths_file;
    std::string mode = "bw_mapf_prism";
    int agents = 50;
    double time_limit = 5.0;
    int threads = 1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--map" && i + 1 < argc) map_path = argv[++i];
        else if (arg == "--scen" && i + 1 < argc) scen_path = argv[++i];
        else if (arg == "--agents" && i + 1 < argc) agents = std::stoi(argv[++i]);
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--out-paths" && i + 1 < argc) out_paths_file = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (map_path.empty() || scen_path.empty()) {
        std::cerr << "Usage: bw_mapf_prism --map <file> --scen <file> --agents <k> "
                  << "--mode <pibt|lacam|lns_random|bw_mapf_prism> --time <sec> "
                  << "[--threads <n>] [--seed <s>] [--out-paths <file>]\n";
        return 2;
    }

    auto t_total = mapf::Clock::now();
    mapf::Instance inst;
    if (!inst.grid.load_map(map_path)) {
        std::cerr << "Failed to load map: " << map_path << "\n";
        return 3;
    }
    if (!inst.load_scen(scen_path, agents)) {
        std::cerr << "Failed to load scen: " << scen_path << "\n";
        return 4;
    }
    if (!inst.precompute_distances(threads)) {
        std::cerr << "Unreachable start/goal pair in scenario\n";
        return 5;
    }
    double prep_s = mapf::elapsed_sec(t_total);

    mapf::RunMetrics best;
    if (threads == 1) {
        best = mapf::run_worker(inst, mode, time_limit, seed);
    } else {
        std::vector<mapf::RunMetrics> results(threads);
#ifdef _OPENMP
        omp_set_num_threads(threads);
#pragma omp parallel for schedule(static, 1)
#endif
        for (int w = 0; w < threads; ++w) {
            uint64_t w_seed = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(w + 1);
            results[w] = mapf::run_worker(inst, mode, time_limit, w_seed);
        }
        int total_iters = 0, total_acc = 0, total_cbs_calls = 0, total_cbs_wins = 0;
        std::array<int, 4> sum_op_c = {0, 0, 0, 0};
        std::array<int, 4> sum_op_w = {0, 0, 0, 0};
        for (int w = 0; w < threads; ++w) {
            total_iters += results[w].lns_iters;
            total_acc += results[w].lns_accepts;
            total_cbs_calls += results[w].cbs_calls;
            total_cbs_wins += results[w].cbs_wins;
            for (int o = 0; o < 4; ++o) {
                sum_op_c[o] += results[w].op_calls[o];
                sum_op_w[o] += results[w].op_wins[o];
            }
            if (results[w].solved && (!best.solved || results[w].best_soc < best.best_soc)) {
                best = std::move(results[w]);
            }
        }
        best.lns_iters = total_iters;
        best.lns_accepts = total_acc;
        best.cbs_calls = total_cbs_calls;
        best.cbs_wins = total_cbs_wins;
        best.op_calls = sum_op_c;
        best.op_wins = sum_op_w;
    }

    // Mandatory Internal Zero-Tolerance Verification Guard
    if (best.solved) {
        auto vstat = mapf::verify_solution_internal(inst, best.best_paths);
        if (!vstat.valid) {
            std::cerr << "INTERNAL VERIFICATION FAILURE: " << vstat.error << "\n";
            return 9;
        }
        best.best_soc = vstat.soc;
        best.best_makespan = vstat.makespan;
        if (!out_paths_file.empty()) {
            if (!mapf::write_paths_file(inst, best.best_paths, out_paths_file)) {
                std::cerr << "Failed to write paths file: " << out_paths_file << "\n";
                return 6;
            }
        }
    }

    double total_s = mapf::elapsed_sec(t_total);
    std::cout << std::fixed << std::setprecision(4)
              << "{"
              << "\"mode\":\"" << mode << "\","
              << "\"agents\":" << inst.K << ","
              << "\"threads\":" << threads << ","
              << "\"seed\":" << seed << ","
              << "\"solved\":" << (best.solved ? "true" : "false") << ","
              << "\"lb_soc\":" << inst.lb_soc << ","
              << "\"lb_makespan\":" << inst.lb_makespan << ","
              << "\"init_soc\":" << (best.solved ? best.init_soc : -1) << ","
              << "\"soc\":" << (best.solved ? best.best_soc : -1) << ","
              << "\"makespan\":" << (best.solved ? best.best_makespan : -1) << ","
              << "\"delay\":" << (best.solved ? (best.best_soc - inst.lb_soc) : -1) << ","
              << "\"lns_iters\":" << best.lns_iters << ","
              << "\"lns_accepts\":" << best.lns_accepts << ","
              << "\"cbs_calls\":" << best.cbs_calls << ","
              << "\"cbs_wins\":" << best.cbs_wins << ","
              << "\"op_calls\":[" << best.op_calls[0] << "," << best.op_calls[1] << "," << best.op_calls[2] << "," << best.op_calls[3] << "],"
              << "\"op_wins\":[" << best.op_wins[0] << "," << best.op_wins[1] << "," << best.op_wins[2] << "," << best.op_wins[3] << "],"
              << "\"prep_s\":" << prep_s << ","
              << "\"solve_s\":" << best.elapsed_s << ","
              << "\"total_s\":" << total_s
              << "}\n";
    return 0;
}
