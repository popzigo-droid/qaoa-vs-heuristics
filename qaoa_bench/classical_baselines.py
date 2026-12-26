"""Fair classical MaxCut baselines sharing identical graph instances and timing rules.

Implemented solvers:
- Brute-Force Exact (n <= 14)
- Goemans-Williamson-like SDP relaxation (Burer-Monteiro rank-r projected gradient)
  with deterministic hyperplane rounding (and pure-Python spectral rounding fallback).
- Simulated Annealing (incremental O(deg) cut updates, multi-start geometric schedule).
- Tabu Search (incremental deltas, tenure queue, aspiration criterion, multi-start).
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

from .circuit import HAS_NUMPY
from .statevector import WeightedGraph

if HAS_NUMPY:
    import numpy as np  # type: ignore


@dataclass(frozen=True)
class BaselineResult:
    """Standardized result record for classical MaxCut solvers."""

    graph_name: str
    family: str
    solver: str
    n_nodes: int
    n_edges: int
    cut_value: float
    exact_optimum: float
    approx_ratio: float
    best_bitstring: int
    evals: int
    wall_time_s: float
    extra: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _laplacian_matrix(graph: WeightedGraph) -> List[List[float]]:
    n = graph.n_nodes
    mat = [[0.0] * n for _ in range(n)]
    for u, v, w in graph.edges:
        mat[u][u] += w
        mat[v][v] += w
        mat[u][v] -= w
        mat[v][u] -= w
    return mat


def _cut_from_spin(graph: WeightedGraph, spins: List[int]) -> Tuple[float, int]:
    bitstring = 0
    for q, s in enumerate(spins):
        if s < 0:
            bitstring |= 1 << q
    return graph.cut_value(bitstring), bitstring


def _delta_cut_on_flip(adj: List[List[Tuple[int, float]]], bits: List[int], node: int) -> float:
    """Exact change in cut weight if bit[node] flips."""
    cur = bits[node]
    delta = 0.0
    for nbr, w in adj[node]:
        if bits[nbr] == cur:
            delta += w
        else:
            delta -= w
    return delta


def solve_brute_force(graph: WeightedGraph, max_nodes: int = 14) -> BaselineResult:
    """Exact exhaustive MaxCut search breaking Z2 spin-flip symmetry (bit 0 fixed to 0)."""
    if graph.n_nodes > max_nodes:
        raise ValueError(f"Brute-force restricted to <= {max_nodes} nodes (got {graph.n_nodes})")
    t0 = time.perf_counter()
    n = graph.n_nodes
    half_dim = 1 << (n - 1)
    best_cut = -1.0
    best_bits = 0
    opt_count = 0

    if HAS_NUMPY and n >= 8:
        idx = np.arange(half_dim, dtype=np.int64)
        costs = np.zeros(half_dim, dtype=np.float64)
        for u, v, w in graph.edges:
            bu = (idx >> u) & 1
            bv = (idx >> v) & 1
            costs += w * (bu ^ bv)
        best_cut = float(np.max(costs))
        opt_mask = np.abs(costs - best_cut) <= 1e-12
        opt_count = int(np.sum(opt_mask))
        best_bits = int(np.argmax(costs))
        evals = int(half_dim)
    else:
        for bits in range(half_dim):
            c = graph.cut_value(bits)
            if c > best_cut + 1e-12:
                best_cut = c
                best_bits = bits
                opt_count = 1
            elif abs(c - best_cut) <= 1e-12:
                opt_count += 1
        evals = half_dim

    wall = time.perf_counter() - t0
    return BaselineResult(
        graph_name=graph.name,
        family=graph.family,
        solver="brute_force_exact",
        n_nodes=n,
        n_edges=graph.n_edges,
        cut_value=float(best_cut),
        exact_optimum=float(best_cut),
        approx_ratio=1.0,
        best_bitstring=int(best_bits),
        evals=evals,
        wall_time_s=float(wall),
        extra={"optimal_states_mod_z2": opt_count},
    )


def solve_goemans_williamson(
    graph: WeightedGraph,
    exact_optimum: Optional[float] = None,
    seed: int = 42,
    n_rounds: int = 64,
    sdp_iters: int = 220,
) -> BaselineResult:
    """Goemans-Williamson-like SDP relaxation (Burer-Monteiro rank-r) + hyperplane rounding.

    Maximizes 0.25 * Tr(L V V^T) subject to unit-norm rows ||v_i||_2 = 1.
    Falls back to deterministic spectral Laplacian rounding when NumPy is unavailable.
    """
    t0 = time.perf_counter()
    n = graph.n_nodes
    rng = random.Random(seed)
    evals = 0

    if HAS_NUMPY:
        np_rng = np.random.default_rng(seed)
        lap = np.asarray(_laplacian_matrix(graph), dtype=np.float64)
        rank = min(n, max(4, int(math.ceil(math.sqrt(2.0 * n))) + 1))

        # Initialize V on the unit sphere (multi-start best of 2 for determinism & tightness).
        best_sdp_bound = -1.0
        best_v = None
        for restart in range(2):
            v = np_rng.normal(size=(n, rank))
            v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-15
            # Warm-start first restart with top Laplacian eigenvector.
            if restart == 0 and n >= 2:
                eigvals, eigvecs = np.linalg.eigh(lap)
                top = eigvecs[:, -1]
                v[:, 0] = top * math.sqrt(n)
                v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-15

            lr = 0.25 / (float(np.max(np.diag(lap))) + 1e-9)
            for it in range(sdp_iters):
                grad = lap @ v
                # Riemannian tangent projection onto unit sphere rows.
                dots = np.sum(v * grad, axis=1, keepdims=True)
                t_grad = grad - dots * v
                step = lr * (0.992 ** it)
                v = v + step * t_grad
                v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-15
                evals += 1

            sdp_val = 0.25 * float(np.sum(v * (lap @ v)))
            if sdp_val > best_sdp_bound:
                best_sdp_bound = sdp_val
                best_v = v

        assert best_v is not None
        best_cut = -1.0
        best_bits = 0
        for _ in range(n_rounds):
            hyper = np_rng.normal(size=(rank,))
            proj = best_v @ hyper
            bits = 0
            for q in range(n):
                if proj[q] < 0.0:
                    bits |= 1 << q
            c = graph.cut_value(bits)
            evals += 1
            if c > best_cut:
                best_cut = c
                best_bits = bits
        solver_name = "gw_sdp_rounding"
        extra = {"sdp_upper_bound": round(best_sdp_bound, 6), "rounds": n_rounds, "rank": rank}
    else:
        # Pure-Python power iteration on weighted Laplacian + single-vector rounding.
        lap = _laplacian_matrix(graph)
        x = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        for _ in range(120):
            nx = [sum(lap[i][j] * x[j] for j in range(n)) for i in range(n)]
            norm = math.sqrt(sum(val * val for val in nx)) + 1e-15
            x = [val / norm for val in nx]
            evals += 1
        bits = 0
        for q, val in enumerate(x):
            if val < 0.0:
                bits |= 1 << q
        best_cut = graph.cut_value(bits)
        best_bits = bits
        solver_name = "spectral_rounding"
        extra = {"rounds": 1}

    wall = time.perf_counter() - t0
    opt = exact_optimum if exact_optimum is not None else best_cut
    approx = best_cut / opt if opt > 0.0 else 1.0
    return BaselineResult(
        graph_name=graph.name,
        family=graph.family,
        solver=solver_name,
        n_nodes=n,
        n_edges=graph.n_edges,
        cut_value=float(best_cut),
        exact_optimum=float(opt),
        approx_ratio=float(approx),
        best_bitstring=int(best_bits),
        evals=evals,
        wall_time_s=float(wall),
        extra=extra,
    )


def solve_simulated_annealing(
    graph: WeightedGraph,
    exact_optimum: Optional[float] = None,
    seed: int = 42,
    steps: int = 1200,
    restarts: int = 4,
) -> BaselineResult:
    """Multi-start Simulated Annealing with incremental O(deg) cut delta evaluation."""
    t0 = time.perf_counter()
    n = graph.n_nodes
    adj = graph.adjacency_list()
    rng = random.Random(seed)
    avg_w = graph.total_weight() / max(1, graph.n_edges)
    t_start = max(0.5, 2.5 * avg_w)
    t_end = max(1e-3, 0.01 * avg_w)
    cooling = (t_end / t_start) ** (1.0 / max(1, steps - 1))

    best_cut = -1.0
    best_bits = 0
    evals = 0

    for _ in range(restarts):
        bits = [rng.randint(0, 1) for _ in range(n)]
        bitmask = sum((b << q) for q, b in enumerate(bits))
        cur_cut = graph.cut_value(bitmask)
        evals += 1
        temp = t_start
        for _ in range(steps):
            node = rng.randrange(n)
            delta = _delta_cut_on_flip(adj, bits, node)
            evals += 1
            if delta >= 0.0 or rng.random() < math.exp(delta / max(temp, 1e-12)):
                bits[node] ^= 1
                bitmask ^= 1 << node
                cur_cut += delta
                if cur_cut > best_cut + 1e-12:
                    best_cut = cur_cut
                    best_bits = bitmask
            temp *= cooling
        if cur_cut > best_cut + 1e-12:
            best_cut = cur_cut
            best_bits = bitmask

    wall = time.perf_counter() - t0
    opt = exact_optimum if exact_optimum is not None else best_cut
    approx = best_cut / opt if opt > 0.0 else 1.0
    return BaselineResult(
        graph_name=graph.name,
        family=graph.family,
        solver="simulated_annealing",
        n_nodes=n,
        n_edges=graph.n_edges,
        cut_value=float(best_cut),
        exact_optimum=float(opt),
        approx_ratio=float(approx),
        best_bitstring=int(best_bits),
        evals=evals,
        wall_time_s=float(wall),
        extra={"steps": steps, "restarts": restarts},
    )


def solve_tabu_search(
    graph: WeightedGraph,
    exact_optimum: Optional[float] = None,
    seed: int = 42,
    max_iters: int = 160,
    tabu_tenure: int = 5,
    restarts: int = 4,
) -> BaselineResult:
    """Multi-start Tabu Search with aspiration criterion and incremental flip gains."""
    t0 = time.perf_counter()
    n = graph.n_nodes
    adj = graph.adjacency_list()
    rng = random.Random(seed)

    global_best_cut = -1.0
    global_best_bits = 0
    evals = 0

    for _ in range(restarts):
        bits = [rng.randint(0, 1) for _ in range(n)]
        bitmask = sum((b << q) for q, b in enumerate(bits))
        cur_cut = graph.cut_value(bitmask)
        evals += 1
        tabu_until = [0] * n
        if cur_cut > global_best_cut + 1e-12:
            global_best_cut = cur_cut
            global_best_bits = bitmask

        for it in range(1, max_iters + 1):
            best_move = -1
            best_delta = -float("inf")
            for node in range(n):
                delta = _delta_cut_on_flip(adj, bits, node)
                evals += 1
                is_tabu = tabu_until[node] > it
                aspiration = (cur_cut + delta) > global_best_cut + 1e-12
                if (not is_tabu or aspiration) and delta > best_delta:
                    best_delta = delta
                    best_move = node
            if best_move == -1:
                best_move = rng.randrange(n)
                best_delta = _delta_cut_on_flip(adj, bits, best_move)
                evals += 1

            bits[best_move] ^= 1
            bitmask ^= 1 << best_move
            cur_cut += best_delta
            tabu_until[best_move] = it + tabu_tenure + rng.randint(0, 2)
            if cur_cut > global_best_cut + 1e-12:
                global_best_cut = cur_cut
                global_best_bits = bitmask

    wall = time.perf_counter() - t0
    opt = exact_optimum if exact_optimum is not None else global_best_cut
    approx = global_best_cut / opt if opt > 0.0 else 1.0
    return BaselineResult(
        graph_name=graph.name,
        family=graph.family,
        solver="tabu_search",
        n_nodes=n,
        n_edges=graph.n_edges,
        cut_value=float(global_best_cut),
        exact_optimum=float(opt),
        approx_ratio=float(approx),
        best_bitstring=int(global_best_bits),
        evals=evals,
        wall_time_s=float(wall),
        extra={"max_iters": max_iters, "tabu_tenure": tabu_tenure, "restarts": restarts},
    )
