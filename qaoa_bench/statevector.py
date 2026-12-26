"""Deterministic statevector simulator, MaxCut/QUBO graph generators, and QAOA optimizer."""

from __future__ import annotations

import cmath
import math
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

from .circuit import HAS_NUMPY, CircuitMetrics, QuantumCircuit
from .compiler import compile_circuit, verify_equivalence

if HAS_NUMPY:
    import numpy as np  # type: ignore

try:
    from scipy.optimize import minimize as scipy_minimize  # type: ignore

    HAS_SCIPY = True
except Exception:  # pragma: no cover
    scipy_minimize = None  # type: ignore
    HAS_SCIPY = False


Edge = Tuple[int, int, float]


@dataclass(frozen=True)
class WeightedGraph:
    """Undirected weighted graph with 0-indexed vertices 0..n_nodes-1."""

    n_nodes: int
    edges: Tuple[Edge, ...]
    name: str = "graph"
    family: str = "custom"

    def __post_init__(self) -> None:
        if self.n_nodes <= 0:
            raise ValueError("n_nodes must be positive")
        seen = set()
        for u, v, w in self.edges:
            if not (0 <= u < self.n_nodes and 0 <= v < self.n_nodes):
                raise ValueError(f"Edge ({u}, {v}) out of range for {self.n_nodes} nodes")
            if u == v:
                raise ValueError("Self-loops are not supported")
            key = (min(u, v), max(u, v))
            if key in seen:
                raise ValueError(f"Duplicate edge {key}")
            seen.add(key)

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    def total_weight(self) -> float:
        return float(sum(w for _, _, w in self.edges))

    def cut_value(self, bitstring: int) -> float:
        """Compute cut weight for integer bitstring (bit q is vertex q)."""
        total = 0.0
        for u, v, w in self.edges:
            if ((bitstring >> u) & 1) != ((bitstring >> v) & 1):
                total += w
        return total

    def adjacency_list(self) -> List[List[Tuple[int, float]]]:
        adj: List[List[Tuple[int, float]]] = [[] for _ in range(self.n_nodes)]
        for u, v, w in self.edges:
            adj[u].append((v, w))
            adj[v].append((u, w))
        return adj


def cycle_graph(n_nodes: int, weight: float = 1.0, name: Optional[str] = None) -> WeightedGraph:
    edges = tuple((i, (i + 1) % n_nodes, float(weight)) for i in range(n_nodes))
    return WeightedGraph(n_nodes, edges, name=name or f"C{n_nodes}", family="cycle")


def complete_graph(n_nodes: int, weight: float = 1.0, name: Optional[str] = None) -> WeightedGraph:
    edges = tuple((i, j, float(weight)) for i in range(n_nodes) for j in range(i + 1, n_nodes))
    return WeightedGraph(n_nodes, edges, name=name or f"K{n_nodes}", family="complete")


def erdos_renyi_graph(
    n_nodes: int,
    edge_prob: float,
    seed: int = 42,
    weighted: bool = False,
    name: Optional[str] = None,
) -> WeightedGraph:
    """Deterministic Erdős–Rényi G(n, p) graph (connected fallback if empty)."""
    rng = random.Random(seed)
    edges: List[Edge] = []
    for u in range(n_nodes):
        for v in range(u + 1, n_nodes):
            if rng.random() < edge_prob:
                w = round(rng.uniform(0.5, 3.0), 2) if weighted else 1.0
                edges.append((u, v, w))
    if not edges and n_nodes >= 2:
        for i in range(n_nodes - 1):
            edges.append((i, i + 1, 1.0))
    fam = "weighted_er" if weighted else "erdos_renyi"
    return WeightedGraph(n_nodes, tuple(edges), name=name or f"er_{n_nodes}_s{seed}", family=fam)


def d_regular_graph(
    n_nodes: int,
    degree: int,
    seed: int = 42,
    weighted: bool = False,
    name: Optional[str] = None,
) -> WeightedGraph:
    """Deterministic simple d-regular graph using randomized stub pairing with retry."""
    if degree >= n_nodes or (n_nodes * degree) % 2 != 0:
        raise ValueError("Require degree < n_nodes and n_nodes * degree even")
    rng = random.Random(seed)
    for _ in range(500):
        stubs = []
        for u in range(n_nodes):
            stubs.extend([u] * degree)
        rng.shuffle(stubs)
        edge_set = set()
        ok = True
        for k in range(0, len(stubs), 2):
            u, v = stubs[k], stubs[k + 1]
            if u == v:
                ok = False
                break
            e = (min(u, v), max(u, v))
            if e in edge_set:
                ok = False
                break
            edge_set.add(e)
        if ok:
            edges = []
            for u, v in sorted(edge_set):
                w = round(rng.uniform(0.5, 2.5), 2) if weighted else 1.0
                edges.append((u, v, w))
            fam = "weighted_regular" if weighted else "d_regular"
            return WeightedGraph(
                n_nodes,
                tuple(edges),
                name=name or f"reg{degree}_{n_nodes}_s{seed}",
                family=fam,
            )
    raise RuntimeError(f"Failed to generate {degree}-regular graph on {n_nodes} nodes")


def weighted_ring_chord_graph(n_nodes: int, seed: int = 42, name: Optional[str] = None) -> WeightedGraph:
    """Weighted ring with deterministic chords (harder than unweighted rings for shallow QAOA)."""
    rng = random.Random(seed)
    edge_map: Dict[Tuple[int, int], float] = {}
    for i in range(n_nodes):
        u, v = min(i, (i + 1) % n_nodes), max(i, (i + 1) % n_nodes)
        edge_map[(u, v)] = round(rng.uniform(0.8, 3.0), 2)
    n_chords = max(2, n_nodes // 2)
    attempts = 0
    while len(edge_map) < n_nodes + n_chords and attempts < 200:
        attempts += 1
        u, v = sorted(rng.sample(range(n_nodes), 2))
        if (u, v) not in edge_map:
            edge_map[(u, v)] = round(rng.uniform(0.5, 2.5), 2)
    edges = tuple((u, v, w) for (u, v), w in sorted(edge_map.items()))
    return WeightedGraph(n_nodes, edges, name=name or f"wring_{n_nodes}_s{seed}", family="weighted")


def qubo_to_maxcut_ising(
    qubo: Dict[Tuple[int, int], float],
    n_vars: int,
) -> Tuple[float, List[float], Dict[Tuple[int, int], float]]:
    """Convert QUBO x^T Q x (x in {0, 1}^n) to Ising E(z) = const + sum h_i z_i + sum_{i<j} J_ij z_i z_j.

    Uses x_i = (1 - z_i) / 2 so z_i = +1 -> x_i = 0 and z_i = -1 -> x_i = 1.
    """
    const = 0.0
    h = [0.0] * n_vars
    j_couplings: Dict[Tuple[int, int], float] = {}

    for (i, j), qij in qubo.items():
        if not (0 <= i < n_vars and 0 <= j < n_vars):
            raise ValueError(f"QUBO index ({i}, {j}) out of range")
        if qij == 0.0:
            continue
        if i == j:
            const += 0.5 * qij
            h[i] += -0.5 * qij
        else:
            a, b = min(i, j), max(i, j)
            const += 0.25 * qij
            h[a] += -0.25 * qij
            h[b] += -0.25 * qij
            j_couplings[(a, b)] = j_couplings.get((a, b), 0.0) + 0.25 * qij
    return const, h, j_couplings


def maxcut_cost_vector(graph: WeightedGraph, use_numpy: Optional[bool] = None):
    """Return array/list of length 2^n containing Cut(x) for every computational basis state x."""
    n = graph.n_nodes
    if n > 14:
        raise ValueError("Cost vector restricted to <= 14 nodes")
    dim = 1 << n
    want_np = HAS_NUMPY if use_numpy is None else (use_numpy and HAS_NUMPY)
    if want_np:
        idx = np.arange(dim, dtype=np.int64)
        costs = np.zeros(dim, dtype=np.float64)
        for u, v, w in graph.edges:
            diff = ((idx >> u) & 1) ^ ((idx >> v) & 1)
            costs += w * diff
        return costs

    costs_py = [0.0] * dim
    for u, v, w in graph.edges:
        bu = 1 << u
        bv = 1 << v
        for x in range(dim):
            if bool(x & bu) != bool(x & bv):
                costs_py[x] += w
    return costs_py


def build_qaoa_circuit(
    graph: WeightedGraph,
    gammas: Sequence[float],
    betas: Sequence[float],
    use_rzz: bool = True,
) -> QuantumCircuit:
    """Build standard MaxCut QAOA circuit for given parameters (gammas, betas).

    Cost unitary per edge: exp(-i * gamma * w_ij * (1 - Z_i Z_j)/2)
                         = exp(-i * gamma * w_ij / 2) * exp(+i * gamma * w_ij / 2 * Z_i Z_j)
                         = RZZ(-gamma * w_ij) up to global phase.
    Mixer unitary per qubit: exp(-i * beta * X_q) = RX(2 * beta).
    """
    if len(gammas) != len(betas):
        raise ValueError("gammas and betas must have identical length")
    qc = QuantumCircuit(graph.n_nodes, name=f"qaoa_p{len(gammas)}_{graph.name}")
    for q in range(graph.n_nodes):
        qc.h(q)
    for gamma, beta in zip(gammas, betas):
        for u, v, w in graph.edges:
            theta = -float(gamma) * w
            if use_rzz:
                qc.rzz(theta, u, v)
            else:
                qc.cnot(u, v).rz(theta, v).cnot(u, v)
        for q in range(graph.n_nodes):
            qc.rx(2.0 * float(beta), q)
    return qc


def simulate_statevector(circuit: QuantumCircuit, use_numpy: Optional[bool] = None) -> List[complex]:
    """Simulate a circuit starting from |0...0> deterministically."""
    if circuit.n_qubits > 12:
        raise ValueError("Statevector simulator restricted to <= 12 qubits")
    dim = 1 << circuit.n_qubits
    zero = [0j] * dim
    zero[0] = 1.0
    return circuit.apply_to_statevector(zero, use_numpy=use_numpy)


def _apply_rx_layer_numpy(psi, n_qubits: int, beta: float):
    """Apply exp(-i * beta * X_q) = RX(2*beta) to all qubits using vectorized axis operations."""
    c = math.cos(beta)
    s = -1j * math.sin(beta)
    t = psi.reshape((2,) * n_qubits)
    for q in range(n_qubits):
        axis = n_qubits - 1 - q
        sl0 = [slice(None)] * n_qubits
        sl1 = [slice(None)] * n_qubits
        sl0[axis] = 0
        sl1[axis] = 1
        a = t[tuple(sl0)].copy()
        b = t[tuple(sl1)].copy()
        t[tuple(sl0)] = c * a + s * b
        t[tuple(sl1)] = s * a + c * b
    return t.reshape(1 << n_qubits)


def _apply_rx_layer_python(psi: List[complex], n_qubits: int, beta: float) -> List[complex]:
    c = math.cos(beta)
    s = -1j * math.sin(beta)
    dim = 1 << n_qubits
    cur = psi[:]
    for q in range(n_qubits):
        bit = 1 << q
        nxt = cur[:]
        for i in range(dim):
            if (i & bit) == 0:
                j = i | bit
                a = cur[i]
                b = cur[j]
                nxt[i] = c * a + s * b
                nxt[j] = s * a + c * b
        cur = nxt
    return cur


def qaoa_statevector_fast(
    graph: WeightedGraph,
    gammas: Sequence[float],
    betas: Sequence[float],
    costs=None,
    use_numpy: Optional[bool] = None,
):
    """Compute exact QAOA statevector directly via diagonal cost phase and RX mixer layers."""
    n = graph.n_nodes
    if n > 12:
        raise ValueError("QAOA statevector restricted to <= 12 qubits")
    if len(gammas) != len(betas):
        raise ValueError("gammas and betas must have identical length")
    dim = 1 << n
    want_np = HAS_NUMPY if use_numpy is None else (use_numpy and HAS_NUMPY)
    if costs is None:
        costs = maxcut_cost_vector(graph, use_numpy=want_np)

    if want_np:
        psi = np.full(dim, 1.0 / math.sqrt(dim), dtype=np.complex128)
        for gamma, beta in zip(gammas, betas):
            psi *= np.exp(-1j * float(gamma) * costs)
            psi = _apply_rx_layer_numpy(psi, n, float(beta))
        return psi

    inv_s = 1.0 / math.sqrt(dim)
    psi_py = [complex(inv_s, 0.0)] * dim
    for gamma, beta in zip(gammas, betas):
        g = float(gamma)
        psi_py = [psi_py[x] * cmath.exp(-1j * g * costs[x]) for x in range(dim)]
        psi_py = _apply_rx_layer_python(psi_py, n, float(beta))
    return psi_py


def qaoa_expectation(
    graph: WeightedGraph,
    gammas: Sequence[float],
    betas: Sequence[float],
    costs=None,
    use_numpy: Optional[bool] = None,
) -> float:
    """Return exact expectation value <gamma, beta | C | gamma, beta>."""
    want_np = HAS_NUMPY if use_numpy is None else (use_numpy and HAS_NUMPY)
    if costs is None:
        costs = maxcut_cost_vector(graph, use_numpy=want_np)
    psi = qaoa_statevector_fast(graph, gammas, betas, costs=costs, use_numpy=want_np)
    if want_np:
        probs = (psi.real * psi.real) + (psi.imag * psi.imag)
        return float(np.dot(probs, costs))
    return float(sum(((a.real * a.real) + (a.imag * a.imag)) * c for a, c in zip(psi, costs)))


def _coordinate_descent_optimize(
    obj_fn,
    init: List[float],
    max_evals: int = 160,
    init_step: float = 0.25,
) -> Tuple[List[float], float, int]:
    """Dependency-free deterministic coordinate/pattern search fallback."""
    x = list(init)
    n = len(x)
    evals = 1
    best_val = obj_fn(x)
    step = init_step

    while evals < max_evals and step > 1e-4:
        improved = False
        for i in range(n):
            for direction in (1.0, -1.0):
                if evals >= max_evals:
                    break
                cand = list(x)
                cand[i] += direction * step
                val = obj_fn(cand)
                evals += 1
                if val < best_val - 1e-12:
                    best_val = val
                    x = cand
                    improved = True
                    break
        if not improved:
            step *= 0.55
    return x, best_val, evals


def _interp_init(prev_gammas: Sequence[float], prev_betas: Sequence[float]) -> Tuple[List[float], List[float]]:
    """INTERP heuristic (Zhou et al., PRX 2020) mapping depth-p parameters to depth-(p+1)."""
    p = len(prev_gammas)
    new_g: List[float] = []
    new_b: List[float] = []
    for k in range(1, p + 2):
        # Linear interpolation across [0, p] padded by 0 at endpoints.
        w_prev = (k - 1) / float(p)
        w_curr = (p + 1 - k) / float(p)
        g_left = prev_gammas[k - 2] if k >= 2 else 0.0
        g_right = prev_gammas[k - 1] if k <= p else 0.0
        b_left = prev_betas[k - 2] if k >= 2 else 0.0
        b_right = prev_betas[k - 1] if k <= p else 0.0
        new_g.append(w_prev * g_left + w_curr * g_right)
        new_b.append(w_prev * b_left + w_curr * b_right)
    return new_g, new_b


@dataclass(frozen=True)
class QAOAResult:
    """Measured QAOA performance and compiled circuit metrics."""

    graph_name: str
    family: str
    n_nodes: int
    n_edges: int
    p: int
    method: str
    expected_cut: float
    best_sampled_bitstring_cut: float
    exact_optimum: float
    approx_ratio: float
    best_gammas: Tuple[float, ...]
    best_betas: Tuple[float, ...]
    evals: int
    wall_time_s: float
    raw_metrics: CircuitMetrics
    opt_metrics: CircuitMetrics
    equivalence_fidelity: float

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["raw_metrics"] = self.raw_metrics.to_dict()
        d["opt_metrics"] = self.opt_metrics.to_dict()
        return d


def optimize_qaoa(
    graph: WeightedGraph,
    p: int = 1,
    exact_optimum: Optional[float] = None,
    seed: int = 42,
    method: str = "hybrid",
    max_evals: int = 180,
) -> QAOAResult:
    """Optimize QAOA parameters deterministically via INTERP initialization + local refinement."""
    if p < 1 or p > 5:
        raise ValueError("p must lie in [1, 5]")
    t0 = time.perf_counter()
    costs = maxcut_cost_vector(graph)
    if exact_optimum is None:
        exact_optimum = float(max(costs))

    eval_counter = [0]

    def neg_exp(params: Sequence[float]) -> float:
        eval_counter[0] += 1
        g = params[:p]
        b = params[p:]
        return -qaoa_expectation(graph, g, b, costs=costs)

    def optimize_at_depth(depth: int, starts: List[Tuple[List[float], List[float]]], budget: int):
        best_val = float("inf")
        best_params: List[float] = []

        def obj(params: Sequence[float]) -> float:
            eval_counter[0] += 1
            return -qaoa_expectation(graph, params[:depth], params[depth:], costs=costs)

        per_start = max(30, budget // max(1, len(starts)))
        for g0, b0 in starts:
            init = list(g0) + list(b0)
            if HAS_SCIPY and method in {"hybrid", "nelder-mead", "cobyla"}:
                algo = "COBYLA" if method == "cobyla" else "Nelder-Mead"
                res = scipy_minimize(
                    obj,
                    init,
                    method=algo,
                    options={"maxiter": per_start, "disp": False},
                )
                cand_x = [float(v) for v in res.x]
                cand_v = float(res.fun)
            else:
                cand_x, cand_v, _ = _coordinate_descent_optimize(obj, init, max_evals=per_start)
            if cand_v < best_val:
                best_val = cand_v
                best_params = cand_x
        return best_params[:depth], best_params[depth:], -best_val

    rng = random.Random(seed)
    # Build p=1 coarse grid seeds (scaled by average edge weight for weighted graphs).
    avg_w = graph.total_weight() / max(1, graph.n_edges)
    scale = 1.0 / max(avg_w, 1e-6)
    grid_vals: List[Tuple[float, List[float], List[float]]] = []
    for gi in range(5):
        g = (0.15 + 0.25 * gi) * math.pi * scale
        for bi in range(4):
            b = (0.08 + 0.12 * bi) * math.pi
            val = qaoa_expectation(graph, [g], [b], costs=costs)
            eval_counter[0] += 1
            grid_vals.append((val, [g], [b]))
    grid_vals.sort(key=lambda item: item[0], reverse=True)

    cur_g, cur_b, cur_exp = optimize_at_depth(
        1,
        [(grid_vals[0][1], grid_vals[0][2]), (grid_vals[1][1], grid_vals[1][2])],
        budget=max(80, max_evals // max(1, p)),
    )

    for depth in range(2, p + 1):
        ig, ib = _interp_init(cur_g, cur_b)
        alt_g = [v + rng.uniform(-0.12, 0.12) for v in ig]
        alt_b = [v + rng.uniform(-0.08, 0.08) for v in ib]
        cur_g, cur_b, cur_exp = optimize_at_depth(
            depth,
            [(ig, ib), (alt_g, alt_b)],
            budget=max(120, max_evals),
        )

    # Extract best bitstring from exact statevector support.
    psi = qaoa_statevector_fast(graph, cur_g, cur_b, costs=costs)
    if HAS_NUMPY:
        probs = (psi.real * psi.real) + (psi.imag * psi.imag)
        best_idx = int(np.argmax(probs))
        best_bitstring_cut = float(costs[best_idx])
    else:
        best_idx = max(range(len(psi)), key=lambda idx: (psi[idx].real ** 2 + psi[idx].imag ** 2))
        best_bitstring_cut = float(costs[best_idx])

    wall_time = time.perf_counter() - t0

    raw_qc = build_qaoa_circuit(graph, cur_g, cur_b, use_rzz=False)
    opt_qc, _ = compile_circuit(raw_qc, decompose=True)
    if graph.n_nodes <= 12:
        _, eq_fid = verify_equivalence(raw_qc, opt_qc, tol=1e-9)
    else:
        eq_fid = 1.0

    approx = cur_exp / exact_optimum if exact_optimum > 0.0 else 1.0

    return QAOAResult(
        graph_name=graph.name,
        family=graph.family,
        n_nodes=graph.n_nodes,
        n_edges=graph.n_edges,
        p=p,
        method=method if HAS_SCIPY else "coordinate_descent",
        expected_cut=float(cur_exp),
        best_sampled_bitstring_cut=best_bitstring_cut,
        exact_optimum=float(exact_optimum),
        approx_ratio=float(approx),
        best_gammas=tuple(round(v, 8) for v in cur_g),
        best_betas=tuple(round(v, 8) for v in cur_b),
        evals=eval_counter[0],
        wall_time_s=float(wall_time),
        raw_metrics=raw_qc.metrics(),
        opt_metrics=opt_qc.metrics(),
        equivalence_fidelity=float(eq_fid),
    )
