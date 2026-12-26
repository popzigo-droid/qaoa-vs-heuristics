"""Tests for statevector simulation, graph/QUBO mappings, and QAOA optimization."""

import math
import pytest

from qaoa_bench.classical_baselines import solve_brute_force
from qaoa_bench.statevector import (
    build_qaoa_circuit,
    complete_graph,
    cycle_graph,
    d_regular_graph,
    erdos_renyi_graph,
    maxcut_cost_vector,
    optimize_qaoa,
    qaoa_expectation,
    qaoa_statevector_fast,
    qubo_to_maxcut_ising,
    simulate_statevector,
    weighted_ring_chord_graph,
)


def test_qaoa_fast_statevector_matches_gate_circuit_exact():
    g = weighted_ring_chord_graph(5, seed=9)
    gammas = [0.37, 0.81]
    betas = [0.29, 0.54]
    qc = build_qaoa_circuit(g, gammas, betas, use_rzz=True)
    psi_gate = simulate_statevector(qc)
    psi_fast = qaoa_statevector_fast(g, gammas, betas)

    # Overlap |<psi_gate | psi_fast>|^2 must equal 1.0 (differs only by global phase).
    overlap = sum(a.conjugate() * b for a, b in zip(psi_gate, psi_fast))
    assert abs(overlap) ** 2 == pytest.approx(1.0, abs=1e-12)

    # Expectation value must agree directly.
    costs = maxcut_cost_vector(g)
    exp_gate = sum((abs(a) ** 2) * c for a, c in zip(psi_gate, costs))
    exp_fast = qaoa_expectation(g, gammas, betas, costs=costs)
    assert exp_gate == pytest.approx(exp_fast, abs=1e-12)


def test_statevector_normalization_and_python_numpy_parity():
    g = erdos_renyi_graph(6, 0.5, seed=13, weighted=True)
    e_np = qaoa_expectation(g, [0.4], [0.3], use_numpy=True)
    e_py = qaoa_expectation(g, [0.4], [0.3], use_numpy=False)
    assert e_np == pytest.approx(e_py, abs=1e-12)

    psi = qaoa_statevector_fast(g, [0.4], [0.3])
    norm = sum(abs(a) ** 2 for a in psi)
    assert norm == pytest.approx(1.0, abs=1e-12)


def test_qaoa_cycle_c4_p1_known_optimum_ratio():
    # For even cycle C4 (2-regular bipartite graph), p=1 optimal MaxCut ratio is 0.75 (3.0 / 4.0).
    g = cycle_graph(4)
    res = optimize_qaoa(g, p=1, exact_optimum=4.0, seed=42, max_evals=160)
    assert res.approx_ratio >= 0.749
    assert res.approx_ratio <= 1.000001
    assert res.equivalence_fidelity >= 1.0 - 1e-10


def test_qaoa_depth_improves_or_matches_on_c6():
    g = cycle_graph(6)
    opt = solve_brute_force(g).exact_optimum
    assert opt == pytest.approx(6.0)
    r1 = optimize_qaoa(g, p=1, exact_optimum=opt, seed=10, max_evals=150)
    r2 = optimize_qaoa(g, p=2, exact_optimum=opt, seed=10, max_evals=180)
    r3 = optimize_qaoa(g, p=3, exact_optimum=opt, seed=10, max_evals=220)
    assert r1.approx_ratio >= 0.74
    assert r2.approx_ratio >= r1.approx_ratio - 1e-3
    assert r3.approx_ratio >= r2.approx_ratio - 1e-3
    assert r3.approx_ratio >= 0.90


def test_qaoa_complete_graph_k4():
    g = complete_graph(4)
    opt = solve_brute_force(g).exact_optimum
    assert opt == pytest.approx(4.0)
    r1 = optimize_qaoa(g, p=1, exact_optimum=opt, seed=5, max_evals=140)
    assert r1.approx_ratio >= 0.75


def test_qubo_to_ising_exact_energy_identity():
    qubo = {(0, 0): -2.0, (1, 1): 3.0, (2, 2): -1.0, (0, 1): 4.0, (1, 2): -2.5, (0, 2): 1.5}
    const, h, j_map = qubo_to_maxcut_ising(qubo, n_vars=3)
    for bits in range(8):
        x = [(bits >> q) & 1 for q in range(3)]
        z = [1 - 2 * xi for xi in x]
        qubo_val = sum(qij * x[i] * x[j] for (i, j), qij in qubo.items())
        ising_val = const + sum(h[i] * z[i] for i in range(3)) + sum(j * z[a] * z[b] for (a, b), j in j_map.items())
        assert qubo_val == pytest.approx(ising_val, abs=1e-12)


def test_d_regular_graph_degree_invariant():
    g = d_regular_graph(8, 3, seed=77)
    adj = g.adjacency_list()
    assert g.n_nodes == 8
    assert g.n_edges == 12
    assert all(len(nbrs) == 3 for nbrs in adj)
