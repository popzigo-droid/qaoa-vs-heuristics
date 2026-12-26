"""Strict equivalence and resource-reduction tests for the Clifford+T / reversible compiler."""

import math
import pytest

from qaoa_bench.circuit import QuantumCircuit, random_circuit
from qaoa_bench.compiler import (
    build_reversible_phase_poly_benchmark,
    compile_circuit,
    verify_equivalence,
)
from qaoa_bench.statevector import build_qaoa_circuit, d_regular_graph, erdos_renyi_graph


def test_basic_involutions_cancel_to_empty():
    qc = QuantumCircuit(3)
    qc.h(0).h(0).x(1).x(1).y(2).y(2).z(0).z(0)
    qc.cnot(0, 1).cnot(0, 1).cz(1, 2).cz(1, 2).swap(0, 2).swap(0, 2)
    opt, rep = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert len(opt) == 0
    assert rep.gate_count_reduction_pct == 100.0


def test_clifford_t_fusion_identities():
    qc = QuantumCircuit(4)
    # T*T -> S (0 T), S*S -> Z (0 T), T^4 -> Z (0 T), T*Tdg -> I (0 T)
    qc.t(0).t(0)
    qc.s(1).s(1)
    qc.t(2).t(2).t(2).t(2)
    qc.t(3).tdg(3)
    opt, rep = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert opt.metrics().t_count == 0
    assert rep.before.t_count == 8
    assert rep.t_count_reduction_pct == 100.0


def test_t8_cancels_to_identity():
    qc = QuantumCircuit(1)
    for _ in range(8):
        qc.t(0)
    opt, _ = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert len(opt) == 0


def test_commutation_across_cnot_control_and_target():
    qc = QuantumCircuit(2)
    # Diagonal T on control commutes across CNOT and cancels with Tdg.
    qc.t(0).cnot(0, 1).tdg(0)
    # X on target commutes across CNOT and cancels with X.
    qc.x(1).cnot(0, 1).x(1)
    opt, _ = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert opt.metrics().t_count == 0
    assert opt.metrics().cnot_count == 0


def test_hadamard_templates_and_cnot_reversal():
    qc = QuantumCircuit(2)
    qc.h(0).h(1).cnot(0, 1).h(0).h(1)
    qc.h(0).z(0).h(0)
    qc.h(1).x(1).h(1)
    opt, rep = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert opt.metrics().gate_count < rep.before.gate_count
    assert opt.metrics().cnot_count == 1


def test_x_conjugates_diagonal_phase_flip():
    qc = QuantumCircuit(1)
    qc.x(0).t(0).x(0).t(0)  # Tdg * T = I (up to global phase)
    opt, _ = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert opt.metrics().t_count == 0
    assert len(opt) == 0


def test_four_cnot_triangle_reduces_to_single_cnot():
    qc = QuantumCircuit(3)
    qc.cnot(0, 1).cnot(1, 2).cnot(0, 1).cnot(1, 2)
    opt, rep = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert rep.before.cnot_count == 4
    assert opt.metrics().cnot_count == 1


def test_phase_polynomial_fusion_across_cnots():
    qc = QuantumCircuit(3)
    # Same parity x0 ^ x1 ^ x2 receives T + T + T + Tdg = S (0 T gates!).
    qc.cnot(0, 1).cnot(1, 2).t(2).cnot(1, 2).cnot(0, 1)
    qc.cnot(0, 1).cnot(1, 2).t(2).cnot(1, 2).cnot(0, 1)
    qc.cnot(0, 1).cnot(1, 2).t(2).cnot(1, 2).cnot(0, 1)
    qc.cnot(0, 1).cnot(1, 2).tdg(2).cnot(1, 2).cnot(0, 1)
    opt, rep = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert rep.before.t_count == 4
    assert opt.metrics().t_count == 0
    assert opt.metrics().cnot_count < rep.before.cnot_count


def test_random_circuits_preserve_exact_unitary_equivalence():
    for seed in range(20):
        n_q = 2 + (seed % 3)  # 2, 3, or 4 qubits
        qc = random_circuit(n_q, depth=24, seed=200 + seed, clifford_t_only=(seed % 2 == 0))
        opt, _ = compile_circuit(qc, decompose=True)
        ok, fid = verify_equivalence(qc, opt, tol=1e-10)
        assert ok, f"Seed {seed} failed equivalence: fidelity={fid}"
        assert opt.unitarity_error() < 1e-11


def test_structured_reversible_phase_poly_suite_reduces_resources():
    for n_q, seed in [(4, 11), (5, 22), (6, 33)]:
        qc = build_reversible_phase_poly_benchmark(n_q, seed=seed)
        opt, rep = compile_circuit(qc, decompose=True)
        ok, fid = verify_equivalence(qc, opt, tol=1e-10)
        assert ok and fid >= 1.0 - 1e-10
        assert rep.after.t_count < rep.before.t_count
        assert rep.after.two_qubit_count < rep.before.two_qubit_count
        assert rep.after.gate_count < rep.before.gate_count


def test_qaoa_continuous_and_discrete_compilation_equivalence():
    g = erdos_renyi_graph(5, 0.6, seed=7)
    raw_cont = build_qaoa_circuit(g, gammas=[0.41, 0.72], betas=[0.33, 0.19], use_rzz=False)
    opt_cont, _ = compile_circuit(raw_cont)
    ok_c, fid_c = verify_equivalence(raw_cont, opt_cont, tol=1e-10)
    assert ok_c and fid_c >= 1.0 - 1e-10

    raw_disc = build_qaoa_circuit(g, gammas=[math.pi / 4.0, math.pi / 4.0], betas=[math.pi / 4.0, math.pi / 4.0], use_rzz=False)
    opt_disc, rep_d = compile_circuit(raw_disc)
    ok_d, fid_d = verify_equivalence(raw_disc, opt_disc, tol=1e-10)
    assert ok_d and fid_d >= 1.0 - 1e-10
    assert opt_disc.metrics().gate_count <= rep_d.before.gate_count


def test_compiler_verify_equivalence_large_statevector_path():
    g = d_regular_graph(8, 3, seed=55)
    raw = build_qaoa_circuit(g, gammas=[0.5, 0.8], betas=[0.4, 0.2], use_rzz=False)
    opt, _ = compile_circuit(raw)
    ok, fid = verify_equivalence(raw, opt, tol=1e-10)
    assert ok and fid >= 1.0 - 1e-10


def test_cnot_resynthesis_never_breaks_equivalence():
    qc = QuantumCircuit(4)
    # Build redundant invertible CNOT sequence that simplifies to fewer CNOTs.
    qc.cnot(0, 1).cnot(1, 2).cnot(2, 3).cnot(2, 3).cnot(1, 2).cnot(0, 1).cnot(0, 3)
    opt, rep = compile_circuit(qc)
    ok, fid = verify_equivalence(qc, opt)
    assert ok and fid >= 1.0 - 1e-12
    assert opt.metrics().cnot_count == 1
    assert rep.before.cnot_count == 7
