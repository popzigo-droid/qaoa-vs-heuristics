"""Unit tests for Gate, QuantumCircuit, exact unitarity, metrics, and OpenQASM2 export."""

import math
import pytest

from qaoa_bench.circuit import (
    SUPPORTED_GATES,
    Gate,
    QuantumCircuit,
    classify_z_rotation,
    estimate_rz_t_count,
    gate_matrix,
    matrix_unitarity_error,
    normalize_angle,
    random_circuit,
)


@pytest.mark.parametrize(
    "name,params",
    [
        ("H", ()),
        ("X", ()),
        ("Y", ()),
        ("Z", ()),
        ("S", ()),
        ("Sdg", ()),
        ("T", ()),
        ("Tdg", ()),
        ("RX", (0.73,)),
        ("RY", (-1.12,)),
        ("RZ", (2.31,)),
        ("CNOT", ()),
        ("CZ", ()),
        ("SWAP", ()),
        ("RZZ", (0.91,)),
    ],
)
def test_every_supported_gate_is_unitary(name, params):
    mat = gate_matrix(name, params)
    err = matrix_unitarity_error(mat)
    assert err < 1e-12, f"Gate {name} unitarity error too high: {err}"


def test_supported_gate_inventory_complete():
    expected = {"H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg", "RX", "RY", "RZ", "CNOT", "CZ", "SWAP", "RZZ"}
    assert SUPPORTED_GATES == expected


def test_circuit_unitarity_and_inverse():
    qc = QuantumCircuit(3)
    qc.h(0).t(0).cnot(0, 1).rzz(0.65, 1, 2).cz(0, 2).swap(0, 1).ry(0.4, 2).sdg(1)
    assert qc.unitarity_error() < 1e-12

    inv = qc.inverse()
    roundtrip = QuantumCircuit(3, qc.gates + inv.gates)
    u = roundtrip.unitary()
    dim = 8
    for r in range(dim):
        for c in range(dim):
            target = 1.0 if r == c else 0.0
            assert abs(u[r][c] - target) < 1e-12


def test_metrics_t_count_t_depth_and_two_qubit():
    qc = QuantumCircuit(3)
    qc.h(0).t(0).t(1).cnot(0, 1).tdg(1).cnot(1, 2).rz(0.37, 2)
    m = qc.metrics()
    assert m.n_qubits == 3
    assert m.gate_count == 7
    assert m.single_qubit_count == 5
    assert m.two_qubit_count == 2
    assert m.cnot_count == 2
    assert m.t_count == 3  # T(0), T(1), Tdg(1)
    assert m.t_depth == 2  # T(0) & T(1) parallel layer 1, then tdg(1) layer 2
    assert m.continuous_rotation_count == 1
    assert m.estimated_t_count_eps_1e8 > m.t_count


def test_rotation_classification_and_t_estimate():
    assert classify_z_rotation(0.0)[0] == "I"
    assert classify_z_rotation(math.pi / 4.0)[0] == "T"
    assert classify_z_rotation(-math.pi / 4.0)[0] == "Tdg"
    assert classify_z_rotation(math.pi / 2.0)[0] == "S"
    assert classify_z_rotation(math.pi)[0] == "Z"
    assert classify_z_rotation(3.0 * math.pi / 4.0)[0] == "S_T"
    assert estimate_rz_t_count(math.pi / 2.0) == 0
    assert estimate_rz_t_count(math.pi / 4.0) == 1
    assert estimate_rz_t_count(0.314159) >= 70
    assert normalize_angle(3.0 * math.pi) == pytest.approx(math.pi, abs=1e-10)


def test_decompose_preserves_unitary():
    qc = QuantumCircuit(3)
    qc.h(0).swap(0, 2).cz(0, 1).rzz(-0.42, 1, 2)
    dec = qc.decompose_to_basic()
    assert all(g.name not in {"SWAP", "CZ", "RZZ"} for g in dec.gates)
    # Compare full matrices directly.
    u_orig = qc.unitary()
    u_dec = dec.unitary()
    for r in range(8):
        for c in range(8):
            assert abs(u_orig[r][c] - u_dec[r][c]) < 1e-12


def test_numpy_and_pure_python_statevector_match():
    qc = random_circuit(4, depth=28, seed=101, clifford_t_only=False)
    init = [0j] * 16
    init[0] = 1.0
    s_np = qc.apply_to_statevector(init, use_numpy=True)
    s_py = qc.apply_to_statevector(init, use_numpy=False)
    for a, b in zip(s_np, s_py):
        assert abs(a - b) < 1e-12


def test_invalid_gate_and_qubit_validation():
    with pytest.raises(ValueError):
        Gate("FOO", (0,))
    with pytest.raises(ValueError):
        Gate("CNOT", (1, 1))
    with pytest.raises(ValueError):
        Gate("RZ", (0,), ())
    with pytest.raises(ValueError):
        QuantumCircuit(2).h(2)


def test_openqasm2_export_format():
    qc = QuantumCircuit(2).h(0).cnot(0, 1).rzz(0.5, 0, 1).sdg(0).tdg(1)
    qasm = qc.to_openqasm2()
    assert "OPENQASM 2.0;" in qasm
    assert "qreg q[2];" in qasm
    assert "cx q[0], q[1];" in qasm
    assert "sdg q[0];" in qasm
    assert "tdg q[1];" in qasm
