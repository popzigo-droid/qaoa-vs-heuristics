"""Quantum circuit representation, exact gate unitaries, metrics, and OpenQASM 2 export.

Runs in pure Python with optional NumPy acceleration for fast dense unitary construction.
"""

from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except Exception:  # pragma: no cover
    np = None  # type: ignore
    HAS_NUMPY = False

TWO_PI = 2.0 * math.pi
ANGLE_TOL = 1e-10

SINGLE_QUBIT_GATES = frozenset({"H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg", "RX", "RY", "RZ"})
TWO_QUBIT_GATES = frozenset({"CNOT", "CZ", "SWAP", "RZZ"})
PARAMETRIC_GATES = frozenset({"RX", "RY", "RZ", "RZZ"})
CLIFFORD_GATES = frozenset({"H", "X", "Y", "Z", "S", "Sdg", "CNOT", "CZ", "SWAP"})
DIAGONAL_1Q_GATES = frozenset({"Z", "S", "Sdg", "T", "Tdg", "RZ"})
SUPPORTED_GATES = SINGLE_QUBIT_GATES | TWO_QUBIT_GATES

ComplexMatrix = List[List[complex]]


def normalize_angle(angle: float) -> float:
    """Wrap an angle into (-pi, pi]."""
    wrapped = (angle + math.pi) % TWO_PI - math.pi
    if wrapped <= -math.pi + ANGLE_TOL:
        wrapped = math.pi
    if abs(wrapped) < ANGLE_TOL:
        return 0.0
    return wrapped


def angle_mod_2pi_positive(angle: float) -> float:
    """Wrap an angle into [0, 2*pi)."""
    wrapped = angle % TWO_PI
    if abs(wrapped) < ANGLE_TOL or abs(TWO_PI - wrapped) < ANGLE_TOL:
        return 0.0
    return wrapped


def classify_z_rotation(angle: float, tol: float = ANGLE_TOL) -> Tuple[str, float]:
    """Classify exp(-i * angle/2 * Z) up to global phase into a canonical gate name.

    Returns ("I", 0.0), ("T", ...), ("S", ...), ("Z", ...), ("Sdg", ...), ("Tdg", ...),
    or ("RZ", normalized_angle) when the angle is not a multiple of pi/4.
    """
    a = normalize_angle(angle)
    step = math.pi / 4.0
    k_real = a / step
    k = round(k_real)
    if abs(k_real - k) <= tol / step:
        k_mod = k % 8
        mapping = {
            0: "I",
            1: "T",
            2: "S",
            3: "S_T",
            4: "Z",
            5: "Z_T",
            6: "Sdg",
            7: "Tdg",
        }
        return mapping[k_mod], a
    return "RZ", a


def is_clifford_angle(angle: float, tol: float = ANGLE_TOL) -> bool:
    """True when angle is an integer multiple of pi/2."""
    step = math.pi / 2.0
    return abs(angle / step - round(angle / step)) <= tol / step


def is_t_multiple_angle(angle: float, tol: float = ANGLE_TOL) -> bool:
    """True when angle is an odd multiple of pi/4."""
    step = math.pi / 4.0
    k_real = angle / step
    if abs(k_real - round(k_real)) > tol / step:
        return False
    return (round(k_real) % 2) == 1


def estimate_rz_t_count(angle: float, eps: float = 1e-8) -> int:
    """Return exact T count for discrete Clifford+T angles or Ross-Selinger upper estimate."""
    if is_clifford_angle(angle):
        return 0
    if is_t_multiple_angle(angle):
        return 1
    if eps <= 0.0 or eps >= 1.0:
        raise ValueError("eps must lie in (0, 1)")
    return int(math.ceil(3.0 * math.log2(1.0 / eps)))


def gate_matrix(name: str, params: Tuple[float, ...] = ()) -> ComplexMatrix:
    """Return the exact unitary matrix (2x2 or 4x4) for a supported gate."""
    if name not in SUPPORTED_GATES:
        raise ValueError(f"Unsupported gate: {name}")

    if name == "H":
        s = 1.0 / math.sqrt(2.0)
        return [[s, s], [s, -s]]
    if name == "X":
        return [[0.0, 1.0], [1.0, 0.0]]
    if name == "Y":
        return [[0.0, -1j], [1j, 0.0]]
    if name == "Z":
        return [[1.0, 0.0], [0.0, -1.0]]
    if name == "S":
        return [[1.0, 0.0], [0.0, 1j]]
    if name == "Sdg":
        return [[1.0, 0.0], [0.0, -1j]]
    if name == "T":
        return [[1.0, 0.0], [0.0, cmath.exp(1j * math.pi / 4.0)]]
    if name == "Tdg":
        return [[1.0, 0.0], [0.0, cmath.exp(-1j * math.pi / 4.0)]]
    if name == "RX":
        theta = params[0]
        c = math.cos(theta / 2.0)
        s = -1j * math.sin(theta / 2.0)
        return [[c, s], [s, c]]
    if name == "RY":
        theta = params[0]
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        return [[c, -s], [s, c]]
    if name == "RZ":
        theta = params[0]
        return [[cmath.exp(-0.5j * theta), 0.0], [0.0, cmath.exp(0.5j * theta)]]
    if name == "CNOT":
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    if name == "CZ":
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
        ]
    if name == "SWAP":
        return [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    if name == "RZZ":
        theta = params[0]
        ep = cmath.exp(0.5j * theta)
        em = cmath.exp(-0.5j * theta)
        return [
            [em, 0.0, 0.0, 0.0],
            [0.0, ep, 0.0, 0.0],
            [0.0, 0.0, ep, 0.0],
            [0.0, 0.0, 0.0, em],
        ]
    raise ValueError(f"Unhandled gate: {name}")  # pragma: no cover


def matrix_unitarity_error(matrix: Any) -> float:
    """Compute Frobenius norm ||U^dagger U - I||_F."""
    if HAS_NUMPY:
        arr = np.asarray(matrix, dtype=np.complex128)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("Unitary matrix must be square")
        dim = arr.shape[0]
        diff = arr.conj().T @ arr - np.eye(dim, dtype=np.complex128)
        return float(np.linalg.norm(diff, ord="fro"))

    dim = len(matrix)
    total = 0.0
    for i in range(dim):
        for j in range(dim):
            val = 0j
            for k in range(dim):
                val += matrix[k][i].conjugate() * matrix[k][j]
            if i == j:
                val -= 1.0
            total += (val.real * val.real) + (val.imag * val.imag)
    return math.sqrt(total)


@dataclass(frozen=True)
class Gate:
    """Immutable quantum gate operation acting on 0-indexed logical qubits."""

    name: str
    qubits: Tuple[int, ...]
    params: Tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.name not in SUPPORTED_GATES:
            raise ValueError(f"Unsupported gate '{self.name}'")
        expected_arity = 1 if self.name in SINGLE_QUBIT_GATES else 2
        if len(self.qubits) != expected_arity:
            raise ValueError(f"Gate '{self.name}' expects {expected_arity} qubit(s), got {len(self.qubits)}")
        if expected_arity == 2 and self.qubits[0] == self.qubits[1]:
            raise ValueError(f"Two-qubit gate '{self.name}' requires distinct qubits, got {self.qubits}")
        if any(q < 0 for q in self.qubits):
            raise ValueError(f"Qubit indices must be non-negative, got {self.qubits}")
        expected_params = 1 if self.name in PARAMETRIC_GATES else 0
        if len(self.params) != expected_params:
            raise ValueError(f"Gate '{self.name}' expects {expected_params} parameter(s), got {len(self.params)}")

    def matrix(self) -> ComplexMatrix:
        return gate_matrix(self.name, self.params)

    def inverse(self) -> "Gate":
        if self.name in {"H", "X", "Y", "Z", "CNOT", "CZ", "SWAP"}:
            return self
        if self.name == "S":
            return Gate("Sdg", self.qubits)
        if self.name == "Sdg":
            return Gate("S", self.qubits)
        if self.name == "T":
            return Gate("Tdg", self.qubits)
        if self.name == "Tdg":
            return Gate("T", self.qubits)
        return Gate(self.name, self.qubits, (-self.params[0],))

    def is_t_gate(self) -> bool:
        return self.name in {"T", "Tdg"}

    def is_two_qubit(self) -> bool:
        return self.name in TWO_QUBIT_GATES

    def to_openqasm2(self) -> str:
        qs = ", ".join(f"q[{q}]" for q in self.qubits)
        if self.name == "CNOT":
            return f"cx {qs};"
        if self.name == "Sdg":
            return f"sdg {qs};"
        if self.name == "Tdg":
            return f"tdg {qs};"
        if self.name in PARAMETRIC_GATES:
            return f"{self.name.lower()}({self.params[0]:.12g}) {qs};"
        return f"{self.name.lower()} {qs};"


@dataclass(frozen=True)
class CircuitMetrics:
    """Resource counts for a quantum circuit."""

    n_qubits: int
    gate_count: int
    single_qubit_count: int
    two_qubit_count: int
    cnot_count: int
    t_count: int
    t_depth: int
    clifford_count: int
    continuous_rotation_count: int
    estimated_t_count_eps_1e8: int
    depth: int

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


class QuantumCircuit:
    """Ordered list of quantum gates over a fixed register of qubits."""

    def __init__(self, n_qubits: int, gates: Optional[Iterable[Gate]] = None, name: str = "circuit") -> None:
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive")
        self.n_qubits = int(n_qubits)
        self.name = name
        self.gates: List[Gate] = []
        if gates is not None:
            for g in gates:
                self.add(g)

    def add(self, gate: Gate) -> "QuantumCircuit":
        for q in gate.qubits:
            if q >= self.n_qubits:
                raise ValueError(f"Qubit index {q} out of range for {self.n_qubits}-qubit circuit")
        self.gates.append(gate)
        return self

    def h(self, q: int) -> "QuantumCircuit":
        return self.add(Gate("H", (q,)))

    def x(self, q: int) -> "QuantumCircuit":
        return self.add(Gate("X", (q,)))

    def y(self, q: int) -> "QuantumCircuit":
        return self.add(Gate("Y", (q,)))

    def z(self, q: int) -> "QuantumCircuit":
        return self.add(Gate("Z", (q,)))

    def s(self, q: int) -> "QuantumCircuit":
        return self.add(Gate("S", (q,)))

    def sdg(self, q: int) -> "QuantumCircuit":
        return self.add(Gate("Sdg", (q,)))

    def t(self, q: int) -> "QuantumCircuit":
        return self.add(Gate("T", (q,)))

    def tdg(self, q: int) -> "QuantumCircuit":
        return self.add(Gate("Tdg", (q,)))

    def rx(self, theta: float, q: int) -> "QuantumCircuit":
        return self.add(Gate("RX", (q,), (float(theta),)))

    def ry(self, theta: float, q: int) -> "QuantumCircuit":
        return self.add(Gate("RY", (q,), (float(theta),)))

    def rz(self, theta: float, q: int) -> "QuantumCircuit":
        return self.add(Gate("RZ", (q,), (float(theta),)))

    def cnot(self, control: int, target: int) -> "QuantumCircuit":
        return self.add(Gate("CNOT", (control, target)))

    def cz(self, q0: int, q1: int) -> "QuantumCircuit":
        return self.add(Gate("CZ", (q0, q1)))

    def swap(self, q0: int, q1: int) -> "QuantumCircuit":
        return self.add(Gate("SWAP", (q0, q1)))

    def rzz(self, theta: float, q0: int, q1: int) -> "QuantumCircuit":
        return self.add(Gate("RZZ", (q0, q1), (float(theta),)))

    def copy(self) -> "QuantumCircuit":
        return QuantumCircuit(self.n_qubits, self.gates, name=self.name)

    def inverse(self) -> "QuantumCircuit":
        return QuantumCircuit(
            self.n_qubits,
            (g.inverse() for g in reversed(self.gates)),
            name=f"{self.name}_inv",
        )

    def __len__(self) -> int:
        return len(self.gates)

    def __iter__(self):
        return iter(self.gates)

    def decompose_to_basic(self, expand_cz: bool = True, expand_swap: bool = True, expand_rzz: bool = True) -> "QuantumCircuit":
        """Expand composite two-qubit gates into {CNOT, H, RZ} primitives."""
        out = QuantumCircuit(self.n_qubits, name=self.name)
        for g in self.gates:
            if g.name == "SWAP" and expand_swap:
                a, b = g.qubits
                out.cnot(a, b).cnot(b, a).cnot(a, b)
            elif g.name == "CZ" and expand_cz:
                a, b = g.qubits
                out.h(b).cnot(a, b).h(b)
            elif g.name == "RZZ" and expand_rzz:
                a, b = g.qubits
                theta = g.params[0]
                out.cnot(a, b).rz(theta, b).cnot(a, b)
            else:
                out.add(g)
        return out

    def metrics(self, eps: float = 1e-8) -> CircuitMetrics:
        """Compute exact gate counts, discrete T-count, T-depth, 2Q-count, and circuit depth."""
        qubit_layers = [0] * self.n_qubits
        qubit_t_layers = [0] * self.n_qubits
        single_q = 0
        two_q = 0
        cnot_count = 0
        t_count = 0
        clifford_count = 0
        cont_rot = 0
        est_t = 0

        for g in self.gates:
            if g.is_two_qubit():
                two_q += 1
                if g.name == "CNOT":
                    cnot_count += 1
                elif g.name == "SWAP":
                    cnot_count += 0  # kept distinct until decomposed
                elif g.name == "RZZ":
                    theta = g.params[0]
                    if is_clifford_angle(theta):
                        clifford_count += 1
                    elif is_t_multiple_angle(theta):
                        t_count += 1
                        est_t += 1
                    else:
                        cont_rot += 1
                        est_t += estimate_rz_t_count(theta, eps=eps)
                if g.name in CLIFFORD_GATES:
                    clifford_count += 1
            else:
                single_q += 1
                if g.name in {"T", "Tdg"}:
                    t_count += 1
                    est_t += 1
                elif g.name in CLIFFORD_GATES:
                    clifford_count += 1
                elif g.name in {"RX", "RY", "RZ"}:
                    theta = g.params[0]
                    if is_clifford_angle(theta):
                        clifford_count += 1
                    elif is_t_multiple_angle(theta):
                        t_count += 1
                        est_t += 1
                    else:
                        cont_rot += 1
                        est_t += estimate_rz_t_count(theta, eps=eps)

            # Schedule ASAP layer depth
            start_layer = max(qubit_layers[q] for q in g.qubits) + 1
            for q in g.qubits:
                qubit_layers[q] = start_layer

            # Schedule T-depth considering discrete T/Tdg and non-Clifford T-multiples
            gate_has_t = g.is_t_gate() or (
                g.name in {"RX", "RY", "RZ", "RZZ"} and is_t_multiple_angle(g.params[0])
            )
            base_t = max(qubit_t_layers[q] for q in g.qubits)
            new_t = base_t + (1 if gate_has_t else 0)
            for q in g.qubits:
                qubit_t_layers[q] = new_t

        return CircuitMetrics(
            n_qubits=self.n_qubits,
            gate_count=len(self.gates),
            single_qubit_count=single_q,
            two_qubit_count=two_q,
            cnot_count=cnot_count,
            t_count=t_count,
            t_depth=max(qubit_t_layers, default=0),
            clifford_count=clifford_count,
            continuous_rotation_count=cont_rot,
            estimated_t_count_eps_1e8=est_t,
            depth=max(qubit_layers, default=0),
        )

    def apply_to_statevector(self, state: Sequence[complex], use_numpy: Optional[bool] = None) -> List[complex]:
        """Apply the circuit to a statevector of length 2**n_qubits."""
        dim = 1 << self.n_qubits
        if len(state) != dim:
            raise ValueError(f"Expected statevector length {dim}, got {len(state)}")
        want_np = HAS_NUMPY if use_numpy is None else (use_numpy and HAS_NUMPY)

        if want_np:
            psi = np.asarray(state, dtype=np.complex128).copy()
            for g in self.gates:
                psi = _apply_gate_numpy(psi, self.n_qubits, g)
            return psi.tolist()

        psi_py = [complex(x) for x in state]
        for g in self.gates:
            psi_py = _apply_gate_python(psi_py, self.n_qubits, g)
        return psi_py

    def unitary(self, max_qubits: int = 7) -> Any:
        """Build the full 2^n x 2^n unitary matrix column-by-column."""
        if self.n_qubits > max_qubits:
            raise ValueError(f"Dense unitary restricted to <= {max_qubits} qubits (got {self.n_qubits})")
        dim = 1 << self.n_qubits
        if HAS_NUMPY:
            mat = np.zeros((dim, dim), dtype=np.complex128)
            for col in range(dim):
                basis = np.zeros(dim, dtype=np.complex128)
                basis[col] = 1.0
                for g in self.gates:
                    basis = _apply_gate_numpy(basis, self.n_qubits, g)
                mat[:, col] = basis
            return mat

        cols: List[List[complex]] = []
        for col in range(dim):
            basis_py = [0j] * dim
            basis_py[col] = 1.0
            for g in self.gates:
                basis_py = _apply_gate_python(basis_py, self.n_qubits, g)
            cols.append(basis_py)
        return [[cols[c][r] for c in range(dim)] for r in range(dim)]

    def unitarity_error(self, max_qubits: int = 7) -> float:
        """Return Frobenius norm ||U^dagger U - I||_F for the compiled circuit."""
        return matrix_unitarity_error(self.unitary(max_qubits=max_qubits))

    def to_openqasm2(self) -> str:
        """Export the circuit as valid OpenQASM 2.0 text."""
        lines = [
            "OPENQASM 2.0;",
            'include "qelib1.inc";',
            f"qreg q[{self.n_qubits}];",
        ]
        for g in self.gates:
            if g.name == "RZZ":
                a, b = g.qubits
                lines.append(f"cx q[{a}], q[{b}];")
                lines.append(f"rz({g.params[0]:.12g}) q[{b}];")
                lines.append(f"cx q[{a}], q[{b}];")
            else:
                lines.append(g.to_openqasm2())
        return "\n".join(lines) + "\n"


def _apply_gate_numpy(psi: Any, n_qubits: int, gate: Gate) -> Any:
    """Fast vectorized single- or two-qubit gate application (little-endian qubit 0 = LSB)."""
    # Reshape to tensor where axis (n_qubits - 1 - q) indexes qubit q.
    # Using MSB-first indexing in reshape keeps basis integer index matching statevector order.
    dim = 1 << n_qubits
    if len(gate.qubits) == 1:
        q = gate.qubits[0]
        axis = n_qubits - 1 - q
        mat = np.asarray(gate.matrix(), dtype=np.complex128)
        t = psi.reshape((2,) * n_qubits)
        t = np.tensordot(mat, t, axes=([1], [axis]))
        t = np.moveaxis(t, 0, axis)
        return t.reshape(dim)

    q0, q1 = gate.qubits
    if gate.name == "CNOT":
        bit0 = 1 << q0
        bit1 = 1 << q1
        idx = np.arange(dim)
        mask = (idx & bit0) != 0
        src = idx[mask & ((idx & bit1) == 0)]
        dst = src | bit1
        out = psi.copy()
        out[src] = psi[dst]
        out[dst] = psi[src]
        return out
    if gate.name == "CZ":
        mask = (1 << q0) | (1 << q1)
        idx = np.arange(dim)
        out = psi.copy()
        out[(idx & mask) == mask] *= -1.0
        return out
    if gate.name == "SWAP":
        bit0 = 1 << q0
        bit1 = 1 << q1
        idx = np.arange(dim)
        mask = ((idx & bit0) != 0) & ((idx & bit1) == 0)
        a = idx[mask]
        b = (a ^ bit0) ^ bit1
        out = psi.copy()
        out[a] = psi[b]
        out[b] = psi[a]
        return out
    if gate.name == "RZZ":
        theta = gate.params[0]
        bit0 = 1 << q0
        bit1 = 1 << q1
        idx = np.arange(dim)
        parity = (((idx & bit0) != 0) ^ ((idx & bit1) != 0)).astype(np.float64)
        # z0*z1 = +1 if same bit (parity 0), -1 if different (parity 1)
        z0z1 = 1.0 - 2.0 * parity
        return psi * np.exp(-0.5j * theta * z0z1)
    raise ValueError(f"Unhandled two-qubit gate: {gate.name}")  # pragma: no cover


def _apply_gate_python(psi: List[complex], n_qubits: int, gate: Gate) -> List[complex]:
    """Pure-Python fallback gate application (little-endian qubit 0 = LSB)."""
    dim = 1 << n_qubits
    out = psi[:]
    if len(gate.qubits) == 1:
        q = gate.qubits[0]
        bit = 1 << q
        u = gate.matrix()
        u00, u01 = u[0][0], u[0][1]
        u10, u11 = u[1][0], u[1][1]
        for i in range(dim):
            if (i & bit) == 0:
                j = i | bit
                a = psi[i]
                b = psi[j]
                out[i] = u00 * a + u01 * b
                out[j] = u10 * a + u11 * b
        return out

    q0, q1 = gate.qubits
    b0 = 1 << q0
    b1 = 1 << q1
    if gate.name == "CNOT":
        for i in range(dim):
            if (i & b0) != 0 and (i & b1) == 0:
                j = i | b1
                out[i], out[j] = psi[j], psi[i]
        return out
    if gate.name == "CZ":
        for i in range(dim):
            if (i & b0) != 0 and (i & b1) != 0:
                out[i] = -psi[i]
        return out
    if gate.name == "SWAP":
        for i in range(dim):
            if (i & b0) != 0 and (i & b1) == 0:
                j = (i ^ b0) ^ b1
                out[i], out[j] = psi[j], psi[i]
        return out
    if gate.name == "RZZ":
        theta = gate.params[0]
        ep = cmath.exp(0.5j * theta)
        em = cmath.exp(-0.5j * theta)
        for i in range(dim):
            same = ((i & b0) != 0) == ((i & b1) != 0)
            out[i] = psi[i] * (em if same else ep)
        return out
    raise ValueError(f"Unhandled two-qubit gate: {gate.name}")  # pragma: no cover


def random_circuit(
    n_qubits: int,
    depth: int,
    seed: int = 42,
    clifford_t_only: bool = False,
) -> QuantumCircuit:
    """Generate a deterministic pseudo-random circuit for testing and benchmarking."""
    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits, name=f"rand_{n_qubits}q_d{depth}_s{seed}")
    discrete_1q = ["H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg"]
    cont_1q = ["RX", "RY", "RZ"]
    two_q = ["CNOT", "CZ", "SWAP"] if not clifford_t_only else ["CNOT", "CZ"]
    if not clifford_t_only:
        two_q.append("RZZ")

    for _ in range(depth):
        if n_qubits >= 2 and rng.random() < 0.45:
            gname = rng.choice(two_q)
            q0, q1 = rng.sample(range(n_qubits), 2)
            if gname == "RZZ":
                qc.add(Gate(gname, (q0, q1), (rng.uniform(-math.pi, math.pi),)))
            else:
                qc.add(Gate(gname, (q0, q1)))
        else:
            q = rng.randrange(n_qubits)
            if clifford_t_only or rng.random() < 0.65:
                gname = rng.choice(discrete_1q)
                qc.add(Gate(gname, (q,)))
            else:
                gname = rng.choice(cont_1q)
                qc.add(Gate(gname, (q,), (rng.uniform(-math.pi, math.pi),)))
    return qc
