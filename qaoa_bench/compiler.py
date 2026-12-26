"""Deterministic reversible and Clifford+T quantum circuit compiler.

Optimization passes (all exact up to global phase):
1. Composite decomposition (SWAP -> 3 CNOT, CZ -> H-CNOT-H, RZZ -> CNOT-RZ-CNOT)
   and canonicalization of discrete Z-rotations into {Z, S, Sdg, T, Tdg}.
2. Exact commutation across diagonal gates, CNOT controls (diagonal 1Q),
   CNOT targets (X / RX), and disjoint/sharing CNOT pairs.
3. Local cancellation and rotation fusion (H^2=I, X^2=I, CNOT^2=I, T*T=S,
   T*Tdg=I, S*S=Z, RX/RY/RZ angle merging, X*RZ(a)*X=RZ(-a)).
4. Template rewriting (H*Z*H=X, H*X*H=Z, H*RX*H=RZ, H*RZ*H=RX,
   H-H-CNOT-H-H reversal, 4-CNOT triangle -> 1 CNOT).
5. CNOT-phase-polynomial fusion: merges all Z-phase rotations acting on the
   same GF(2) parity linear form across each {CNOT, Z, S, Sdg, T, Tdg, RZ} block.
6. Pure-CNOT block Gaussian-elimination re-synthesis (keeps replacement only
   when strictly fewer CNOTs are produced).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

from .circuit import (
    ANGLE_TOL,
    DIAGONAL_1Q_GATES,
    HAS_NUMPY,
    CircuitMetrics,
    Gate,
    QuantumCircuit,
    angle_mod_2pi_positive,
    classify_z_rotation,
    normalize_angle,
)

if HAS_NUMPY:
    import numpy as np  # type: ignore

SELF_INVERSE_1Q = frozenset({"H", "X", "Y", "Z"})


@dataclass(frozen=True)
class CompileReport:
    """Summary of compilation passes and measured resource delta."""

    before: CircuitMetrics
    after: CircuitMetrics
    iterations: int
    applied_rules: Dict[str, int]
    t_count_reduction_pct: float
    two_qubit_reduction_pct: float
    gate_count_reduction_pct: float
    depth_reduction_pct: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "iterations": self.iterations,
            "applied_rules": dict(self.applied_rules),
            "t_count_reduction_pct": self.t_count_reduction_pct,
            "two_qubit_reduction_pct": self.two_qubit_reduction_pct,
            "gate_count_reduction_pct": self.gate_count_reduction_pct,
            "depth_reduction_pct": self.depth_reduction_pct,
        }


def _pct_reduction(before: int, after: int) -> float:
    if before <= 0:
        return 0.0
    return round(100.0 * (before - after) / before, 2)


def _bump(stats: Dict[str, int], key: str, delta: int = 1) -> None:
    if delta:
        stats[key] = stats.get(key, 0) + delta


def _diag_angle(gate: Gate) -> Optional[float]:
    """Return phase phi in diag(1, exp(i * phi)) up to global phase, or None."""
    if gate.name == "Z":
        return math.pi
    if gate.name == "S":
        return math.pi / 2.0
    if gate.name == "Sdg":
        return -math.pi / 2.0
    if gate.name == "T":
        return math.pi / 4.0
    if gate.name == "Tdg":
        return -math.pi / 4.0
    if gate.name == "RZ":
        return gate.params[0]
    return None


def _emit_diag_gates(qubit: int, angle: float, prefer_clifford_t: bool = True) -> List[Gate]:
    """Emit minimal canonical Z-rotation gate sequence for diag(1, exp(i * angle))."""
    a = normalize_angle(angle)
    if abs(a) < ANGLE_TOL:
        return []
    if prefer_clifford_t:
        kind, norm = classify_z_rotation(a)
        if kind == "I":
            return []
        if kind == "T":
            return [Gate("T", (qubit,))]
        if kind == "S":
            return [Gate("S", (qubit,))]
        if kind == "S_T":
            return [Gate("S", (qubit,)), Gate("T", (qubit,))]
        if kind == "Z":
            return [Gate("Z", (qubit,))]
        if kind == "Z_T":
            return [Gate("Z", (qubit,)), Gate("T", (qubit,))]
        if kind == "Sdg":
            return [Gate("Sdg", (qubit,))]
        if kind == "Tdg":
            return [Gate("Tdg", (qubit,))]
        return [Gate("RZ", (qubit,), (norm,))]
    return [Gate("RZ", (qubit,), (a,))]


def _canonicalize_single_gates(gates: List[Gate], stats: Dict[str, int]) -> List[Gate]:
    out: List[Gate] = []
    for g in gates:
        if g.name == "RZ":
            emitted = _emit_diag_gates(g.qubits[0], g.params[0])
            if not emitted:
                _bump(stats, "drop_identity_rz")
            elif len(emitted) == 1 and emitted[0].name != "RZ":
                _bump(stats, "canonicalize_rz_to_clifford_t")
            out.extend(emitted)
        elif g.name == "RX":
            a = normalize_angle(g.params[0])
            if abs(a) < ANGLE_TOL:
                _bump(stats, "drop_identity_rx")
            elif abs(abs(a) - math.pi) < ANGLE_TOL:
                out.append(Gate("X", g.qubits))
                _bump(stats, "canonicalize_rx_to_x")
            else:
                out.append(Gate("RX", g.qubits, (a,)))
        elif g.name == "RY":
            a = normalize_angle(g.params[0])
            if abs(a) < ANGLE_TOL:
                _bump(stats, "drop_identity_ry")
            elif abs(abs(a) - math.pi) < ANGLE_TOL:
                out.append(Gate("Y", g.qubits))
                _bump(stats, "canonicalize_ry_to_y")
            else:
                out.append(Gate("RY", g.qubits, (a,)))
        else:
            out.append(g)
    return out


def _gates_commute(g1: Gate, g2: Gate) -> bool:
    """Return True if g1 and g2 strictly commute (up to global phase = +1)."""
    q1 = set(g1.qubits)
    q2 = set(g2.qubits)
    if q1.isdisjoint(q2):
        return True

    # Two diagonal 1Q gates on the same qubit always commute.
    if g1.name in DIAGONAL_1Q_GATES and g2.name in DIAGONAL_1Q_GATES:
        return True

    # Same axis rotations commute.
    if g1.name in {"X", "RX"} and g2.name in {"X", "RX"}:
        return True
    if g1.name in {"Y", "RY"} and g2.name in {"Y", "RY"}:
        return True

    # Commutation across CNOT(c, t).
    if g1.name == "CNOT" and len(g2.qubits) == 1:
        c, t = g1.qubits
        q = g2.qubits[0]
        if q == c and g2.name in DIAGONAL_1Q_GATES:
            return True
        if q == t and g2.name in {"X", "RX"}:
            return True
    if g2.name == "CNOT" and len(g1.qubits) == 1:
        return _gates_commute(g2, g1)

    # Commutation across CZ(a, b): any diagonal 1Q gate commutes.
    if g1.name == "CZ" and g2.name in DIAGONAL_1Q_GATES:
        return True
    if g2.name == "CZ" and g1.name in DIAGONAL_1Q_GATES:
        return True

    # Two CNOTs commute if control of one is not target of the other.
    if g1.name == "CNOT" and g2.name == "CNOT":
        c1, t1 = g1.qubits
        c2, t2 = g2.qubits
        return c1 != t2 and t1 != c2

    # Two CZ gates always commute.
    if g1.name == "CZ" and g2.name == "CZ":
        return True

    return False


def _cancel_and_fuse_pair(g1: Gate, g2: Gate, stats: Dict[str, int]) -> Optional[List[Gate]]:
    """Fuse or cancel two adjacent gates acting on overlapping qubits; None if unchanged."""
    if g1.qubits != g2.qubits:
        return None

    # Exact self-inverse cancellation.
    if g1.name == g2.name and g1.name in {"H", "X", "Y", "Z", "CNOT", "CZ", "SWAP"}:
        _bump(stats, f"cancel_{g1.name.lower()}_pair")
        return []

    # Diagonal 1Q phase fusion (covers T*T=S, T*Tdg=I, S*S=Z, Z*S=Sdg, RZ*T, etc.).
    if g1.name in DIAGONAL_1Q_GATES and g2.name in DIAGONAL_1Q_GATES:
        a1 = _diag_angle(g1)
        a2 = _diag_angle(g2)
        if a1 is not None and a2 is not None:
            merged = _emit_diag_gates(g1.qubits[0], a1 + a2)
            if len(merged) < 2 or [g.name for g in merged] != [g1.name, g2.name]:
                if not merged:
                    _bump(stats, "cancel_diagonal_pair")
                else:
                    _bump(stats, "fuse_diagonal_pair")
                return merged
            return None

    # RX / RY fusion (including X*RX and Y*RY up to global phase).
    if g1.name in {"X", "RX"} and g2.name in {"X", "RX"}:
        a1 = math.pi if g1.name == "X" else g1.params[0]
        a2 = math.pi if g2.name == "X" else g2.params[0]
        s = normalize_angle(a1 + a2)
        _bump(stats, "fuse_rx_pair")
        if abs(s) < ANGLE_TOL:
            return []
        if abs(abs(s) - math.pi) < ANGLE_TOL:
            return [Gate("X", g1.qubits)]
        return [Gate("RX", g1.qubits, (s,))]

    if g1.name in {"Y", "RY"} and g2.name in {"Y", "RY"}:
        a1 = math.pi if g1.name == "Y" else g1.params[0]
        a2 = math.pi if g2.name == "Y" else g2.params[0]
        s = normalize_angle(a1 + a2)
        _bump(stats, "fuse_ry_pair")
        if abs(s) < ANGLE_TOL:
            return []
        if abs(abs(s) - math.pi) < ANGLE_TOL:
            return [Gate("Y", g1.qubits)]
        return [Gate("RY", g1.qubits, (s,))]

    return None


def _pass_cancel_with_commutation(gates: List[Gate], stats: Dict[str, int], max_lookahead: int = 24) -> List[Gate]:
    """Cancel or fuse gates even when separated by commuting operations."""
    seq = list(gates)
    i = 0
    while i < len(seq):
        g1 = seq[i]
        merged_found = False
        q1_set = set(g1.qubits)
        # Scan forward while every intermediate gate commutes with g1 (so g1 can move right).
        limit = min(len(seq), i + 1 + max_lookahead)
        for j in range(i + 1, limit):
            g2 = seq[j]
            if g2.qubits == g1.qubits:
                replacement = _cancel_and_fuse_pair(g1, g2, stats)
                if replacement is not None:
                    # Also verify g2 didn't lose ordering: moving g1 right past [i+1..j-1] is valid
                    # because we checked _gates_commute(g1, seq[k]) for all k in (i, j).
                    if len(replacement) < 2 or _pair_improves_canon(g1, g2, replacement):
                        del seq[j]
                        seq[i : i + 1] = replacement
                        # Step back slightly to catch cascading cancellations.
                        i = max(0, i - 2)
                        merged_found = True
                        break
            if not _gates_commute(g1, g2):
                break
            if not q1_set.isdisjoint(g2.qubits):
                # Keep scanning through commuting gates on the same qubit.
                continue
        if not merged_found:
            i += 1
    return seq


def _pair_improves_canon(g1: Gate, g2: Gate, replacement: List[Gate]) -> bool:
    """Avoid infinite oscillation when rewriting e.g. T*Z into Z*T."""
    order = {"Z": 0, "S": 1, "Sdg": 2, "T": 3, "Tdg": 4, "RZ": 5}
    if len(replacement) == 2:
        old_key = (order.get(g1.name, 9), order.get(g2.name, 9))
        new_key = (order.get(replacement[0].name, 9), order.get(replacement[1].name, 9))
        return new_key < old_key
    return True


def _pass_template_rewrites(gates: List[Gate], stats: Dict[str, int]) -> List[Gate]:
    """Apply exact algebraic template identities across local qubit timelines."""
    seq = list(gates)
    changed = True
    while changed:
        changed = False
        # 1) Single-qubit conjugation templates on next gate touching same qubit.
        new_seq: List[Gate] = []
        i = 0
        while i < len(seq):
            # Look for H - G - H on same qubit with no interfering gate on that qubit.
            if i + 2 < len(seq) and seq[i].name == "H" and len(seq[i].qubits) == 1:
                q = seq[i].qubits[0]
                if seq[i + 1].qubits == (q,) and seq[i + 2].name == "H" and seq[i + 2].qubits == (q,):
                    mid = seq[i + 1]
                    if mid.name == "Z":
                        new_seq.append(Gate("X", (q,)))
                        _bump(stats, "template_hzh_to_x")
                        i += 3
                        changed = True
                        continue
                    if mid.name == "X":
                        new_seq.append(Gate("Z", (q,)))
                        _bump(stats, "template_hxh_to_z")
                        i += 3
                        changed = True
                        continue
                    if mid.name == "RX":
                        new_seq.extend(_emit_diag_gates(q, mid.params[0]))
                        _bump(stats, "template_hrxh_to_rz")
                        i += 3
                        changed = True
                        continue
                    if mid.name == "RZ":
                        a = normalize_angle(mid.params[0])
                        if abs(a) < ANGLE_TOL:
                            pass
                        elif abs(abs(a) - math.pi) < ANGLE_TOL:
                            new_seq.append(Gate("X", (q,)))
                        else:
                            new_seq.append(Gate("RX", (q,), (a,)))
                        _bump(stats, "template_hrzh_to_rx")
                        i += 3
                        changed = True
                        continue

            # Look for X - diag - X => diag(-phi) (exact up to global phase).
            if i + 2 < len(seq) and seq[i].name == "X":
                q = seq[i].qubits[0]
                if (
                    seq[i + 1].qubits == (q,)
                    and seq[i + 1].name in DIAGONAL_1Q_GATES
                    and seq[i + 2].name == "X"
                    and seq[i + 2].qubits == (q,)
                ):
                    phi = _diag_angle(seq[i + 1])
                    assert phi is not None
                    new_seq.extend(_emit_diag_gates(q, -phi))
                    _bump(stats, "template_x_diag_x")
                    i += 3
                    changed = True
                    continue

            # Look for H(c), H(t), CNOT(c, t), H(c), H(t) => CNOT(t, c) (contiguous window of 5).
            if i + 4 < len(seq):
                w = seq[i : i + 5]
                if (
                    w[0].name == "H"
                    and w[1].name == "H"
                    and w[2].name == "CNOT"
                    and w[3].name == "H"
                    and w[4].name == "H"
                ):
                    c, t = w[2].qubits
                    left_qs = {w[0].qubits[0], w[1].qubits[0]}
                    right_qs = {w[3].qubits[0], w[4].qubits[0]}
                    if left_qs == {c, t} and right_qs == {c, t}:
                        new_seq.append(Gate("CNOT", (t, c)))
                        _bump(stats, "template_hadamard_cnot_reversal")
                        i += 5
                        changed = True
                        continue

            # Look for 4-CNOT triangle: CNOT(a,b) CNOT(b,c) CNOT(a,b) CNOT(b,c) = CNOT(a,c).
            if i + 3 < len(seq):
                w = seq[i : i + 4]
                if all(g.name == "CNOT" for g in w):
                    if w[0] == w[2] and w[1] == w[3]:
                        a, b = w[0].qubits
                        c1, d1 = w[1].qubits
                        if b == c1 and a != d1:
                            new_seq.append(Gate("CNOT", (a, d1)))
                            _bump(stats, "template_cnot_triangle")
                            i += 4
                            changed = True
                            continue

            new_seq.append(seq[i])
            i += 1
        seq = new_seq
    return seq


def _pass_phase_polynomial_fusion(n_qubits: int, gates: List[Gate], stats: Dict[str, int]) -> List[Gate]:
    """Fuse diagonal rotations sharing identical GF(2) parities inside CNOT+diagonal blocks.

    For each maximal contiguous block drawn from {CNOT, Z, S, Sdg, T, Tdg, RZ}:
    - Track the parity bitmask mask[q] representing x_q as a linear function of block inputs.
    - Accumulate total rotation angle per distinct parity bitmask across the whole block.
    - Replay the CNOT skeleton and emit each non-zero fused rotation exactly once at the
      first position where that parity is present on any qubit.
    """
    out: List[Gate] = []
    i = 0
    block_allowed = DIAGONAL_1Q_GATES | {"CNOT"}

    while i < len(gates):
        if gates[i].name not in block_allowed:
            out.append(gates[i])
            i += 1
            continue

        j = i
        while j < len(gates) and gates[j].name in block_allowed:
            j += 1
        block = gates[i:j]
        i = j

        # Compute parity at each diagonal gate and total fused phase per parity mask.
        masks = [1 << q for q in range(n_qubits)]
        phase_sums: Dict[int, float] = {}
        diag_positions: Dict[int, int] = {}
        n_diag_original = 0

        for idx, g in enumerate(block):
            if g.name == "CNOT":
                c, t = g.qubits
                masks[t] ^= masks[c]
            else:
                q = g.qubits[0]
                phi = _diag_angle(g)
                assert phi is not None
                n_diag_original += 1
                p = masks[q]
                phase_sums[p] = phase_sums.get(p, 0.0) + phi
                diag_positions[idx] = p

        if n_diag_original <= 1:
            out.extend(block)
            continue

        # Replay CNOTs and emit each fused parity phase at its first occurrence.
        emitted_parities = set()
        rebuilt: List[Gate] = []
        n_diag_after = 0
        for idx, g in enumerate(block):
            if g.name == "CNOT":
                rebuilt.append(g)
            else:
                p = diag_positions[idx]
                if p in emitted_parities:
                    _bump(stats, "phase_poly_merged_term")
                    continue
                emitted_parities.add(p)
                total = angle_mod_2pi_positive(phase_sums.get(p, 0.0))
                if abs(total) < ANGLE_TOL:
                    _bump(stats, "phase_poly_canceled_term")
                    continue
                fused_gates = _emit_diag_gates(g.qubits[0], total)
                rebuilt.extend(fused_gates)
                n_diag_after += len(fused_gates)

        # Keep rebuilt block only if it does not increase gate/T count.
        if len(rebuilt) <= len(block):
            out.extend(rebuilt)
        else:
            out.extend(block)

    return out


def _synthesize_cnot_matrix(rows: List[int], n_qubits: int) -> List[Gate]:
    """Synthesize a linear GF(2) invertible map into a CNOT sequence via Gaussian elimination.

    rows[i] encodes the bitmask of input variables summed into output qubit i.
    Working backward from output matrix M to identity records inverse row ops in reverse order.
    """
    m = rows[:]
    ops_rev: List[Tuple[int, int]] = []

    # Eliminate lower triangular entries (pivot column col).
    for col in range(n_qubits):
        pivot_bit = 1 << col
        if (m[col] & pivot_bit) == 0:
            swap_row = -1
            for r in range(col + 1, n_qubits):
                if m[r] & pivot_bit:
                    swap_row = r
                    break
            if swap_row == -1:
                raise ValueError("Linear matrix is singular over GF(2)")
            # Swap row col and swap_row using 3 XOR ops (CNOTs).
            m[col] ^= m[swap_row]
            ops_rev.append((swap_row, col))
            m[swap_row] ^= m[col]
            ops_rev.append((col, swap_row))
            m[col] ^= m[swap_row]
            ops_rev.append((swap_row, col))

        for r in range(col + 1, n_qubits):
            if m[r] & pivot_bit:
                m[r] ^= m[col]
                ops_rev.append((col, r))

    # Eliminate upper triangular entries.
    for col in range(n_qubits - 1, -1, -1):
        pivot_bit = 1 << col
        for r in range(col):
            if m[r] & pivot_bit:
                m[r] ^= m[col]
                ops_rev.append((col, r))

    # Reverse ops reconstruct M from I.
    return [Gate("CNOT", (c, t)) for c, t in reversed(ops_rev)]


def _pass_cnot_resynthesis(n_qubits: int, gates: List[Gate], stats: Dict[str, int]) -> List[Gate]:
    """Re-synthesize contiguous pure-CNOT blocks when Gaussian elimination uses fewer CNOTs."""
    out: List[Gate] = []
    i = 0
    while i < len(gates):
        if gates[i].name != "CNOT":
            out.append(gates[i])
            i += 1
            continue
        j = i
        while j < len(gates) and gates[j].name == "CNOT":
            j += 1
        block = gates[i:j]
        i = j

        if len(block) <= 1 or n_qubits > 24:
            out.extend(block)
            continue

        # Restrict Gaussian elimination to active qubits in this block.
        active = sorted({q for g in block for q in g.qubits})
        local_idx = {q: idx for idx, q in enumerate(active)}
        k = len(active)
        rows = [1 << idx for idx in range(k)]
        for g in block:
            c, t = local_idx[g.qubits[0]], local_idx[g.qubits[1]]
            rows[t] ^= rows[c]

        # Identity check first.
        if all(rows[idx] == (1 << idx) for idx in range(k)):
            _bump(stats, "cnot_resynth_identity", len(block))
            continue

        synth_local = _synthesize_cnot_matrix(rows, k)
        if len(synth_local) < len(block):
            _bump(stats, "cnot_resynth_saved", len(block) - len(synth_local))
            for sg in synth_local:
                out.append(Gate("CNOT", (active[sg.qubits[0]], active[sg.qubits[1]])))
        else:
            out.extend(block)

    return out


def _pass_phase_poly_cnot_cleanup(n_qubits: int, gates: List[Gate], stats: Dict[str, int]) -> List[Gate]:
    """Push trailing pure-CNOT blocks together after phase-poly cancellation frees qubits."""
    seq = list(gates)
    # Bubble any diagonal gate leftward across a CNOT when it acts on the CNOT's control qubit.
    changed = True
    while changed:
        changed = False
        for i in range(len(seq) - 1):
            g1, g2 = seq[i], seq[i + 1]
            if g1.name == "CNOT" and g2.name in DIAGONAL_1Q_GATES and g2.qubits[0] == g1.qubits[0]:
                seq[i], seq[i + 1] = g2, g1
                changed = True
    return _pass_cnot_resynthesis(n_qubits, seq, stats)


def compile_circuit(
    circuit: QuantumCircuit,
    decompose: bool = True,
    max_iters: int = 8,
    use_phase_poly: bool = True,
) -> Tuple[QuantumCircuit, CompileReport]:
    """Compile and optimize a circuit with exact equivalence up to global phase."""
    working = circuit.decompose_to_basic() if decompose else circuit.copy()
    before = working.metrics() if decompose else circuit.metrics()
    stats: Dict[str, int] = {}

    gates = _canonicalize_single_gates(working.gates, stats)
    best_gates = list(gates)
    best_score = _score_gates(circuit.n_qubits, best_gates)

    iterations = 0
    for it in range(1, max_iters + 1):
        iterations = it
        prev_snapshot = tuple(gates)

        gates = _pass_cancel_with_commutation(gates, stats)
        gates = _pass_template_rewrites(gates, stats)
        gates = _pass_cnot_resynthesis(circuit.n_qubits, gates, stats)
        if use_phase_poly:
            gates = _pass_phase_polynomial_fusion(circuit.n_qubits, gates, stats)
        gates = _pass_phase_poly_cnot_cleanup(circuit.n_qubits, gates, stats)
        gates = _pass_cancel_with_commutation(gates, stats)
        gates = _pass_template_rewrites(gates, stats)

        cur_score = _score_gates(circuit.n_qubits, gates)
        if cur_score <= best_score:
            best_score = cur_score
            best_gates = list(gates)
        if tuple(gates) == prev_snapshot:
            break

    compiled = QuantumCircuit(circuit.n_qubits, best_gates, name=f"{circuit.name}_opt")
    after = compiled.metrics()

    report = CompileReport(
        before=before,
        after=after,
        iterations=iterations,
        applied_rules=stats,
        t_count_reduction_pct=_pct_reduction(before.t_count, after.t_count),
        two_qubit_reduction_pct=_pct_reduction(before.two_qubit_count, after.two_qubit_count),
        gate_count_reduction_pct=_pct_reduction(before.gate_count, after.gate_count),
        depth_reduction_pct=_pct_reduction(before.depth, after.depth),
    )
    return compiled, report


def _score_gates(n_qubits: int, gates: List[Gate]) -> Tuple[int, int, int, int]:
    m = QuantumCircuit(n_qubits, gates).metrics()
    return (m.t_count, m.two_qubit_count, m.gate_count, m.depth)


def statevector_fidelity(psi_a: Sequence[complex], psi_b: Sequence[complex]) -> float:
    """Return |<psi_a | psi_b>|^2 in [0, 1] (invariant under global phase)."""
    if len(psi_a) != len(psi_b):
        raise ValueError("Statevectors must have identical dimension")
    if HAS_NUMPY:
        a = np.asarray(psi_a, dtype=np.complex128)
        b = np.asarray(psi_b, dtype=np.complex128)
        overlap = np.vdot(a, b)
        return float(abs(overlap) ** 2)
    overlap = sum(a.conjugate() * b for a, b in zip(psi_a, psi_b))
    return float((overlap.real * overlap.real) + (overlap.imag * overlap.imag))


def verify_equivalence(
    original: QuantumCircuit,
    compiled: QuantumCircuit,
    tol: float = 1e-10,
    seed: int = 1234,
) -> Tuple[bool, float]:
    """Verify exact equivalence up to global phase.

    - For n_qubits <= 6: computes full unitary overlap |Tr(U1^dagger U2)| / 2^n.
    - For 7 <= n_qubits <= 12: checks fidelity on |0...0>, |+...+>, and 2 deterministic
      pseudo-random basis/superposition inputs.
    Returns (is_equivalent, min_or_unitary_fidelity).
    """
    if original.n_qubits != compiled.n_qubits:
        return False, 0.0
    n = original.n_qubits
    dim = 1 << n

    if n <= 6:
        u1 = original.unitary(max_qubits=6)
        u2 = compiled.unitary(max_qubits=6)
        if HAS_NUMPY:
            tr = np.trace(u1.conj().T @ u2)
            fid = float(abs(tr) / dim)
        else:
            tr = 0j
            for col in range(dim):
                for row in range(dim):
                    tr += u1[row][col].conjugate() * u2[row][col]
            fid = float(abs(tr) / dim)
        return fid >= 1.0 - tol, fid

    if n > 12:
        raise ValueError("Statevector equivalence check supports up to 12 qubits")

    import random

    rng = random.Random(seed)
    probes: List[List[complex]] = []

    zero = [0j] * dim
    zero[0] = 1.0
    probes.append(zero)

    inv_s = 1.0 / math.sqrt(dim)
    probes.append([complex(inv_s, 0.0)] * dim)

    for _ in range(2):
        vec = [cmath.rect(1.0, rng.uniform(0.0, 2.0 * math.pi)) * (0.5 + rng.random()) for _ in range(dim)]
        norm = math.sqrt(sum((v.real * v.real) + (v.imag * v.imag) for v in vec))
        probes.append([v / norm for v in vec])

    min_fid = 1.0
    for state in probes:
        s1 = original.apply_to_statevector(state)
        s2 = compiled.apply_to_statevector(state)
        fid = statevector_fidelity(s1, s2)
        if fid < min_fid:
            min_fid = fid
    return min_fid >= 1.0 - tol, min_fid


def build_reversible_phase_poly_benchmark(n_qubits: int, seed: int = 7) -> QuantumCircuit:
    """Construct a structured reversible + Clifford+T phase-polynomial benchmark circuit.

    Contains realistic unoptimized patterns encountered in fault-tolerant subroutines
    (CNOT-sandwiched parity phase gadgets, Hadamard conjugations, redundant T/S/Z runs,
    4-CNOT triangles, and reversible uncomputation pairs).
    """
    import random

    rng = random.Random(seed)
    qc = QuantumCircuit(n_qubits, name=f"clifford_t_rev_{n_qubits}q_s{seed}")
    if n_qubits < 3:
        raise ValueError("Need at least 3 qubits")

    # Block 1: Repeated parity phase gadgets with canceling and merging T/Tdg/S phases.
    for _ in range(3):
        a, b = rng.sample(range(n_qubits), 2)
        qc.cnot(a, b).t(b).cnot(a, b)
        qc.cnot(a, b).t(b).cnot(a, b)  # merges to S (0 T gates!)
        c = rng.randrange(n_qubits)
        qc.t(c).t(c).t(c).t(c)  # merges to Z (0 T gates!)

    # Block 2: Hadamard-conjugated CNOT reversal + H-Z-H / H-X-H templates.
    a, b, c = rng.sample(range(n_qubits), 3)
    qc.h(a).h(b).cnot(a, b).h(a).h(b)
    qc.h(c).z(c).h(c)
    qc.h(a).x(a).h(a)
    qc.x(b).t(b).x(b)

    # Block 3: 4-CNOT triangle and reversible uncomputation.
    qc.cnot(a, b).cnot(b, c).cnot(a, b).cnot(b, c)
    qc.cnot(c, a).s(c).sdg(c).cnot(c, a)
    qc.cz(a, b).cz(a, b)
    qc.swap(b, c).swap(b, c)

    # Block 4: Additional T-gadget pairs across commuting CNOTs.
    for _ in range(2):
        p, q = rng.sample(range(n_qubits), 2)
        qc.t(p).cnot(p, q).t(q).cnot(p, q).tdg(p)
        qc.cnot(p, q).tdg(q).cnot(p, q)

    return qc
