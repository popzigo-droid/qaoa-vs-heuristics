"""qaoa-vs-heuristics: deterministic quantum circuit compiler and MaxCut benchmark suite."""

from .circuit import Gate, QuantumCircuit, CircuitMetrics, random_circuit
from .compiler import CompileReport, compile_circuit, verify_equivalence
from .statevector import (
    WeightedGraph,
    QAOAResult,
    erdos_renyi_graph,
    d_regular_graph,
    weighted_ring_chord_graph,
    cycle_graph,
    complete_graph,
    qubo_to_maxcut_ising,
    build_qaoa_circuit,
    simulate_statevector,
    qaoa_expectation,
    optimize_qaoa,
)
from .classical_baselines import (
    BaselineResult,
    solve_brute_force,
    solve_goemans_williamson,
    solve_simulated_annealing,
    solve_tabu_search,
)

__version__ = "1.0.0"

__all__ = [
    "Gate",
    "QuantumCircuit",
    "CircuitMetrics",
    "CompileReport",
    "WeightedGraph",
    "QAOAResult",
    "BaselineResult",
    "random_circuit",
    "compile_circuit",
    "verify_equivalence",
    "erdos_renyi_graph",
    "d_regular_graph",
    "weighted_ring_chord_graph",
    "cycle_graph",
    "complete_graph",
    "qubo_to_maxcut_ising",
    "build_qaoa_circuit",
    "simulate_statevector",
    "qaoa_expectation",
    "optimize_qaoa",
    "solve_brute_force",
    "solve_goemans_williamson",
    "solve_simulated_annealing",
    "solve_tabu_search",
]
