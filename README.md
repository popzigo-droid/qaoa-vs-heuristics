# qaoa-vs-heuristics

**Deterministic Clifford+T / reversible circuit compiler and exact QAOA vs. classical MaxCut/QUBO benchmark suite.**

`qaoa-vs-heuristics` is a lightweight, MIT-licensed, zero-required-dependency Python toolkit built for two complementary goals:
1. **Honest quantum-vs-classical benchmarking:** compare exact, zero-shot QAOA statevector expectations (`p = 1, 2, 3`) against strong classical baselines (`Brute-Force Exact`, `Goemans-Williamson-like SDP rounding`, `Tabu Search`, and `Simulated Annealing`) on identical weighted and unweighted MaxCut/QUBO instances.
2. **Verifiably exact circuit compilation:** optimize Clifford+T and reversible CNOT-phase-polynomial subcircuits with strict global-phase unitary/statevector equivalence verification (`fidelity = 1.000000000000`).

![qaoa-vs-heuristics benchmark results](results/qaoa_vs_classical_benchmark.png)

---

## Why This Project Exists

Many introductory quantum-optimization demos omit strong classical heuristics, hide shot/optimizer cost, or report gate reductions without proving unitary equivalence. This repository enforces strict scientific reproducibility:

- **Zero shot noise, zero fake claims:** QAOA approximation ratios are reported as exact statevector expectations `<C> / C_opt` alongside wall-clock optimization runtime and evaluation counts. On `n = 8..10` graphs, classical heuristics already reach `1.000` optimum in milliseconds—this baseline makes the real gap explicit rather than obscured.
- **Discrete vs. continuous T-count accounting:** Exact discrete `T`/`Tdg` gates (`t_count`) are tracked separately from continuous `RZ/RX/RY` rotations (`continuous_rotation_count`) and analytical Ross–Selinger estimates (`estimated_t_count_eps_1e8`).
- **Exact compiler equivalence checking:** Every compiled circuit is checked via full unitary overlap `|Tr(U_1^† U_2)| / 2^n` for `n <= 6` and multi-probe statevector fidelity for `7 <= n <= 12`.
- **Standard-library core:** Runs in pure Python 3.10+ with optional `numpy`/`scipy` acceleration and optional `pillow` plotting.

---

## Measured Results (`seed=42`)

All numbers below are generated verbatim by `python -m qaoa_bench.benchmark_runner --output-dir results --seed 42` (full run in `results/benchmark_summary.json` and `results/benchmark_table.csv`).

### 1. Exact QAOA vs. Classical MaxCut Baselines (`9` instances, `n = 8..10`)

| Graph Family | QAOA `p=1` | QAOA `p=2` | QAOA `p=3` | GW-SDP (64 rounds) | Tabu Search | Simulated Annealing |
|---|---:|---:|---:|---:|---:|---:|
| Erdős–Rényi (`n=8,8,10`) | `0.7853` | `0.8651` | `0.9140` | `1.0000` | `1.0000` | `1.0000` |
| `d`-Regular (`d=3,4`, `n=8,8,10`) | `0.8184` | `0.9036` | `0.9435` | `1.0000` | `1.0000` | `1.0000` |
| Weighted Ring+Chord (`n=8,8,10`) | `0.7774` | `0.8541` | `0.9051` | `1.0000` | `1.0000` | `1.0000` |
| **Overall Mean (`9` graphs)** | **`0.7937`** | **`0.8742`** | **`0.9209`** | **`1.0000`** | **`1.0000`** | **`1.0000`** |

**Cumulative wall-clock runtime across all 9 instances:**
- Brute-Force Exact (`Z2`-symmetry halved): `2.26 ms`
- Tabu Search (4 restarts, incremental `O(deg)` deltas): `25.64 ms`
- Simulated Annealing (4 restarts, incremental deltas): `40.97 ms`
- Burer–Monteiro GW-SDP + 64 hyperplane rounds: `122.94 ms`
- QAOA `p = 1..3` exact statevector optimization (INTERP + Nelder–Mead): `4,723.07 ms`

> **Interpretation:** On small instances (`n <= 10`), classical heuristics dominate in both solution quality and wall-clock time. Increasing QAOA depth monotonically improves expected cut (`0.794 → 0.874 → 0.921`), exceeding the worst-case GW guarantee (`0.878`) by `p = 3` in expectation while remaining far slower to simulate classically.

### 2. Clifford+T & Reversible Circuit Compiler Compression

Evaluated against decomposed native `{CNOT, 1Q}` baselines with exact unitary verification:

| Circuit Suite | Raw → Opt `T`-count | Raw → Opt `2Q / CNOT` | Raw → Opt Total Gates | Raw → Opt Depth | Min Equivalence Fidelity |
|---|---:|---:|---:|---:|---:|
| 6 structured reversible / phase-poly circuits (`n=4..6`) | `162 → 6` (`-96.30%`) | `210 → 46` (`-78.10%`) | `480 → 117` (`-75.62%`) | `334 → 74` (`-77.84%`) | `1.000000000000` |
| 4 discrete-angle QAOA circuits (`γ=β=π/4`, `p=2,3`, `n=6`) | `70 → 70` (`0.00%`) | `140 → 140` (`0.00%`) | `294 → 294` (`0.00%`) | — | `1.000000000000` |

> **Honest limitation on shallow alternating QAOA layers:** Between consecutive `RZZ` cost layers, non-commuting `RX(π/2)` mixers prevent cross-layer phase-polynomial fusion in our current single-block pass. By contrast, inside contiguous `{CNOT, Z, S, Sdg, T, Tdg, RZ}` reversible/phase-polynomial subroutines, parity-phase fusion plus Gaussian CNOT re-synthesis compresses `T`-count by `96.3%` and `2Q` count by `78.1%` with exact unitary equivalence.

---

## Architecture

```text
qaoa-vs-heuristics/
├── qaoa_bench/
│   ├── circuit.py              # 15 supported gates, ||U†U-I||_F check, T/T-depth/2Q/depth metrics, OpenQASM 2 export
│   ├── compiler.py             # Multi-pass Clifford+T optimizer, commutation, templates, phase-poly fusion, CNOT GF(2) resynth
│   ├── statevector.py          # Deterministic statevector simulator (n<=12), MaxCut/QUBO generators, INTERP QAOA optimizer
│   ├── classical_baselines.py  # Brute-force, Burer–Monteiro GW-SDP rounding, Tabu Search, Simulated Annealing
│   ├── plotting.py             # Supersampled 2-panel PNG chart renderer (Pillow + SVG fallback)
│   └── benchmark_runner.py     # Deterministic CLI generating JSON, CSV, and PNG artifacts
├── tests/
│   ├── test_circuit.py         # Unitarity of all 15 gates, metrics, NumPy vs pure-Python parity, QASM2
│   ├── test_compiler.py        # Fusion, commutation, templates, phase-poly, 20 random circuits, QAOA & CNOT resynth
│   ├── test_statevector_qaoa.py# Exact gate vs fast simulator parity, C4/C6/K4 QAOA bounds, QUBO-to-Ising identity
│   └── test_classical_and_cli.py # Exact optima, GW>=0.878, determinism, CLI reproducibility, privacy hygiene scan
├── results/
│   ├── benchmark_summary.json
│   ├── benchmark_table.csv
│   └── qaoa_vs_classical_benchmark.png
├── LICENSE                     # MIT
├── pyproject.toml
└── requirements.txt
```

### Supported Gate Set (`15` gates)
`H`, `X`, `Y`, `Z`, `S`, `Sdg`, `T`, `Tdg`, `RX`, `RY`, `RZ`, `CNOT`, `CZ`, `SWAP`, `RZZ`.

### Compiler Optimization Passes (exact up to global phase)
1. **Decomposition & canonicalization:** `SWAP -> 3 CNOT`, `CZ -> H·CNOT·H`, `RZZ -> CNOT·RZ·CNOT`; exact wrapping of `RZ(kπ/4)` into `{I, T, S, S·T, Z, Z·T, Sdg, Tdg}`.
2. **Exact commutation:** moves diagonal 1Q gates across `CNOT` controls, `X`/`RX` across `CNOT` targets, diagonals across `CZ`, and non-interfering `CNOT` pairs.
3. **Local cancellation & fusion:** `H²=X²=Y²=Z²=CNOT²=CZ²=SWAP²=I`, `T·T=S`, `S·S=Z`, `T·Tdg=I`, `T⁸=I`, `RX`/`RY` angle merging.
4. **Template rewriting:** `H·Z·H=X`, `H·X·H=Z`, `H·RX·H=RZ`, `H·RZ·H=RX`, `X·diag(φ)·X=diag(-φ)`, Hadamard-conjugated `CNOT` reversal, 4-`CNOT` triangle `→ 1 CNOT`.
5. **CNOT-phase-polynomial fusion:** tracks `GF(2)` parity bitmasks across maximal `{CNOT, Z, S, Sdg, T, Tdg, RZ}` blocks, sums rotations acting on identical parity linear forms modulo `2π`, and emits each non-zero phase once.
6. **Pure-`CNOT` Gaussian re-synthesis:** extracts the linear map `M ∈ GL(n, F_2)` for pure `CNOT` subblocks and keeps the Gaussian-elimination synthesis only when strictly shorter.

---

## Quick Start

```bash
# 1. Optional acceleration & plotting packages (core runs on Python stdlib alone)
pip install numpy scipy pillow pytest

# 2. Run the full verification suite (48 unit tests)
python -m pytest -v

# 3. Reproduce JSON, CSV, and PNG benchmark artifacts deterministically
python -m qaoa_bench.benchmark_runner --output-dir results --seed 42

# Fast n<=8 smoke run
python -m qaoa_bench.benchmark_runner --output-dir results_quick --seed 42 --quick
```

### Minimal Python Usage

```python
from qaoa_bench import (
    build_qaoa_circuit,
    compile_circuit,
    d_regular_graph,
    optimize_qaoa,
    solve_brute_force,
    solve_goemans_williamson,
    verify_equivalence,
)

graph = d_regular_graph(8, 3, seed=42)
opt = solve_brute_force(graph).exact_optimum
gw = solve_goemans_williamson(graph, exact_optimum=opt, seed=42)
qaoa = optimize_qaoa(graph, p=3, exact_optimum=opt, seed=42)
print(f"GW={gw.approx_ratio:.4f}, QAOA(p=3)={qaoa.approx_ratio:.4f}")

raw = build_qaoa_circuit(graph, qaoa.best_gammas, qaoa.best_betas, use_rzz=False)
compiled, report = compile_circuit(raw)
ok, fidelity = verify_equivalence(raw, compiled)
print(ok, fidelity, report.t_count_reduction_pct, report.two_qubit_reduction_pct)
```

---

## Roadmap

- **Month 1 (Benchmark Expansion):** Add larger-scale problem suites (`n = 12..16` weighted MaxCut/QUBO, Ising spin-glasses, constrained TSP/VRP reductions), OpenQASM 2/3 round-trip import, and standardized cross-library adapter scripts comparing against Qiskit / PyZX / Cirq when installed.
- **Month 2 (Compiler & Reversible Logic):** Implement Hadamard-gadget / Pauli-gadget phase-polynomial fusion across `RX` mixer layers (targeting alternating QAOA circuits where current single-block fusion stalls at `0%`), Toffoli/AND-ancilla clean uncomputation templates, and benchmark compatibility with Google Quantum AI's `kickmix` / Qualtran reversible-circuit model (`invsqrt`, `dqi`, `dfthcsos`).
- **Month 3 (Community Release):** Publish versioned PyPI release, reproducible Jupyter/CLI notebooks, CI regression checks enforcing `fidelity >= 1 - 1e-10`, and community-contributed problem instances on Metriq-style scoreboards.

---

## License

MIT License — see [LICENSE](LICENSE).
