"""Tests for classical baselines, CLI end-to-end determinism, and Law #9 hygiene."""

import json
import re
from pathlib import Path

from qaoa_bench.benchmark_runner import main as bench_main
from qaoa_bench.classical_baselines import (
    solve_brute_force,
    solve_goemans_williamson,
    solve_simulated_annealing,
    solve_tabu_search,
)
from qaoa_bench.statevector import (
    WeightedGraph,
    complete_graph,
    cycle_graph,
    erdos_renyi_graph,
    weighted_ring_chord_graph,
)


def test_brute_force_exact_on_known_graphs():
    assert solve_brute_force(cycle_graph(6)).exact_optimum == 6.0
    assert solve_brute_force(complete_graph(5)).exact_optimum == 6.0  # 2 * 3 = 6
    # Bipartite K_{3,3} has optimum 9.0
    edges = tuple((i, 3 + j, 1.0) for i in range(3) for j in range(3))
    k33 = WeightedGraph(6, edges, name="K33")
    assert solve_brute_force(k33).exact_optimum == 9.0


def test_goemans_williamson_meets_guarantee_on_suite():
    for g in [
        erdos_renyi_graph(8, 0.5, seed=1),
        erdos_renyi_graph(10, 0.4, seed=2),
        weighted_ring_chord_graph(8, seed=3),
    ]:
        opt = solve_brute_force(g).exact_optimum
        gw = solve_goemans_williamson(g, exact_optimum=opt, seed=42, n_rounds=64)
        assert gw.approx_ratio >= 0.878
        assert gw.approx_ratio <= 1.0 + 1e-9
        assert gw.cut_value == g.cut_value(gw.best_bitstring)


def test_simulated_annealing_and_tabu_valid_and_deterministic():
    g = weighted_ring_chord_graph(10, seed=17)
    opt = solve_brute_force(g).exact_optimum
    sa1 = solve_simulated_annealing(g, exact_optimum=opt, seed=99)
    sa2 = solve_simulated_annealing(g, exact_optimum=opt, seed=99)
    ts1 = solve_tabu_search(g, exact_optimum=opt, seed=99)
    ts2 = solve_tabu_search(g, exact_optimum=opt, seed=99)

    assert sa1.best_bitstring == sa2.best_bitstring
    assert ts1.best_bitstring == ts2.best_bitstring
    assert sa1.cut_value == g.cut_value(sa1.best_bitstring)
    assert ts1.cut_value == g.cut_value(ts1.best_bitstring)
    assert sa1.approx_ratio >= 0.90
    assert ts1.approx_ratio >= 0.95


def test_cli_end_to_end_and_reproducibility(tmp_path: Path):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    rc1 = bench_main(["--output-dir", str(out1), "--seed", "42", "--quick"])
    rc2 = bench_main(["--output-dir", str(out2), "--seed", "42", "--quick"])
    assert rc1 == 0 and rc2 == 0

    for name in ("benchmark_summary.json", "benchmark_table.csv", "qaoa_vs_classical_benchmark.png"):
        assert (out1 / name).exists()
        assert (out1 / name).stat().st_size > 100

    s1 = json.loads((out1 / "benchmark_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((out2 / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert s1["overall_mean_approx_ratio"] == s2["overall_mean_approx_ratio"]
    assert s1["compiler_suite_totals"] == s2["compiler_suite_totals"]
    assert s1["min_compiler_fidelity"] >= 1.0 - 1e-10


def test_repository_contains_no_private_paths_or_internal_identifiers():
    repo_root = Path(__file__).resolve().parent.parent
    forbidden = [
        re.compile(r"EMA_CORE", re.I),
        re.compile(r"EMA_TREZOR", re.I),
        re.compile(r"popzi", re.I),
        re.compile(r"192\.168\.\d+\.\d+"),
        re.compile(r"C:\\Users\\", re.I),
        re.compile(r"EMA_SUBMISSION_READY", re.I),
    ]
    scanned = 0
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {"__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        if path.suffix.lower() in {".png", ".pyc", ".zip"}:
            continue
        if path.name == "test_classical_and_cli.py":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        scanned += 1
        for pat in forbidden:
            assert not pat.search(text), f"Forbidden pattern {pat.pattern!r} leaked in {path}"
    assert scanned >= 8
