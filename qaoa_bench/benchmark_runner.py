"""Deterministic CLI runner generating JSON, CSV, and PNG benchmark artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Tuple

from .circuit import QuantumCircuit
from .classical_baselines import (
    solve_brute_force,
    solve_goemans_williamson,
    solve_simulated_annealing,
    solve_tabu_search,
)
from .compiler import (
    build_reversible_phase_poly_benchmark,
    compile_circuit,
    verify_equivalence,
)
from .plotting import render_benchmark_figure
from .statevector import (
    WeightedGraph,
    build_qaoa_circuit,
    d_regular_graph,
    erdos_renyi_graph,
    optimize_qaoa,
    weighted_ring_chord_graph,
)


def build_benchmark_instances(seed: int = 42) -> List[WeightedGraph]:
    """Build deterministic MaxCut instance suite spanning 3 graph families (n=8, 10)."""
    return [
        erdos_renyi_graph(8, 0.45, seed=seed + 1, name="er_n8_p45_a"),
        erdos_renyi_graph(8, 0.55, seed=seed + 2, name="er_n8_p55_b"),
        erdos_renyi_graph(10, 0.38, seed=seed + 3, name="er_n10_p38_a"),
        d_regular_graph(8, 3, seed=seed + 11, name="reg3_n8_a"),
        d_regular_graph(8, 4, seed=seed + 12, name="reg4_n8_a"),
        d_regular_graph(10, 3, seed=seed + 13, name="reg3_n10_a"),
        weighted_ring_chord_graph(8, seed=seed + 21, name="wring_n8_a"),
        weighted_ring_chord_graph(8, seed=seed + 22, name="wring_n8_b"),
        weighted_ring_chord_graph(10, seed=seed + 23, name="wring_n10_a"),
    ]


def run_compiler_suite(seed: int = 42) -> Tuple[List[Dict[str, object]], Dict[str, object], List[Dict[str, object]]]:
    """Benchmark the Clifford+T/reversible compiler on phase-poly and discrete-angle QAOA circuits."""
    rev_records: List[Dict[str, object]] = []
    min_fid = 1.0

    # Part 1: Structured reversible + Clifford+T phase-polynomial circuits (n=4,5,6 full unitary check).
    rev_specs = [(4, seed + 1), (4, seed + 2), (5, seed + 3), (5, seed + 4), (6, seed + 5), (6, seed + 6)]
    totals = {
        "raw_t_count": 0,
        "opt_t_count": 0,
        "raw_two_qubit": 0,
        "opt_two_qubit": 0,
        "raw_gate_count": 0,
        "opt_gate_count": 0,
        "raw_depth": 0,
        "opt_depth": 0,
    }
    for n_q, s in rev_specs:
        raw = build_reversible_phase_poly_benchmark(n_q, seed=s)
        opt, rep = compile_circuit(raw, decompose=True)
        ok, fid = verify_equivalence(raw, opt, tol=1e-10)
        if not ok:
            raise RuntimeError(f"Equivalence check failed on {raw.name}: fidelity={fid}")
        min_fid = min(min_fid, fid)
        totals["raw_t_count"] += rep.before.t_count
        totals["opt_t_count"] += rep.after.t_count
        totals["raw_two_qubit"] += rep.before.two_qubit_count
        totals["opt_two_qubit"] += rep.after.two_qubit_count
        totals["raw_gate_count"] += rep.before.gate_count
        totals["opt_gate_count"] += rep.after.gate_count
        totals["raw_depth"] += rep.before.depth
        totals["opt_depth"] += rep.after.depth
        rev_records.append(
            {
                "circuit": raw.name,
                "n_qubits": n_q,
                "equivalence_fidelity": round(fid, 12),
                **rep.to_dict(),
            }
        )

    def pct(a: int, b: int) -> float:
        return round(100.0 * (a - b) / a, 2) if a > 0 else 0.0

    totals_out: Dict[str, object] = {
        **totals,
        "t_count_reduction_pct": pct(totals["raw_t_count"], totals["opt_t_count"]),
        "two_qubit_reduction_pct": pct(totals["raw_two_qubit"], totals["opt_two_qubit"]),
        "gate_count_reduction_pct": pct(totals["raw_gate_count"], totals["opt_gate_count"]),
        "depth_reduction_pct": pct(totals["raw_depth"], totals["opt_depth"]),
    }

    # Part 2: Discrete Clifford+T angle QAOA circuits (gamma=pi/4, beta=pi/4) for honest QAOA compression data.
    qaoa_comp_records: List[Dict[str, object]] = []
    sample_graphs = [
        erdos_renyi_graph(6, 0.55, seed=seed + 101, name="qaoa_er6"),
        d_regular_graph(6, 3, seed=seed + 102, name="qaoa_reg3_6"),
    ]
    for g in sample_graphs:
        for p in (2, 3):
            raw_q = build_qaoa_circuit(
                g,
                gammas=[math.pi / 4.0] * p,
                betas=[math.pi / 4.0] * p,
                use_rzz=False,
            )
            opt_q, rep_q = compile_circuit(raw_q, decompose=True)
            ok, fid = verify_equivalence(raw_q, opt_q, tol=1e-10)
            if not ok:
                raise RuntimeError(f"QAOA equivalence failed on {raw_q.name}: fidelity={fid}")
            min_fid = min(min_fid, fid)
            qaoa_comp_records.append(
                {
                    "circuit": raw_q.name,
                    "n_qubits": g.n_nodes,
                    "p": p,
                    "equivalence_fidelity": round(fid, 12),
                    **rep_q.to_dict(),
                }
            )

    return rev_records, {"totals": totals_out, "min_fidelity": min_fid}, qaoa_comp_records


def run_benchmark(output_dir: Path, seed: int = 42, quick: bool = False) -> Dict[str, object]:
    """Execute the full deterministic benchmark and write JSON, CSV, and PNG outputs."""
    t_start = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graphs = build_benchmark_instances(seed=seed)
    if quick:
        graphs = [g for g in graphs if g.n_nodes <= 8]

    csv_rows: List[Dict[str, object]] = []
    instance_records: List[Dict[str, object]] = []
    fam_buckets: Dict[str, Dict[str, List[float]]] = {}
    min_compiler_fid = 1.0

    for g_idx, graph in enumerate(graphs):
        g_seed = seed + 1000 + g_idx * 17
        bf = solve_brute_force(graph)
        opt_val = bf.exact_optimum

        gw = solve_goemans_williamson(graph, exact_optimum=opt_val, seed=g_seed, n_rounds=64)
        tabu = solve_tabu_search(graph, exact_optimum=opt_val, seed=g_seed)
        sa = solve_simulated_annealing(graph, exact_optimum=opt_val, seed=g_seed)

        qaoa_results = {}
        for p in (1, 2, 3):
            qr = optimize_qaoa(
                graph,
                p=p,
                exact_optimum=opt_val,
                seed=g_seed + p,
                method="hybrid",
                max_evals=160 if not quick else 90,
            )
            qaoa_results[f"p{p}"] = qr
            min_compiler_fid = min(min_compiler_fid, qr.equivalence_fidelity)

        fam_buckets.setdefault(graph.family, {})
        for label, ratio in [
            ("QAOA p=1", qaoa_results["p1"].approx_ratio),
            ("QAOA p=2", qaoa_results["p2"].approx_ratio),
            ("QAOA p=3", qaoa_results["p3"].approx_ratio),
            ("GW-SDP", gw.approx_ratio),
            ("Tabu", tabu.approx_ratio),
            ("SA", sa.approx_ratio),
        ]:
            fam_buckets[graph.family].setdefault(label, []).append(ratio)

        # Record CSV rows for every solver on this instance.
        csv_rows.append(
            {
                "graph": graph.name,
                "family": graph.family,
                "n_nodes": graph.n_nodes,
                "n_edges": graph.n_edges,
                "solver": bf.solver,
                "value": round(bf.cut_value, 6),
                "exact_optimum": round(opt_val, 6),
                "approx_ratio": 1.0,
                "evals": bf.evals,
                "wall_time_ms": round(bf.wall_time_s * 1000.0, 4),
                "raw_gates": 0,
                "opt_gates": 0,
                "eq_fidelity": "",
            }
        )
        for res in (gw, tabu, sa):
            csv_rows.append(
                {
                    "graph": graph.name,
                    "family": graph.family,
                    "n_nodes": graph.n_nodes,
                    "n_edges": graph.n_edges,
                    "solver": res.solver,
                    "value": round(res.cut_value, 6),
                    "exact_optimum": round(opt_val, 6),
                    "approx_ratio": round(res.approx_ratio, 6),
                    "evals": res.evals,
                    "wall_time_ms": round(res.wall_time_s * 1000.0, 4),
                    "raw_gates": 0,
                    "opt_gates": 0,
                    "eq_fidelity": "",
                }
            )
        for p in (1, 2, 3):
            qr = qaoa_results[f"p{p}"]
            csv_rows.append(
                {
                    "graph": graph.name,
                    "family": graph.family,
                    "n_nodes": graph.n_nodes,
                    "n_edges": graph.n_edges,
                    "solver": f"qaoa_p{p}",
                    "value": round(qr.expected_cut, 6),
                    "exact_optimum": round(opt_val, 6),
                    "approx_ratio": round(qr.approx_ratio, 6),
                    "evals": qr.evals,
                    "wall_time_ms": round(qr.wall_time_s * 1000.0, 4),
                    "raw_gates": qr.raw_metrics.gate_count,
                    "opt_gates": qr.opt_metrics.gate_count,
                    "eq_fidelity": round(qr.equivalence_fidelity, 12),
                }
            )

        instance_records.append(
            {
                "graph": graph.name,
                "family": graph.family,
                "n_nodes": graph.n_nodes,
                "n_edges": graph.n_edges,
                "exact_optimum": opt_val,
                "brute_force": bf.to_dict(),
                "gw_sdp": gw.to_dict(),
                "tabu_search": tabu.to_dict(),
                "simulated_annealing": sa.to_dict(),
                "qaoa": {k: v.to_dict() for k, v in qaoa_results.items()},
            }
        )

    family_approx_ratios: Dict[str, Dict[str, float]] = {
        fam: {label: round(statistics.mean(vals), 6) for label, vals in solvers.items()}
        for fam, solvers in fam_buckets.items()
    }

    overall_means: Dict[str, float] = {}
    for label in ("QAOA p=1", "QAOA p=2", "QAOA p=3", "GW-SDP", "Tabu", "SA"):
        all_vals = [v for fam_d in fam_buckets.values() for v in fam_d.get(label, [])]
        overall_means[label] = round(statistics.mean(all_vals), 6) if all_vals else 0.0

    rev_records, rev_meta, qaoa_comp_records = run_compiler_suite(seed=seed)
    min_compiler_fid = min(min_compiler_fid, float(rev_meta["min_fidelity"]))

    node_counts = sorted({g.n_nodes for g in graphs})
    node_range = f"{node_counts[0]}..{node_counts[-1]}" if len(node_counts) > 1 else str(node_counts[0])

    summary: Dict[str, object] = {
        "package": "qaoa-vs-heuristics",
        "version": "1.0.0",
        "license": "MIT",
        "seed": seed,
        "quick_mode": quick,
        "n_instances": len(graphs),
        "node_range": node_range,
        "overall_mean_approx_ratio": overall_means,
        "family_approx_ratios": family_approx_ratios,
        "min_compiler_fidelity": float(min_compiler_fid),
        "compiler_suite_totals": rev_meta["totals"],
        "compiler_suite_circuits": rev_records,
        "compiler_qaoa_discrete_angles": qaoa_comp_records,
        "instances": instance_records,
        "total_wall_time_s": round(time.perf_counter() - t_start, 3),
    }

    json_path = output_dir / "benchmark_summary.json"
    csv_path = output_dir / "benchmark_table.csv"
    png_path = output_dir / "qaoa_vs_classical_benchmark.png"

    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fieldnames = [
        "graph",
        "family",
        "n_nodes",
        "n_edges",
        "solver",
        "value",
        "exact_optimum",
        "approx_ratio",
        "evals",
        "wall_time_ms",
        "raw_gates",
        "opt_gates",
        "eq_fidelity",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    plot_path = render_benchmark_figure(summary, png_path)
    summary["artifacts"] = {
        "json": json_path.name,
        "csv": csv_path.name,
        "plot": plot_path.name,
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="qaoa-bench",
        description="Run deterministic QAOA vs. classical MaxCut and Clifford+T compiler benchmarks.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Output directory for JSON/CSV/PNG.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--quick", action="store_true", help="Run reduced n<=8 graph suite for fast checks.")
    args = parser.parse_args(argv)

    summary = run_benchmark(args.output_dir, seed=args.seed, quick=args.quick)
    totals = summary["compiler_suite_totals"]
    print(f"Benchmark complete in {summary['total_wall_time_s']:.3f}s (seed={summary['seed']}, instances={summary['n_instances']})")
    print("Overall mean approx ratio:", summary["overall_mean_approx_ratio"])
    print(
        "Compiler suite:",
        f"T {totals['raw_t_count']}->{totals['opt_t_count']} (-{totals['t_count_reduction_pct']}%),",  # type: ignore
        f"2Q {totals['raw_two_qubit']}->{totals['opt_two_qubit']} (-{totals['two_qubit_reduction_pct']}%),",  # type: ignore
        f"Gates {totals['raw_gate_count']}->{totals['opt_gate_count']} (-{totals['gate_count_reduction_pct']}%),",  # type: ignore
        f"min_fidelity={summary['min_compiler_fidelity']:.12f}",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
