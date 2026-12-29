"""CLI runner to reproduce Figs. 5-9 from the EdgeDASH paper (Bayhan et al., IEEE TNSM 2021)."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Callable, Dict, List, Sequence

from edgedash.config import Scheme, SimulationConfig
from edgedash.plotting import (
    SCHEME_ORDER,
    plot_fig5_num_clients,
    plot_fig6_backhaul,
    plot_fig7_cache_weight,
    plot_fig8_delta_e,
    plot_fig9_num_videos,
)
from edgedash.simulator import ScenarioSummary, run_scenario


def _summary_to_dict(summary: ScenarioSummary) -> Dict[str, Dict[str, float]]:
    return {
        field: {
            "mean": getattr(summary, field).mean,
            "ci95": getattr(summary, field).ci95,
            "std": getattr(summary, field).std,
        }
        for field in (
            "avg_bitrate_kbps",
            "stalling_ratio",
            "cache_bit_hit_ratio",
            "initial_latency_s",
            "instability",
            "backhaul_utilization",
            "overwrite_ratio",
        )
    }


def _run_sweep(
    name: str,
    x_values: Sequence[Any],
    config_builder: Callable[[Scheme, Any], SimulationConfig],
    num_runs: int,
    base_seed: int,
    schemes: Sequence[Scheme] = SCHEME_ORDER,
) -> Dict[Scheme, List[ScenarioSummary]]:
    print(f"\n=== Running {name} (x={list(x_values)}, runs={num_runs}) ===")
    t0 = time.perf_counter()
    results: Dict[Scheme, List[ScenarioSummary]] = {s: [] for s in schemes}
    for x in x_values:
        parts = []
        for scheme in schemes:
            cfg = config_builder(scheme, x)
            summary = run_scenario(cfg, num_runs=num_runs, base_seed=base_seed)
            results[scheme].append(summary)
            parts.append(
                f"{scheme.value}: br={summary.avg_bitrate_kbps.mean:.0f}kbps, "
                f"hit={summary.cache_bit_hit_ratio.mean:.3f}, "
                f"stall={summary.stalling_ratio.mean:.3f}"
            )
        print(f"  x={x:>6} | " + " | ".join(parts))
    print(f"=== Finished {name} in {time.perf_counter() - t0:.1f}s ===")
    return results


def _save_json(
    output_dir: str,
    filename: str,
    x_name: str,
    x_values: Sequence[Any],
    results: Dict[Scheme, List[ScenarioSummary]],
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    payload = {
        "x_name": x_name,
        "x_values": list(x_values),
        "schemes": {
            scheme.value: [_summary_to_dict(s) for s in summaries]
            for scheme, summaries in results.items()
        },
    }
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EdgeDASH paper experiments (Figs. 5-9).")
    parser.add_argument(
        "--fig",
        nargs="+",
        default=["all"],
        choices=["all", "5", "6", "7", "8", "9"],
        help="Which figure(s) to reproduce (default: all).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Monte Carlo runs per point (paper uses 200; default: 20).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=150.0,
        help="Simulated session duration per run in seconds (default: 150.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for Common Random Numbers (default: 42).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="results",
        help="Directory to write plots and JSON summaries (default: results).",
    )
    parser.add_argument("--include-layered", action="store_true", help="Matched all-scheme layered comparison.")
    parser.add_argument("--include-rolling", action="store_true", help="Also compare the rolling-calendar extension (implies --include-layered).")
    parser.add_argument("--quality-levels", type=int, default=3, help="Common quality levels in layered comparison.")
    parser.add_argument("--cache-gb", type=float, default=100.0, help="Cache capacity in GiB.")
    parser.add_argument("--layered-alpha", type=float, default=2.66)
    parser.add_argument("--layered-lambda-b", type=float, default=0.05)
    args = parser.parse_args()
    if args.runs < 1 or args.duration <= 0 or args.quality_levels < 2 or args.cache_gb < 0:
        parser.error("Invalid run count, duration, quality levels or cache size")
    if args.include_rolling:
        args.include_layered = True
        if args.outdir == "results":
            args.outdir = "results_rolling"
    if args.include_layered and args.outdir == "results":
        args.outdir = "results_layered"

    figs = {"5", "6", "7", "8", "9"} if "all" in args.fig else set(args.fig)
    base_cfg = SimulationConfig(sim_duration_s=args.duration, cache_capacity_bytes=args.cache_gb * 1024**3,
                                layered_alpha=args.layered_alpha, layered_lambda_b=args.layered_lambda_b)
    comparison_schemes = SCHEME_ORDER
    if args.include_layered:
        base_cfg = base_cfg.clone(prefix_comparison=True, num_quality_levels=args.quality_levels)
        comparison_schemes = (*SCHEME_ORDER, Scheme.LAYERED_BUFF)
        if args.include_rolling:
            comparison_schemes += (Scheme.LAYERED_ROLLING,)
        if "all" in args.fig:
            figs = {"5", "6", "9"}
        elif figs & {"7", "8"}:
            parser.error("Layered comparison supports figs 5, 6 and 9 only")
    os.makedirs(args.outdir, exist_ok=True)
    with open(os.path.join(args.outdir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"arguments": vars(args), "simulation_config": dict(base_cfg.__dict__),
                   "schemes": [s.value for s in comparison_schemes]}, f, indent=2)

    if "5" in figs:
        n_values = [1, 2, 5, 8, 10, 15, 20]
        res = _run_sweep(
            "Fig. 5 (Number of DASH clients N)",
            n_values,
            lambda s, n: base_cfg.clone(scheme=s, num_clients=n),
            num_runs=args.runs,
            base_seed=args.seed,
            schemes=comparison_schemes,
        )
        plot_fig5_num_clients(n_values, res, os.path.join(args.outdir, "fig5_num_clients.png"))
        _save_json(args.outdir, "fig5_num_clients.json", "num_clients", n_values, res)

    if "6" in figs:
        bh_kbps_values = [5000, 8000, 12000, 15000, 20000, 25000]
        res = _run_sweep(
            "Fig. 6 (Backhaul capacity Gamma_bh)",
            bh_kbps_values,
            lambda s, bh: base_cfg.clone(scheme=s, backhaul_capacity_mbps=bh / 1000.0),
            num_runs=args.runs,
            base_seed=args.seed,
            schemes=comparison_schemes,
        )
        plot_fig6_backhaul(bh_kbps_values, res, os.path.join(args.outdir, "fig6_backhaul.png"))
        _save_json(args.outdir, "fig6_backhaul.json", "backhaul_kbps", bh_kbps_values, res)

    if "7" in figs:
        mu_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        res = _run_sweep(
            "Fig. 7 (Cache delivery weight mu_c)",
            mu_values,
            lambda s, mu: base_cfg.clone(scheme=s, mu_c=mu),
            num_runs=args.runs,
            base_seed=args.seed,
            schemes=comparison_schemes,
        )
        plot_fig7_cache_weight(mu_values, res, os.path.join(args.outdir, "fig7_cache_weight.png"))
        _save_json(args.outdir, "fig7_cache_weight.json", "mu_c", mu_values, res)

    if "8" in figs:
        delta_values = [0, 1, 2, 3, 4]
        res = _run_sweep(
            "Fig. 8 (Tolerated quality difference Delta E)",
            delta_values,
            lambda s, de: base_cfg.clone(scheme=s, delta_e=de),
            num_runs=args.runs,
            base_seed=args.seed,
            schemes=comparison_schemes,
        )
        plot_fig8_delta_e(delta_values, res, os.path.join(args.outdir, "fig8_delta_e.png"))
        _save_json(args.outdir, "fig8_delta_e.json", "delta_e", delta_values, res)

    if "9" in figs:
        v_values = [1, 2, 5, 10, 20, 100, 1000]
        res = _run_sweep(
            "Fig. 9 (Number of videos V)",
            v_values,
            lambda s, v: base_cfg.clone(scheme=s, num_videos=v),
            num_runs=args.runs,
            base_seed=args.seed,
            schemes=comparison_schemes,
        )
        plot_fig9_num_videos(v_values, res, os.path.join(args.outdir, "fig9_num_videos.png"))
        _save_json(args.outdir, "fig9_num_videos.json", "num_videos", v_values, res)

    print(f"\nSaved outputs to {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
