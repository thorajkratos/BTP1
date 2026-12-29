"""Discrete-time RAI simulator and Monte Carlo experiment runner for EdgeDASH."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from .ap import EdgeDASHAP
from .channel import compute_client_capacities_bps
from .client import DashClient
from .config import Scheme, SimulationConfig
from .models import VideoCatalog
from .layered import LayeredDashClient, LayeredEdgeDASHAP
from .rolling import RollingAP


@dataclass(frozen=True)
class RunMetrics:
    """Metrics collected from one simulation run (matching Figs. 5-9)."""

    avg_bitrate_kbps: float
    stalling_ratio: float
    cache_bit_hit_ratio: float
    initial_latency_s: float
    instability: float
    backhaul_utilization: float
    overwrite_ratio: float


@dataclass(frozen=True)
class MetricSummary:
    """Mean and 95% confidence interval half-width for a metric across Monte Carlo runs."""

    mean: float
    ci95: float
    std: float
    n: int


@dataclass(frozen=True)
class ScenarioSummary:
    """Aggregated statistics across Monte Carlo runs for one (scheme, config) pair."""

    avg_bitrate_kbps: MetricSummary
    stalling_ratio: MetricSummary
    cache_bit_hit_ratio: MetricSummary
    initial_latency_s: MetricSummary
    instability: MetricSummary
    backhaul_utilization: MetricSummary
    overwrite_ratio: MetricSummary


def run_single_simulation(config: SimulationConfig) -> RunMetrics:
    """Execute one simulation run of length config.sim_duration_s."""
    if config.scheme in (Scheme.LAYERED_BUFF, Scheme.LAYERED_ROLLING):
        config = config.clone(prefix_comparison=True)
    rng = np.random.default_rng(config.seed)

    # Generate video catalog (shared deterministically across schemes for same seed).
    catalog = VideoCatalog(config, rng)

    # Sample client positions inside AP coverage disk & compute Keenan-Motley capacities.
    distances_m, capacities_bps = compute_client_capacities_bps(
        num_clients=config.num_clients,
        ap_radius_m=config.ap_radius_m,
        bandwidth_mhz=config.channel_bandwidth_mhz,
        rng=rng,
    )

    # Assign each client a video according to Zipf popularity and an optional async start time.
    clients: List[DashClient] = []
    spread = max(0.0, min(config.client_start_spread_s, config.sim_duration_s * 0.5))
    for i in range(config.num_clients):
        vid_id = catalog.sample_video_id(rng)
        video = catalog.get_video(vid_id)
        if spread > 0.0 and config.num_clients > 1:
            # First client starts at t=0; remaining clients arrive uniformly in [0, spread]
            # (rounded to RAI boundary for clean discrete scheduling).
            raw_start = 0.0 if i == 0 else float(rng.uniform(0.0, spread))
            start_s = math.floor(raw_start / config.rai_s) * config.rai_s
        else:
            start_s = 0.0
        clients.append(
            (LayeredDashClient if config.scheme in (Scheme.LAYERED_BUFF, Scheme.LAYERED_ROLLING) else DashClient)(
                client_id=i,
                video=video,
                capacity_bps=capacities_bps[i],
                distance_m=distances_m[i],
                config=config,
                session_start_s=start_s,
            )
        )

    ap_class = {Scheme.LAYERED_BUFF: LayeredEdgeDASHAP, Scheme.LAYERED_ROLLING: RollingAP}.get(config.scheme, EdgeDASHAP)
    ap = ap_class(config=config, catalog=catalog, clients=clients)

    rai = config.rai_s
    num_steps = max(1, int(math.ceil(config.sim_duration_s / rai)))

    for step in range(num_steps):
        t_start = step * rai
        t_end = min(config.sim_duration_s, t_start + rai)

        # Active clients generate requests at the beginning of the RAI / QSI cycle.
        for client in clients:
            if t_start + 1e-9 < client.session_start_s:
                continue
            for req in client.generate_requests(t_start):
                ap.enqueue_request(req)

        # AP performs quality selection, airtime assignment, backhaul & DL scheduling.
        ap.step_rai(t_start, t_end)

    sim_dur = min(num_steps * rai, config.sim_duration_s)

    avg_bitrate = float(np.mean([c.avg_bitrate_kbps() for c in clients])) if clients else 0.0
    stalling_ratio = (
        float(
            np.mean([
                c.stalling_ratio(max(config.rai_s, sim_dur - c.session_start_s))
                for c in clients
            ])
        )
        if clients
        else 0.0
    )

    total_bits = sum(c.delivered_bits_total for c in clients)
    total_cache_bits = sum(c.delivered_bits_from_cache for c in clients)
    cache_bit_hit_ratio = (total_cache_bits / total_bits) if total_bits > 0.0 else 0.0

    startup_latencies = [
        c.startup_latency_s if c.startup_latency_s is not None else sim_dur for c in clients
    ]
    initial_latency = float(np.mean(startup_latencies)) if startup_latencies else 0.0

    instabilities = [c.instability() for c in clients]
    instability = float(np.mean(instabilities)) if instabilities else 0.0

    total_bh_capacity_bits = config.backhaul_capacity_bps() * sim_dur
    bh_utilization = (
        min(1.0, ap.total_backhaul_bits_downloaded / total_bh_capacity_bits)
        if total_bh_capacity_bits > 0.0
        else 0.0
    )

    total_chunks = sum(c.total_chunks_delivered for c in clients)
    total_overwrites = sum(c.quality_overwrites for c in clients)
    overwrite_ratio = (total_overwrites / total_chunks) if total_chunks > 0 else 0.0

    return RunMetrics(
        avg_bitrate_kbps=avg_bitrate,
        stalling_ratio=stalling_ratio,
        cache_bit_hit_ratio=cache_bit_hit_ratio,
        initial_latency_s=initial_latency,
        instability=instability,
        backhaul_utilization=bh_utilization,
        overwrite_ratio=overwrite_ratio,
    )


def _summarize(values: List[float]) -> MetricSummary:
    n = len(values)
    if n == 0:
        return MetricSummary(mean=0.0, ci95=0.0, std=0.0, n=0)
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    if n < 2:
        return MetricSummary(mean=mean, ci95=0.0, std=0.0, n=n)
    std = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci95 = t_crit * std / math.sqrt(n)
    return MetricSummary(mean=mean, ci95=ci95, std=std, n=n)


def aggregate_metrics(runs: List[RunMetrics]) -> ScenarioSummary:
    """Aggregate a list of RunMetrics into means and 95% confidence intervals."""
    return ScenarioSummary(
        avg_bitrate_kbps=_summarize([r.avg_bitrate_kbps for r in runs]),
        stalling_ratio=_summarize([r.stalling_ratio for r in runs]),
        cache_bit_hit_ratio=_summarize([r.cache_bit_hit_ratio for r in runs]),
        initial_latency_s=_summarize([r.initial_latency_s for r in runs]),
        instability=_summarize([r.instability for r in runs]),
        backhaul_utilization=_summarize([r.backhaul_utilization for r in runs]),
        overwrite_ratio=_summarize([r.overwrite_ratio for r in runs]),
    )


def run_scenario(
    config: SimulationConfig,
    num_runs: int = 20,
    base_seed: int = 42,
) -> ScenarioSummary:
    """Run multiple Monte Carlo trials with deterministic seeds and return summary stats."""
    results: List[RunMetrics] = []
    for run_idx in range(num_runs):
        run_cfg = config.clone(seed=base_seed + run_idx)
        results.append(run_single_simulation(run_cfg))
    return aggregate_metrics(results)


def run_scheme_comparison(
    base_config: SimulationConfig,
    schemes: Optional[List[Scheme]] = None,
    num_runs: int = 20,
    base_seed: int = 42,
) -> Dict[Scheme, ScenarioSummary]:
    """Compare all schemes on identical Common Random Number seeds."""
    if schemes is None:
        schemes = [Scheme.BUFF, Scheme.CPH, Scheme.CPH_EQ, Scheme.CLIENT_CACHE, Scheme.CLIENT]
    out: Dict[Scheme, ScenarioSummary] = {}
    for scheme in schemes:
        cfg = base_config.clone(scheme=scheme)
        out[scheme] = run_scenario(cfg, num_runs=num_runs, base_seed=base_seed)
    return out
