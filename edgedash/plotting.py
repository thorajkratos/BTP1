"""Matplotlib plotting helpers reproducing Figs. 5-9 of the EdgeDASH paper."""

from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import Scheme
from .simulator import ScenarioSummary


SCHEME_STYLE: Dict[Scheme, dict] = {
    Scheme.LAYERED_ROLLING: {"label": "LAYERED-ROLLING", "color": "#146b3a", "marker": "X", "linestyle": "--"},
    Scheme.LAYERED_BUFF: {"label": "LAYERED-BUFF", "color": "#1f4e99", "marker": "P", "linestyle": "--"},
    Scheme.BUFF: {"label": "BUFF", "color": "#8e44ad", "marker": "o", "linestyle": "-"},
    Scheme.CPH: {"label": "CPH", "color": "#16a085", "marker": "s", "linestyle": "-"},
    Scheme.CPH_EQ: {"label": "CPH-EQ", "color": "#f39c12", "marker": "^", "linestyle": "-"},
    Scheme.CLIENT_CACHE: {"label": "CLIENT-CACHE", "color": "#e91e63", "marker": "*", "linestyle": "-"},
    Scheme.CLIENT: {"label": "CLIENT", "color": "#e74c3c", "marker": "d", "linestyle": "-"},
}

SCHEME_ORDER: Tuple[Scheme, ...] = (
    Scheme.BUFF,
    Scheme.CPH,
    Scheme.CPH_EQ,
    Scheme.CLIENT_CACHE,
    Scheme.CLIENT,
)


def _plot_metric_panel(
    ax: plt.Axes,
    x_values: Sequence[float | int],
    results_by_scheme: Dict[Scheme, List[ScenarioSummary]],
    metric_attr: str,
    ylabel: str,
    xlabel: str,
    title: str,
    categorical_x: bool = False,
) -> None:
    x_plot = list(range(len(x_values))) if categorical_x else list(x_values)
    for scheme in (*SCHEME_ORDER, Scheme.LAYERED_BUFF, Scheme.LAYERED_ROLLING):
        if scheme not in results_by_scheme:
            continue
        summaries = results_by_scheme[scheme]
        means = [getattr(s, metric_attr).mean for s in summaries]
        cis = [getattr(s, metric_attr).ci95 for s in summaries]
        style = SCHEME_STYLE[scheme]
        ax.errorbar(
            x_plot,
            means,
            yerr=cis,
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.5,
            markersize=5,
            capsize=2,
        )

    if categorical_x:
        ax.set_xticks(x_plot)
        ax.set_xticklabels([str(x) for x in x_values])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7, ncol=2, frameon=True)


def plot_fig5_num_clients(
    n_values: Sequence[int],
    results: Dict[Scheme, List[ScenarioSummary]],
    output_path: str,
) -> None:
    """Fig. 5: Impact of number of DASH clients (N)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _plot_metric_panel(
        axes[0], n_values, results, "avg_bitrate_kbps",
        "Video quality delivered (Kbps)", "Number of stations", "(a) Video quality in Kbps.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[1], n_values, results, "stalling_ratio",
        "Stalling ratio", "Number of stations", "(b) Stalling ratio.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[2], n_values, results, "cache_bit_hit_ratio",
        "Cache hitrate (bits)", "Number of stations", "(c) Cache bit hit ratio.",
        categorical_x=True,
    )
    fig.suptitle("Fig. 5: Impact of Number of DASH Clients", fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_backhaul(
    bh_kbps_values: Sequence[int],
    results: Dict[Scheme, List[ScenarioSummary]],
    output_path: str,
) -> None:
    """Fig. 6: Impact of backhaul capacity (Gamma_bh)."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    _plot_metric_panel(
        axes[0, 0], bh_kbps_values, results, "stalling_ratio",
        "Stalling ratio", "Backhaul capacity (Kbps)", "(a) Stalling ratio.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[0, 1], bh_kbps_values, results, "avg_bitrate_kbps",
        "Video quality delivered (Kbps)", "Backhaul capacity (Kbps)", "(b) Video quality in Kbps.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[0, 2], bh_kbps_values, results, "cache_bit_hit_ratio",
        "Cache hitrate (bits)", "Backhaul capacity (Kbps)", "(c) Cache bit hit ratio.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[1, 0], bh_kbps_values, results, "initial_latency_s",
        "Initial latency (seconds)", "Backhaul capacity (Kbps)", "(d) Initial latency in seconds.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[1, 1], bh_kbps_values, results, "instability",
        "Instability", "Backhaul capacity (Kbps)", "(e) Instability.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[1, 2], bh_kbps_values, results, "backhaul_utilization",
        "Backhaul utilization", "Backhaul capacity (Kbps)", "(f) Backhaul utilization.",
        categorical_x=True,
    )
    fig.suptitle("Fig. 6: Impact of Backhaul Capacity (N = 10, V = 10)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig7_cache_weight(
    mu_values: Sequence[float],
    results: Dict[Scheme, List[ScenarioSummary]],
    output_path: str,
) -> None:
    """Fig. 7: Impact of cache delivery weight (mu_c)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _plot_metric_panel(
        axes[0], mu_values, results, "avg_bitrate_kbps",
        "Video quality delivered (Kbps)", "Cache delivery weight", "(a) Video quality in Kbps.",
    )
    _plot_metric_panel(
        axes[1], mu_values, results, "cache_bit_hit_ratio",
        "Cache hitrate (bits)", "Cache delivery weight", "(b) Cache bit hit ratio.",
    )
    _plot_metric_panel(
        axes[2], mu_values, results, "backhaul_utilization",
        "Backhaul utilization", "Cache delivery weight", "(c) Backhaul utilization.",
    )
    fig.suptitle("Fig. 7: Impact of Cache Delivery Weight (mu_c)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig8_delta_e(
    delta_values: Sequence[int],
    results: Dict[Scheme, List[ScenarioSummary]],
    output_path: str,
) -> None:
    """Fig. 8: Impact of tolerated quality difference (Delta E)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _plot_metric_panel(
        axes[0], delta_values, results, "avg_bitrate_kbps",
        "Video quality delivered (Kbps)", "Tolerated quality difference", "(a) Video quality in Kbps.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[1], delta_values, results, "cache_bit_hit_ratio",
        "Cache hitrate (bits)", "Tolerated quality difference", "(b) Cache bit hit ratio.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[2], delta_values, results, "stalling_ratio",
        "Stalling ratio", "Tolerated quality difference", "(c) Stalling ratio.",
        categorical_x=True,
    )
    fig.suptitle("Fig. 8: Impact of Tolerated Quality Difference (Delta E)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fig9_num_videos(
    v_values: Sequence[int],
    results: Dict[Scheme, List[ScenarioSummary]],
    output_path: str,
) -> None:
    """Fig. 9: Impact of number of videos (V)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    _plot_metric_panel(
        axes[0], v_values, results, "cache_bit_hit_ratio",
        "Cache hitrate (bits)", "Number of videos", "(a) Cache bit hit ratio.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[1], v_values, results, "avg_bitrate_kbps",
        "Video quality delivered (Kbps)", "Number of videos", "(b) Video quality in Kbps.",
        categorical_x=True,
    )
    _plot_metric_panel(
        axes[2], v_values, results, "backhaul_utilization",
        "Backhaul utilization", "Number of videos", "(c) Backhaul utilization.",
        categorical_x=True,
    )
    fig.suptitle("Fig. 9: Impact of Number of Videos (V)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
