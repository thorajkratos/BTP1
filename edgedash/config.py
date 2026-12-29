"""Configuration dataclasses and scheme definitions matching Table I & Section VIII-A."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Scheme(str, Enum):
    """Evaluated schemes from Section VIII-A of the EdgeDASH paper."""

    CLIENT = "CLIENT"
    CLIENT_CACHE = "CLIENT-CACHE"
    CPH_EQ = "CPH-EQ"
    CPH = "CPH"
    BUFF = "BUFF"
    LAYERED_BUFF = "LAYERED-BUFF"
    LAYERED_ROLLING = "LAYERED-ROLLING"


@dataclass
class SimulationConfig:
    """System and simulation parameters (defaults match Section VIII-A)."""

    # Network and AP parameters
    num_clients: int = 10               # N
    backhaul_capacity_mbps: float = 20.0  # Gamma_bh (Mbps)
    ap_radius_m: float = 70.0           # Coverage radius (meters)
    channel_bandwidth_mhz: float = 40.0  # WiFi channel width (MHz)
    rai_s: float = 0.5                  # T_ap = RAI (seconds)
    max_dl_airtime: float = 1.0         # theta_bar in Eq. (9)

    # EdgeDASH parameters
    delta_e: int = 2                    # Delta E: tolerated quality difference
    mu_c: float = 1.3                   # mu_c: cache delivery weight
    b_max_s: float = 15.0               # B_max: client playout buffer capacity (s)
    b_min_s: float = 4.0                # B_min: target minimum buffer level (s)
    phi_min_buffer_s: Optional[float] = None  # Phi in Eq. (10); None disables hard bound
    cph_max_configs: Optional[int] = 128  # Optional cap L in CPH for scalability

    # Cache parameters
    # Section VIII-A assumes a high-capacity cache so replacement impact is minimal.
    cache_capacity_bytes: float = 100.0 * (1024 ** 3)  # 100 GB default

    # Video catalog parameters
    num_videos: int = 10                # V
    zipf_exponent: float = 1.2          # Zipf content popularity exponent
    chunk_duration_s: float = 2.0       # tau_j (seconds, paper uses 2-4 s)
    video_duration_s: float = 600.0     # 10 minutes per video
    num_quality_levels: int = 19        # Q_j (synthetic trace: 19 levels)
    min_bitrate_kbps: float = 100.0     # Synthetic trace min bitrate
    max_bitrate_kbps: float = 15000.0   # Synthetic trace max bitrate (15 Mbps)
    vbr_std_fraction: float = 0.18      # Relative std dev of actual chunk size vs s_{j,m}

    # Client DASH player parameters (Section VIII-A)
    harmonic_window: int = 5            # Harmonic mean over last 5 downloaded chunks
    max_in_flight: int = 3              # At most 3 requests on the fly after playout starts
    startup_buffer_chunks: int = 1      # Playout starts after buffering first chunk
    instability_window: int = 20        # FESTIVE [13] instability window (chunks)
    client_start_spread_s: float = 30.0  # Uniform async client arrival window [0, spread] (s)

    # Simulation run parameters
    sim_duration_s: float = 150.0       # Simulated session duration per run (s)
    seed: Optional[int] = None          # Random seed for reproducibility
    scheme: Scheme = Scheme.CPH

    # Custom quality ladder override (in Kbps); if None, log-spaced 100..15000 Kbps
    quality_bitrates_kbps: Optional[tuple[float, ...]] = None

    # Internal: use smooth log(1 + B_hat) in U_2 to avoid negative-log inversion with mu_c
    # when 0 < B_hat < 1 s. Set False for literal Eq. (3) log(B_hat).
    smooth_u2: bool = True

    # Matched synthetic prefix experiment (all compared schemes share sizes).
    prefix_comparison: bool = False
    layered_alpha: float = 2.66
    layered_lambda_b: float = 0.05  # penalty per Mbit

    def backhaul_capacity_bps(self) -> float:
        """Backhaul capacity Gamma_bh in bits per second."""
        return self.backhaul_capacity_mbps * 1e6

    def backhaul_capacity_kbps(self) -> float:
        """Backhaul capacity Gamma_bh in kilobits per second."""
        return self.backhaul_capacity_mbps * 1e3

    def cache_capacity_bits(self) -> float:
        """Cache capacity S in bits."""
        return self.cache_capacity_bytes * 8.0

    def clone(self, **overrides) -> "SimulationConfig":
        """Return a shallow copy with updated fields."""
        data = dict(self.__dict__)
        data.update(overrides)
        return SimulationConfig(**data)
