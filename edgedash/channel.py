"""Keenan-Motley indoor propagation channel model for a 40 MHz WiFi AP (Section VIII-A)."""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np


# 802.11n 40 MHz 2x2 MIMO (SGI) MCS table: (min_snr_db, phy_rate_mbps)
# Ordered from highest SNR to lowest SNR.
_MCS_TABLE_40MHZ: Tuple[Tuple[float, float], ...] = (
    (30.0, 300.0),
    (27.0, 270.0),
    (24.0, 243.0),
    (21.0, 180.0),
    (18.0, 135.0),
    (15.0, 108.0),
    (12.0, 81.0),
    (9.0, 54.0),
    (6.0, 30.0),
    (3.0, 15.0),
)


def keenan_motley_path_loss_db(
    distance_m: float,
    freq_ghz: float = 5.2,
    path_loss_exp: float = 2.4,
    wall_spacing_m: float = 18.0,
    wall_attenuation_db: float = 3.5,
    num_floors: int = 0,
    floor_attenuation_db: float = 12.0,
) -> float:
    """Compute indoor path loss (dB) using the Keenan-Motley model [28].

    PL(d) = PL(d0) + 10 * n * log10(d / d0) + n_w * L_w + n_f * L_f
    where d0 = 1 m.
    """
    d = max(1.0, float(distance_m))
    c = 2.99792458e8
    freq_hz = freq_ghz * 1e9
    pl_d0 = 20.0 * math.log10(4.0 * math.pi * freq_hz / c)
    num_walls = int(d // wall_spacing_m)
    return (
        pl_d0
        + 10.0 * path_loss_exp * math.log10(d)
        + num_walls * wall_attenuation_db
        + num_floors * floor_attenuation_db
    )


def snr_to_effective_rate_bps(
    snr_db: float,
    bandwidth_mhz: float = 40.0,
    mac_efficiency: float = 0.65,
) -> float:
    """Map SNR (dB) to effective AP-client downlink capacity C_i (bps).

    Uses 802.11n 40 MHz MCS rates scaled linearly if bandwidth differs and
    multiplied by MAC/protocol efficiency.
    """
    bw_scale = bandwidth_mhz / 40.0
    phy_mbps = 15.0
    for min_snr, rate_mbps in _MCS_TABLE_40MHZ:
        if snr_db >= min_snr:
            phy_mbps = rate_mbps
            break
    return phy_mbps * bw_scale * mac_efficiency * 1e6


def sample_client_positions(
    num_clients: int,
    ap_radius_m: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample client (x, y) coordinates uniformly inside a circle of radius ap_radius_m."""
    u = rng.uniform(0.0, 1.0, size=num_clients)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=num_clients)
    r = ap_radius_m * np.sqrt(u)
    return np.column_stack((r * np.cos(theta), r * np.sin(theta)))


def compute_client_capacities_bps(
    num_clients: int,
    ap_radius_m: float,
    bandwidth_mhz: float,
    rng: np.random.Generator,
    tx_power_dbm: float = 20.0,
    noise_figure_db: float = 7.0,
    shadowing_std_db: float = 2.0,
) -> Tuple[List[float], List[float]]:
    """Return (distances_m, effective_capacities_bps) for uniformly placed clients."""
    positions = sample_client_positions(num_clients, ap_radius_m, rng)
    distances = np.linalg.norm(positions, axis=1)
    distances = np.maximum(1.0, distances)

    # Thermal noise floor over channel bandwidth (dBm)
    noise_floor_dbm = -174.0 + 10.0 * math.log10(bandwidth_mhz * 1e6) + noise_figure_db
    shadowing = rng.normal(0.0, shadowing_std_db, size=num_clients) if shadowing_std_db > 0 else np.zeros(num_clients)

    capacities_bps: List[float] = []
    for i in range(num_clients):
        pl_db = keenan_motley_path_loss_db(float(distances[i]))
        rx_power_dbm = tx_power_dbm - pl_db + float(shadowing[i])
        snr_db = rx_power_dbm - noise_floor_dbm
        cap_bps = snr_to_effective_rate_bps(snr_db, bandwidth_mhz=bandwidth_mhz)
        capacities_bps.append(cap_bps)

    return [float(d) for d in distances], capacities_bps
