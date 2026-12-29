"""Unit and integration tests for the EdgeDASH implementation."""

from __future__ import annotations

import math
import unittest

import numpy as np

from edgedash.algorithms import (
    ClientStateView,
    buff_quality_assignment,
    compute_airtime_assignment,
    compute_utility,
    cph_quality_assignment,
    estimate_expected_buffer_s,
    solve_cph_groups,
)
from edgedash.cache import LRUCache
from edgedash.channel import keenan_motley_path_loss_db, snr_to_effective_rate_bps
from edgedash.config import Scheme, SimulationConfig
from edgedash.models import ChunkRequest, VideoCatalog
from edgedash.simulator import run_single_simulation


class TestCPHExamples(unittest.TestCase):
    """Verify Algorithm 1 against the exact toy examples in Fig. 3(a) and Fig. 3(b)."""

    def test_fig3a_original_cph(self) -> None:
        # G1: video 0, G2: video 1, G3: video 2; capacity = 1200.
        groups = [
            ((0, 0), [(5.0, 100.0, (0, 0, 1)), (10.0, 350.0, (0, 0, 2)), (1.0, 800.0, (0, 0, 3))]),
            ((1, 0), [(6.0, 150.0, (1, 0, 1)), (10.0, 500.0, (1, 0, 2))]),
            ((2, 0), [(7.0, 150.0, (2, 0, 1)), (9.0, 300.0, (2, 0, 2)), (10.0, 450.0, (2, 0, 3)), (19.0, 1100.0, (2, 0, 4))]),
        ]
        res = solve_cph_groups(groups, capacity=1200.0, max_configs=None)
        self.assertIsNotNone(res)
        util, cost, chosen = res
        self.assertAlmostEqual(util, 29.0)
        self.assertAlmostEqual(cost, 1150.0)
        self.assertEqual([c[2] for c in chosen], [2, 2, 2])

    def test_fig3b_adapted_cph_shared_content(self) -> None:
        # Part 1: Exact numbers from Fig. 3(b) diagram.
        # Note: (21, 500, [r1, r1]) + (15, 1200, [r2]) = (36, 1700) is strictly better
        # than the hand-drawn (35, 1700) in the paper's Fig. 3(b) illustration.
        groups = [
            ((0, 0), [(10.0, 500.0, (0, 0, 1)), (14.0, 800.0, (0, 0, 2)), (9.0, 1200.0, (0, 0, 3))]),
            ((0, 0), [(11.0, 500.0, (0, 0, 1)), (13.0, 800.0, (0, 0, 2)), (7.0, 1200.0, (0, 0, 3))]),
            ((1, 0), [(2.0, 800.0, (1, 0, 1)), (15.0, 1200.0, (1, 0, 2)), (17.0, 1600.0, (1, 0, 3))]),
        ]
        res = solve_cph_groups(groups, capacity=1900.0, max_configs=None)
        self.assertIsNotNone(res)
        util, cost, chosen = res
        self.assertAlmostEqual(util, 36.0)
        self.assertAlmostEqual(cost, 1700.0)
        self.assertEqual([c[2] for c in chosen], [1, 1, 2])

    def test_same_content_skips_premature_pareto_elimination(self) -> None:
        # All 3 clients request the same content (0, 0), capacity = 1000.
        # After merging G1 and G2:
        #   [r1, r1] -> (U=20, cost=500)
        #   [r2, r2] -> (U=19, cost=1000)  <-- Pareto-dominated by [r1, r1]!
        # Naive CPH eliminates [r2, r2] and gets (21, 500, [r1, r1, r1]).
        # Adapted CPH keeps [r2, r2] and finds the true optimum (34, 1000, [r2, r2, r2]).
        groups = [
            ((0, 0), [(10.0, 500.0, (0, 0, 1)), (11.0, 1000.0, (0, 0, 2))]),
            ((0, 0), [(10.0, 500.0, (0, 0, 1)), (8.0, 1000.0, (0, 0, 2))]),
            ((0, 0), [(1.0, 500.0, (0, 0, 1)), (15.0, 1000.0, (0, 0, 2))]),
        ]
        res = solve_cph_groups(groups, capacity=1000.0, max_configs=None)
        self.assertIsNotNone(res)
        util, cost, chosen = res
        self.assertAlmostEqual(util, 34.0)
        self.assertAlmostEqual(cost, 1000.0)
        self.assertEqual([c[2] for c in chosen], [2, 2, 2])

    def test_infeasible_returns_none(self) -> None:
        groups = [
            ((0, 0), [(10.0, 500.0, (0, 0, 1))]),
            ((1, 0), [(10.0, 600.0, (1, 0, 1))]),
        ]
        self.assertIsNone(solve_cph_groups(groups, capacity=1000.0))


class TestUtilityAndBufferEstimation(unittest.TestCase):
    """Verify Eqs. (1)-(4) and Cases I-IV (Section VII, Fig. 4)."""

    def test_utility_regions(self) -> None:
        # U1: B_hat >= B_min
        u1_cache = compute_utility(1000.0, 8.0, True, b_min_s=4.0, b_max_s=15.0, mu_c=1.3)
        u1_bh = compute_utility(1000.0, 8.0, False, b_min_s=4.0, b_max_s=15.0, mu_c=1.3)
        self.assertAlmostEqual(u1_cache, math.log(1000.0) * 1.3 + math.log(8.0))
        self.assertAlmostEqual(u1_bh, math.log(1000.0) + math.log(8.0))
        self.assertGreater(u1_cache, u1_bh)

        # U1 buffer clamped at B_max
        u1_clamped = compute_utility(1000.0, 25.0, False, b_min_s=4.0, b_max_s=15.0, mu_c=1.3)
        self.assertAlmostEqual(u1_clamped, math.log(1000.0) + math.log(15.0))

        # U2: 0 < B_hat < B_min
        u2_small_cache = compute_utility(1000.0, 0.5, True, b_min_s=4.0, b_max_s=15.0, mu_c=1.3, smooth_u2=True)
        u2_small_bh = compute_utility(1000.0, 0.5, False, b_min_s=4.0, b_max_s=15.0, mu_c=1.3, smooth_u2=True)
        self.assertGreater(u2_small_cache, u2_small_bh)

        # U3: B_hat <= 0
        u3 = compute_utility(1000.0, -2.5, True, b_min_s=4.0, b_max_s=15.0, mu_c=1.3)
        self.assertAlmostEqual(u3, -2.5)

    def test_expected_buffer_cases(self) -> None:
        # Case I: backhaul, empty DL queue -> B - (Tb + Tdl)
        b1 = estimate_expected_buffer_s(
            buffer_s=6.0, capacity_bps=10e6, dl_queue_bits=0.0, dl_queue_duration_s=0.0,
            chunk_avg_size_bits=2e6, from_cache=False, backhaul_capacity_bps=2e6,
            backhaul_backlog_bits=0.0, airtime_share=0.5,
        )
        # Tb = 2e6/2e6 = 1.0, Tdl = 2e6/5e6 = 0.4 -> 6.0 - 1.4 = 4.6
        self.assertAlmostEqual(b1, 4.6)

        # Case II: backhaul, non-empty DL queue -> B - max(Di/(Ci*theta), Tb) - Tdl + tau_D
        b2 = estimate_expected_buffer_s(
            buffer_s=6.0, capacity_bps=10e6, dl_queue_bits=10e6, dl_queue_duration_s=2.0,
            chunk_avg_size_bits=2e6, from_cache=False, backhaul_capacity_bps=2e6,
            backhaul_backlog_bits=0.0, airtime_share=0.5,
        )
        # t_queue = 10e6/5e6 = 2.0, Tb = 1.0, Tdl = 0.4 -> 6.0 - 2.0 - 0.4 + 2.0 = 5.6
        self.assertAlmostEqual(b2, 5.6)

        # Case III: cache, empty DL queue -> B - Tdl
        b3 = estimate_expected_buffer_s(
            buffer_s=6.0, capacity_bps=10e6, dl_queue_bits=0.0, dl_queue_duration_s=0.0,
            chunk_avg_size_bits=2e6, from_cache=True, backhaul_capacity_bps=2e6,
            backhaul_backlog_bits=100e6, airtime_share=0.5,
        )
        self.assertAlmostEqual(b3, 5.6)

        # Case IV: cache, non-empty DL queue -> B - Di/(Ci*theta) - Tdl + tau_D
        b4 = estimate_expected_buffer_s(
            buffer_s=6.0, capacity_bps=10e6, dl_queue_bits=5e6, dl_queue_duration_s=2.0,
            chunk_avg_size_bits=2e6, from_cache=True, backhaul_capacity_bps=2e6,
            backhaul_backlog_bits=100e6, airtime_share=0.5,
        )
        # t_queue = 1.0, Tdl = 0.4 -> 6.0 - 1.0 - 0.4 + 2.0 = 6.6
        self.assertAlmostEqual(b4, 6.6)


class TestCacheAndChannelAndAirtime(unittest.TestCase):
    def test_lru_cache_eviction(self) -> None:
        cache = LRUCache(capacity_bits=1000.0)
        self.assertTrue(cache.put((0, 0, 0), 400.0))
        self.assertTrue(cache.put((0, 1, 0), 400.0))
        # Touch first entry so second becomes LRU.
        self.assertTrue(cache.touch((0, 0, 0)))
        self.assertTrue(cache.put((0, 2, 0), 400.0))
        self.assertTrue(cache.contains((0, 0, 0)))
        self.assertFalse(cache.contains((0, 1, 0)))
        self.assertTrue(cache.contains((0, 2, 0)))
        self.assertLessEqual(cache.used_bits, 1000.0)

    def test_channel_monotonicity(self) -> None:
        self.assertGreater(keenan_motley_path_loss_db(50.0), keenan_motley_path_loss_db(10.0))
        self.assertGreater(snr_to_effective_rate_bps(32.0), snr_to_effective_rate_bps(10.0))

    def test_airtime_assignment_eq16(self) -> None:
        # One risky client (B=2 < B_min=4), one non-risky client (B=8 >= 4).
        risky = ClientStateView(
            client_id=0, buffer_s=2.0, capacity_bps=20e6,
            dl_queue_bits=4e6, dl_queue_duration_s=2.0, dl_queue_avg_bitrate_bps=2e6,
        )
        safe = ClientStateView(
            client_id=1, buffer_s=8.0, capacity_bps=20e6,
            dl_queue_bits=4e6, dl_queue_duration_s=2.0, dl_queue_avg_bitrate_bps=2e6,
        )
        alloc = compute_airtime_assignment([risky, safe], b_min_s=4.0, rai_s=0.5, max_dl_airtime=1.0)
        # req = min(4e6, 2.0 * 2e6) / (20e6 * 0.5) = 0.4
        self.assertAlmostEqual(alloc[0], 0.4)
        self.assertAlmostEqual(alloc[1], 0.6)

        # Two heavily risky clients: sum > 1 -> normalized, sum == 1.
        r1 = ClientStateView(0, 0.0, 10e6, 10e6, 5.0, 2e6)
        r2 = ClientStateView(1, 0.0, 10e6, 20e6, 5.0, 4e6)
        alloc2 = compute_airtime_assignment([r1, r2], b_min_s=4.0, rai_s=0.5, max_dl_airtime=1.0)
        self.assertAlmostEqual(alloc2[0] + alloc2[1], 1.0)
        self.assertGreater(alloc2[1], alloc2[0])


class TestBuffAndSimulationIntegration(unittest.TestCase):
    def test_buff_prefers_cached_and_shares_cost(self) -> None:
        cfg = SimulationConfig(
            num_clients=2, num_videos=1, num_quality_levels=5,
            min_bitrate_kbps=500.0, max_bitrate_kbps=4000.0,
            backhaul_capacity_mbps=5.0, delta_e=1, mu_c=1.5, seed=7,
        )
        rng = np.random.default_rng(7)
        catalog = VideoCatalog(cfg, rng)
        cache = LRUCache(cfg.cache_capacity_bits())
        # Cache quality 2 of (0, 0).
        cache.put((0, 0, 2), catalog.get_avg_size_bits(0, 2))
        reqs = [
            ChunkRequest(0, 0, 0, 1, 0.0),
            ChunkRequest(1, 0, 0, 2, 0.0),
        ]
        states = {
            0: ClientStateView(0, 6.0, 50e6, 0.0, 0.0, 0.0),
            1: ClientStateView(1, 6.0, 50e6, 0.0, 0.0, 0.0),
        }
        res = buff_quality_assignment(
            requests=reqs, client_states=states, num_total_clients=2,
            available_backhaul_bps=5e6, backhaul_backlog_bits=0.0,
            in_flight_backhaul_keys=frozenset(), cache=cache, catalog=catalog, config=cfg,
        )
        self.assertEqual(len(res), 2)
        self.assertTrue(res[0].from_cache)
        self.assertEqual(res[0].assigned_quality, 2)
        self.assertTrue(res[1].from_cache)
        self.assertEqual(res[1].assigned_quality, 2)

    def test_all_schemes_run_and_invariants(self) -> None:
        for scheme in (Scheme.CLIENT, Scheme.CLIENT_CACHE, Scheme.CPH_EQ, Scheme.CPH, Scheme.BUFF):
            cfg = SimulationConfig(
                scheme=scheme, num_clients=6, num_videos=3,
                sim_duration_s=30.0, backhaul_capacity_mbps=15.0, seed=123,
            )
            m = run_single_simulation(cfg)
            self.assertGreater(m.avg_bitrate_kbps, 0.0)
            self.assertGreaterEqual(m.stalling_ratio, 0.0)
            self.assertLessEqual(m.stalling_ratio, 1.0)
            self.assertGreaterEqual(m.cache_bit_hit_ratio, 0.0)
            self.assertLessEqual(m.cache_bit_hit_ratio, 1.0)
            self.assertGreaterEqual(m.backhaul_utilization, 0.0)
            self.assertLessEqual(m.backhaul_utilization, 1.0)
            if scheme == Scheme.CLIENT:
                self.assertEqual(m.cache_bit_hit_ratio, 0.0)
                self.assertEqual(m.overwrite_ratio, 0.0)
            if scheme == Scheme.CLIENT_CACHE:
                self.assertEqual(m.overwrite_ratio, 0.0)

    def test_delta_e_zero_no_overwrites(self) -> None:
        cfg = SimulationConfig(
            scheme=Scheme.CPH, num_clients=8, num_videos=2,
            delta_e=0, sim_duration_s=30.0, seed=99,
        )
        m = run_single_simulation(cfg)
        self.assertEqual(m.overwrite_ratio, 0.0)

    def test_multi_completion_causality_inside_single_rai(self) -> None:
        """Verify chunk B completing from backhaul at t=0.2s cannot arrive before t=0.2s."""
        from edgedash.ap import EdgeDASHAP
        from edgedash.client import DashClient

        cfg = SimulationConfig(
            scheme=Scheme.CLIENT,
            num_clients=2,
            num_videos=1,
            num_quality_levels=1,
            min_bitrate_kbps=1000.0,
            max_bitrate_kbps=1000.0,
            chunk_duration_s=1.0,
            vbr_std_fraction=0.0,
            backhaul_capacity_mbps=10.0,  # Each 1 Mbit chunk takes exactly 0.1s on backhaul.
            rai_s=0.5,
            seed=1,
        )
        rng = np.random.default_rng(1)
        catalog = VideoCatalog(cfg, rng)
        video = catalog.get_video(0)
        c0 = DashClient(0, video, capacity_bps=1000e6, distance_m=5.0, config=cfg)
        c1 = DashClient(1, video, capacity_bps=1000e6, distance_m=5.0, config=cfg)
        ap = EdgeDASHAP(cfg, catalog, [c0, c1])
        ap.enqueue_request(ChunkRequest(0, 0, 0, 0, 0.0))
        ap.enqueue_request(ChunkRequest(1, 0, 1, 0, 0.0))
        ap.step_rai(0.0, 0.5)

        # c0 finishes backhaul at t=0.1s (+0.001s DL = 0.101s).
        # c1 finishes backhaul at t=0.2s (+0.001s DL = 0.201s) — MUST NOT arrive at 0.101s!
        self.assertIsNotNone(c0.startup_latency_s)
        self.assertIsNotNone(c1.startup_latency_s)
        self.assertGreaterEqual(c0.startup_latency_s, 0.10)
        self.assertLess(c0.startup_latency_s, 0.11)
        self.assertGreaterEqual(c1.startup_latency_s, 0.20)
        self.assertLess(c1.startup_latency_s, 0.21)

    def test_in_flight_wait_bits_and_buff_stall_fallback(self) -> None:
        from edgedash.ap import BackhaulEntry, EdgeDASHAP
        from edgedash.client import DashClient

        cfg = SimulationConfig(
            scheme=Scheme.BUFF,
            num_clients=2,
            num_videos=1,
            num_quality_levels=3,
            min_bitrate_kbps=500.0,
            max_bitrate_kbps=2000.0,
            chunk_duration_s=2.0,
            vbr_std_fraction=0.0,
            backhaul_capacity_mbps=5.0,
            delta_e=1,
            seed=2,
        )
        rng = np.random.default_rng(2)
        catalog = VideoCatalog(cfg, rng)
        video = catalog.get_video(0)
        c0 = DashClient(0, video, capacity_bps=10e6, distance_m=5.0, config=cfg)
        c1 = DashClient(1, video, capacity_bps=10e6, distance_m=5.0, config=cfg)
        ap = EdgeDASHAP(cfg, catalog, [c0, c1])
        ap.backhaul_queue.append(BackhaulEntry((0, 0, 0), 1e6, 0.6e6, 500e3))
        ap.backhaul_queue.append(BackhaulEntry((0, 1, 1), 2e6, 2.0e6, 1000e3))
        wait = ap._in_flight_wait_bits()
        self.assertAlmostEqual(wait[(0, 0, 0)], 0.6e6)
        self.assertAlmostEqual(wait[(0, 1, 1)], 2.6e6)

        # All tolerated candidates cause stalls (buffer=0.0, large backlog) -> BUFF keeps min_m=0.
        req = ChunkRequest(0, 0, 2, 1, 0.0)
        states = {0: ClientStateView(0, 0.0, 10e6, 0.0, 0.0, 0.0)}
        res = buff_quality_assignment(
            requests=[req], client_states=states, num_total_clients=1,
            available_backhaul_bps=5e6, backhaul_backlog_bits=100e6,
            in_flight_backhaul_keys=frozenset(), cache=LRUCache(1e9),
            catalog=catalog, config=cfg,
        )
        self.assertEqual(res[0].assigned_quality, 0)

    def test_single_client_high_bitrate_no_float_stall(self) -> None:
        """Regression test: 1 client on 20 Mbps backhaul must sustain > 10 Mbps with 0 stalls."""
        for scheme in (Scheme.CLIENT, Scheme.CLIENT_CACHE, Scheme.CPH, Scheme.CPH_EQ, Scheme.BUFF):
            cfg = SimulationConfig(
                scheme=scheme, num_clients=1, num_videos=1,
                backhaul_capacity_mbps=20.0, sim_duration_s=150.0, seed=42,
            )
            m = run_single_simulation(cfg)
            self.assertGreater(m.avg_bitrate_kbps, 8000.0, f"{scheme.value} bitrate too low: {m.avg_bitrate_kbps}")
            self.assertEqual(m.stalling_ratio, 0.0, f"{scheme.value} unexpectedly stalled: {m.stalling_ratio}")


if __name__ == "__main__":
    unittest.main()
