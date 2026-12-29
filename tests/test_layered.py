import unittest
import numpy as np

from edgedash.config import SimulationConfig, Scheme
from edgedash.models import ChunkRequest, VideoCatalog
from edgedash.layered import LayeredDashClient, LayeredEdgeDASHAP
from edgedash.simulator import run_single_simulation


class LayeredIntegrationTests(unittest.TestCase):
    def fixture(self, cache_bytes=1000000):
        cfg = SimulationConfig(num_clients=2, num_videos=1, quality_bitrates_kbps=(100, 200, 300),
                               vbr_std_fraction=0, backhaul_capacity_mbps=1,
                               cache_capacity_bytes=cache_bytes, prefix_comparison=True,
                               scheme=Scheme.LAYERED_BUFF)
        cat = VideoCatalog(cfg,np.random.default_rng(3))
        clients = [LayeredDashClient(i,cat.get_video(0),1e6,1,cfg) for i in range(2)]
        return cfg,cat,clients,LayeredEdgeDASHAP(cfg,cat,clients)

    def test_group_shared_base_and_upgrades(self):
        cfg,cat,clients,ap = self.fixture()
        for c in clients:
            c.started = True
            c.buffer_s = 5
            c.in_flight_count = 1
            ap.enqueue_request(ChunkRequest(c.client_id,0,0,2,0))
        ap.step_rai(0,0.1)
        self.assertAlmostEqual(ap.total_backhaul_bits_downloaded,100000)
        self.assertEqual(len(ap.cache),0)
        self.assertTrue(all(c.total_chunks_delivered == 0 for c in clients))
        # second RAI starts with an outstanding batch, no duplicate fetch
        ap.step_rai(.1,2)
        self.assertAlmostEqual(ap.total_backhaul_bits_downloaded,600000)
        self.assertEqual(ap.batches,1)
        self.assertEqual(len(ap.cache),3)
        for c in clients:
            self.assertEqual(c.delivered_bitrates_kbps,[300])
            self.assertEqual(c.total_chunks_delivered,1)
            self.assertEqual(c.delivered_duration_s,2)
            self.assertAlmostEqual(c.buffer_s,5)
            self.assertAlmostEqual(c.delivered_bits_total,600000)
            self.assertEqual(c.in_flight_count,0)
        # Same objects can be re-used without fetching from origin.
        for c in clients:
            c.in_flight_count = 1
            ap.enqueue_request(ChunkRequest(c.client_id,0,0,2,2))
        ap.step_rai(2,4)
        self.assertAlmostEqual(ap.total_backhaul_bits_downloaded,600000)
        self.assertTrue(all(c.delivered_bits_from_cache == 600000 for c in clients))

    def test_no_late_enhancement_and_zero_cache(self):
        cfg,cat,clients,ap = self.fixture(0)
        for c in clients:
            c.in_flight_count = 1
            ap.enqueue_request(ChunkRequest(c.client_id,0,0,2,0))
        ap.step_rai(0,2)
        self.assertEqual(len(ap.cache),0)
        self.assertTrue(all(c.delivered_bitrates_kbps == [100] for c in clients))
        self.assertAlmostEqual(ap.total_backhaul_bits_downloaded,200000)

    def test_seed_reproducibility(self):
        cfg = SimulationConfig(num_clients=5,num_quality_levels=3,sim_duration_s=15,
                               seed=42,scheme=Scheme.LAYERED_BUFF)
        a = run_single_simulation(cfg)
        b = run_single_simulation(cfg)
        self.assertEqual(a,b)
        self.assertGreater(a.avg_bitrate_kbps,0)
        self.assertTrue(0 <= a.cache_bit_hit_ratio <= 1)
        self.assertTrue(0 <= a.backhaul_utilization <= 1)


if __name__ == "__main__":
    unittest.main()
