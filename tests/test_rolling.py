import unittest,numpy as np
from edgedash.config import SimulationConfig
from edgedash.models import VideoCatalog,ChunkRequest
from edgedash.layered import LayeredDashClient
from edgedash.rolling import RollingAP

class RollingTests(unittest.TestCase):
    def test_reuse_inflight_and_deadline(self):
        cfg=SimulationConfig(num_clients=2,num_videos=1,quality_bitrates_kbps=(100,200,300),vbr_std_fraction=0,
             backhaul_capacity_mbps=1,prefix_comparison=True)
        cat=VideoCatalog(cfg,np.random.default_rng(1))
        cs=[LayeredDashClient(i,cat.get_video(0),10e6,1,cfg) for i in range(2)]
        ap=RollingAP(cfg,cat,cs)
        for c in cs:
            c.started=True;c.buffer_s=5;c.in_flight_count=1
        ap.enqueue_request(ChunkRequest(0,0,0,2,0))
        ap.step_rai(0,.25)
        ap.enqueue_request(ChunkRequest(1,0,0,2,.25))
        ap.step_rai(.25,2)
        assert ap.total_backhaul_bits_downloaded <= 600000+1e-5
        for c in cs:
            self.assertEqual(c.delivered_bitrates_kbps,[300])
            self.assertEqual(c.total_chunks_delivered,1)
            self.assertEqual(c.delivered_duration_s,2)
            self.assertAlmostEqual(c.buffer_s,5)
        self.assertAlmostEqual(ap.total_backhaul_bits_downloaded,600000)
        self.assertEqual(len(ap.cache),3)
        self.assertEqual(ap.base_pending,set())
    def test_multiple_batches_and_cache_zero(self):
        cfg=SimulationConfig(num_clients=2,num_videos=1,quality_bitrates_kbps=(100,200,300),vbr_std_fraction=0,
            backhaul_capacity_mbps=1,prefix_comparison=True,cache_capacity_bytes=0)
        cat=VideoCatalog(cfg,np.random.default_rng(1))
        cs=[LayeredDashClient(i,cat.get_video(0),1e6,1,cfg) for i in range(2)]
        ap=RollingAP(cfg,cat,cs)
        for c in cs:
            c.in_flight_count=2
            ap.enqueue_request(ChunkRequest(c.client_id,0,0,2,0))
            ap.enqueue_request(ChunkRequest(c.client_id,0,1,2,0))
        for n in range(6):
            ap.step_rai(n/2,(n+1)/2)
        self.assertEqual(len(ap.cache),0)
        for c in cs:
            self.assertEqual(c.total_chunks_delivered,2)
            self.assertEqual(c.delivered_duration_s,4)
            self.assertEqual(c.in_flight_count,0)
        self.assertLessEqual(ap.total_backhaul_bits_downloaded,1e6*3)
