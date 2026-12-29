"""Adapter from the group-layer scheduler to the original discrete-event simulator.

A batch contains at most one FIFO request per client. Its cache snapshot is
pinned in temporary serving storage; persistent cache admissions occur at fetch
completion. Each base delivery adds one segment of playtime; timely upgrades
modify the same segment's statistics, not its buffer duration.
"""
from collections import deque

from extension.layered_buff_lru import Batch, schedule, validate

from .cache import LRUCache
from .client import DashClient
from .models import ChunkAssignment


class LayeredDashClient(DashClient):
    def on_layer_received(self, request, k, final_level, bits, hit, now):
        if k == 0:
            self._segment = request
            self._level = 0
            self._segment_bits = bits
            self._all_cached = hit
            super().on_chunk_received(ChunkAssignment(
                request, 0, hit, self.video.bitrate_bps(0),
                self.video.avg_size_bits(0), bits, self.video.chunk_duration_s), now)
            return
        assert request == self._segment and k == self._level + 1
        self.advance_playout_to(now)
        # Correct the current segment's overwrite/bitrate/cache statistics.
        self.quality_overwrites += int(k != request.requested_quality) - int(self._level != request.requested_quality)
        self.delivered_bits_total += bits
        if hit:
            self.delivered_bits_from_cache += bits
        elif self._all_cached:
            self.cache_hit_count -= 1
            self._all_cached = False
        self._segment_bits += bits
        self._level = k
        self.delivered_bitrates_kbps[-1] = self.video.bitrate_kbps(k)
        self._throughput_history_bps[-1] = self._segment_bits / max(now - request.request_time, 1e-4)
        if len(self.delivered_bitrates_kbps) > 1:
            self._instability_values[-1] = self.compute_current_instability()


class LayeredEdgeDASHAP:
    """Use one backhaul and one Wi-Fi calendar, with no overlapping batches."""
    def __init__(self, config, catalog, clients):
        if config.startup_buffer_chunks != 1 or config.backhaul_capacity_mbps <= 0 or config.max_dl_airtime <= 0:
            raise ValueError("Layered BUFF requires one-chunk startup and positive link rates")
        self.config, self.catalog = config, catalog
        self.clients = {c.client_id: c for c in clients}
        self.cache = LRUCache(config.cache_capacity_bits())
        self.queue = deque()
        self.total_backhaul_bits_downloaded = 0.0
        self.batches = 0
        self.bh = []
        self.events = []
        self.end = 0.0

    def enqueue_request(self, request):
        self.queue.append(request)

    def _start_batch(self, now):
        requests, remaining, seen = [], deque(), set()
        for req in self.queue:
            if req.client_id in seen:
                remaining.append(req)
            else:
                requests.append(req)
                seen.add(req.client_id)
        self.queue = remaining
        if not requests:
            return
        groups = {}
        for req in requests:
            g = req.content_key
            if g in groups:
                continue
            v = self.catalog.get_video(req.video_id)
            cumulative = [v.actual_size_bits(req.chunk_id, k) for k in range(v.num_qualities)]
            sizes = [cumulative[0]] + [b-a for a,b in zip(cumulative, cumulative[1:])]
            groups[g] = dict(sizes=[s/1e6 for s in sizes],
                             cached=[k for k in range(len(sizes)) if self.cache.contains((*g,k))])
        users = [(r.content_key,
                  self.clients[r.client_id].capacity_bps*self.config.max_dl_airtime/1e6,
                  self.clients[r.client_id].buffer_s) for r in requests]
        batch = Batch(dict(gamma=self.config.backhaul_capacity_mbps, groups=groups, users=users,
                           alpha=self.config.layered_alpha, lambda_b=self.config.layered_lambda_b))
        plan = schedule(batch)
        validate(batch, plan)
        self.batches += 1
        scale = batch.scale
        self.bh = [(now+s/scale, now+e/scale) for g,k,s,e in plan["bh"]]
        events = []
        for g,k,s,e in plan["bh"]:
            events.append((now+e/scale, 0, (*g,k), float(batch.sizes[g][k])*1e6))
        touched = set()
        for i,k,s,e in plan["dl"]:
            req = requests[i]
            g = req.content_key
            hit = k in batch.hits[g]
            key = (*g,k)
            if hit and key not in touched:
                self.cache.touch(key)
                touched.add(key)
            events.append((now+e/scale,1,req,k,plan["levels"][i],float(batch.sizes[g][k])*1e6,hit))
        # Backhaul completions precede downlink completions at the same instant.
        self.events = deque(sorted(events, key=lambda x:(x[0],x[1])))
        self.end = self.events[-1][0]

    def step_rai(self, t_start, t_end):
        # Account for elapsed backhaul service even if a download spans RAIs
        # or the simulation stops before it completes.
        if not self.events:
            self._start_batch(t_start)
        for start,end in self.bh:
            overlap = max(0.0, min(end,t_end)-max(start,t_start))
            self.total_backhaul_bits_downloaded += overlap*self.config.backhaul_capacity_bps()
        self.bh = [(s,e) for s,e in self.bh if e > t_end]
        while self.events and self.events[0][0] <= t_end:
            now,kind,*payload = self.events.popleft()
            if kind == 0:
                self.cache.put(*payload)
            else:
                req,k,level,bits,hit = payload
                self.clients[req.client_id].on_layer_received(req,k,level,bits,hit,now)
        for client in self.clients.values():
            client.advance_playout_to(t_end)
