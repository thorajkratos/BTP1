"""EdgeDASH WiFi Access Point functional blocks (Fig. 2(b), Sections IV-VII)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, FrozenSet, List, Optional, Tuple

from .algorithms import (
    ClientStateView,
    buff_quality_assignment,
    compute_airtime_assignment,
    compute_equal_airtime,
    cph_quality_assignment,
)
from .cache import LRUCache
from .client import DashClient
from .config import Scheme, SimulationConfig
from .models import ChunkAssignment, ChunkKey, ChunkRequest, VideoCatalog


@dataclass
class BackhaulEntry:
    """An entry in the AP's backhaul FIFO download queue."""

    chunk_key: ChunkKey
    actual_size_bits: float
    remaining_bits: float
    bitrate_bps: float
    waiters: List[ChunkAssignment] = field(default_factory=list)


@dataclass
class DLEntry:
    """An entry in a client's downlink transmission queue at the AP."""

    assignment: ChunkAssignment
    remaining_bits: float


class EdgeDASHAP:
    """WiFi AP running EdgeDASH control logic, LRU cache, backhaul FIFO, and DL scheduler."""

    def __init__(
        self,
        config: SimulationConfig,
        catalog: VideoCatalog,
        clients: List[DashClient],
    ) -> None:
        self.config = config
        self.catalog = catalog
        self.clients: Dict[int, DashClient] = {c.client_id: c for c in clients}
        self.cache = LRUCache(config.cache_capacity_bits())

        # Request queue (requests waiting for quality selection at next RAI)
        self.request_queue: Deque[ChunkRequest] = deque()

        # Backhaul FIFO queue and index for deduplicating concurrent downloads
        self.backhaul_queue: Deque[BackhaulEntry] = deque()
        self._backhaul_index: Dict[ChunkKey, BackhaulEntry] = {}

        # Per-client DL queues at the AP
        self.dl_queues: Dict[int, Deque[DLEntry]] = {c.client_id: deque() for c in clients}

        # Aggregate AP telemetry
        self.total_backhaul_bits_downloaded: float = 0.0
        self.total_backhaul_requests: int = 0
        self.total_cache_hits: int = 0
        self.total_cache_misses: int = 0
        self.total_overwrites: int = 0
        self.total_deduplicated: int = 0

    def enqueue_request(self, request: ChunkRequest) -> None:
        self.request_queue.append(request)

    def _backhaul_backlog_bits(self) -> float:
        return sum(entry.remaining_bits for entry in self.backhaul_queue)

    def _in_flight_backhaul_keys(self) -> FrozenSet[ChunkKey]:
        return frozenset(self._backhaul_index.keys())

    def _in_flight_wait_bits(self) -> Dict[ChunkKey, float]:
        """Return cumulative remaining bits up to and including each queued backhaul chunk."""
        wait_bits: Dict[ChunkKey, float] = {}
        cumulative = 0.0
        for entry in self.backhaul_queue:
            cumulative += entry.remaining_bits
            wait_bits[entry.chunk_key] = cumulative
        return wait_bits

    def _build_client_state_view(self, client_id: int) -> ClientStateView:
        client = self.clients[client_id]
        dl_q = self.dl_queues[client_id]
        dl_bits = sum(e.remaining_bits for e in dl_q)
        dl_dur = sum(e.assignment.duration_s for e in dl_q)
        if dl_q:
            avg_br = sum(e.assignment.bitrate_bps for e in dl_q) / len(dl_q)
        else:
            avg_br = 0.0
        return ClientStateView(
            client_id=client_id,
            buffer_s=client.buffer_s,
            capacity_bps=client.capacity_bps,
            dl_queue_bits=dl_bits,
            dl_queue_duration_s=dl_dur,
            dl_queue_avg_bitrate_bps=avg_br,
        )

    def _pop_rai_batch(self) -> List[ChunkRequest]:
        """Pop up to one pending request per client for quality selection (set N^1)."""
        batch: List[ChunkRequest] = []
        seen_clients = set()
        deferred: Deque[ChunkRequest] = deque()

        while self.request_queue:
            req = self.request_queue.popleft()
            if req.client_id not in seen_clients:
                seen_clients.add(req.client_id)
                batch.append(req)
            else:
                deferred.append(req)

        self.request_queue = deferred
        return batch

    def _run_quality_selection(self, batch: List[ChunkRequest]) -> List[ChunkAssignment]:
        """Select quality levels and cache/backhaul source for N^1 according to scheme."""
        if not batch:
            return []

        scheme = self.config.scheme

        if scheme == Scheme.CLIENT:
            # AP acts as a repeater: no cache check, no quality modification.
            assignments: List[ChunkAssignment] = []
            for req in batch:
                video = self.catalog.get_video(req.video_id)
                q = req.requested_quality
                assignments.append(
                    ChunkAssignment(
                        request=req,
                        assigned_quality=q,
                        from_cache=False,
                        bitrate_bps=video.bitrate_bps(q),
                        avg_size_bits=video.avg_size_bits(q),
                        actual_size_bits=video.actual_size_bits(req.chunk_id, q),
                        duration_s=video.chunk_duration_s,
                    )
                )
            return assignments

        if scheme == Scheme.CLIENT_CACHE:
            # Exact cache lookup without overwriting client's chosen quality.
            assignments = []
            for req in batch:
                video = self.catalog.get_video(req.video_id)
                q = req.requested_quality
                in_cache = self.cache.contains(req.chunk_key)
                assignments.append(
                    ChunkAssignment(
                        request=req,
                        assigned_quality=q,
                        from_cache=in_cache,
                        bitrate_bps=video.bitrate_bps(q),
                        avg_size_bits=video.avg_size_bits(q),
                        actual_size_bits=video.actual_size_bits(req.chunk_id, q),
                        duration_s=video.chunk_duration_s,
                    )
                )
            return assignments

        client_views = {cid: self._build_client_state_view(cid) for cid in self.clients}
        in_flight_keys = self._in_flight_backhaul_keys()
        in_flight_wait = self._in_flight_wait_bits()
        backlog_bits = self._backhaul_backlog_bits()
        bh_cap_bps = self.config.backhaul_capacity_bps()

        if scheme in (Scheme.CPH, Scheme.CPH_EQ):
            return cph_quality_assignment(
                requests=batch,
                client_states=client_views,
                num_total_clients=len(self.clients),
                available_backhaul_bps=bh_cap_bps,
                backhaul_backlog_bits=backlog_bits,
                in_flight_backhaul_keys=in_flight_keys,
                cache=self.cache,
                catalog=self.catalog,
                config=self.config,
                in_flight_wait_bits=in_flight_wait,
            )

        if scheme == Scheme.BUFF:
            return buff_quality_assignment(
                requests=batch,
                client_states=client_views,
                num_total_clients=len(self.clients),
                available_backhaul_bps=bh_cap_bps,
                backhaul_backlog_bits=backlog_bits,
                in_flight_backhaul_keys=in_flight_keys,
                cache=self.cache,
                catalog=self.catalog,
                config=self.config,
                in_flight_wait_bits=in_flight_wait,
            )

        raise ValueError(f"Unsupported scheme: {scheme}")

    def _dispatch_assignments(self, assignments: List[ChunkAssignment]) -> None:
        """Route assigned chunks either from cache to DL queue or into backhaul FIFO queue."""
        use_cache = self.config.scheme != Scheme.CLIENT
        dedup_backhaul = self.config.scheme != Scheme.CLIENT

        for asn in assignments:
            if asn.assigned_quality != asn.request.requested_quality:
                self.total_overwrites += 1

            ckey = asn.assigned_key
            if use_cache and asn.from_cache and self.cache.touch(ckey):
                self.total_cache_hits += 1
                self.dl_queues[asn.request.client_id].append(
                    DLEntry(assignment=asn, remaining_bits=asn.actual_size_bits)
                )
            else:
                if use_cache:
                    self.total_cache_misses += 1
                if dedup_backhaul and ckey in self._backhaul_index:
                    # Coalesce with an existing in-flight backhaul download for the same chunk.
                    self.total_deduplicated += 1
                    self._backhaul_index[ckey].waiters.append(asn)
                else:
                    entry = BackhaulEntry(
                        chunk_key=ckey,
                        actual_size_bits=asn.actual_size_bits,
                        remaining_bits=asn.actual_size_bits,
                        bitrate_bps=asn.bitrate_bps,
                        waiters=[asn],
                    )
                    self.backhaul_queue.append(entry)
                    self.total_backhaul_requests += 1
                    if dedup_backhaul:
                        self._backhaul_index[ckey] = entry

    def _advance_backhaul(self, t_start: float, t_end: float) -> List[Tuple[float, List[int]]]:
        """Transfer data over the FIFO bottleneck backhaul link during [t_start, t_end].

        Returns list of (completion_time, waiter_client_ids) for chunks completed in this interval.
        """
        dt_rem = t_end - t_start
        bh_rate_bps = self.config.backhaul_capacity_bps()
        if dt_rem <= 0.0 or bh_rate_bps <= 0.0:
            return []

        use_cache = self.config.scheme != Scheme.CLIENT
        dedup_backhaul = self.config.scheme != Scheme.CLIENT
        budget_bits = bh_rate_bps * dt_rem
        cur_time = t_start
        completed: List[Tuple[float, List[int]]] = []

        while budget_bits > 0.0 and self.backhaul_queue:
            head = self.backhaul_queue[0]
            tol = max(1e-6, 1e-9 * head.actual_size_bits)
            if head.remaining_bits <= budget_bits + tol:
                transferred = head.remaining_bits
                dt_used = transferred / bh_rate_bps
                cur_time = min(t_end, cur_time + dt_used)
                budget_bits = max(0.0, budget_bits - transferred)
                self.total_backhaul_bits_downloaded += transferred
                head.remaining_bits = 0.0
                self.backhaul_queue.popleft()
                if dedup_backhaul and self._backhaul_index.get(head.chunk_key) is head:
                    del self._backhaul_index[head.chunk_key]

                # Admit downloaded chunk into AP LRU cache (Section IV).
                if use_cache:
                    self.cache.put(head.chunk_key, head.actual_size_bits)

                # Move chunk to the DL queue of every waiting client.
                waiter_ids: List[int] = []
                for waiter_asn in head.waiters:
                    cid = waiter_asn.request.client_id
                    self.dl_queues[cid].append(
                        DLEntry(assignment=waiter_asn, remaining_bits=waiter_asn.actual_size_bits)
                    )
                    waiter_ids.append(cid)
                completed.append((cur_time, waiter_ids))
            else:
                head.remaining_bits -= budget_bits
                self.total_backhaul_bits_downloaded += budget_bits
                budget_bits = 0.0

        return completed

    def _assign_dl_airtime(self) -> Dict[int, float]:
        """Compute DL airtime share theta_i for clients with non-empty DL queues."""
        active_ids = [cid for cid, q in self.dl_queues.items() if q]
        if not active_ids:
            return {}

        if self.config.scheme in (Scheme.CLIENT, Scheme.CLIENT_CACHE, Scheme.CPH_EQ):
            return compute_equal_airtime(active_ids, max_dl_airtime=self.config.max_dl_airtime)

        # Buffer-aware airtime assignment (Section VI-B, Eq. 16) for CPH and BUFF.
        active_views = [self._build_client_state_view(cid) for cid in active_ids]
        return compute_airtime_assignment(
            active_client_states=active_views,
            b_min_s=self.config.b_min_s,
            rai_s=self.config.rai_s,
            max_dl_airtime=self.config.max_dl_airtime,
        )

    def _advance_downlink(
        self,
        t_start: float,
        t_end: float,
        airtime_shares: Dict[int, float],
    ) -> None:
        """Transmit chunks from AP DL queues in a work-conserving airtime-weighted manner."""
        dt = t_end - t_start
        if dt <= 0.0:
            return

        # Keep track of active clients with positive weight and non-empty queue.
        cur_time = t_start
        active_weights = {
            cid: w for cid, w in airtime_shares.items() if w > 0.0 and self.dl_queues[cid]
        }
        total_airtime_cap = self.config.max_dl_airtime

        while cur_time < t_end - 1e-12 and active_weights:
            weight_sum = sum(active_weights.values())
            if weight_sum <= 0.0:
                break

            # Work-conserving scaling: normalize weights to use full available DL airtime.
            norm_shares = {
                cid: total_airtime_cap * (w / weight_sum) for cid, w in active_weights.items()
            }
            rem_dt = t_end - cur_time

            # Find the earliest head-of-line queue completion time (or t_end).
            min_finish_dt = rem_dt
            for cid, share in norm_shares.items():
                dl_q = self.dl_queues[cid]
                rate_bps = self.clients[cid].capacity_bps * share
                if rate_bps <= 0.0 or not dl_q:
                    continue
                q_bits = sum(e.remaining_bits for e in dl_q)
                finish_dt = q_bits / rate_bps
                if finish_dt < min_finish_dt:
                    min_finish_dt = finish_dt

            step_dt = max(0.0, min_finish_dt)
            next_time = min(t_end, cur_time + step_dt)

            finished_clients: List[int] = []
            for cid, share in norm_shares.items():
                client = self.clients[cid]
                dl_q = self.dl_queues[cid]
                rate_bps = client.capacity_bps * share
                if rate_bps <= 0.0 or not dl_q:
                    finished_clients.append(cid)
                    continue

                budget_bits = rate_bps * step_dt
                chunk_t = cur_time
                while budget_bits > 0.0 and dl_q:
                    entry = dl_q[0]
                    tol = max(1e-6, 1e-9 * entry.assignment.actual_size_bits)
                    if entry.remaining_bits <= budget_bits + tol:
                        tx_t = entry.remaining_bits / rate_bps
                        chunk_t = min(next_time, chunk_t + tx_t)
                        budget_bits -= entry.remaining_bits
                        entry.remaining_bits = 0.0
                        dl_q.popleft()
                        client.on_chunk_received(entry.assignment, chunk_t)
                    else:
                        entry.remaining_bits -= budget_bits
                        budget_bits = 0.0
                if not dl_q:
                    finished_clients.append(cid)

            for cid in finished_clients:
                active_weights.pop(cid, None)

            if next_time <= cur_time + 1e-12:
                break
            cur_time = next_time

    def step_rai(self, t_start: float, t_end: float) -> None:
        """Execute one Resource Allocation Interval [t_start, t_end] causally.

        Advances backhaul and DL queues across every exact backhaul completion timestamp
        inside [t_start, t_end], so no chunk begins DL transmission before it finishes
        downloading from the backhaul.
        """
        # 1. Quality selection for pending requests (set N^1).
        #    Cached chunks enter client DL queues immediately at t_start.
        batch = self._pop_rai_batch()
        if batch:
            assignments = self._run_quality_selection(batch)
            self._dispatch_assignments(assignments)

        # 2. Event-driven sub-interval loop over backhaul completion times in [t_start, t_end].
        bh_rate_bps = self.config.backhaul_capacity_bps()
        cur_t = t_start
        while cur_t < t_end - 1e-12:
            if self.backhaul_queue and bh_rate_bps > 0.0:
                head = self.backhaul_queue[0]
                head_rem = head.remaining_bits
                head_tol = max(1e-6, 1e-9 * head.actual_size_bits)
                if head_rem <= head_tol:
                    # Head chunk is already complete (float rounding); flush it without advancing time.
                    self._advance_backhaul(cur_t, cur_t + max(1e-9, head_rem / bh_rate_bps + 1e-9))
                    continue
                next_bh_t = cur_t + head_rem / bh_rate_bps
                next_t = min(t_end, next_bh_t)
            else:
                next_t = t_end

            # Transmit only chunks already present in DL queues during [cur_t, next_t].
            if next_t > cur_t and any(bool(q) for q in self.dl_queues.values()):
                airtime = self._assign_dl_airtime()
                self._advance_downlink(cur_t, next_t, airtime)

            # Advance backhaul up to next_t; any chunk finishing at next_t enters DL queues now.
            if self.backhaul_queue and bh_rate_bps > 0.0 and next_t > cur_t:
                self._advance_backhaul(cur_t, next_t)

            if next_t <= cur_t + 1e-12:
                # Only possible if cur_t reached t_end within floating-point precision.
                break
            cur_t = next_t

        # 3. Advance all clients' playout clocks to t_end.
        for client in self.clients.values():
            client.advance_playout_to(t_end)
