"""DASH client with RBA, harmonic-mean throughput estimation, playout/stall, and QoE metrics."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Tuple

from .config import SimulationConfig
from .models import ChunkAssignment, ChunkRequest, Video


class DashClient:
    """Simulated DASH client station u_i."""

    def __init__(
        self,
        client_id: int,
        video: Video,
        capacity_bps: float,
        distance_m: float,
        config: SimulationConfig,
        session_start_s: float = 0.0,
    ) -> None:
        self.client_id = client_id
        self.video = video
        self.capacity_bps = float(capacity_bps)
        self.distance_m = float(distance_m)
        self.config = config
        self.session_start_s = float(session_start_s)

        # Playout buffer state
        self.buffer_s: float = 0.0
        self.started: bool = False
        self.startup_latency_s: Optional[float] = None
        self.stall_duration_s: float = 0.0
        self.stall_count: int = 0
        self._currently_stalled: bool = False
        self.last_playout_time_s: float = float(session_start_s)

        # Request scheduling state
        self.next_chunk_id: int = 0
        self.in_flight_count: int = 0
        self.downloaded_chunks: int = 0

        # Throughput estimator (harmonic mean over last 5 downloaded chunks) [30]
        self._throughput_history_bps: Deque[float] = deque(maxlen=config.harmonic_window)

        # Delivered chunk statistics
        self.delivered_bitrates_kbps: List[float] = []
        self.delivered_bits_total: float = 0.0
        self.delivered_bits_from_cache: float = 0.0
        self.delivered_duration_s: float = 0.0
        self.cache_hit_count: int = 0
        self.total_chunks_delivered: int = 0
        self.quality_overwrites: int = 0

        # Instability tracking (FESTIVE [13])
        self._instability_values: List[float] = []

    def estimate_throughput_bps(self) -> Optional[float]:
        """Compute harmonic mean of recently observed chunk throughputs."""
        if not self._throughput_history_bps:
            return None
        inv_sum = sum(1.0 / max(r, 1.0) for r in self._throughput_history_bps)
        if inv_sum <= 0.0:
            return None
        return len(self._throughput_history_bps) / inv_sum

    def select_quality(self) -> int:
        """Rate-Based Adaptation (RBA) [29]: highest bitrate smaller than estimated rate.

        Before enough chunks are downloaded to estimate throughput, picks quality 0.
        """
        est_bps = self.estimate_throughput_bps()
        if est_bps is None:
            return 0

        # Also follow Section VIII-A: while buffer is below startup threshold, pick lowest quality.
        if not self.started and self.downloaded_chunks < self.config.startup_buffer_chunks:
            return 0

        selected = 0
        for m in range(self.video.num_qualities):
            if self.video.bitrates_bps[m] <= est_bps:
                selected = m
            else:
                break
        return selected

    def generate_requests(self, current_time_s: float) -> List[ChunkRequest]:
        """Generate new chunk requests respecting initial-phase and steady-state rules."""
        requests: List[ChunkRequest] = []
        tau = self.video.chunk_duration_s

        while True:
            # Do not generate new requests if buffer + in-flight chunks would fill B_max.
            projected_buffer_s = self.buffer_s + self.in_flight_count * tau
            if (self.config.prefix_comparison and projected_buffer_s + tau > self.config.b_max_s + 1e-9) or projected_buffer_s >= self.config.b_max_s - 1e-9:
                break

            # Cap concurrent in-flight requests (max 3 in steady state; allow up to 2 at startup
            # so initial buffer fills quickly without starving other clients on the bottleneck).
            max_inflight = self.config.max_in_flight if self.started else min(self.config.max_in_flight, 2)
            if self.in_flight_count >= max_inflight:
                break

            quality = self.select_quality()
            req = ChunkRequest(
                client_id=self.client_id,
                video_id=self.video.video_id,
                chunk_id=self.next_chunk_id,
                requested_quality=quality,
                request_time=current_time_s,
            )
            self.next_chunk_id += 1
            self.in_flight_count += 1
            requests.append(req)

            # In steady state, avoid bursting multiple requests at the exact same instant
            # when buffer already has at least one chunk above startup; allow 1 request per RAI
            # unless buffer is empty or in initial startup phase.
            if self.started and self.buffer_s > 0.0:
                break

        return requests

    def advance_playout_to(self, target_time_s: float) -> None:
        """Advance client playout buffer and accumulate stall time up to target_time_s."""
        dt = target_time_s - self.last_playout_time_s
        if dt <= 0.0:
            return
        self.last_playout_time_s = target_time_s

        if not self.started:
            return

        if self.buffer_s >= dt:
            self.buffer_s -= dt
            self._currently_stalled = False
        else:
            stall_dt = dt - self.buffer_s
            self.buffer_s = 0.0
            if stall_dt > 1e-9:
                if not self._currently_stalled:
                    self.stall_count += 1
                    self._currently_stalled = True
                self.stall_duration_s += stall_dt

    def on_chunk_received(self, assignment: ChunkAssignment, receive_time_s: float) -> None:
        """Handle full arrival of a video chunk at the client."""
        # First drain playout buffer up to exact chunk arrival time.
        self.advance_playout_to(receive_time_s)

        self.in_flight_count = max(0, self.in_flight_count - 1)
        self.downloaded_chunks += 1
        self.total_chunks_delivered += 1

        # Throughput sample uses actual delivered chunk size and total download latency.
        elapsed_s = max(receive_time_s - assignment.request.request_time, 1e-4)
        sample_bps = assignment.actual_size_bits / elapsed_s
        self._throughput_history_bps.append(sample_bps)

        # Update buffer (clamped at B_max).
        self.buffer_s = min(self.config.b_max_s, self.buffer_s + assignment.duration_s)
        self._currently_stalled = False

        # Start playout once startup threshold is reached.
        if not self.started and self.downloaded_chunks >= self.config.startup_buffer_chunks:
            self.started = True
            self.startup_latency_s = receive_time_s - self.session_start_s
            self.last_playout_time_s = receive_time_s

        # Track quality and cache metrics.
        q_kbps = assignment.bitrate_bps / 1e3
        self.delivered_bitrates_kbps.append(q_kbps)
        self.delivered_bits_total += assignment.actual_size_bits
        self.delivered_duration_s += assignment.duration_s
        if assignment.from_cache:
            self.delivered_bits_from_cache += assignment.actual_size_bits
            self.cache_hit_count += 1
        if assignment.assigned_quality != assignment.request.requested_quality:
            self.quality_overwrites += 1

        # Record FESTIVE [13] rolling instability sample when at least 2 chunks delivered.
        instab = self.compute_current_instability()
        if instab is not None:
            self._instability_values.append(instab)

    def compute_current_instability(self) -> Optional[float]:
        """Compute FESTIVE [13] instability over the recent window of delivered chunks."""
        n = len(self.delivered_bitrates_kbps)
        if n < 2:
            return None
        w = min(self.config.instability_window, n - 1)
        num = 0.0
        den = 0.0
        for d in range(w):
            weight = w - d
            curr = self.delivered_bitrates_kbps[n - 1 - d]
            prev = self.delivered_bitrates_kbps[n - 2 - d]
            num += abs(curr - prev) * weight
            den += curr * weight
        if den <= 0.0:
            return 0.0
        return num / den

    def avg_bitrate_kbps(self) -> float:
        if not self.delivered_bitrates_kbps:
            return 0.0
        return sum(self.delivered_bitrates_kbps) / len(self.delivered_bitrates_kbps)

    def stalling_ratio(self, total_session_s: float) -> float:
        if total_session_s <= 0.0:
            return 0.0
        return self.stall_duration_s / total_session_s

    def cache_bit_hit_ratio(self) -> float:
        if self.delivered_bits_total <= 0.0:
            return 0.0
        return self.delivered_bits_from_cache / self.delivered_bits_total

    def instability(self) -> float:
        if not self._instability_values:
            return 0.0
        return sum(self._instability_values) / len(self._instability_values)
