"""Data models for videos, chunks, requests, and Zipf content catalog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .config import SimulationConfig

ChunkKey = Tuple[int, int, int]      # (video_id j, chunk_id k, quality_id m)
ContentKey = Tuple[int, int]         # (video_id j, chunk_id k)


@dataclass(frozen=True)
class ChunkRequest:
    """Client request r_i = v_{j, k, m} arriving at the AP."""

    client_id: int
    video_id: int
    chunk_id: int
    requested_quality: int
    request_time: float

    @property
    def chunk_key(self) -> ChunkKey:
        return (self.video_id, self.chunk_id, self.requested_quality)

    @property
    def content_key(self) -> ContentKey:
        return (self.video_id, self.chunk_id)


@dataclass(frozen=True)
class ChunkAssignment:
    """AP delivery decision r_hat_i = v_{j, k, m_hat} for a client request."""

    request: ChunkRequest
    assigned_quality: int
    from_cache: bool       # phi_i: True if served from cache, False if from backhaul
    bitrate_bps: float     # q_{j, m_hat} in bps
    avg_size_bits: float   # s_{j, m_hat} = q_{j, m_hat} * tau_j (known to AP)
    actual_size_bits: float  # s_{j, k, m_hat} (actual VBR chunk size)
    duration_s: float      # tau_j

    @property
    def assigned_key(self) -> ChunkKey:
        return (self.request.video_id, self.request.chunk_id, self.assigned_quality)


class Video:
    """Represents a DASH video v_j with Q_j quality levels and VBR chunk sizes."""

    def __init__(
        self,
        video_id: int,
        bitrates_kbps: np.ndarray,
        chunk_duration_s: float,
        num_chunks: int,
        vbr_std_fraction: float,
        rng: np.random.Generator,
    ) -> None:
        self.video_id = video_id
        self.bitrates_kbps = np.asarray(bitrates_kbps, dtype=float)
        self.bitrates_bps = self.bitrates_kbps * 1e3
        self.chunk_duration_s = float(chunk_duration_s)
        self.num_chunks = int(num_chunks)
        self.num_qualities = len(self.bitrates_kbps)

        # Average chunk size s_{j, m} = q_{j, m} * tau_j (bits) — known to AP via MPD.
        self.avg_chunk_sizes_bits = self.bitrates_bps * self.chunk_duration_s

        # Actual VBR chunk sizes s_{j, k, m} (bits) — NOT known to AP.
        # Share the same scene-complexity factor per chunk across qualities with small
        # per-quality jitter so encoding reflects realistic VBR scenes.
        if vbr_std_fraction > 0.0:
            scene_factor = np.clip(
                rng.normal(1.0, vbr_std_fraction, size=(self.num_chunks, 1)),
                0.55,
                1.65,
            )
            quality_jitter = np.clip(
                rng.normal(1.0, vbr_std_fraction * 0.25, size=(self.num_chunks, self.num_qualities)),
                0.85,
                1.15,
            )
            factors = np.clip(scene_factor * quality_jitter, 0.50, 1.80)
        else:
            factors = np.ones((self.num_chunks, self.num_qualities), dtype=float)

        self.actual_chunk_sizes_bits = self.avg_chunk_sizes_bits[np.newaxis, :] * factors

    def avg_size_bits(self, quality: int) -> float:
        return float(self.avg_chunk_sizes_bits[quality])

    def actual_size_bits(self, chunk_id: int, quality: int) -> float:
        idx = chunk_id % self.num_chunks
        return float(self.actual_chunk_sizes_bits[idx, quality])

    def bitrate_bps(self, quality: int) -> float:
        return float(self.bitrates_bps[quality])

    def bitrate_kbps(self, quality: int) -> float:
        return float(self.bitrates_kbps[quality])


class VideoCatalog:
    """Catalog of V videos with Zipf popularity distribution (lazy deterministic loading)."""

    def __init__(self, config: SimulationConfig, rng: np.random.Generator) -> None:
        self.config = config
        if config.quality_bitrates_kbps is not None:
            self._bitrates_kbps = np.asarray(config.quality_bitrates_kbps, dtype=float)
        else:
            # Synthetic trace: Q=19 logarithmically spaced qualities in [100, 15000] Kbps.
            self._bitrates_kbps = np.geomspace(
                config.min_bitrate_kbps,
                config.max_bitrate_kbps,
                num=config.num_quality_levels,
            )

        self._num_chunks = max(1, int(np.ceil(config.video_duration_s / config.chunk_duration_s)))
        self._base_seed = int(rng.integers(0, 2**31 - 1))
        self._videos: dict[int, Video] = {}

        # Zipf popularity distribution P(rank r) ~ r^{-alpha}, r = 1..V.
        ranks = np.arange(1, config.num_videos + 1, dtype=float)
        weights = ranks ** (-config.zipf_exponent)
        self.popularity = weights / weights.sum()

    def get_video(self, video_id: int) -> Video:
        video = self._videos.get(video_id)
        if video is None:
            v_rng = np.random.default_rng(self._base_seed + video_id * 1000003)
            video = Video(
                video_id=video_id,
                bitrates_kbps=self._bitrates_kbps,
                chunk_duration_s=self.config.chunk_duration_s,
                num_chunks=self._num_chunks,
                vbr_std_fraction=self.config.vbr_std_fraction,
                rng=v_rng,
            )
            if self.config.prefix_comparison:
                # Common cumulative prefix sizes; enforce positive enhancement sizes.
                a = video.actual_chunk_sizes_bits
                for k in range(1, video.num_qualities):
                    a[:, k] = np.maximum(a[:, k], a[:, k-1] + 1.0)
            self._videos[video_id] = video
        return video

    def sample_video_id(self, rng: np.random.Generator) -> int:
        return int(rng.choice(self.config.num_videos, p=self.popularity))

    def get_avg_size_bits(self, video_id: int, quality: int) -> float:
        return self.get_video(video_id).avg_size_bits(quality)

    def get_actual_size_bits(self, video_id: int, chunk_id: int, quality: int) -> float:
        return self.get_video(video_id).actual_size_bits(chunk_id, quality)

    def get_bitrate_bps(self, video_id: int, quality: int) -> float:
        return self.get_video(video_id).bitrate_bps(quality)

    def get_bitrate_kbps(self, video_id: int, quality: int) -> float:
        return self.get_video(video_id).bitrate_kbps(quality)
