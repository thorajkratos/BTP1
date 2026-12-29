"""EdgeDASH quality assignment (CPH, BUFF), utility, expected buffer, and airtime algorithms."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from .cache import LRUCache
from .config import SimulationConfig
from .models import ChunkAssignment, ChunkKey, ChunkRequest, ContentKey, VideoCatalog


@dataclass
class ClientStateView:
    """Snapshot of a client's state as known to the WiFi AP (via SAND messages)."""

    client_id: int
    buffer_s: float              # B_i (from SAND ClientQoS)
    capacity_bps: float          # C_i (PHY/effective DL rate)
    dl_queue_bits: float         # D_i (bits in AP DL queue for this client)
    dl_queue_duration_s: float   # tau_D (video duration in AP DL queue)
    dl_queue_avg_bitrate_bps: float  # b_bar_i (average bitrate of chunks in DL queue)


def estimate_expected_buffer_s(
    buffer_s: float,
    capacity_bps: float,
    dl_queue_bits: float,
    dl_queue_duration_s: float,
    chunk_avg_size_bits: float,
    from_cache: bool,
    backhaul_capacity_bps: float,
    backhaul_backlog_bits: float,
    airtime_share: float,
) -> float:
    """Estimate expected buffer level B_hat_i using Cases I-IV (Section VII, Fig. 4).

    Case I   (backhaul, empty DL queue):    B_hat = B_i - (T_b + T_dl)
    Case II  (backhaul, non-empty DL queue): B_hat = B_i - max(D_i/(C_i*theta_i), T_b) - T_dl + tau_D
    Case III (cache, empty DL queue):       B_hat = B_i - T_dl
    Case IV  (cache, non-empty DL queue):   B_hat = B_i - D_i/(C_i*theta_i) - T_dl + tau_D
    """
    eff_rate = capacity_bps * airtime_share
    if eff_rate <= 0.0:
        return -math.inf

    t_dl = chunk_avg_size_bits / eff_rate

    if from_cache:
        if dl_queue_bits <= 0.0:
            # Case III
            return buffer_s - t_dl
        # Case IV
        t_queue = dl_queue_bits / eff_rate
        return buffer_s - t_queue - t_dl + dl_queue_duration_s

    # Backhaul delivery
    if backhaul_capacity_bps <= 0.0:
        return -math.inf
    t_b = (backhaul_backlog_bits + chunk_avg_size_bits) / backhaul_capacity_bps

    if dl_queue_bits <= 0.0:
        # Case I
        return buffer_s - (t_b + t_dl)
    # Case II
    t_queue = dl_queue_bits / eff_rate
    return buffer_s - max(t_queue, t_b) - t_dl + dl_queue_duration_s


def compute_utility(
    bitrate_kbps: float,
    expected_buffer_s: float,
    from_cache: bool,
    b_min_s: float,
    b_max_s: float,
    mu_c: float,
    smooth_u2: bool = True,
) -> float:
    """Compute user utility U_i from Eqs. (1)-(4), Section V-B.

    U_1 = log(q_{j,m_hat}) * (mu_c * phi_i + (1 - phi_i)) + log(min(B_hat_i, B_max))  if B_hat_i >= B_min
    U_2 = log(B_hat_i) * (mu_c * phi_i + (1 - phi_i))                                 if 0 < B_hat_i < B_min
    U_3 = B_hat_i                                                                     otherwise
    """
    cache_weight = mu_c if from_cache else 1.0

    if expected_buffer_s >= b_min_s:
        buf_term = math.log(min(expected_buffer_s, b_max_s))
        return math.log(max(bitrate_kbps, 1e-9)) * cache_weight + buf_term

    if expected_buffer_s > 0.0:
        if smooth_u2:
            return math.log1p(expected_buffer_s) * cache_weight
        return math.log(expected_buffer_s) * cache_weight

    return expected_buffer_s


def compute_buff_utility(bitrate_kbps: float, from_cache: bool, mu_c: float) -> float:
    """Compute BUFF objective log(q_{j,m_hat}) * (mu_c * phi_i + (1 - phi_i)) (Section VII)."""
    cache_weight = mu_c if from_cache else 1.0
    return math.log(max(bitrate_kbps, 1e-9)) * cache_weight


def tolerated_quality_range(requested_quality: int, num_qualities: int, delta_e: int) -> range:
    """Return tolerated quality indices M_i = {m_hat in Q_j : |m_hat - m| <= Delta E}."""
    low = max(0, requested_quality - delta_e)
    high = min(num_qualities - 1, requested_quality + delta_e)
    return range(low, high + 1)


@dataclass(frozen=True)
class CPHConfig:
    """A partial or complete configuration in CPH."""

    utility: float
    cost: float
    choices: Tuple[Tuple[int, ChunkKey], ...]  # ((client_idx, (j, k, m)), ...)
    chunks_in_config: FrozenSet[ChunkKey]      # Distinct chunks selected (for cost sharing)


def pareto_minimize(
    configs: Sequence[CPHConfig],
    max_configs: Optional[int] = None,
) -> List[CPHConfig]:
    """Keep only Pareto-optimal configurations (non-dominated in utility max, cost min).

    If max_configs (L) is specified and exceeded, retains the L configurations with
    the highest utility, as described in Section VI-A.
    """
    if not configs:
        return []

    # Sort by cost ascending, utility descending.
    sorted_cfgs = sorted(configs, key=lambda c: (c.cost, -c.utility))
    frontier: List[CPHConfig] = []
    best_utility = -math.inf
    for cfg in sorted_cfgs:
        if cfg.utility > best_utility + 1e-12:
            frontier.append(cfg)
            best_utility = cfg.utility

    if max_configs is not None and len(frontier) > max_configs:
        # Retain top L configurations with highest utility (they are at the end of frontier).
        frontier = frontier[-max_configs:]

    return frontier


def solve_cph_groups(
    groups: Sequence[Tuple[ContentKey, Sequence[Tuple[float, float, ChunkKey]]]],
    capacity: float,
    max_configs: Optional[int] = None,
    same_content_cap: int = 512,
) -> Optional[Tuple[float, float, List[ChunkKey]]]:
    """Generic modified CPH solver (Algorithm 1 & Fig. 3(b)).

    Args:
        groups: List of (content_key, items) where each item is (utility, cost, chunk_key).
                Groups sharing the same content_key are merged first WITHOUT Pareto elimination.
        capacity: Maximum resource capacity (e.g., available backhaul bitrate).
        max_configs: Optional parameter L to limit Pareto frontier size after merging.
        same_content_cap: Safety cap on intermediate states within a single same-content group
                          to keep runtime bounded for very large N and V=1.

    Returns:
        (best_utility, best_cost, list_of_chunk_keys_aligned_with_groups) or None if infeasible.
    """
    if not groups:
        return None

    # Partition group indices by content_key (j, k).
    content_buckets: Dict[ContentKey, List[int]] = defaultdict(list)
    for idx, (content_key, _) in enumerate(groups):
        content_buckets[content_key].append(idx)

    # Step 1: Merge groups sharing the same content WITHOUT Pareto elimination (Fig. 3(b)).
    bucket_frontiers: List[List[CPHConfig]] = []
    for content_key, indices in content_buckets.items():
        first_idx = indices[0]
        partial: List[CPHConfig] = []
        for u, cost, ckey in groups[first_idx][1]:
            if cost <= capacity + 1e-9:
                partial.append(
                    CPHConfig(
                        utility=u,
                        cost=cost,
                        choices=((first_idx, ckey),),
                        chunks_in_config=frozenset((ckey,)),
                    )
                )
        if not partial:
            return None

        for g_idx in indices[1:]:
            items = groups[g_idx][1]
            # Exact lossless deduplication: among configs with identical selected-chunk set
            # and cost, only the maximum-utility one can ever be part of an optimal solution.
            best_by_state: Dict[Tuple[FrozenSet[ChunkKey], float], CPHConfig] = {}
            for p in partial:
                for u, cost, ckey in items:
                    if ckey in p.chunks_in_config:
                        new_cost = p.cost
                        new_chunks = p.chunks_in_config
                    else:
                        new_cost = p.cost + cost
                        new_chunks = p.chunks_in_config | {ckey}
                    if new_cost > capacity + 1e-9:
                        continue
                    new_u = p.utility + u
                    state_key = (new_chunks, round(new_cost, 6))
                    existing = best_by_state.get(state_key)
                    if existing is None or new_u > existing.utility:
                        best_by_state[state_key] = CPHConfig(
                            utility=new_u,
                            cost=new_cost,
                            choices=p.choices + ((g_idx, ckey),),
                            chunks_in_config=new_chunks,
                        )
            partial = list(best_by_state.values())
            if not partial:
                return None
            if same_content_cap is not None and len(partial) > same_content_cap:
                partial.sort(key=lambda c: c.utility, reverse=True)
                partial = partial[:same_content_cap]

        # After all clients for this content are merged, apply Pareto minimization.
        frontier = pareto_minimize(partial, max_configs=max_configs)
        if not frontier:
            return None
        bucket_frontiers.append(frontier)

    # Step 2: Merge distinct-content Pareto frontiers with Pareto minimization at each step.
    g_ps = bucket_frontiers[0]
    for next_frontier in bucket_frontiers[1:]:
        merged: List[CPHConfig] = []
        for p in g_ps:
            for item in next_frontier:
                new_cost = p.cost + item.cost
                if new_cost > capacity + 1e-9:
                    continue
                merged.append(
                    CPHConfig(
                        utility=p.utility + item.utility,
                        cost=new_cost,
                        choices=p.choices + item.choices,
                        chunks_in_config=p.chunks_in_config | item.chunks_in_config,
                    )
                )
        g_ps = pareto_minimize(merged, max_configs=max_configs)
        if not g_ps:
            return None

    best = max(g_ps, key=lambda c: (c.utility, -c.cost))
    ordered_keys: List[Optional[ChunkKey]] = [None] * len(groups)
    for g_idx, ckey in best.choices:
        ordered_keys[g_idx] = ckey
    return best.utility, best.cost, [k for k in ordered_keys if k is not None]


def _make_assignment(
    req: ChunkRequest,
    quality: int,
    from_cache: bool,
    catalog: VideoCatalog,
) -> ChunkAssignment:
    video = catalog.get_video(req.video_id)
    return ChunkAssignment(
        request=req,
        assigned_quality=quality,
        from_cache=from_cache,
        bitrate_bps=video.bitrate_bps(quality),
        avg_size_bits=video.avg_size_bits(quality),
        actual_size_bits=video.actual_size_bits(req.chunk_id, quality),
        duration_s=video.chunk_duration_s,
    )


def _fallback_assignments(
    requests: Sequence[ChunkRequest],
    cache: Optional[LRUCache],
    catalog: VideoCatalog,
    check_cache: bool,
) -> List[ChunkAssignment]:
    assignments: List[ChunkAssignment] = []
    for req in requests:
        in_cache = bool(check_cache and cache is not None and cache.contains(req.chunk_key))
        assignments.append(_make_assignment(req, req.requested_quality, in_cache, catalog))
    return assignments


def cph_quality_assignment(
    requests: Sequence[ChunkRequest],
    client_states: Dict[int, ClientStateView],
    num_total_clients: int,
    available_backhaul_bps: float,
    backhaul_backlog_bits: float,
    in_flight_backhaul_keys: FrozenSet[ChunkKey],
    cache: LRUCache,
    catalog: VideoCatalog,
    config: SimulationConfig,
    in_flight_wait_bits: Optional[Dict[ChunkKey, float]] = None,
) -> List[ChunkAssignment]:
    """Algorithm 1: CPH-based quality assignment with cache awareness and content sharing."""
    if not requests:
        return []

    equal_airtime = config.max_dl_airtime / max(1, num_total_clients)
    bh_cap_bps = max(0.0, available_backhaul_bps)
    total_bh_bps = config.backhaul_capacity_bps()

    groups: List[Tuple[ContentKey, List[Tuple[float, float, ChunkKey]]]] = []
    for req in requests:
        state = client_states[req.client_id]
        video = catalog.get_video(req.video_id)
        m_range = tolerated_quality_range(req.requested_quality, video.num_qualities, config.delta_e)

        items: List[Tuple[float, float, ChunkKey]] = []
        fallback_items: List[Tuple[float, float, ChunkKey]] = []
        for m in m_range:
            ckey: ChunkKey = (req.video_id, req.chunk_id, m)
            in_cache = cache.contains(ckey)
            already_fetching = (not in_cache) and (ckey in in_flight_backhaul_keys)
            # Cost omega_{j,m}: 0 if cached (or already being fetched in backhaul), else q_{j,m}
            cost_bps = 0.0 if (in_cache or already_fetching) else video.bitrate_bps(m)

            if already_fetching:
                # Account for remaining bytes ahead of & including this chunk in the FIFO queue.
                eff_backlog = (
                    max(0.0, in_flight_wait_bits[ckey] - video.avg_size_bits(m))
                    if (in_flight_wait_bits is not None and ckey in in_flight_wait_bits)
                    else 0.0
                )
            else:
                eff_backlog = backhaul_backlog_bits

            b_hat = estimate_expected_buffer_s(
                buffer_s=state.buffer_s,
                capacity_bps=state.capacity_bps,
                dl_queue_bits=state.dl_queue_bits,
                dl_queue_duration_s=state.dl_queue_duration_s,
                chunk_avg_size_bits=video.avg_size_bits(m),
                from_cache=in_cache,
                backhaul_capacity_bps=total_bh_bps,
                backhaul_backlog_bits=eff_backlog,
                airtime_share=equal_airtime,
            )

            util = compute_utility(
                bitrate_kbps=video.bitrate_kbps(m),
                expected_buffer_s=b_hat,
                from_cache=in_cache,
                b_min_s=config.b_min_s,
                b_max_s=config.b_max_s,
                mu_c=config.mu_c,
                smooth_u2=config.smooth_u2,
            )
            entry = (util, cost_bps, ckey)
            fallback_items.append(entry)
            if config.phi_min_buffer_s is None or b_hat >= config.phi_min_buffer_s:
                items.append(entry)

        groups.append((req.content_key, items if items else fallback_items))

    solution = solve_cph_groups(
        groups=groups,
        capacity=bh_cap_bps,
        max_configs=config.cph_max_configs,
    )

    if solution is None:
        # Section VIII-A: if no feasible solution exists, AP delivers requested qualities.
        return _fallback_assignments(requests, cache, catalog, check_cache=True)

    _, _, chosen_keys = solution
    return [
        _make_assignment(req, ckey[2], cache.contains(ckey), catalog)
        for req, ckey in zip(requests, chosen_keys)
    ]


def buff_quality_assignment(
    requests: Sequence[ChunkRequest],
    client_states: Dict[int, ClientStateView],
    num_total_clients: int,
    available_backhaul_bps: float,
    backhaul_backlog_bits: float,
    in_flight_backhaul_keys: FrozenSet[ChunkKey],
    cache: LRUCache,
    catalog: VideoCatalog,
    config: SimulationConfig,
    in_flight_wait_bits: Optional[Dict[ChunkKey, float]] = None,
) -> List[ChunkAssignment]:
    """Algorithm 2: BUFF greedy quality assignment for avoiding buffer stalls (Section VII)."""
    if not requests:
        return []

    equal_airtime = config.max_dl_airtime / max(1, num_total_clients)
    remaining_bh_bps = max(0.0, available_backhaul_bps)
    total_bh_bps = config.backhaul_capacity_bps()

    # Build candidate set U: dict[(req_idx, quality)] -> (utility, cost_bps, chunk_key)
    candidates: Dict[Tuple[int, int], Tuple[float, float, ChunkKey]] = {}
    for idx, req in enumerate(requests):
        state = client_states[req.client_id]
        video = catalog.get_video(req.video_id)
        m_range = tolerated_quality_range(req.requested_quality, video.num_qualities, config.delta_e)
        min_m = m_range.start

        viable: List[Tuple[int, float, float, ChunkKey]] = []
        min_entry: Optional[Tuple[int, float, float, ChunkKey]] = None

        for m in m_range:
            ckey: ChunkKey = (req.video_id, req.chunk_id, m)
            in_cache = cache.contains(ckey)
            already_fetching = (not in_cache) and (ckey in in_flight_backhaul_keys)
            cost_bps = 0.0 if (in_cache or already_fetching) else video.bitrate_bps(m)

            if already_fetching:
                eff_backlog = (
                    max(0.0, in_flight_wait_bits[ckey] - video.avg_size_bits(m))
                    if (in_flight_wait_bits is not None and ckey in in_flight_wait_bits)
                    else 0.0
                )
            else:
                eff_backlog = backhaul_backlog_bits

            b_hat = estimate_expected_buffer_s(
                buffer_s=state.buffer_s,
                capacity_bps=state.capacity_bps,
                dl_queue_bits=state.dl_queue_bits,
                dl_queue_duration_s=state.dl_queue_duration_s,
                chunk_avg_size_bits=video.avg_size_bits(m),
                from_cache=in_cache,
                backhaul_capacity_bps=total_bh_bps,
                backhaul_backlog_bits=eff_backlog,
                airtime_share=equal_airtime,
            )

            util = compute_buff_utility(
                bitrate_kbps=video.bitrate_kbps(m),
                from_cache=in_cache,
                mu_c=config.mu_c,
            )
            entry = (m, util, cost_bps, ckey)
            if m == min_m:
                min_entry = entry
            if b_hat >= 0.0:
                viable.append(entry)

        # Keep stall-free candidates; if none exist, keep minimum tolerated quality level.
        selected_entries = viable if viable else ([min_entry] if min_entry is not None else [])
        for m, util, cost_bps, ckey in selected_entries:
            if cost_bps <= remaining_bh_bps + 1e-9:
                candidates[(idx, m)] = (util, cost_bps, ckey)

    assigned: Dict[int, ChunkAssignment] = {}
    unassigned = set(range(len(requests)))

    # Greedy assignment loop (Algorithm 2, Lines 7-14).
    # Continue while unassigned clients have feasible candidates (including zero-cost cache hits).
    while unassigned and candidates:
        best_pair: Optional[Tuple[int, int]] = None
        best_util = -math.inf
        best_cost = math.inf
        best_ckey: Optional[ChunkKey] = None

        for pair, (util, cost_bps, ckey) in candidates.items():
            if util > best_util + 1e-12 or (abs(util - best_util) <= 1e-12 and cost_bps < best_cost):
                best_pair = pair
                best_util = util
                best_cost = cost_bps
                best_ckey = ckey

        if best_pair is None or best_ckey is None:
            break

        idx_star, m_star = best_pair
        req_star = requests[idx_star]
        assigned[idx_star] = _make_assignment(
            req_star,
            m_star,
            cache.contains(best_ckey),
            catalog,
        )
        unassigned.remove(idx_star)

        # Decrease available backhaul capacity (Line 12).
        remaining_bh_bps = max(0.0, remaining_bh_bps - best_cost)

        # Remove all candidates for assigned client idx_star (Line 10),
        # set cost of remaining requests for exact chunk best_ckey to 0 (Line 11),
        # and prune infeasible settings with cost > remaining_bh_bps (Line 13).
        new_candidates: Dict[Tuple[int, int], Tuple[float, float, ChunkKey]] = {}
        for (i, m), (util, cost_bps, ckey) in candidates.items():
            if i == idx_star:
                continue
            if ckey == best_ckey:
                cost_bps = 0.0
            if cost_bps <= remaining_bh_bps + 1e-9:
                new_candidates[(i, m)] = (util, cost_bps, ckey)
        candidates = new_candidates

    # Any client left unassigned falls back to its requested quality (Section VIII-A).
    result: List[ChunkAssignment] = []
    for idx, req in enumerate(requests):
        if idx in assigned:
            result.append(assigned[idx])
        else:
            in_cache = cache.contains(req.chunk_key)
            result.append(_make_assignment(req, req.requested_quality, in_cache, catalog))
    return result


def compute_equal_airtime(
    active_client_ids: Sequence[int],
    max_dl_airtime: float = 1.0,
) -> Dict[int, float]:
    """Allocate DL airtime equally among clients with non-empty DL queues."""
    if not active_client_ids:
        return {}
    share = max_dl_airtime / len(active_client_ids)
    return {cid: share for cid in active_client_ids}


def compute_airtime_assignment(
    active_client_states: Sequence[ClientStateView],
    b_min_s: float,
    rai_s: float,
    max_dl_airtime: float = 1.0,
) -> Dict[int, float]:
    """Buffer-aware DL airtime assignment from Section VI-B, Eq. (16).

    theta_i = min(D_i, (B_min - B_i) * b_bar_i) / (C_i * T_ap)
    """
    if not active_client_states:
        return {}

    risky_req: Dict[int, float] = {}
    non_risky: List[int] = []
    max_needed: Dict[int, float] = {}

    for st in active_client_states:
        if st.dl_queue_bits <= 0.0 or st.capacity_bps <= 0.0 or rai_s <= 0.0:
            continue
        denom = st.capacity_bps * rai_s
        max_needed[st.client_id] = st.dl_queue_bits / denom
        deficit_bits = (b_min_s - st.buffer_s) * st.dl_queue_avg_bitrate_bps
        if deficit_bits > 0.0:
            theta_i = min(st.dl_queue_bits, deficit_bits) / denom
            if theta_i > 0.0:
                risky_req[st.client_id] = theta_i
                continue
        non_risky.append(st.client_id)

    total_risky = sum(risky_req.values())
    allocation: Dict[int, float] = {st.client_id: 0.0 for st in active_client_states}

    if total_risky > max_dl_airtime and total_risky > 0.0:
        for cid, req in risky_req.items():
            allocation[cid] = max_dl_airtime * (req / total_risky)
        return allocation

    # Risky clients receive their required airtime first.
    for cid, req in risky_req.items():
        allocation[cid] = req

    remaining = max(0.0, max_dl_airtime - total_risky)
    if remaining <= 0.0:
        return allocation

    if non_risky:
        share = remaining / len(non_risky)
        for cid in non_risky:
            allocation[cid] = share
    else:
        # All active clients are risky: distribute remaining airtime equally among those
        # that still have undelivered data in their DL queue to avoid wasting AP capacity.
        extra_candidates = [
            cid for cid in risky_req if max_needed.get(cid, 0.0) > allocation[cid] + 1e-12
        ]
        if extra_candidates:
            share = remaining / len(extra_candidates)
            for cid in extra_candidates:
                allocation[cid] += share

    return allocation
