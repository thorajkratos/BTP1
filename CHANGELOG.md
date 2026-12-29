# Layered EdgeDASH — Research & Implementation Changelog

This file tracks observed problems, diagnosed causes, proposed fixes, actual implementation changes, validation results, and remaining work. Append a dated entry for each future change; preserve previous results and distinguish hypotheses from verified findings.

## 2026-12-30 00:32:55 IST (UTC+05:30) — Initial retrospective audit

**Branch:** `layered-edgedash-rolling`  
**Scope:** Documentation only. This entry records earlier implementation and experiments; the timestamp is the time of documentation, not the original change time.

### 1. Problems, causes, fixes and status

| ID | Observed problem | Cause / diagnosis | Fix or proposed action | Status |
| --- | --- | --- | --- | --- |
| P01 | Low bitrate and low backhaul utilization in Figures 5, 6 and 9 | The previous scheduler blocked new batches until both links finished and until the next RAI boundary. At N=10, 20 Mbps, about 22.95 s of a 150-s run had no outstanding backhaul transfer despite queued requests (RAI-sampled indicator). | Use independent rolling backhaul and downlink calendars, carrying forward reservations and in-flight releases. Begin a new eligible batch when a link becomes available. | Implemented and tested |
| P02 | Cached enhancement layers waiting unnecessarily | Cached layers were constrained by the completion of unrelated backhaul transfers. | Start cached-layer delivery when its dependencies, object readiness and downlink reservations permit. | Implemented and tested |
| P03 | Quality utility differed from the mathematical formulation | The earlier code used cumulative actual segment-size ratios rather than nominal bitrate ratios for VBR content. | Use nominal bitrate ratios for logarithmic utility; use actual sizes for transfer time and traffic cost. | Implemented in rolling variant |
| P04 | Large quality jumps and high instability | The synthetic three-level common ladder is approximately 100, 1,225 and 15,000 Kbps. The final enhancement requires roughly 27.55 Mbit for a two-second segment before VBR variation. Coarse granularity is a suspected contributor to instability. | Evaluate a realistic SVC ladder and separately rerun all schemes with the same 19-quality ladder; retain the original three-level experiments. | Pending |
| P05 | Stalling remains slightly higher than original BUFF in the default scenario | Already committed enhancements can delay newly arriving urgent bases. Base scheduling is fixed before enhancement selection, so changing alpha does not influence enhancement rankings within that batch. | Investigate urgent base-layer scheduling and future-stall-aware admission without violating reservations or layer dependencies. | Next priority; proposed, not implemented |
| P06 | Quality instability is not explicitly controlled by the objective | The existing objective omits a quality-switching penalty. The three-level ladder and greedy choices may also contribute. | Analyze playback quality transitions, then evaluate whether a literature-supported switching term or a scheduling change is necessary. | Pending |
| P07 | Penalty weights are preliminary and waste is not separately evaluated | Weights are illustrative, and deterministic deadline-feasible enhancements predict zero late waste under the current assumptions. | Perform controlled sensitivity analysis with separate validation seeds; assess realized waste under uncertain delivery rates before claiming benefits. | Pending |
| P08 | Cache benefits and real-world generalizability are not fully established | The default experiment uses a large 100-GiB cache and synthetic prefix-derived layers with fixed rates and known sizes. | Sweep cache capacity, compare cache hit ratio and actual traffic, and validate against real SVC layer traces when available. | Pending |

### 2. Changes already implemented

- Previous integration: commit `9a8945b2435da08edef6e4afaac643d4fd2c119d` on `layered-edgedash`.
- Rolling correction: commit `5c06fcdc3fa6f6664806665143976034fde09bf9` on `layered-edgedash-rolling`.
- Added `edgedash/rolling.py` for independent rolling calendars, in-flight layer reuse and per-client base admission.
- Extended `extension/layered_buff_lru.py` for calendar offsets, layer readiness and nominal-bitrate utility in the rolling variant.
- Updated simulator, scheme configuration, plotting and experiment runner to expose the optional `--include-rolling` comparison.
- Added targeted rolling scheduler tests and preserved the original Layered BUFF scheme and its graphs for reproducibility.
- No algorithm or parameter changes were made in this documentation commit.

### 3. Experimental evidence (default scenario)

Same common synthetic three-quality ladder, 10 users, 10 videos, 20 Mbps backhaul, 150 s per run, 20 trials (seeds 42–61). No penalty-weight changes for the primary comparison.

| Metric | Original BUFF | Previous Layered BUFF | Rolling correction |
| --- | ---: | ---: | ---: |
| Average bitrate (Kbps) | 3,561 | 2,276 | 3,421 |
| Backhaul utilization | 98.44% | 71.79% | 99.64% |
| Cache-bit hit ratio | 24.06% | 27.07% | 32.90% |
| Stalling ratio | 0.795% | 0.613% | 0.809% |
| Instability | 0.522 | 0.753 | 0.512 |

Restarting at exact batch completion alone increased bitrate to approximately 2,680 Kbps and backhaul utilization to 81.78%. The full rolling correction improved mean bitrate by approximately 50.3% relative to previous Layered BUFF at this setting. The rolling scheme does not universally outperform original BUFF; differences in means are not by themselves a statistical significance claim.

Validation previously completed: 20 simulator tests and 600 randomized standalone scheduler tests passed. These tests establish tested invariants, not optimality or real-world performance.

Results: [previous comparison](extension/results/comparison_20runs/) and [rolling comparison](extension/results/rolling_20runs/).

### 4. Immediate next step

Investigate and validate base-layer priority across consecutive batches to reduce stalls. Preserve the existing objective unless a mathematical or empirical reason justifies a change. Compare against both previous variants with matched settings and record all outcomes, including regressions.

## Template for future entries

- **Date and time (IST):**
- **Observed problem / evidence:**
- **Suspected or verified cause:**
- **Proposed fix and mathematical justification (if applicable):**
- **Implemented changes and affected files:**
- **Commit / experiment settings:**
- **Before vs. after results and validation:**
- **Remaining issues / next action:**
- **Status:** Proposed / Implemented / Tested / Rejected
