# Cache-aware and deadline-aware layered video streaming

This is Version 1 of the Group-Based Layered BUFF extension to EdgeDASH. The original EdgeDASH simulator remains unchanged and is the baseline for future comparative experiments.

## Files

- `layered_buff_lru.py`: deterministic layer scheduler and persistent, variable-size LRU cache. Includes self-tests.
- `validate_group_layered_buff.py`: independent schedule replay, brute-force feasible-subset checks, greedy selection audit and restricted exhaustive comparisons.
- `examples/five_users.json` and `verify_example.py`: reproduce the five-user worked example in the presentation.
- `results/`: reproducible synthetic validation output; no real-network measurements.
- `docs/EdgeDASH_BTP_Presentation.tex` and `.pdf`: current research presentation with system model, mathematical formulation, references, formal pseudocode, example and preliminary validation.

## Run

Python 3.10 or later; no third-party dependencies for this extension.

From the repository root:

```bash
python extension/layered_buff_lru.py --self-test
python extension/validate_group_layered_buff.py
python extension/verify_example.py
python extension/layered_buff_lru.py --capacity 5 --batches 4
```

The example produces selected layer indices `[1, 1, 0, 1, 2]`, 0 s of stalling, 8 Mbit of origin traffic and an objective of approximately 2.0849. Indices 0, 1, 2 are the three quality levels (base, first enhancement, second enhancement). Cache hits for this single batch are preloaded in the input; the persistent LRU simulation starts empty.

## Algorithm

1. Group identical video segments by content identity.
2. Schedule mandatory base layers first; missing bases use earliest group deadline, ready bases use EDF on the wireless link.
3. For each enhancement index, evaluate eligible users in each group using current backhaul and wireless availability.
4. Apply Moore–Hodgson to find a maximum-cardinality on-time local subset. Calculate its incremental objective gain (including the one-time shared fetch cost).
5. Commit the best positive candidate, update both calendars and reevaluate remaining groups.
6. Update persistent cache using LRU; selected cached and fetched objects use a separate temporary serving queue.

The local Moore–Hodgson result is optimal under its fixed common-start, equal-incremental-utility assumptions. The overall scheduler is a heuristic, not globally optimal.

## Scope and remaining work

This is a standalone synthetic prototype, not yet integrated into `edgedash/simulator.py`. It assumes exact layer sizes, constant rates, independent serial backhaul/downlink calendars, one request per user in a batch, no overlapping batches, and sufficient temporary staging capacity. It does not yet model continuous playback, buffer-capacity admission, explicit maximum requested quality, variable rates or measured wastage. The deterministic model predicts zero wastage; the research objective retains that term for later experiments. The uncapped prototype reproduces the presentation example without exceeding its targets.

Next: integrate the extension with the original simulator, compare all baseline schemes under matched conditions, and calibrate the penalty weights. See the presentation for references, equations and the complexity derivation.

## Integrated simulator comparison

The standalone validated scheduler is now also available as `LAYERED-BUFF`
inside the existing EdgeDASH simulator. No change to the original `main`
branch is required.

From the repository root (Python 3.10+):

```bash
python -m pip install numpy scipy matplotlib
python -m unittest discover -s tests -v
python extension/layered_buff_lru.py --self-test
python run_experiments.py --include-layered --fig 5 6 9 --runs 3 --duration 60 --outdir results_layered_smoke
python run_experiments.py --include-layered --fig 5 6 9 --runs 20 --duration 150 --outdir results_layered
```

The CLI generates PNG plots, JSON metric summaries (means, standard deviations,
95% confidence intervals), and run_config.json. The original CLI without
`--include-layered` still runs the five original schemes, with the original
19-level ladder and defaults.

### Comparison assumptions

- Same seeded catalog, user arrivals, channel capacities, video popularity,
  playback timing and cache byte budget across all six schemes; independent
  cache state per run. The default comparison uses three cumulative qualities
  (one base and two enhancement layers); use `--quality-levels 19` for a
  separate 19-level comparison. All schemes receive the same monotonic VBR
  cumulative sizes and conservative buffer-reservation request rule.
- These are synthetic scalable layers obtained by subtracting adjacent
  cumulative representation sizes; they are not actual SVC encodes. The
  layered scheduler knows the exact object sizes (assumed metadata), while
  baseline quality selection uses average sizes as in the existing simulator.
- Layered BUFF processes one FIFO segment per client per batch, with a shared
  serial backhaul and a shared serial Wi-Fi calendar. Both may overlap.
  A batch starts only at an RAI boundary when the previous batch has completed.
  This conservative scheduling can introduce idle time and affect performance.
- Missing objects are fetched once per group per batch; cached layer objects
  are pinned in temporary serving storage for that batch. Persistent cache
  insertion and LRU eviction occur at fetch completion. `--cache-gb` varies
  the cache byte budget in GiB; default 100 GiB. The base layer is mandatory;
  enhancements must complete before the segment playback deadline.
- The prototype assumes constant rates, known sizes and negligible decode cost.
  No late enhancement is deliberately scheduled, so a separate realized
  waste penalty is not evaluated. The current scheduler uses fixed base
  decisions, then greedy positive quality gain less traffic cost; it is not
  a global optimizer. Penalty defaults alpha=2.66 and lambda_b=0.05 per Mbit
  are configurable with `--layered-alpha` and `--layered-lambda-b`.
- The reported average bitrate, cache-bit hit ratio, stalling, startup latency,
  instability, backhaul utilization and overwritten request quality use the
  original simulator's metric conventions. Upgrades update the existing
  segment record, not its playout duration. A base delivered before the
  simulation end is counted at the highest layer actually received.
- These are new controlled simulations, not digitized published curves or
  independent reproductions of exact paper values. A different quality ladder
  makes old results unsuitable for direct overlay. Do not claim improvement
  without inspecting the results and their uncertainty.

### Experiment outputs

Figures 5, 6, and 9 sweep user count, backhaul capacity, and catalog size,
respectively. The saved JSON has all seven metrics. Figure 7 (cache weight)
and Figure 8 (quality tolerance) are original-scheme studies and remain
available without the layered flag.

## Experimental correction: rolling calendars

The original Layered BUFF implementation waited until both calendars finished
and then until the next RAI, even if one link was idle and requests were queued.
At N=10, BH=20 Mbps, 20 seeds 42–61 and 150 s, a sampled audit found
111.7 seconds with an outstanding batch and queued requests, including
22.95 seconds with no outstanding backhaul transfer. The latter is a
RAI-sampled indicator, not an exact busy-time integral.

An experimental scheme, LAYERED-ROLLING, is available on this branch. It
appends a new batch to the independently reserved backhaul and Wi-Fi
calendars when one link becomes free. It carries forward the existing
calendar offsets and in-flight object release times; it admits at most
one undelivered base per client. It keeps all mandatory bases and checks
every selected enhancement deadline against the current playable buffer.
Existing assignments are not preempted; a new urgent base can still wait
behind previously committed enhancements. Cache and in-flight reuse are
distinguished, and cached enhancements need not wait for unrelated fetches.
Quality utility uses the model's nominal bitrate ratio, not the variable
actual size ratio. Rates and sizes are still deterministic and known.
The original Layered BUFF remains selectable for reproducibility.

```bash
python -m unittest discover -s tests -v
python extension/layered_buff_lru.py --self-test
python run_experiments.py --include-rolling --fig 5 6 9 --runs 20 --duration 150 --outdir results_rolling
```

This compares seven schemes (including the previous and experimental
layered variants). In the default 10-user, 20-Mbps condition, the older
layered scheme produced 2276 kbps at 71.79% backhaul use. Restarting at
exact batch completion alone produced 2680 kbps at 81.78% utilization.
The rolling correction, including nominal utility, produced 3421 kbps
at 99.64% utilization and 32.9% cache-bit hit ratio. Original BUFF was
3561 kbps, 98.44% and 24.06%, respectively. The corrected algorithm is
not universally better and is not an optimality claim; its stalling
ratio was 0.809% vs 0.795% for BUFF. Results are synthetic, not real SVC.

The preliminary three-level common ladder is 100, 1224.745, 15000 kbps:
the largest enhancement requires about 27.55 Mbit for a two-second chunk
before VBR variation. This coarse ladder is a major limitation for
quality comparisons and contributes to abrupt quality switches. Use
--quality-levels 19 for another matched experiment, not to replace
the three-layer result or cherry-pick an improvement. The fixed base
calendar also means the stall weight alpha does not affect the greedy
enhancement choices. Do not claim that changing alpha tunes stalling;
a future rolling/base-aware planner is needed to optimize future stalls.
