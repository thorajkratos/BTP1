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
