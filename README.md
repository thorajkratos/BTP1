# EdgeDASH Implementation

Python implementation of:

> **EdgeDASH: Exploiting Network-Assisted Adaptive Video Streaming for Edge Caching**  
> Suzan Bayhan, Setareh Maghsudi, and Anatolij Zubow  
> *IEEE Transactions on Network and Service Management*, vol. 18, no. 2, pp. 1732–1745, June 2021.

## Architecture & Paper Mapping

| Module | Paper Section | Description |
|---|---|---|
| [`edgedash/config.py`](edgedash/config.py) | Table I, Sec. VIII-A | Parameters (`ΔE`, `μ_c`, `B_max`, `B_min`, `Γ_bh`, `T_ap`, `N`, `V`, Zipf `1.2`, 19-level synthetic trace `100 Kbps – 15 Mbps`) and `Scheme` enum. |
| [`edgedash/models.py`](edgedash/models.py) | Sec. IV | Video catalog, Zipf popularity model, average chunk size `s_{j,m} = q_{j,m} · τ_j` (known to AP) vs. VBR actual chunk size `s_{j,k,m}` (unknown to AP), request/assignment models. |
| [`edgedash/channel.py`](edgedash/channel.py) | Sec. VIII-A | 40 MHz WiFi AP with Keenan-Motley indoor path loss model [28], uniform client placement in a 70 m radius disk, and 802.11n MCS effective rate mapping. |
| [`edgedash/cache.py`](edgedash/cache.py) | Sec. IV | Admit-all Least-Recently-Used (LRU) edge cache enforcing bit capacity constraint `S`. |
| [`edgedash/algorithms.py`](edgedash/algorithms.py) | Sec. V-B, VI, VII | Utility function `U_1/U_2/U_3` (Eqs. 1–4), expected buffer estimator Cases I–IV (Fig. 4), **Algorithm 1: CPH** with non-Pareto same-content merging (Fig. 3b), **Algorithm 2: BUFF**, and buffer-aware DL airtime assignment (Eq. 16). |
| [`edgedash/client.py`](edgedash/client.py) | Sec. VIII-A | DASH client with RBA [29], harmonic-mean throughput estimator over last 5 chunks [30], startup/playout/stall state machine, and FESTIVE [13] rolling instability metric. |
| [`edgedash/ap.py`](edgedash/ap.py) | Fig. 2(b), Sec. V-A | AP functional blocks: request queue, quality selection, backhaul FIFO queue with concurrent download deduplication, LRU cache, client DL queues, and DL airtime scheduler. |
| [`edgedash/simulator.py`](edgedash/simulator.py) | Sec. VIII | Discrete-time RAI simulator and Monte Carlo runner using Common Random Numbers and 95% confidence intervals. |
| [`edgedash/plotting.py`](edgedash/plotting.py) | Figs. 5–9 | Publication-style plots reproducing Figures 5, 6, 7, 8, and 9. |
| [`run_experiments.py`](run_experiments.py) | Sec. VIII-B | CLI runner to execute experiments and save plots + JSON summaries to `results/`. |

## Evaluated Schemes

- `CLIENT`: Baseline repeater — no cache lookup, no quality overwriting, equal DL airtime.
- `CLIENT-CACHE`: Exact cache lookup without overwriting client requests, equal DL airtime.
- `CPH-EQ`: Adapted CPH quality assignment (Algorithm 1) + equal DL airtime.
- `CPH`: Adapted CPH quality assignment (Algorithm 1) + buffer-aware DL airtime (Eq. 16).
- `BUFF`: Greedy stall-avoiding quality assignment (Algorithm 2) + buffer-aware DL airtime (Eq. 16).

## Running Tests

```bash
python -m unittest discover -s tests -v
```

Tests verify the exact toy example in **Fig. 3(a)** (`utility=29, cost=1150, [r2, r2, r2]`), same-content non-Pareto merging (including a case where premature Pareto elimination loses the true optimum, plus noting that on the Fig. 3(b) numbers `(21, 500, [r1, r1]) + (15, 1200, [r2]) = (36, 1700)` strictly beats the diagram's hand-drawn `35`), utility regions `U_1/U_2/U_3`, expected buffer Cases I–IV, LRU eviction, Eq. (16) airtime normalization, Algorithm 2 (BUFF) stall-fallback & cost sharing, exact in-flight backhaul wait-bit accounting, strict multi-completion causality within a single RAI, and full end-to-end simulation invariants across all 5 schemes.

## Reproducing Paper Experiments (Figs. 5–9)

```bash
# Quick sweep (20 Monte Carlo runs per point, 150s sessions)
python run_experiments.py --fig all --runs 20 --duration 150

# Paper-scale sweep (200 Monte Carlo runs per point)
python run_experiments.py --fig all --runs 200 --duration 150

# Run a single figure
python run_experiments.py --fig 6 --runs 50
```

Outputs (PNG plots and JSON summaries with mean, 95% CI, and std) are written to `results/`.

### Layered BUFF extension
On the `layered-edgedash` branch, a matched comparison including the proposed
group-based layer scheduler can be run with:

```bash
python run_experiments.py --include-layered --fig 5 6 9 --runs 20 --duration 150 --outdir results_layered
```

See [extension/README.md](extension/README.md) for assumptions, tests, and
the interpretation of the generated plots. The original five-scheme CLI
continues to work without the new flag.
