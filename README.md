# Wireless Sensor Network Simulation: Sink Placement and Routing Cost

A reproducible Python study of a 100-node wireless sensor network. It asks one question:
**where should the sink (the node that collects all data) be placed to minimise network
traffic and energy cost?**

![Network with candidate sinks](results/figures/07_network_sinks.png)

## What the simulation does

1. Places 100 sensor nodes at random in a unit square. Each node sends packets on its own
   fixed period of 1–10 s.
2. Connects nodes that are within radio range `rc`, and finds the smallest range that keeps
   the network connected (via the minimum spanning tree bottleneck edge: `rc_min ≈ 0.138`).
3. Builds a routing tree towards each candidate sink: shortest paths by hop count, or by
   geometric length.
4. For **all 100 possible sinks**, it measures:
   - total transmissions per second (relay load),
   - **E2**: load × length of the next link, summed over nodes (a transmission-energy proxy),
   - **E3**: the sum of remaining path distances per source.
5. Sweeps the radio range to show how hop counts and transmissions change with `rc`.

## Key findings

- **The most-connected node is a poor sink.** Node 79 (highest degree, 19 neighbours) costs
  **24% more on E2** and **55% more on E3** than the optimum.
- **A central node is best.** The node nearest the centre of the field (node 70) is the E2
  optimum and needs **~19% fewer transmissions** than node 79.
- Optimising for E2 or for E3 gives different sinks (70 and 28), but each costs only 1–2% more
  on the other metric. Both are good compromises.

![Sink comparison](results/figures/06_energy_comparison.png)

## Engineering notes

- **Fully reproducible:** fixed seeds on NumPy's PCG64 generator. Rerunning the script gives
  identical numbers.
- **Self-checking:** 16 automated validation checks run on every execution, e.g. every route
  reaches its sink without cycles, cumulative loads match an independent recomputation, and
  saved CSVs round-trip exactly. See [`results/validation.txt`](results/validation.txt).
- **Results are data:** every table is saved as CSV, and the plots are drawn from those same
  CSVs. Each figure is exported as PNG and PDF.

## Running it

```bash
pip install -r requirements.txt
python wsn_simulation.py                 # writes to ./results
python wsn_simulation.py --output out/   # or to another folder
```

Takes about 10 seconds.

## Output

| Path | Contents |
|---|---|
| `results/summary.json` | Key numbers (rc_min, optimal sinks, metric minima) |
| `results/*.csv` | Per-node and per-sink tables, radius sweep |
| `results/figures/` | 7 figures (PNG + PDF) |
| `results/validation.txt` | Results of the validation checks |

## Tech

Python · NumPy · NetworkX · pandas · Matplotlib

*Originally a university networking course assignment; code comments are in Greek.*
