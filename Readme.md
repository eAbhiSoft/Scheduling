# Scheduling & Route Optimization

[![eAbhiSoft Client Work](https://img.shields.io/badge/eAbhiSoft-Ajir_Technologies_(2019)-6366f1?style=flat-square)](https://eabhisoft.github.io/eAbhiSoft/)
[![License: eAbhiSoft EASL-1.0](https://img.shields.io/badge/License-eAbhiSoft_EASL--1.0-06b6d4?style=flat-square)](https://eabhisoft.github.io/eAbhiSoft/license.html)

Corporate employee cab-pooling and route-optimization engine — originally built in **2019** as contract engineering work for **Ajir Technologies** under **[eAbhiSoft](https://github.com/eAbhiSoft)**.

Given a shift's employee pickup coordinates and an office hub, the scheduler partitions riders into ordered cab pools that minimize total vehicle mileage and fleet cost while enforcing seat capacities (`INDICA`, `SUMO`, `TRAVELLER`) and per-rider detour limits.

![Theoretical Efficiency](./Dashboard/Compare.JPG)

---

## Architecture

```mermaid
flowchart LR
    A["Rider Coordinates<br/>(JSON / Shift Data)"] --> B["Symmetric Haversine Matrix<br/>(Road Factor 1.3x)"]
    B --> C["Farthest-First<br/>Corridor Seeding"]
    C --> D["Greedy Optimal-Slot Insertion<br/>(Capacity + Detour Bounds)"]
    D --> E["Fleet Sizing<br/>INDICA (4) · SUMO (6) · TRAVELLER (12)"]
    E --> F["CLI Table / JSON<br/>Fleet Comparison / HTML SVG Map"]
```

---

## Quickstart & CLI (`src/cab_pooling.py`)

`src/cab_pooling.py` uses only the **Python 3.9+ standard library** (zero third-party runtime dependencies).

```bash
# Run built-in 24-rider Bengaluru commute demo (Electronic City hub)
python3 -m src.cab_pooling --demo

# Compare INDICA (4-seat), SUMO (6-seat), and TRAVELLER (12-seat) side-by-side
python3 -m src.cab_pooling --demo --compare-fleet

# Generate a self-contained dark-mode SVG route map & KPI dashboard
python3 -m src.cab_pooling --demo --html-report Dashboard/demo_report.html

# Emit structured JSON or run on your own riders file
python3 -m src.cab_pooling --demo --json --capacity 6 --max-detour 1.35
python3 -m src.cab_pooling --input riders.json --capacity 4 --max-detour 1.5
```

A pre-generated demo output is included at [`Dashboard/demo_report.html`](./Dashboard/demo_report.html).

---

## Demo Results (24 Riders · Electronic City Hub · 1.30x Road Factor · 1.50x Max Detour)

### Solo vs. Pooled (`INDICA`, 4-seat)
| Metric | Solo Baseline | Pooled Schedule | Change |
| :--- | ---: | ---: | ---: |
| Total Cabs | 24 | 6 | -18 cabs (-75.0%) |
| Total Distance | 301.25 km | 101.01 km | **-200.24 km (66.5% saved)** |
| Estimated Fleet Cost | 4,518.70 INR | 1,515.12 INR | **-3,003.58 INR (66.5% saved)** |
| Average Cab Occupancy | 25.0% | 100.0% | +75.0 pp |
| Max Rider Detour Ratio | 1.00x | 1.44x | Within 1.50x limit |

### Fleet Capacity Comparison (`--compare-fleet`)
| Cab Type | Capacity | Cabs | Pooled km | Saved % | Cost (INR) | Occupancy | Max Detour |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `INDICA` | 4 | 6 | 101.01 | 66.5% | 1,515.12 | 100.0% | 1.44x |
| `SUMO` | 6 | 5 | 102.35 | 66.0% | 1,535.21 | 85.7% | 1.48x |
| `TRAVELLER` | 12 | 4 | 90.49 | 70.0% | 1,608.22 | 70.6% | 1.50x |

---

## Testing & Google Maps Helper

```bash
pip install -r requirements.txt
pytest -v
```

For real-traffic distance matrices, [`google distance.py`](./google%20distance.py) reads `GOOGLE_MAPS_API_KEY` from the environment:

```bash
export GOOGLE_MAPS_API_KEY="your-google-maps-api-key"
```

---

## Repository Layout

```text
.
├── src/
│   ├── __init__.py
│   └── cab_pooling.py        # Haversine matrix, corridor optimizer, fleet comparison & HTML report CLI
├── tests/
│   └── test_cab_pooling.py   # pytest suite for distance math, constraints, fleet compare & HTML report
├── Dashboard/
│   ├── Compare.JPG           # Efficiency comparison chart
│   └── demo_report.html      # Generated interactive SVG corridor map & KPI dashboard
├── Analysis/                 # Historical 2019 shift benchmarks, notebooks & comparison HTML
├── Anaconda Checkpoints/     # Early POC notebooks
├── Data/                     # Historical shift and distance matrix data
├── google distance.py        # Google Maps Distance Matrix helper (env-based key)
├── requirements.txt          # Dependencies for legacy notebooks & pytest
├── LICENSE / NOTICE / COPYRIGHT.md
└── Readme.md
```

---

## License & Copyright

**Copyright © 2018–2026 [eAbhiSoft](https://github.com/eAbhiSoft) — Founded by [Abhinav Jha (`aBITnav`)](https://github.com/aBITnav)**

Originally developed in **2019** as client contract work for **Ajir Technologies**. Licensed under the **[eAbhiSoft Public License v1.0 (`EASL-1.0`)](LICENSE)** (`LicenseRef-EASL-1.0`) — see [COPYRIGHT.md](COPYRIGHT.md), [NOTICE](NOTICE), and the [License Portal](https://eabhisoft.github.io/eAbhiSoft/license.html).
