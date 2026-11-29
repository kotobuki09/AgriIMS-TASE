# AgriIMS: Reproducibility Artifact (`v1.0.1`)

Code, deterministic seed protocol, and raw 10-seed simulation outputs accompanying the **IEEE Transactions on Automation Science and Engineering (IEEE T-ASE)** manuscript:

> **AgriIMS: Crop-Aware Multi-Agent Reinforcement Learning for Coordinated Hybrid VLC/RF Automation in Controlled Environment Agriculture**  
> Trung Kien Ngo, Duc Nhan Nguyen, Van Trang Nguyen, and Thanh Quang Nguyen  
> ERA Lab (Emerging & Responsible Agentic Systems, [eralab.si](https://eralab.si/)) and Hanoi School of Business and Management, Vietnam National University, Hanoi

## Repository Layout

- `code/agriims_env.py`: Coupled 500 m² glasshouse physics simulator (multi-luminaire Lambertian geometry, Beer–Lambert canopy extinction, Mie humidity scattering, solar shot noise, FAO-56 evapotranspiration, BBCH phenology, and hard daytime PAR/emergency irrigation shields).
- `code/agents_marl.py`: Pure-NumPy implementations of five non-ML baselines (`RF-only`, `VLC-only`, `Random`, `RSSI-Hyst+FAO56`, `LAI-Rule+FAO56`), four competing MARL baselines (`IQL`, `VDN`, `CommNet`, `MAPPO`), and `AgriIMS` (residual monotonic QMIX), plus single-thread CPU latency/FLOPs profiling.
- `code/run_experiments.py`: Deterministic parallel experiment runner (`train=101..110`, disjoint held-out `test=201..210`, 5-seed sensitivity `101..105`, Welch's *t*-tests with Holm–Bonferroni correction).
- `code/make_tase_figures.py`: Reproduces vector data figures (`fig2`–`fig8`) directly from `results/experiment_results.json` (and preserves `fig1_architecture_flow.pdf`).
- `results/experiment_results.json`: Full aggregated summaries, ablations, cross-crop transfer, diurnal traces, perturbations, and CPU benchmarks.
- `results/per_seed_metrics.csv`: Complete raw per-seed metrics across all controllers, scenarios, and sweeps.
- `results/results_summary.md`: Human-readable summary tables matching Table II and Supplementary Tables S3–S5.
- `CHECKSUMS.sha256`: SHA-256 checksums for all tracked code and data files.

## Quick Reproduction

```bash
pip install -r requirements.txt
python code/run_experiments.py --workers 12
python code/make_tase_figures.py
```

Verified host baseline: `Python 3.14.0`, `NumPy 2.5.5`, single-thread CPU forward pass latency `0.0439 ms` (p50) / `0.0899 ms` (p99).
