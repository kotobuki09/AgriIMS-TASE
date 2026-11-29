# AgriIMS Experiment Results Summary (10-Seed Train/Test Split)

Total wall-clock runtime: 373.9s (`workers=16`)

Notes on units & nominal configuration:
- Nominal reward weights: `alpha = (0.33, 0.34, 0.33)`.
- **Yield (`kg/m^2`)**: 90-day seasonal-equivalent fresh-mass crop-cycle proxy (`yield_scale * biomass / (10 * n_days_rep)`), paired with **Daily Assim.** (`env.biomass / 10` assimilated dry-mass proxy units per representative day across the 10-day / 240-h episode).
- **Energy (`Wh/step`)**: Mean simulated energy consumption per hourly step (`env.total_energy_wh / 240`).

## Exp 1: VLC Channel Crossover (SNR_min < 10 dB)
- Orchid nominal (RH=80%, Solar=500 W/m²): crossover LAI = 6.12
- Orchid stressed (RH=90%, Solar=800 W/m²): crossover LAI = 1.0
- Tomato nominal (RH=70%, Solar=400 W/m²): crossover LAI = 6.88
- Tomato stressed (RH=82%, Solar=750 W/m²): crossover LAI = 1.15

## Exp 2: Orchid Held-Out Test Comparison (n=10 seeds)
| Controller | DS (%) | Offload Time (%) | Offload Traffic (%) | RF Red. (%) | Latency (ms) | Seasonal Yield (kg/m², 90-d eq.) | Daily Assim. (/d) | WP (kg/m³) | Energy (Wh/step) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-only | 80.0 ± 1.4 | 0.0 | 0.0 ± 0.0 | 0.0 | 379.9 | 0.42 ± 0.01 | 1.15 | 8.18 | 0.617 ± 0.000 |
| VLC-only | 55.4 ± 1.4 | 64.5 | 89.2 ± 0.3 | 64.5 | 359.3 | 0.42 ± 0.01 | 1.16 | 8.05 | 0.424 ± 0.001 |
| Random | 10.0 ± 1.4 | 43.6 | 60.2 ± 3.2 | 37.2 | 332.2 | 0.49 ± 0.02 | 1.37 | 0.81 | 0.744 ± 0.011 |
| RSSI-Hyst+FAO56 | 88.0 ± 1.8 | 53.7 | 75.1 ± 0.3 | 53.7 | 288.1 | 0.48 ± 0.01 | 1.34 | 9.31 | 0.403 ± 0.001 |
| LAI-Rule+FAO56 | 84.4 ± 2.6 | 41.0 | 57.3 ± 9.6 | 40.2 | 313.3 | 0.48 ± 0.01 | 1.35 | 9.33 | 0.457 ± 0.023 |
| IQL | 72.6 ± 10.9 | 61.3 | 84.7 ± 4.5 | 58.5 | 259.5 | 0.69 ± 0.23 | 1.90 | 11.47 | 0.589 ± 0.050 |
| VDN | 70.2 ± 21.1 | 63.6 | 87.4 ± 3.3 | 61.1 | 253.3 | 0.81 ± 0.30 | 2.24 | 12.89 | 0.604 ± 0.042 |
| CommNet | 82.0 ± 15.0 | 64.6 | 89.0 ± 0.7 | 62.1 | 249.0 | 0.82 ± 0.19 | 2.29 | 13.04 | 0.627 ± 0.037 |
| MAPPO | 36.0 ± 6.1 | 61.1 | 84.4 ± 4.2 | 58.8 | 269.3 | 0.40 ± 0.13 | 1.11 | 7.39 | 0.490 ± 0.108 |
| AgriIMS | 90.7 ± 5.4 | 63.9 | 87.9 ± 1.3 | 61.7 | 250.3 | 0.92 ± 0.26 | 2.55 | 15.57 | 0.614 ± 0.045 |

## Exp 2 Significance (Welch's t-test, Holm-Bonferroni adjusted vs. AgriIMS)
| Baseline | ΔDS (pp) | p_DS (Holm) | ΔYield | p_Yield (Holm) | p_WP (Holm) |
|---|---:|---:|---:|---:|---:|
| RF-only | +10.7 | 7.211e-04 | +0.50 | 1.287e-03 | 1.584e-03 |
| VLC-only | +35.3 | 1.286e-08 | +0.50 | 1.287e-03 | 1.584e-03 |
| Random | +80.7 | 2.902e-12 | +0.42 | 2.798e-03 | 9.235e-06 |
| RSSI-Hyst+FAO56 | +2.7 | 2.318e-01 | +0.43 | 2.798e-03 | 4.104e-03 |
| LAI-Rule+FAO56 | +6.3 | 2.358e-02 | +0.43 | 2.798e-03 | 4.104e-03 |
| IQL | +18.0 | 2.042e-03 | +0.23 | 1.473e-01 | 1.015e-01 |
| VDN | +20.5 | 4.172e-02 | +0.11 | 7.307e-01 | 5.112e-01 |
| CommNet | +8.6 | 2.318e-01 | +0.09 | 7.307e-01 | 5.112e-01 |
| MAPPO | +54.7 | 4.764e-13 | +0.52 | 6.072e-04 | 7.704e-04 |

## Exp 3: Tomato Held-Out Test Comparison (n=10 seeds)
| Controller | DS (%) | Offload Time (%) | Offload Traffic (%) | RF Red. (%) | Latency (ms) | Seasonal Yield (kg/m², 90-d eq.) | Daily Assim. (/d) | WP (kg/m³) | Energy (Wh/step) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF-only | 78.9 ± 1.9 | 0.0 | 0.0 ± 0.0 | 0.0 | 377.8 | 11.1 ± 0.2 | 1.63 | 171.1 | 0.620 ± 0.000 |
| VLC-only | 59.7 ± 1.0 | 65.8 | 90.9 ± 0.2 | 65.8 | 351.1 | 11.1 ± 0.2 | 1.63 | 175.6 | 0.422 ± 0.001 |
| Random | 11.0 ± 1.6 | 45.5 | 62.6 ± 2.8 | 39.1 | 325.0 | 12.7 ± 0.9 | 1.87 | 21.3 | 0.727 ± 0.021 |
| RSSI-Hyst+FAO56 | 90.2 ± 1.8 | 54.2 | 75.8 ± 0.0 | 54.2 | 284.7 | 12.7 ± 0.2 | 1.86 | 204.4 | 0.404 ± 0.000 |
| LAI-Rule+FAO56 | 91.7 ± 2.3 | 58.3 | 81.5 ± 0.0 | 58.3 | 277.2 | 12.6 ± 0.2 | 1.86 | 203.9 | 0.391 ± 0.000 |
| IQL | 78.4 ± 13.0 | 61.9 | 85.3 ± 9.5 | 58.7 | 258.2 | 18.5 ± 7.7 | 2.72 | 288.0 | 0.603 ± 0.070 |
| VDN | 85.7 ± 11.6 | 66.4 | 91.3 ± 0.3 | 64.2 | 246.3 | 25.8 ± 6.1 | 3.79 | 351.3 | 0.598 ± 0.061 |
| CommNet | 85.9 ± 11.8 | 66.4 | 91.1 ± 0.3 | 63.8 | 246.2 | 26.2 ± 5.3 | 3.85 | 364.8 | 0.620 ± 0.054 |
| MAPPO | 30.9 ± 15.2 | 64.3 | 88.5 ± 3.5 | 62.6 | 264.4 | 10.3 ± 6.0 | 1.51 | 176.4 | 0.493 ± 0.104 |
| AgriIMS | 93.2 ± 4.6 | 66.3 | 90.8 ± 0.3 | 64.2 | 246.7 | 29.4 ± 3.8 | 4.33 | 436.3 | 0.594 ± 0.040 |

## Exp 3 Significance on Tomato (Welch's t-test, Holm-Bonferroni adjusted vs. AgriIMS)
| Baseline | ΔDS (pp) | p_DS (Holm) | ΔYield | p_Yield (Holm) | p_WP (Holm) |
|---|---:|---:|---:|---:|---:|
| RF-only | +14.2 | 6.833e-06 | +18.36 | 8.730e-07 | 9.992e-07 |
| VLC-only | +33.5 | 7.317e-09 | +18.34 | 8.730e-07 | 1.023e-06 |
| Random | +82.2 | 7.921e-14 | +16.76 | 8.730e-07 | 2.165e-08 |
| RSSI-Hyst+FAO56 | +3.0 | 3.420e-01 | +16.77 | 1.243e-06 | 1.936e-06 |
| LAI-Rule+FAO56 | +1.5 | 3.780e-01 | +16.81 | 1.243e-06 | 1.936e-06 |
| IQL | +14.8 | 2.846e-02 | +10.94 | 4.167e-03 | 4.994e-03 |
| VDN | +7.4 | 3.420e-01 | +3.68 | 2.525e-01 | 5.468e-02 |
| CommNet | +7.3 | 3.420e-01 | +3.25 | 2.525e-01 | 5.468e-02 |
| MAPPO | +62.2 | 7.780e-07 | +19.16 | 1.334e-06 | 1.280e-06 |

## Exp 4: Ablations on Orchid (n=10 seeds)
| Variant | DS (%) | PAR Viol. (%) | Offload Traffic (%) | Seasonal Yield (kg/m², 90-d eq.) | Energy (Wh/step) |
|---|---:|---:|---:|---:|---:|
| Full AgriIMS | 90.7 ± 5.4 | 0.0 | 87.9 | 0.92 | 0.614 |
| w/o Action Mask (Eval Unmasked) | 83.9 ± 12.7 | 14.1 | 87.7 | 0.90 | 0.608 |
| VDN (No Mixer) | 70.2 ± 21.1 | 0.0 | 87.4 | 0.81 | 0.604 |
| w/o Crop State | 59.4 ± 16.2 | 0.0 | 88.6 | 1.01 | 0.608 |
| w/o Soil State | 88.1 ± 5.6 | 0.0 | 88.9 | 1.07 | 0.637 |
| w/o Channel Feat | 85.7 ± 10.2 | 0.0 | 89.3 | 1.05 | 0.643 |
| w/o Curriculum | 81.5 ± 19.4 | 0.0 | 88.8 | 0.96 | 0.586 |
| w/o Reward Shaping | 41.5 ± 26.3 | 0.0 | 89.2 | 0.64 | 0.648 |

## Exp 5: Orchid -> Tomato Transfer (n=10 seeds)
| Regime | DS (%) | Offload Traffic (%) | Seasonal Yield (kg/m², 90-d eq.) | WP (kg/m³) |
|---|---:|---:|---:|---:|
| Zero-shot (Orchid->Tomato) | 64.0 ± 27.1 | 90.7 | 20.8 | 324.8 |
| 20-ep Fine-tune | 49.3 ± 21.1 | 89.4 | 17.3 | 309.3 |
| Tomato Scratch (160 ep) | 93.2 ± 4.6 | 90.8 | 29.4 | 436.3 |
| Tomato RSSI-Hyst+FAO56 | 90.2 ± 1.8 | 75.8 | 12.7 | 204.4 |

## Exp 7d: Optical Perturbations (DS %)
| Controller | Nominal | Solar Spikes (p=0.35) | Dust Fouling (+4.5 dB) |
|---|---:|---:|---:|
| AgriIMS | 90.7 | 90.8 | 52.2 |
| RSSI-Hyst+FAO56 | 88.0 | 87.2 | 61.3 |
| LAI-Rule+FAO56 | 84.4 | 84.4 | 51.2 |
| VLC-only | 55.4 | 56.2 | 15.2 |
| RF-only | 80.0 | 79.9 | 80.0 |

## Exp 8: Measured CPU Inference Benchmark (10,000 passes)
- Total params (4 agents): 6,800
- FLOPs / cycle: 13,056
- FP32 weights: 26.56 KB
- Latency p50 / p95 / p99: 0.0439 / 0.0724 / 0.0899 ms
