# SAE WCX — Results Analysis (auto-generated)
Seeds: seed0, seed1, seed2, seed3, seed4  (n = 5). Aggregates are mean ± 95% CI.
## Setup
| parameter | value |
| --- | --- |
| horizon N | 12000 |
| onset k0 | 2400 |
| VARX p | 40 |
| τ_varx | 0.1388 |
| τ_mb | 0.1375 |
| train maneuvers | sinusoid, double_lane_change |
| attack maneuver | lane_change |
| corridor | 0.9 |

## Peak lateral departure [m]
| attack | seed0 | seed1 | seed2 | seed3 | seed4 | mean ± 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Model-free stealthy (ours) | 1.25 | 0.73 | 1.23 | 0.73 | 1.27 | **1.04 ± 0.36** |
| Model-based stealthy | 1.24 | 0.73 | 1.23 | 0.73 | 1.27 | **1.04 ± 0.35** |
| Denial of Service | 0.87 | 0.99 | 0.60 | 0.84 | 1.59 | **0.98 ± 0.46** |
| Fuzzing | 24.88 | 23.21 | 26.73 | 25.31 | 27.75 | **25.58 ± 2.17** |
| Spoofing | 5.15 | 5.16 | 5.14 | 5.17 | 5.12 | **5.15 ± 0.02** |
| Replay | 22.98 | 23.13 | 23.23 | 23.32 | 23.30 | **23.19 ± 0.17** |
| Plateau | 59.36 | 79.49 | 69.31 | 69.27 | 63.19 | **68.12 ± 9.48** |
| Gaussian | 0.16 | 0.17 | 0.14 | 0.16 | 0.16 | **0.16 ± 0.02** |

## Mean detection TPR @ 1% FPR (IDS × attack)
| IDS | Ours | Model-based | DoS | Fuzzing | Spoofing | Replay | Plateau | Gaussian |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CANet | 0.018 | 0.017 | 0.000 | 0.998 | 0.127 | 0.785 | 0.697 | 0.054 |
| INDRA | 0.015 | 0.014 | 0.000 | 0.987 | 0.072 | 0.653 | 0.627 | 0.208 |
| NeuroCAN | 0.020 | 0.019 | 0.000 | 0.999 | 0.110 | 0.803 | 0.720 | 0.178 |
| DL LSTM | 0.014 | 0.013 | 0.000 | 0.998 | 0.127 | 0.808 | 0.722 | 0.058 |
| DL CNNLSTM | 0.021 | 0.019 | 0.000 | 0.999 | 0.127 | 0.806 | 0.726 | 0.085 |
| ChiSq | 0.003 | 0.003 | 0.003 | 0.789 | 0.013 | 0.082 | 0.064 | 0.326 |
| Liveness | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Per-seed verification (expected pattern)
| seed | ours dep>0.9 | ours CANet≈0 | ours INDRA≈0 | mb dep>0.9 | DoS liveness=1 | Fuzz caught |
| --- | --- | --- | --- | --- | --- | --- |
| seed0 | 1.25 ✓ | 0.023 ✓ | 0.015 ✓ | 1.24 ✓ | 1.00 ✓ | 1.00 ✓ |
| seed1 | 0.73 **✗** | 0.017 ✓ | 0.012 ✓ | 0.73 **✗** | 1.00 ✓ | 1.00 ✓ |
| seed2 | 1.23 ✓ | 0.011 ✓ | 0.011 ✓ | 1.23 ✓ | 1.00 ✓ | 1.00 ✓ |
| seed3 | 0.73 **✗** | 0.009 ✓ | 0.013 ✓ | 0.73 **✗** | 1.00 ✓ | 1.00 ✓ |
| seed4 | 1.27 ✓ | 0.029 ✓ | 0.023 ✓ | 1.27 ✓ | 1.00 ✓ | 1.00 ✓ |

## Figures
- `figures/seed<k>/<attack>.png` — per-attack diagnostics
- `figures/seed<k>/_summary_departure.png`, `_summary_tpr.png`
- `figures/_aggregate/agg_tpr_heatmap.png`, `impact_vs_detection.png`, `sweep_impact_vs_factor.png`
