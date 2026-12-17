# GSM8K offline benchmark

| Mode | Accuracy | Strict accuracy | Output tok/s | Speedup | Accepted/step | MAL | Acceptance | Exact token matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 91.00% | 81.00% | 1090.72 | 1.00x | — | — | — | 100/100 |
| dflash | 90.00% | 80.00% | 3335.59 | 3.06x | 5.61 | 6.61 | 37.40% | 44/100 |
| suffix | 91.00% | 81.00% | 1289.83 | 1.18x | 0.81 | 1.81 | 10.15% | 45/100 |
| tessera_suffix | 92.00% | 81.00% | 996.68 | 0.91x | 1.42 | 2.42 | 33.54% | 53/100 |

MAL (Mean Acceptance Length) includes one target token per speculative step.
`MAL = 1 + Accepted/step`.
