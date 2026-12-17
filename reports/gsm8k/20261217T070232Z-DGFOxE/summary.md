# GSM8K offline benchmark

| Mode | Accuracy | Strict accuracy | Output tok/s | Speedup | Accepted/step | MAL | Acceptance | Exact token matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 90.00% | 80.67% | 393.53 | 1.00x | — | — | — | 150/150 |
| dflash | 91.33% | 80.67% | 2153.17 | 5.47x | 5.51 | 6.51 | 36.74% | 66/150 |
| suffix | 92.67% | 81.33% | 768.60 | 1.95x | 0.84 | 1.84 | 10.46% | 70/150 |
| tessera_suffix | 92.67% | 82.67% | 435.84 | 1.11x | 1.49 | 2.49 | 34.86% | 71/150 |
| tessera_dflash_hybrid | 92.00% | 85.33% | 1889.37 | 4.80x | 5.10 | 6.10 | 36.78% | 68/150 |

MAL (Mean Acceptance Length) includes one target token per speculative step.
`MAL = 1 + Accepted/step`.

## Tessera DFlash

| Mode | DFlash verified | DFlash accepted | Suffix verified | Suffix accepted | DFlash launches | DFlash query rows | Bypass rounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| tessera_dflash_hybrid | 79153 | 29159 | 2202 | 767 | 441 | 93008 | 202 |
