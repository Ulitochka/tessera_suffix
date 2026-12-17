# GSM8K offline benchmark

| Mode | Accuracy | Strict accuracy | Output tok/s | Speedup | Accepted/step | MAL | Acceptance | Exact token matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 87.00% | 79.00% | 390.48 | 1.00x | — | — | — | 100/100 |
| dflash | 89.00% | 80.00% | 2132.84 | 5.46x | 5.60 | 6.60 | 37.31% | 42/100 |
| suffix | 91.00% | 82.00% | 708.16 | 1.81x | 0.82 | 1.82 | 10.21% | 46/100 |
| tessera_suffix | 91.00% | 83.00% | 430.08 | 1.10x | 1.42 | 2.42 | 33.84% | 45/100 |
| tessera_dflash_hybrid | 89.00% | 86.00% | 1879.86 | 4.81x | 5.13 | 6.13 | 36.98% | 45/100 |

MAL (Mean Acceptance Length) includes one target token per speculative step.
`MAL = 1 + Accepted/step`.

## Tessera DFlash

| Mode | DFlash verified | DFlash accepted | Suffix verified | Suffix accepted | DFlash launches | DFlash query rows | Bypass rounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| tessera_dflash_hybrid | 53245 | 19747 | 1392 | 458 | 298 | 62624 | 122 |
