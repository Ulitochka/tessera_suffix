# GSM8K offline benchmark

| Mode | Accuracy | Strict accuracy | Output tok/s | Speedup | Accepted/step | MAL | Acceptance | Exact token matches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 90.00% | 82.00% | 193.43 | 1.00x | — | — | — | 100/100 |
| dflash | Failed ([log](02.log)) | — | — | — | — | — | — | — |

MAL (Mean Acceptance Length) includes one target token per speculative step.
`MAL = 1 + Accepted/step`.
