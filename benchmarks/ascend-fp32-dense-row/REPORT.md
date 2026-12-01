Measured 1,936 of 1,936 planned cases, with three rounds for each implementation.

Each case compares the DeepSelect baseline with the candidate on the same NPU using identical FP32 input. The table uses the median of per-round P50 and P95. Positive reduction means lower candidate latency.

| Metric | Candidate faster | Candidate slower | Median reduction | Geometric mean speedup | Slower by more than 5 µs |
|---|---:|---:|---:|---:|---:|
| P50 | 1208 | 724 | +0.255% | 1.0497× | 0 |
| P95 | 1200 | 734 | +0.469% | 1.0430× | 4 |

The CPU oracle checked 756,437 rows per implementation. Error counters are counted once per case and implementation.

| Implementation | Rank error rows | Structure error rows | NaN error rows | Value error rows | Same-score ID differences |
|---|---:|---:|---:|---:|---:|
| baseline | 0 | 0 | 0 | 0 | 41562 |
| candidate | 0 | 0 | 0 | 0 | 29304 |

Same-score ID differences use a CPU reference that prefers lower IDs when scores compare equal. They are reported separately from incorrect selected score sets. Value checks apply when value output is requested.

| Distribution | Cases | P50 faster | Median P50 reduction | P95 faster | Median P95 reduction |
|---|---:|---:|---:|---:|---:|
| ascending | 176 | 108 | +0.228% | 103 | +0.242% |
| bimodal | 176 | 109 | +0.269% | 117 | +0.781% |
| descending | 176 | 105 | +0.134% | 107 | +0.338% |
| equal | 176 | 107 | +0.178% | 108 | +0.399% |
| infinity | 176 | 109 | +0.306% | 108 | +0.573% |
| nan | 176 | 121 | +0.320% | 115 | +0.805% |
| narrow | 176 | 112 | +0.356% | 112 | +0.503% |
| negative | 176 | 107 | +0.239% | 111 | +0.476% |
| random | 176 | 110 | +0.198% | 111 | +0.844% |
| signedzero | 176 | 103 | +0.180% | 104 | +0.538% |
| tailspike | 176 | 117 | +0.269% | 104 | +0.191% |

| Candidate path eligibility | Cases | P50 faster | Median P50 reduction | P95 faster | Median P95 reduction |
|---|---:|---:|---:|---:|---:|
| all | 198 | 198 | +20.895% | 189 | +16.734% |
| none | 1364 | 664 | -0.011% | 686 | +0.016% |
| partial | 374 | 346 | +12.462% | 325 | +11.102% |

The full per-case measurements are in [performance-summary.csv](performance-summary.csv). Coverage by Q, K, layout, history band and output mode is in [coverage-summary.csv](coverage-summary.csv). The structured report records the worst P50 and P95 regressions in [summary.json](summary.json).
