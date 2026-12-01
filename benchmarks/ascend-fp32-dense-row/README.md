# Ascend FP32 dense-row TopK benchmark

The DeepSelect baseline is `e90f113014a2b8ad49082ecc4829c4511b1e9c13`. The candidate is `ab7ffa13d45b41bd5bab2b94ebb6b5f905d72def`. Both kernels were built at `-O2` with CANN 9.2.0 for Ascend950PR.

The manifest contains 1,936 generated cases. Each case uses the same FP32 scores and valid-prefix lengths for both kernels on one NPU. The input generator uses the seed in the manifest. There are three rounds per implementation, five warm-ups per round and 15 timed launches for Q > 256 or 25 otherwise. Implementation order alternates. Timing uses ACL device events and excludes CPU reference work and tensor transfers.

- [Report](REPORT.md) and [full paired results](performance-summary.csv)
- [Manifest](cases.csv) and [coverage by group](coverage-summary.csv)
- Raw rounds in [shard 0](shard-0.csv), [shard 1](shard-1.csv), [shard 2](shard-2.csv) and [shard 3](shard-3.csv)
- [P95 follow-up](tail-recheck-summary.csv) and [raw follow-up rounds](tail-recheck-1.csv). Each follow-up round used 200 timed launches on the same NPU.
- [Earlier real-score replay summary](earlier-real-score-replay-summary.csv), from a separate run against the same kernel sources

The independent CPU reference computes exact numeric TopK on each valid prefix and checks the selected score multiset, index range, uniqueness, order, padding and requested value bits. Same-score ID differences are recorded separately. On NaN rows the harness uses the documented index sentinel with abort disabled.

`generate.py` recreates the case manifest. `matrix.cpp` contains input generation, the CPU oracle and device timing. Build the baseline and candidate Ascend FP32 kernels into separate namespaces, renaming `topk_select_ascend_fp32` to `topk_select_ascend_fp32_patch` for the candidate. Compile `dispatch.cpp` once per namespace with `LAUNCH_NAME=LaunchMain` and `LAUNCH_NAME=LaunchPatch`, respectively. Link both kernels and dispatch objects with `matrix.cpp` and CANN's ACL and Ascend C runtime. The executable accepts `DEVICE CASES_CSV SHARD`. Run `python3 summarize.py` to regenerate the aggregate tables from all four raw shards.
