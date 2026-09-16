# <Benchmark Name> Results

**Date:** <YYYY-MM-DD>
**Hardware:** <CPU/GPU/OS/MacChip>
**Build:** <config, backend, flags>

---

## 1. Objective

- <what is measured; the question answered>

## 2. Workload

- <inputs, sizes, params, dataset; how generated deterministically>

## 3. Metrics

- <tokens/s, latency ms, accuracy %, peak memory MB>

## 4. Procedure

- <warmup, runs, averaging method, how the binary is run>

## 5. Results

| Config | Metric | Median | Range | vs baseline |
|--------|--------|--------|-------|-------------|
| <baseline> | | | | — |
| <variant> | | | | |

## 6. Analysis

- <what the numbers mean; outliers; confounds>

## 7. Conclusion

- <takeaway + recommendation>

---

> **Source:** this results doc accompanies `benchmarks/<subsystem>/benchmark_<name>.cpp`.
> Keep the benchmark source self-contained, deterministic, and warning-clean; it links
> `tekom` and is invoked by `scripts/run_benchmarks.sh`.
