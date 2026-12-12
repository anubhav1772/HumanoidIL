# DAgger — experimental results

## Protocol

Start from BC-Full (4,095,988 expert samples). Three rounds collect 512,000 labels each with 512 environments × 1,000 steps, beta=0, sampled commands and default randomization. Collection seeds are 3001, 3002, 3003. The expert is frozen and only the student acts. Each round uses all prior rounds plus the original training set, frozen BC normalization, unweighted MSE, AdamW reset, batch size 4096, learning rate 1e-4 and 2,500 updates. The continued-BC branch starts from the same BC-Full checkpoint and uses only original data with identical additional update and batch budgets. Fixed-budget `last.pt` checkpoints are evaluated.

| Round | Aggregate training rows | Collection MSE | Premature terminations in collection |
|---|---:|---:|---:|
| 1 | 4,607,988 | 0.007193 | 3 |
| 2 | 5,119,988 | 0.005834 | 1 |
| 3 | 5,631,988 | 0.004939 | 0 |

Collection seeds and policies differ, so these are descriptive rather than matched evaluation results.

## Development evaluation

Seed 2028, 128 environments × 2,000 steps, default randomization, sampled commands. Each row is one policy evaluated for 256,000 transitions.

| Policy | Additional updates | Offline validation MSE | Online MSE | Premature terminations |
|---|---:|---:|---:|---:|
| BC-Full | 0 | 0.003270 | 0.006666 | 0 |
| Continued BC-1 | 2,500 | 0.003003 | 0.006175 | 1 |
| Continued BC-2 | 5,000 | 0.002951 | 0.006499 | 2 |
| Continued BC-3 | 7,500 | 0.002905 | 0.006907 | 2 |
| DAgger-1 | 2,500 | 0.003037 | 0.005318 | 0 |
| DAgger-2 | 5,000 | 0.002998 | 0.004955 | 0 |
| DAgger-3 | 7,500 | 0.002975 | 0.004760 | 0 |

## Independent evaluation

Seeds 2029–2031; same rollout configuration, 768,000 transitions per policy. DAgger-3 was chosen on the development benchmark before this evaluation. The following values are rounded from the supplied aggregate console report. The original exported CSVs should be preserved alongside these results.

| Seed | BC-Full MSE | Continued BC-3 MSE | DAgger-3 MSE | Premature counts (BC / control / DAgger) |
|---|---:|---:|---:|---|
| 2029 | 0.006769 | 0.005565 | 0.004948 | 0 / 0 / 1 |
| 2030 | 0.007013 | 0.005778 | 0.004899 | 1 / 2 / 0 |
| 2031 | 0.006903 | 0.005615 | 0.004955 | 1 / 0 / 1 |

| Metric | BC-Full | Continued BC-3 | DAgger-3 |
|---|---:|---:|---:|
| Online MSE | 0.006895 ± 0.000122 | 0.005653 ± 0.000111 | 0.004934 ± 0.000030 |
| P95 | 0.017287 ± 0.000311 | 0.014763 ± 0.000064 | 0.012850 ± 0.000115 |
| P99 | 0.041144 ± 0.000986 | 0.035590 ± 0.000987 | 0.031809 ± 0.000523 |
| P99.9 | 0.121531 ± 0.011306 | 0.096159 ± 0.001104 | 0.081188 ± 0.002299 |
| Maximum transition MSE | 13.402944 | 15.414317 | 0.516603 |
| Maximum raw action | 19.892681 | 17.825697 | 15.225730 |
| Mean step reward | 0.073401 ± 0.000384 | 0.073634 ± 0.000313 | 0.073770 ± 0.000040 |
| Planar velocity RMSE (m/s) | 0.183037 ± 0.004386 | 0.180325 ± 0.001843 | 0.180995 ± 0.004563 |
| Yaw RMSE (rad/s) | 0.242464 ± 0.000971 | 0.240887 ± 0.003673 | 0.237116 ± 0.001861 |
| Premature terminations | 2 | 2 | 2 |
| Timeouts | 766 | 766 | 766 |

Mean ± sample standard deviation across seeds, not confidence intervals. Maxima are maxima across runs; percentile means are not pooled quantiles. DAgger improves mean online MSE by approximately 28.4% vs BC-Full and 12.7% vs continued BC. Mean P99.9 decreases by 33.2% vs BC-Full. Failure counts are identical; the experiment does not demonstrate a lower failure rate. The two DAgger failures show that lower imitation MSE is not a guarantee of stability. Online MSE measures the expert and student on each student's own pre-step observations; state distributions differ. Tracking is descriptive, and task reward is not a hardware safety metric. One training lineage per method and three evaluation seeds limit generalization. No physical deployment or held-out offline test claim is made.

Raw exports: [per-seed results](benchmarks/g1_dagger_v1/per_seed_results.csv) · [aggregate results](benchmarks/g1_dagger_v1/aggregate_results.csv).
