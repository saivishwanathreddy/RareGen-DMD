# Self-test of the torch-free pipeline (scripts/11_selftest.py)

The exact-copy and column-shuffle generators are TEST FIXTURES for the evaluation harness. They are not models and none of these numbers are results.

| Check | Result | Detail |
|---|---|---|
| D1: preprocessing fit on TRAIN only in all 15 splits (guard passes) | PASS |  |
| D1: leakage guard FIRES when a test row is in the fit set (negative control) | PASS |  |
| D1: learned parameters do not depend on test-fold values | PASS |  |
| D1: missing values restored exactly where the original was missing (train roundtrip) | PASS |  |
| D1: integer columns are integers after decoding | PASS |  |
| D1: numeric roundtrip reproduces observed values | PASS |  |
| D1: categorical roundtrip reproduces levels | PASS |  |
| D1: decoded exon within [1,79] | PASS |  |
| D1: harness detects an exact copy (exact_copy_rate >= 0.99) | PASS | 1.0 |
| D1: harness membership attack AUC high on an exact copy (>= 0.9) | PASS | 1.0 |
| D1: shuffle keeps marginals (KS small) but copy-vs-shuffle correlation error is larger | PASS | KS 0.046; corr_rmse copy 0.000 vs shuffle 0.276 |
| D2: preprocessing fit on TRAIN only in all 25 splits (guard passes) | PASS |  |
| D2: leakage guard FIRES when a test row is in the fit set (negative control) | PASS |  |
| D2: learned parameters do not depend on test-fold values | PASS |  |
| D2: missing values restored exactly where the original was missing (train roundtrip) | PASS |  |
| D2: integer columns are integers after decoding | PASS |  |
| D2: numeric roundtrip reproduces observed values | PASS |  |
| D2: categorical roundtrip reproduces levels | PASS |  |
| D2: decoded exon within [1,79] | PASS |  |
| D2: harness detects an exact copy (exact_copy_rate >= 0.99) | PASS | 1.0 |
| D2: harness membership attack AUC high on an exact copy (>= 0.9) | PASS | 1.0 |
| D2: shuffle keeps marginals (KS small) but copy-vs-shuffle correlation error is larger | PASS | KS 0.068; corr_rmse copy 0.000 vs shuffle 0.342 |
| D3: preprocessing fit on TRAIN only in all 25 splits (guard passes) | PASS |  |
| D3: leakage guard FIRES when a test row is in the fit set (negative control) | PASS |  |
| D3: learned parameters do not depend on test-fold values | PASS |  |
| D3: missing values restored exactly where the original was missing (train roundtrip) | PASS |  |
| D3: integer columns are integers after decoding | PASS |  |
| D3: numeric roundtrip reproduces observed values | PASS |  |
| D3: categorical roundtrip reproduces levels | PASS |  |
| D3: harness detects an exact copy (exact_copy_rate >= 0.99) | PASS | 1.0 |
| D3: harness membership attack AUC high on an exact copy (>= 0.9) | PASS | 0.965 |
| D3: shuffle keeps marginals (KS small) but copy-vs-shuffle correlation error is larger | PASS | KS 0.034; corr_rmse copy 0.000 vs shuffle 0.130 |
| D1 T1_log_ck: TSTR(copy) matches TRTR within 0.01 (same rows up to decode round-off) | PASS | 0.558 vs 0.558 |
| D1 T1_log_ck: TSTR(shuffle) loses the age->CK signal (R2 < TRTR - 0.25) | PASS | shuffle -0.193 vs real 0.558 |
| Holm step-down on known input | PASS |  |
| Nadeau-Bengio returns finite t, p | PASS |  |
| Cliff's delta for fully separated samples = 1 | PASS |  |
