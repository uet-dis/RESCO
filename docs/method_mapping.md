# RESCO method-to-code map

| Manuscript | Implementation |
|---|---|
| Eqs. (2)–(4), C1/C2 | encoder.training_profiles, leave_one_out_mean |
| Eq. (3), C1 | theory.pooling_distortion, tests/test_theory.py |
| Eqs. (5)–(6) | Encoder.forward |
| Eqs. (7)–(8) | rejector.knn_distance, calibrate, decide |
| Eq. (9), C3 | inference.FrozenDirectionalEncoder, FrozenRESCO |
| Eqs. (10)–(16), C2 | theory.profile_bound, support_embedding_bound, support_score_bound, rejection_certificate; audit.audit |
| Algorithm 1 | openset_data.prepare, training.train_pair, classifier.fit_classifier, evaluation.build_bank, inference.FrozenRESCO.from_dataset |

Online global-threshold inference scores first and evaluates ET only for accepted queries. Offline evaluation calculates candidate ET labels for closed-set metrics and group-dependent rejection. Cached and uncached calibration are algebraically equivalent, not guaranteed bitwise identical. Audit uses training probes excluded from its diagnostic bank, not held-out queries. The certificate is a fixed-state exact-arithmetic result; the numerical margin is heuristic.

## Evidence and verification

Run compileall, unittest discovery, and main.py selftest on a clean CPU environment. A synthetic test verifies software behavior, not paper accuracy or GPU timing. Preserve original checkpoints/logs before forcing any preparation or training. Record the actual effective settings and source versions. Do not claim historical results from newly added tools. The public repository has no original external-baseline scripts or complete legacy runtime/HNSW artifacts; recover those before treating the paper tables as reproduced. Use paper_results_manifest.csv as a tracking template (not as evidence).
