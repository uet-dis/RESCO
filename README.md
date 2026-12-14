# RESCO: Self-Excluded Contextual Learning for Query-Independent and Cacheable Open-Set Network Intrusion Detection
Khoi T. Nguyen , Hanh P. Du , Hai H. Le , Hung V. Tong , and Hoa N. Nguyen

This repository provides the reference implementation of **RESCO — Role-aware Encoding with Self-exclusion for Cacheable Open-set Inference**.

The design principle is to decouple contextual learning from query-time context computation through role-aware representation and self-exclusion. The three contributions are:

- C1. Role-Aware Contextual Representation Learning.
- C2. Self-Excluded Contextual Encoding and Rejection Stability.
- C3. Query-Independent and Cacheable Open-Set Inference.

Query independence is conditional on a fixed model state; caching applies to the endpoint-specific encoder terms, not the entire inference pipeline.

RESCO classifies each network flow into one of the known classes or rejects it as Unknown. It encodes a flow
together with the outgoing profile of its source and the incoming profile of its destination, both computed
from training flows only. A flow is rejected when its normalized kNN distance exceeds a threshold calibrated on known validation flows. Standalone global-threshold inference evaluates Extra-Trees only for accepted flows; offline evaluation computes candidate labels for all flows to support closed-set metrics and predicted-class-specific thresholds.

## Structure

```text
RESCO/
├── main.py                 command line (python main.py <step> --dataset <name>) and self-test
├── pyproject.toml          Python packages
├── configs/                settings of each dataset, with its held-out partitions
└── resco/
    ├── config.py           paths, settings and partitions
    ├── openset_data.py     download, cleaning, open-set split, scaling, IP graph
    ├── encoder.py          RESCO encoder, training head, ablation encoders
    ├── training.py         training and checkpoints
    ├── classifier.py       extra-trees known-class classifier
    ├── rejector.py         reference bank, k-NN distance, threshold
    ├── evaluation.py       metrics
    ├── analysis.py         sensitivity analysis
    └── figures.py          figures
```

## Installation

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/uet-dis/RESCO.git
cd RESCO
uv sync
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python main.py selftest
```

On Linux, `uv sync` installs PyTorch for CUDA 12.6 and FAISS for the GPU; on Windows, the CPU versions.
Without uv, run `pip install -e .` in a Python 3.12 virtual environment; on Linux, first run
`pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126`.

## Datasets

| `--dataset` | Source |
|---|---|
| `NF-CSE-CIC-IDS2018-v2` | [UQ](https://rdm.uq.edu.au/files/ce5161d0-ef9c-11ed-827d-e762de186848) |
| `NF-UNSW-NB15-v2` | [UQ](https://rdm.uq.edu.au/files/8c6e2a00-ef9c-11ed-827d-e762de186848) |
| `NF-BoT-IoT-v2` | [UQ](https://rdm.uq.edu.au/files/b97fa3c0-ef9c-11ed-8007-832d3bc76ba8) |
| `CICIDS2017` | [UNB](https://www.unb.ca/cic/datasets/ids-2017.html) |

The `download` step fetches the three NF-v2 datasets into `data/raw/`. For CICIDS2017, register on the UNB
page, download `GeneratedLabelledFlows.zip` (not `MachineLearningCSV.zip`, which has no IP columns),
and put it in `data/raw/`.

## Training and evaluation

`train` trains the encoder with its head and then fits the extra-trees classifier; `evaluate` builds the
reference bank, sets the threshold and scores the test flows.

### NF-CSE-CIC-IDS2018-v2

```bash
python main.py download --dataset NF-CSE-CIC-IDS2018-v2
python main.py prepare  --dataset NF-CSE-CIC-IDS2018-v2
python main.py train    --dataset NF-CSE-CIC-IDS2018-v2
python main.py evaluate --dataset NF-CSE-CIC-IDS2018-v2
```

### NF-UNSW-NB15-v2

```bash
python main.py download --dataset NF-UNSW-NB15-v2
python main.py prepare  --dataset NF-UNSW-NB15-v2
python main.py train    --dataset NF-UNSW-NB15-v2
python main.py evaluate --dataset NF-UNSW-NB15-v2
```

### NF-BoT-IoT-v2

```bash
python main.py download --dataset NF-BoT-IoT-v2
python main.py prepare  --dataset NF-BoT-IoT-v2
python main.py train    --dataset NF-BoT-IoT-v2
python main.py evaluate --dataset NF-BoT-IoT-v2
```

### CICIDS2017

```bash
python main.py prepare  --dataset CICIDS2017     # GeneratedLabelledFlows.zip must be in data/raw/
python main.py train    --dataset CICIDS2017
python main.py evaluate --dataset CICIDS2017
```

### All four datasets

```bash
python main.py download --dataset all
python main.py prepare  --dataset all
python main.py train    --dataset all
python main.py evaluate --dataset all
```

## Prepared data and checkpoint migration

The internal encoder identifier is `resco`. The package, CLI identifier, checkpoint/output paths, and classifier metadata now use the RESCO naming convention. Retrain from the prepared data; artifacts saved under earlier encoder names are not compatible and must not be silently renamed or reused. Schema v2 uses a training-only IP map with one reserved unknown endpoint, and checkpoints and classifiers are bound to the training/selection fingerprint. Old prepared data and legacy model bundles must not be silently reused: run `prepare --force` followed by `train --force` for each dataset/partition. Reproduce the manuscript's metrics on the new schema before claiming equivalence. Group-specific thresholds now use predicted groups on the calibration split, matching inference; old group-specific results must be rerun.

## Independent inference

After preparation and training, instantiate `FrozenRESCO.from_dataset(name, seed=1)` from `resco.inference`. It loads the training, selection (for fingerprint verification), and calibration tensors, never the test tensors, constructs the exact reference index and freezes a training-only IP map and projected profile cache. Call `predict_one(src, dst, features)` or `predict_batch(srcs, dsts, features)` with raw feature values in the saved feature order. The result contains numeric labels (K means Unknown) and rejection scores. Never supply raw IPs as numerical features. For GPU FAISS use a separate instance per worker or serialize calls. The API supports the main mean-profile encoder and global threshold only; it is not a network collector. Benchmark and verify agreement near the threshold before deployment.

## Ablation and sensitivity

```bash
python main.py train    --dataset all --encoder all      # RESCO and the eight ablation encoders
python main.py evaluate --dataset all --encoder all
python main.py analyze  --dataset all --encoder all      # other k, alpha, banks and threshold rules; MSP, energy
```

## Held-out partitions

The config of each dataset lists five other held-out class sets (`P1` ... `P5`); the config of NF-BoT-IoT-v2 also
lists the host split (`host`). Each partition is prepared, trained and evaluated on its own:

```bash
python main.py prepare  --dataset NF-UNSW-NB15-v2 --partition P1
python main.py train    --dataset NF-UNSW-NB15-v2 --partition P1
python main.py evaluate --dataset NF-UNSW-NB15-v2 --partition P1
python main.py evaluate --dataset CICIDS2017      --partition all     # after prepare and train
python main.py evaluate --dataset NF-BoT-IoT-v2   --partition host
```

`all` can be replaced by one dataset name. Settings are in `configs/<dataset>.yaml`; `python main.py --help`
lists the command-line options. Results are written to `outputs/`.

## Audit directional support and LOEO

```bash
python -m resco.audit --dataset NF-UNSW-NB15-v2 --seed 1 --device cpu
```

The audit samples training probes across minimum directional-support bins, excludes them from the reference bank, recalibrates on known validation flows, and holds the encoder/bank/threshold fixed. It reports role asymmetry, profile and embedding perturbations, rejection-score bounds, certified margins, observed rejection flips, and cache agreement. This is a diagnostic, not a new model or a held-out performance estimate. Audit JSON is saved under `outputs/<dataset>/resco/audit/`. The support-only certificate is computed before the LOEO embedding. It uses only the full-profile embedding, directional supports, operator norms, fixed-bank score and threshold. The JSON distinguishes it from the observed-profile bound and reports exact-arithmetic conditions, numerical-margin diagnostics and flips. Pooling distortion is reported for sampled endpoints with both role supports positive. No empirical certified coverage is claimed without actual audit results.

## Additional protocol checks

Run `python -m resco.verify --dataset NF-UNSW-NB15-v2` after preparation; the report records split row/feature digests, coverage, class counts, versions and commit. This is an integrity check, not proof of historical test-independent tuning. The `duplicate` partition assigns feature-identical groups intact across all four known splits; held-out-containing groups go to test. The CIC `temporal` partition retains timestamps for the within-class split only, holds ties together, and excludes timestamps from features/conflict matching. Verify date interpretation against the original capture before using its results. Temporal selection permits missing known classes only in E_sel and uses macro-F1 over classes present there, as in the revised manuscript. Training, calibration and known test still require all known classes. The new policy requires preparing and fitting temporal artifacts that predate it. BoT host splitting records original IP groups, discarded-flow counts and support validation before unseen endpoint mapping; E_sel/E_thr are stratified halves of known validation and only held-out flows within test hosts are retained. These implementations do not establish equivalence to legacy results; report achieved counts.

```bash
python main.py prepare --dataset CICIDS2017 --partition duplicate temporal --force
python main.py train --dataset CICIDS2017 --partition duplicate temporal --force
python main.py evaluate --dataset CICIDS2017 --partition duplicate temporal
python -m resco.verify --dataset CICIDS2017/temporal
```

## Raw baseline, cold-start fallback and benchmark

```bash
python -m resco.compare --dataset NF-UNSW-NB15-v2 --method raw --seed 1
python main.py train --dataset NF-UNSW-NB15-v2 --encoder flow-only --force
python -m resco.compare --dataset NF-UNSW-NB15-v2 --method fallback --seed 1
python -m resco.benchmark --dataset NF-UNSW-NB15-v2 --seed 1 --device cpu --n 1000
```

The fallback is an experimental variant, not the main RESCO model: route to flow-only when either required profile is absent; calibrate each route on known calibration data (pooled model-specific threshold if fewer than 100 rows). Report route coverage and FRRs; do not promote the variant based on test metrics. Centered scores are used for the pooled ranking metrics and should not be interpreted as calibrated probabilities. The benchmark reports prepared-input-to-label timing and tests batch/permutation agreement. It does not reproduce the manuscript's raw-to-label timings or measure memory; those measurements still require a hardware-specific script and original artifacts.

CPU CI includes a synthetic integration test covering model fitting, evaluation, the raw baseline, support-aware fallback, and standalone inference after removal of test tensors. The prepared-flow benchmark also compares cached and uncached encodings with a common bank and threshold. These are implementation checks, not evidence of detection performance on the four benchmark datasets.

## Analytical correspondence to the revised manuscript

- C1: `encoder.py` constructs separate outgoing/incoming means and role transformations. `theory.pooling_distortion` evaluates weighted role reconstruction distortion; tests check a pooling collision.
- C2: `encoder.leave_one_out_mean` implements O(F) self-exclusion. `theory.py` implements sharp profile bounds and support-only embedding/score bounds and sufficient stable acceptance/rejection conditions. Audit uses training probes with a separate fixed bank and known calibration scores only. Sharpness applies to the profile bound, not embedding or score bounds.
- C3: `inference.py` implements exact factorization and frozen query-only inference. `benchmark.py` reports encoder-only cache build time, matched-batch encoding costs, role-cache payload and amortization separately from pipeline timing. Floating-point agreement is diagnostic, not assumed.
- Training reads only train/E_sel; audit and standalone inference read only train/E_sel/E_thr. Model and threshold fitting are separate from test scoring. This does not prove historical independence of hyperparameter choices.
- MSP and energy use the MLP training-head logits (one minus max softmax; negative log-sum-exp at unit temperature); ET supplies candidate labels. Logits are not required for primary kNN evaluation.
- Evaluation JSON contains original held-out-class confusion counts and class order, commit, environment and split digests.

Optional direct-profile control and HNSW comparison:

```bash
python -m resco.compare --dataset NF-UNSW-NB15-v2 --method direct --seed 1
python -m resco.hnsw --dataset NF-UNSW-NB15-v2 --seed 1 --links 32 --ef-search 64
```

The direct control concatenates the two directional means and the flow features, with LOEO only for training and bank rows. HNSW compares identical normalized reference vectors and embeddings with exact CPU search; it reports both fixed-exact-threshold and separately recalibrated HNSW outcomes and both rejection and final-label agreement. These are new implementations, not a claim that the historical HNSW or direct-profile results have been reproduced. HNSW timings are search-only, not the manuscript's hardware-specific raw-to-label timing.

## Historical result provenance

The repository does not include the original external-baseline scripts (EFC, CLOSR, ARPL, OpenMax and E-GraphSAGE), every downstream-classifier comparison, or the original HNSW/runtime artifacts. Recover those scripts, settings and outputs to verify the corresponding manuscript tables; in particular, the historical EFC temporal threshold and HNSW calibration/decision definition remain unverified. New implementation checks cannot establish the provenance of historical paper numbers. No benchmark results are synthesized or substituted by this code revision.

The selection-only classifier report can be generated with:

```bash
python -m resco.classifier_comparison --dataset NF-UNSW-NB15-v2 --seed 1
```

It evaluates the training MLP head separately from ET on E_sel without loading test tensors. For DNN/CNN/XGBoost/LightGBM/CatBoost, `--artifacts` optionally reads original per-classifier JSON manifests and NPZ files containing row_id and prediction arrays, bound to the selection digest, encoder fingerprint and original training configuration. Missing models are explicitly reported, never assigned fabricated values.

`resco.baseline_artifacts` is an optional adapter for recovered external-baseline scalar scores and candidate labels. It requires a manifest with the dataset, seed, method, classes, fit fingerprint, three split digests, score direction and original training configuration, plus `val_thr.npz`, `test_known.npz` and `test_unknown.npz` containing aligned row_id, score and prediction arrays. Specify `--mode original` (requires original_tau and original_tau_source) or `--mode recalibrated` (known E_thr quantile) explicitly, and supply `--output`. The adapter does not reproduce the missing baseline training algorithms or retroactively establish provenance.

See [method-to-code mapping](docs/method_mapping.md) and the empty [paper result provenance template](docs/paper_results_manifest.csv). Populate the latter with recovered artifacts; the template does not establish reproduction. The strict input checks, audit diagnostics and provenance fields do not change the primary encoder or its configured hyperparameters.

New preparations record the effective data and split settings; reuse with changed settings is refused. Older schema-v2 artifacts without this field remain readable but their preparation settings must be verified from original manifests. Synthetic integration checks exercise HNSW, the encoder benchmark, scalar-artifact validation and fitting without test tensors; none of those checks establish historical benchmark values.

## Citation

The citation will be added on publication.
