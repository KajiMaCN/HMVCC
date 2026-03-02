# HMVCC: Hypergraph Multi-View Cluster-Contrastive Learning for ncRNA-Drug Association Prediction

中文文档: [README_zh.md](doc/README_zh.md)


## 1. Overview
HMVCC is a hypergraph-based multi-view representation learning framework for **ncRNA-drug association prediction**.
The model jointly exploits:

- triad-level semantics from `(ncRNA, drug, disease)` hyperedges,
- pairwise relational structure from induced bipartite graphs,
- modality-specific embeddings (sequence/text/structure/fingerprint),
- cluster-aware contrastive alignment to improve robustness under heterogeneous feature quality.

The repository provides a complete end-to-end pipeline including:

- data loading and modality-level clustering,
- model training with **5-fold edge split** evaluation,
- optional Optuna hyper-parameter search,
- export of fold metrics, mean/std summaries, ROC/PR CSV, and publication-ready plots.

---

## 2. Method
### 2.1 Problem setup
Given observed positive ncRNA-drug edges and auxiliary disease context, the task is to estimate a score for each ncRNA-drug pair and classify whether an association exists.

### 2.2 Model architecture
HMVCC consists of the following components:

1. **Cluster-aware encoders**
- `SingleModalClusterEncoder` for ncRNA.
- `TwoModalClusterEncoder` for drug and disease.
- Each node embedding is augmented by a learned cluster embedding derived from MiniBatchKMeans labels.

2. **Hypergraph message passing**
- `HyperTriadConv` propagates information over triads `(ncRNA, drug, disease)` as hyperedges.

3. **Pair-graph message passing**
- `BipartiteMeanConv` on three induced bipartite views:
  - ncRNA-drug,
  - drug-disease,
  - ncRNA-disease.

4. **Multi-view gated fusion**
- `GatedSoftmaxFusion` adaptively fuses hypergraph view, pair-graph views, and encoder priors.

5. **Edge decoding**
- Hybrid decoder combining bilinear interaction and MLP feature interactions:
  - `[z_u, z_v, |z_u-z_v|, z_u*z_v] -> MLP`,
  - bilinear score `z_u^T W z_v`,
  - weighted by learnable scalar gate.

6. **Contrastive alignment (drug-side)**
- NT-Xent between two drug modalities where both are available.
- Cluster-supervised contrastive objective on drug pre-fusion representations.

### 2.3 Training and evaluation protocol
- 5-fold split on **ncRNA-drug positive edges**.
- Within each training fold, further split into train/validation.
- Negative sampling for binary training and evaluation.
- Early stopping based on validation AUC.
- Final report includes:
  - per-fold test metrics,
  - mean and standard deviation across folds.

---

## 3. Repository structure
```text
HMVCC/
├─ Datasets/
│  ├─ ncRNADrug/
│  └─ NoncoRNA/
├─ data/
│  └─ dataset.py
├─ model/
│  ├─ components.py
│  └─ model.py
├─ train/
│  ├─ engine.py
│  └─ optuna_runner.py
├─ utils/
│  ├─ common.py
│  └─ logger.py
├─ config.py
└─ main.py
```

---

## 4. Environment and installation
### 4.1 Python dependencies
Install dependencies:

```bash
pip install -r requirements.txt
```

### 4.2 Recommended runtime
- Python 3.9+
- PyTorch with CUDA support (recommended for full training speed)
- Conda environment used in experiments: `HMVCC`

---

## 5. Datasets
Supported datasets:

- `ncRNADrug`
- `NoncoRNA`

Default data root is automatically resolved to:

- `Datasets/ncRNADrug`
- `Datasets/NoncoRNA`

You can override with:

```bash
--dataset_root <custom_path>
```

`data/dataset.py` performs consistency alignment if entity list length and embedding rows mismatch, truncating to the minimum valid size and logging warnings.

---

## 6. How to run
### 6.1 Default behavior
`main.py` is the single entry point.  
By default, the code **does not run Optuna** (`optuna_trials=0`).

### 6.2 Full training without Optuna
Run full 5-fold pipeline for `ncRNADrug`:

```bash
python main.py \
  --dataset ncRNADrug \
  --optuna_trials 0
```

Run full 5-fold pipeline for `NoncoRNA`:

```bash
python main.py \
  --dataset NoncoRNA \
  --optuna_trials 0
```

### 6.3 Run with Optuna
```bash
python main.py \
  --dataset ncRNADrug \
  --optuna_trials 100
```

### 6.4 Log behavior
- Every evaluation interval (default every 10 epochs), logs print training loss only.
- Final validation and final test metrics are printed per fold.
- 5-fold mean±std summary is printed at the end.

---

## 7. Output files
Each run is saved to:

```text
outputs/run_YYYYMMDD_HHMMSS/
```

Main artifacts:

- `run.log`: full training log.
- `fold_metrics.csv`: per-fold validation/test metrics.
- `test_metrics_5fold.csv`: per-fold test metrics + mean/std rows.
- `test_metrics_summary_mean_std.csv`: metric-wise `mean`, `std`, and formatted `mean±std`.
- `roc_all_folds_and_mean.csv`, `pr_all_folds_and_mean.csv`: merged fold curves + mean curve.
- `roc_curves_test.png`, `pr_curves_test.png`: figures with:
  - all folds,
  - chance baseline,
  - mean curve and standard deviation visualization.

Note: per-fold `train_val_log.csv` is intentionally not generated.

---

## 8. Reproducibility notes
- Global random seed is fixed in `utils/common.py`.
- For strict reproducibility across machines, align:
  - Python/PyTorch/CUDA versions,
  - BLAS/MKL/OpenMP runtime behavior,
  - GPU model and driver stack.
