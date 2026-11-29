# Quantization Configuration Choices in Post-Training Static Quantization for ResNet Architectures on CIFAR-10/100

An empirical ablation of PyTorch eager-mode **post-training static quantization (PTQ)** on ResNet-18 and ResNet-34 trained from scratch on CIFAR-10 and CIFAR-100. The study sweeps three configuration axes (64 configurations in total) and reports accuracy drop, CPU speedup, and compression ratio against FP32 baselines.

| Axis | Values |
|---|---|
| Architecture / dataset | ResNet-18, ResNet-34 / CIFAR-10, CIFAR-100 |
| Activation observer | MinMax, Histogram |
| Weight granularity | per-tensor, per-channel (both symmetric) |
| Calibration set size | 1 %, 5 %, 20 %, 100 % of the training set |

This repository contains the notebooks, the per-configuration results, and the per-image predictions and statistics used in the paper. **It does not propose a new quantization algorithm.**

<!-- TODO: add paper link / DOI and venue once the camera-ready is published -->

---

## Key findings

These describe what we observed for two architectures, two datasets, one x86 backend (`fbgemm`), and **one training run per pair**. They are not general rules.

| Finding | Result |
|---|---|
| Activation observer | Histogram: 0.18 pp mean accuracy drop vs. MinMax: 0.38 pp, at about 63 % more calibration time. MinMax is worse in 24 of 32 matched pairs, but significantly so in only 6. |
| Weight granularity | No measurable per-channel advantage: 0.29 pp (per-channel) vs. 0.27 pp (per-tensor); none of 32 matched pairs is significant. |
| Calibration set size | The increase in accuracy drop at 100 % calibration is specific to MinMax on CIFAR-10, where per-layer activation ranges widen. It is within draw-to-draw variation elsewhere. Class-stratified sampling made no systematic difference. |
| Compression | 3.96-3.99x for every configuration (serialized file size). |
| CPU speedup | Median about 3x at batch size 1 on one thread (2.3-4.1x across 1-2 threads and batch sizes 1-128). Per-configuration speedups in `results/` are single timings and are noisy. |
| Statistical power | A single accuracy drop has a median 95 % bootstrap half-width of about 0.28 pp. The interval excludes zero for 25 of 64 configurations, so 39 are not distinguishable from FP32. |

---

## Repository structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── paper/
│   ├── main.tex                      # camera-ready LaTeX source (IEEEtran)
│   └── calibration_curve.png
├── notebooks/
│   ├── PTQ_Ablation_Study.ipynb      # main study: training, 64-config sweep, tables/figures
│   └── PTQ_review_experiments.ipynb  # post-review analyses (per-image tests, calibration draws, benchmark)
├── results/                          # main study outputs
│   ├── per_config/                   # 64 JSON files, one per configuration
│   ├── main_results.csv
│   ├── observer_effect.csv
│   ├── granularity_effect.csv
│   ├── calibration_size_effect.csv
│   └── calibration_curve.png
└── review/                           # post-review analysis outputs
    ├── drop_ci.csv                   # per-image bootstrap CI + McNemar test, 64 configs vs. FP32
    ├── pairwise_cmp.csv              # matched comparisons: observer, granularity
    ├── calib_draws.csv / .jsonl      # repeated random / stratified calibration draws
    ├── layer_ranges.csv              # per-layer activation range and scale, 20 % vs. 100 % calibration
    ├── bench.csv                     # interleaved latency benchmark (threads x batch sizes)
    └── preds/                        # per-image predictions (.npz): FP32 and all 64 INT8 configs
```

Model checkpoints are **not** included because of their size. The FP32 training logs from the original runs were not retained.

---

## Quick start (Google Colab)

### Requirements

- Python 3 with PyTorch (the paper used **PyTorch 2.11.0, CPU build**), `torchvision`, `numpy`, `pandas`, `scipy`, `matplotlib`. See `requirements.txt`.
- Quantization, evaluation and latency run on **CPU** (`fbgemm`, x86). Training the FP32 models needs a GPU runtime.
- CIFAR-10 and CIFAR-100 (`cifar-10-python.tar.gz`, `cifar-100-python.tar.gz`) are expected on Google Drive (see below).

### 1. Main study

1. Upload `notebooks/PTQ_Ablation_Study.ipynb` to Colab.
2. Put the two CIFAR tarballs in the Drive folder set as `DRIVE_DATA_ROOT` in the setup cells.
3. The notebook mounts Drive and writes everything under `PROJECT_DIR` (`checkpoints/`, `results/`, `logs/`). Every result is saved as it is computed, so the sweep is **resumable**: re-run the sweep cell after a disconnect and finished configurations are skipped.
4. Run the cells in order: setup, architecture definitions, factories/training/quantization/latency utilities, the full sweep, then the analysis cell, which builds the summary CSVs and figures.

> **Caution.** The smoke-test cell calls the same FP32 training/loading function as the full run for ResNet-18/CIFAR-10. If it saves a 1-epoch checkpoint to the real checkpoint path on a fresh Drive, delete that file before running the sweep, otherwise the sweep may load an under-trained model.

### 2. Post-review analyses

`notebooks/PTQ_review_experiments.ipynb` reuses the definitions from the main notebook and the saved FP32 checkpoints. Set `NB_PATH` in its first cell to the location of the main notebook on Drive.

| Part | What it does | Runtime |
|---|---|---|
| A1 | Re-runs the 64 configurations, saves per-image predictions, computes bootstrap CIs and McNemar tests | CPU |
| A2 | Repeated random and class-stratified calibration draws, 50 % fraction, shuffled 100 %, per-layer ranges | CPU |
| A3 | Interleaved FP32/INT8 latency over threads and batch sizes | CPU |
| B | Seeds and a 45k/5k validation split with per-epoch logs | GPU, **not run for the paper** (about 4 GPU-hours per seed on a T4) |

Part B is provided for anyone who wants to remove the main limitation described below.

---

## Output files

**`results/per_config/*.json`** (one per configuration; file name is `<arch>__<dataset>__<observer>__<granularity>__calib<fraction>.json`)

| Field | Meaning |
|---|---|
| `config_id`, `arch`, `dataset`, `observer`, `granularity`, `calib_fraction` | Configuration identifiers |
| `status` | `ok` for a finished configuration |
| `fp32_accuracy`, `int8_accuracy`, `accuracy_drop` | Top-1 test accuracy as fractions (0.01 = 1 pp) |
| `fp32_latency_ms`, `int8_latency_ms`, `speedup` | Mean per-sample latency over one 100-pass timing, batch size 1; **noisy** (see below) |
| `fp32_size_mb`, `int8_size_mb`, `compression_ratio` | Serialized file sizes |
| `calibration_wall_time_s` | Calibration time |

**`review/`** files are the outputs of `PTQ_review_experiments.ipynb`; column names are documented in the notebook cells that write them.

---

## Reproducibility notes and known limitations

- **One training run per pair, unseeded.** The training code does not set `torch.manual_seed`, so the FP32 baselines are not reproducible from a recorded seed and variability across seeds is not reported.
- **Test-set checkpoint selection.** The FP32 checkpoint is the epoch with the highest *test* accuracy (no validation split), so FP32 and INT8 accuracies are optimistic. The effect on the accuracy drop could not be bounded because per-epoch logs were not kept. Calibration data always come from the training set.
- **Cross-session differences.** Re-running all 64 configurations in a later session reproduced the stored accuracy exactly in 15 and within 0.05 pp in 47 (maximum 0.27 pp; Histogram mean absolute difference 0.08 pp, MinMax 0.01 pp). Runs repeated inside one session agreed exactly. Differences below about 0.1 pp between Histogram configurations should not be interpreted.
- **Latency is noisy.** Each stored latency is one 100-pass timing on a shared Colab instance, and the FP32 model was re-timed for every configuration, so speedup differences between configurations are mostly timing noise. Use `review/bench.csv` for the repeated, interleaved benchmark.
- **Memory.** Run-time memory was not measured; compression is based on serialized file size.
- **Scope.** Two architectures, two datasets, one backend (`fbgemm`, x86 CPU, Colab Xeon @ 2.20 GHz, 2 vCPUs). Results should not be read as general rules.

---

## Citation

<!-- TODO: fill in authors, venue, year, and DOI/URL after camera-ready. Do not publish placeholder values. -->

```bibtex
@inproceedings{TODO_key,
  title      = {An Empirical Study of Quantization Configuration Choices in Post-Training Static Quantization for ResNet Architectures on CIFAR-10/100},
  author     = {Zoofishan Chohan},
  Conference = {International Conference on Computing, Intelligence and Innovation, ICCII 2026},
  Online     = {IEEE Xplore},
  year       = {2026}
}
```

## Acknowledgments

The notebook extends a baseline PTQ pipeline from Lei Mao's quantization tutorial (ResNet-18/CIFAR-10), and the ResNet definitions are modified from the `torchvision` implementation. Please check and keep the original licenses and credits for both.

## License

<!-- TODO: choose a license (for example MIT or Apache-2.0) and add a LICENSE file. -->

## Contact

<!-- TODO: add contact e-mail or leave issues enabled on this repository. -->
