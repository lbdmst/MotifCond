# MotifCond

MotifCond is a time-series dataset condensation project with learnable local
prototypes. It condenses a full training set into a small synthetic set with a
fixed number of samples per class (SPC), then evaluates student models trained
only on the condensed data.

The current implementation uses:

- global feature matching through BatchNorm statistics;
- a learnable multi-scale local prototype bank;
- local real/synthetic feature alignment during synthesis;
- optional soft targets from the teacher model for student training.

## Repository Structure

```text
.
|-- main.py                         # Main training, synthesis, and evaluation entry
|-- utils.py                        # Data loading, prototype bank utilities, training loops
|-- model/TSmodels.py               # Time-series backbones and prototype-aware variants
|-- config.yml                      # Dataset metadata: path, length, channels, classes
|-- preprocessing.py                # Preprocess raw_data/*.pt style datasets
|-- uea.py                          # Example UCR/UEA preprocessing script
|-- scripts/motifcond/              # Dataset-specific MotifCond launch scripts
|-- scripts/baselines/              # Baseline and ablation launch scripts
|-- scripts/support_experiments/    # Architecture-grid and result-table helpers
|-- data/                           # Processed datasets
|-- raw_data/                       # Raw datasets before preprocessing
|-- syn_data/                       # Saved synthetic datasets
|-- model_dict/                     # Saved teacher/student checkpoints
`-- logs/                           # Experiment logs
```

## Environment

The checked-in Conda file is named `enviroment.yml`.

```bash
conda env create -f enviroment.yml
conda activate rded
```

The environment file pins Python `3.9.21` and includes PyTorch, sktime, aeon,
pyts, scikit-learn, torchmetrics, and related dependencies.

## Data Preparation

Processed data is expected under `data/<dataset>/<split>/`, where each split
contains one NumPy file per class:

```text
data/har/train/00000.npy
data/har/train/00001.npy
...
data/har/val/00000.npy
data/har/test/00000.npy
```

Each `.npy` file should contain an array shaped:

```text
(num_samples, num_channels, time_steps)
```

The class file names must be zero-padded class ids such as `00000.npy`,
`00001.npy`, etc. The expected dataset metadata is configured in `config.yml`.

Datasets currently listed in `config.yml` include:

- `har`
- `electric`
- `sleep`
- `Tiselac`
- `FacesUCR`
- `TwoPatterns`
- `Pedestrian`
- `PenDigits`
- `ECG5000`

For datasets stored as `raw_data/<dataset>/{train,val,test}.pt`, run:

```bash
python preprocessing.py --dataset har
```

For UCR/UEA datasets, adapt the dataset name in `uea.py`, then run:

```bash
python uea.py
```

## Quick Start

Run a small MotifCond experiment directly:

```bash
python main.py \
  --dataset $dataset \
  --model CNNBN \
  --eval_models CNNBN \
  --spc 5 \
  --motifcond 1 \
  --device 0 \
  --prototype_mode univariate \
  --prototype_counts 20 \
  --prototype_length_ratios 0.08,0.12,0.15,0.19,0.23 \
  --prototype_similarity neg_l2 \
  --re_epochs 1500 \
  --ttrain_epochs 100 \
  --strain_epochs 100 \
  --lr_r 1e-3 \
  --lr_teacher 1e-4 \
  --lr_stu 5e-3
```

Or use the dataset-specific scripts:

```bash
bash scripts/motifcond/har.sh 0
bash scripts/motifcond/electric.sh 0
bash scripts/motifcond/sleep.sh 0
bash scripts/motifcond/FacesUCR.sh 0
bash scripts/motifcond/Tiselac.sh 0
bash scripts/motifcond/TwoPatterns.sh 0
bash scripts/motifcond/Pedestrian.sh 0
```

The MotifCond scripts accept positional overrides:

```bash
bash scripts/motifcond/har.sh <device> <seed_start> <eval_models> <num_eval> <spc> <run_suffix>
```

Example:

```bash
bash scripts/motifcond/har.sh 1 2026 CNNBN,Transformer 3 5 har_spc5_test
```

## Main Modes

`main.py` is controlled mainly by `--motifcond`:

- `--motifcond 1`: run MotifCond with a local prototype bank.
- `--motifcond 0`: run the SRe2L-style global feature matching baseline.
- `--motifcond -1`: evaluate a random real subset selected by the teache flow.

Useful execution flags:

- `--synthesize_only 1`: generate and save synthetic data, then skip student evaluation.
- `--use_pre_syn_data 1`: load existing synthetic data from `syn_data/`.
- `--benchmark_skip_teacher 1`: evaluate existing synthetic data without loading/training a teacher.
- `--teacher_only 1`: train/evaluate only the teacher.
- `--num_eval N`: repeat student evaluation `N` times with different seeds.
- `--eval_models CNNBN,Transformer`: evaluate the same synthetic set with multiple students.
- `--run_suffix NAME`: isolate checkpoints, logs, and synthetic outputs for a run.
- `--syn_run_suffix NAME`: load synthetic data from a specific previous run.
- `--teacher_run_suffix NAME`: reuse a specific teacher checkpoint namespace.

## Prototype Parameters

Important MotifCond-specific arguments:

- `--prototype_mode`: `univariate` or `multivariate`.
- `--prototype_length_ratios`: comma-separated prototype lengths relative to sequence length.
- `--prototype_lengths`: comma-separated absolute lengths; overrides ratios.
- `--prototype_counts`: one count shared by all scales, or one count per scale.
- `--prototype_trainable`: `1` to optimize prototypes, `0` to freeze after initialization.
- `--prototype_similarity`: `neg_l2` or `dot`.
- `--prototype_sharpness_min`, `--prototype_sharpness_max`: log-sum-exp pooling schedule.
- `--lambda_global`: global BN feature matching weight.
- `--lambda_local_start`, `--lambda_local_end`: scheduled local alignment weights.
- `--lambda_shape`, `--lambda_div`: prototype regularization in teacher/student training.
- `--lambda_shape_syn`: prototype-to-real-subsequence consistency during synthesis.

## Outputs

Synthetic data is saved under:

```text
syn_data/<model>/<dataset>/motifcond=<0-or-1>/<run_suffix>/spc=<spc>/
```

With `--syn_data_seed_mode per_seed`, an extra seed folder is used:

```text
syn_data/<model>/<dataset>/motifcond=<0-or-1>/<run_suffix>/spc=<spc>/seed=<seed>/
```

Each synthetic class is saved as:

```text
00000.npy
00000_soft.npy
00001.npy
00001_soft.npy
...
```

Experiment logs are written by the scripts under:

```text
logs/CNNBN/<dataset>/
```

Model checkpoints are written under `model_dict/`.

## Baselines

The local baseline wrappers are:

```bash
bash scripts/baselines/run_sre2l_cnnbn.sh har 0
bash scripts/baselines/run_motifcond_cnnbn.sh har 0
```

Wrappers for external baseline repositories are also provided:

```bash
bash scripts/baselines/run_DC.sh har 0 CNNBN
bash scripts/baselines/run_DSA.sh har 0 CNNBN
bash scripts/baselines/run_time_series_cond_coreset.sh har 0
bash scripts/baselines/run_time_series_cond_dcddm.sh har 5 0
bash scripts/baselines/run_time_series_cond_mtt.sh har 5 0
```

These wrappers `cd` into the baseline paths encoded in each script, such as
`DatasetCondensation` or `TimeSeriesCond`. Adjust the paths if your local
checkout layout differs.

## Supported Models

`model/TSmodels.py` supports the following model names through `--model` or
`--eval_models`:

- `CNNBN`, `CNNIN`, `CNNLN`, `CNNBN_`
- `MLP`
- `Transformer`
- `TCN`
- `LSTM`, `GRU`
- `AlexNet`, `AlexNetBN`
- `VGG11`, `VGG11BN`, `VGG13`, `VGG13BN`, `VGG16`, `VGG19`
- `ResNet18`, `ResNet18BN`, `ResNet34`, `ResNet50`, `ResNet101`, `ResNet152`

For `CNNBN_`, architecture details are passed through `--dwnap`:

```bash
python main.py --model CNNBN_ --dwnap 3_64_BN_relu_maxpooling ...
```

For `--eval_models`, the compact architecture form is also accepted:

```bash
python main.py --eval_models CNNBN_3_64_BN_relu_maxpooling ...
```


## Citation

