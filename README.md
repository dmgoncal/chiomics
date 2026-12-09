# Chiomics

Chiomics is a PyTorch framework for multi-omics representation learning built around the X-shaped variational autoencoder (XVAE): one encoder and decoder per omic, a pluggable fusion operator between the per-omic latents, and an optional predictive head on the fused latent.

This repository holds the framework and the experiments of Chapters 6 to 8 of the PhD thesis *Multi-Omics Representation Learning in Precision Oncology: From Interpretable Patterns to Deep Fusion* (Daniel Gonçalves, Instituto Superior Técnico, Universidade de Lisboa).

## Features

- One encoder and decoder per omic, with widths set by an automatic rule (`--reduction`, `--constant_bottleneck`, `--asymmetry_factor`).
- Deterministic or variational latents, with KL (per-feature scaling, free bits, warm-up schedules) or MMD regularization.
- 24 fusion operators that respect a per-sample modality mask: pooling, joint nonlinear, multiplicative and low-rank bilinear, attention pooling, self-attention and transformers, and Gaussian product or mixture of experts (`--fusion_type`, see `chiomics/common/constants.py`).
- Missing modalities: masked reconstruction, masked fusion and modality dropout during training.
- Binary, multiclass, regression and Cox heads, an optional supervised contrastive loss, and continuous or binary (mutation) reconstruction losses.
- Per-fold preprocessing fitted on training samples only.
- Evaluation: head metrics, linear and MLP probes of the latent, UMAP and clustering, missing-modality robustness, attention maps and Integrated Gradients.
- Non-neural references on the same splits: concatenation or PCA with logistic regression, random forest, late fusion, MOFA+, DIABLO and ridge Cox.

## Layout

```
src/chiomics/
  learning/        models, fusion operators, losses, training, evaluation
  data/            TCGA (LinkedOmics), PanCancer Atlas and CPTAC loaders, splits, labels, synthetic generator
  baselines/       non-neural references
  common/          command-line options, paths, plotting
experiments/
  ablations/       Chapter 6: framework ablations
  benchmark/       Chapter 7: controlled study of intermediate fusion
  glyco/           Chapter 8: glycosylation as a scarce modality
    decoder/       factorized glycosylation decoder
```

## Installation

Python 3.10 or later.

```bash
pip install -e .
```

MOFA+ needs `pip install -e .[baselines]`; DIABLO needs R with the Bioconductor package `mixOmics` on `PATH`. `requirements.txt` pins the versions of the Docker image.

### Docker

The image has R 4.6.1 with `mixOmics` 6.36.0, Python 3.10.13 and the pinned requirements, so every experiment, DIABLO included, runs in it. The repository is mounted at `/work`.

```bash
docker build -t chiomics .
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/work" chiomics \
    python -m experiments.benchmark.run --tier smoke --stage synth_worlds --device cuda
```

## Data

Data are read from `data/` (or `CHIOMICS_DATA_DIR`); outputs go to `outputs/` (or `CHIOMICS_OUTPUT_DIR`), including a per-cohort cache of the PanCancer Atlas matrices.

| Folder | Content | Used by |
|---|---|---|
| `data/pancan/` | PanCancer Atlas matrices from the UCSC Xena Pan-Cancer Atlas Hub (https://pancanatlas.xenahubs.net), samples as columns | Chapters 6 and 7 |
| `data/cptac/` | CPTAC matrices, `<cancer>_<modality>[_tumor\|_normal].tsv` and `<cancer>_clinical.tsv` | Chapter 8 |
| `data/tcga/` | LinkedOmics TCGA matrices, `<cohort>_<omic>.tsv` and `<cohort>_clinical.tsv` | command line |

The PanCancer Atlas files are named:

| File | Content |
|---|---|
| `rnaseq.tsv` | batch-effects-normalized mRNA |
| `cnv.tsv` | gene-level copy number (germline CNV removed, SNP6) |
| `methylation.tsv` | Methylation450K beta values |
| `mutation.tsv` | gene-level non-silent mutation (MC3) |
| `mirna.tsv` | batch-effects-normalized miRNA |
| `rppa.tsv` | RPPA |
| `phenotype.tsv` | sample phenotypes |
| `survival.tsv` | curated clinical data |
| `subtype.tsv` | curated molecular subtypes |

The synthetic experiments of Chapter 7 need no data.

## Command line

Every training option is a flag (`python -m chiomics --help`):

```bash
python -m chiomics -p coadread kirc -l rnaseq mirna rppa -o status_h --cv_splits 5
```

## Thesis experiments

Experiments write tidy results, a manifest and their settings under `outputs/`, and resume where they stopped. `--tier smoke` runs a minutes-long check; `--tier full` runs the protocol of the thesis. Settings are fixed in each folder's `frozen_config.json`.

### Chapter 6: framework ablations

Development ladder, posterior-collapse branch, knock-outs, knock-ins and the architecture rule, each variant being the base recipe plus one change. PanCancer Atlas BRCA, UCEC, STAD and SARC, six assays, complete cases, molecular subtype.

```bash
python -m experiments.ablations.run --tier full --device cuda
```

Results go to `outputs/ablations/full/`, followed by the contrasts (`analysis/`), figures (`figures/`) and LaTeX tables (`tables/`).

### Chapter 7: intermediate fusion

Eight fusion operators and the placement of cross-modal computation (fusion block or head), on synthetic worlds and on PanCancer Atlas molecular subtypes (`frozen_config.json`, `frozen_synth_generator.json`, `analysis_config.json`).

```bash
python -m experiments.benchmark.run --tier full --stage synth_worlds --device cuda --out-dir outputs/benchmark
```

| Stage | Experiment |
|---|---|
| `synth_worlds` | synthetic worlds: main grid and sensitivity blocks |
| `synth_diag` | product-argmax diagnostic |
| `subtype` | all labeled patients, eight operators, both heads |
| `real_mech` | complete cases, single assays, label-source exclusion |
| `subtype_sup` | supervised-only backbone |
| `external`, `external_cc` | external references on the `subtype` and `real_mech` patients |
| `external_sens`, `external_sens_cc` | logistic penalty-grid sensitivity |

Then:

```bash
python -m experiments.benchmark.analyze --out-dir outputs/benchmark --tier full
python -m experiments.benchmark.decode_factors --out-dir outputs/benchmark --jobs 8
python -m experiments.benchmark.paper_tables --analysis outputs/benchmark/analysis/full --dest outputs/paper/tables
python -m experiments.benchmark.paper_figures --analysis outputs/benchmark/analysis/full --dest outputs/paper/figures --umap-out-dir outputs/benchmark
python -m experiments.benchmark.modsum_bounds
```

The external references were run in the Docker image with one BLAS thread (`-e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1`).

### Chapter 8: glycosylation

CPTAC PDAC intact-glycopeptide profiles with RNA-seq, proteome and copy number.

```bash
python -m experiments.glyco.run --stage e0
python -m experiments.glyco.run --stage e1 --n-jobs 8
python -m experiments.glyco.run --stage e2 --n-jobs 8
python -m experiments.glyco.run --stage e3 --fetch-annotation
python -m experiments.glyco.run --stage e4 --n-jobs 4
python -m experiments.glyco.run --stage figures
```

| Stage | Question |
|---|---|
| `e0` | data characterization and glycosylation representations |
| `e1` | how much glycosylation the routine omics predict |
| `e2` | whether glycosylation adds to the omics for outcome |
| `e3` | paired tumor-versus-normal candidate screen (appendix) |
| `e4` | a frozen pan-CPTAC XVAE as context |

The factorized decoder scores every (patient, site, glycan) triplet from the patient's XVAE latent, site and glycan features and the protein level, on held-out PDAC patients and on ovarian cancer without refitting:

```bash
python -m experiments.glyco.decoder.prepare --cohorts pdac ov
python -m experiments.glyco.decoder.diagnostics    # relative abundance
python -m experiments.glyco.decoder.detection      # detection and transfer
```

The decoder experiments were run on an earlier version of the framework. The code here is the same model ported to the current one, so its numbers may not match the thesis exactly.

All fits use fixed seeds and deterministic algorithms; results can still differ in the last digits across GPUs and library versions.

## License

MIT
