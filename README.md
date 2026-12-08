# Scaled-resolvent PnP experiments

Experimental materials accompanying **Certified scale control for fixed denoising
priors in primal–dual image restoration**, by Meng Shu, Wei Huang, and Manxia Cao.
This package follows the English submission manuscript revised on 8 December 2026
(45 pages).

The repository contains solver and training code, frozen configurations, scalar
experimental records, table reanalysis, and plotting utilities. Trained network
weights and third-party image data are not distributed. The archived numerical
results and Figure 3 can be checked without these assets or a GPU.

## Quick start: check the reported results

From the repository root, using Python 3.10 or newer:

```bash
# Python standard library only
python scripts/verify_results.py --data results --report verification.json

# Install CPU analysis dependencies, then reproduce statistics and plots
python -m pip install -r requirements-analysis.txt
python scripts/reproduce_tables.py
python scripts/plot_figures.py
python scripts/check_certificate_cpu.py
```

Outputs are placed in `reproduced/`. The checks cover 96 network certificate
cases (1,638 trace records), 12 archived analytic cases, and the main experiment
counts. The final Table 7 intervals use 10,000 image-level bootstrap replicates
with seed 20261015. The three seed-level paired quantities are averaged within
each image before resampling images.

`check_certificate_cpu.py` runs additional analytic checks on new NumPy-generated
inputs. Its inputs differ from the archived CUDA-generated analytic inputs;
the two checks are reported separately.

## Repository contents

| Directory | Contents |
|---|---|
| `restoration/` | Archived solvers, preprocessing and analysis implementations |
| `training/` | Certified denoiser training code, model classes and configurations |
| `results/` | Archived per-run scalar summaries, protocols and certificate traces |
| `figure_data/figure3/` | Scalar curves for both tasks and the four plotted methods |
| `scripts/` | Portable run preparation, reanalysis, plotting and verification |
| `docs/experiment_map.csv` | Current manuscript sections, tables, figures and scripts |
| `environment/` | Historical server package inventory |
| `validation/` | Checks actually performed when preparing this release |

The scope of each check and the distinction between original and final statistical
settings are recorded in [archive provenance](docs/ARCHIVE_PROVENANCE.md).

The certified training provenance is described in [TRAINING.md](docs/TRAINING.md).
The archived command-line seed was 0, while the effective split and training
seeds were 30 because the historical loader reset the global RNG. The revised
entry point makes both seeds explicit and sorts input filenames before dataset
construction.

## Image-restoration experiments

The archived server used Python 3.10.8, PyTorch 2.1.2 with CUDA 12.1 and an NVIDIA
RTX 4090 D. Install a matching PyTorch build in a separate environment, followed
by `requirements-experiments.txt`. The old requirements file under `restoration/`
belongs to the upstream project; the release requirements are at repository root.
The preparation and archived-result checks do not need a GPU. Full restoration
runs use CUDA. A new environment and full GPU rerun were not validated during
this packaging step.

Obtain the necessary image data, blur kernel and model checkpoint as described
in [ASSETS.md](docs/ASSETS.md). The author checkpoint is not public; exact neural
reruns require access to that specific file. Do not substitute a different trained
model and label its output as reproduction of the archived numerical values.

The portable launcher validates the required asset hashes and writes into a new
directory. It adapts checkpoint paths in a working copy without changing solver
updates, tolerances, or denoiser parameters.

The public restoration runner can load either a training checkpoint dictionary
(`state_dict` plus `config`) or the historical serialized full model. Trained
weights remain excluded from this repository.

```bash
# Print the exact launch plan, without running or copying anything
python scripts/run_experiment.py --experiment certificate --workdir runs/certificate --dry-run

# With the separate assets available: prepare a working copy only
python scripts/run_experiment.py --experiment certificate --workdir runs/certificate --assets /path/to/assets --prepare-only

# Alternatively, prepare and run in one command using a NEW destination
python scripts/run_experiment.py --experiment certificate --workdir runs/certificate-new --assets /path/to/assets
```

Choose the following experiment names:

| Name | Scope |
|---|---|
| `pilot` | First external image/seed pair: 18 runs, for execution checks |
| `external` | 240 restricted-setting and 900 external-set runs; Tables 3, 6, 7 |
| `fixed-model` | Seven images, two tasks, 14 settings: 196 runs; Table 4, Figure 3 |
| `certified` | Two tasks, five noise levels, two methods: 140 runs; Table 5 |
| `official` | Official deblurring comparison and Direct inpainting; Tables A1–A2 |
| `certificate` | 12 analytic and 96 network cases; Table 9 |
| `ablations` | Step, tolerance and inner-cap experiments; Tables 8, A3 |

The cap-10 setting is expected to fail its prescribed tolerance. The launcher
stops on a nonzero exit; run the remaining printed cap-11 command manually from
the prepared directory. That failure is part of the recorded experiment.

Figure 2 uses images and therefore requires a completed restricted-setting run:

```bash
python scripts/plot_figures.py --run-root /path/to/completed/run --assets /path/to/assets
```

This generates equally sized panels with the recorded PSNR and SSIM values.
Figure 1 is a conceptual diagram in the manuscript rather than an experimental
data plot. The certificate plot produced by the default plotting command is an
additional visualization of the supplied traces.

## Training and model provenance

The training entry point is `training/train_certified_averaged.py`. The archived
configuration and image-selection metadata are under `training/configfiles/`.
The model used in the certified experiments was selected from the archived
training run; see [training instructions](docs/TRAINING.md). Retraining requires
separately obtained ImageNet data and does not guarantee the identical checkpoint.

## Data, code and citation

The public contents are code, configurations, input-selection manifests and
scalar numerical records. They do not include private weights, image arrays,
server credentials or the manuscript PDF. A statement template is supplied in
`docs/data_code_availability.tex`; it records the public repository URL and the
scope of the released materials.

For source-license scopes and third-party assets, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The original notices are retained.
`CITATION.cff` supplies the associated authors and software metadata. No DOI or
accepted-publication information has been invented.
