# EDIT-Med

**EDIT-Med: Prescription Editing Decisions Informed by Individualized Context and Cohort Transition Memory**  
*AAAI Conference on Artificial Intelligence (AAAI-27), 2027*

EDIT-Med formulates longitudinal medication recommendation as an edit to the previous prescription: **Keep / Remove / Add**, with medication-specific evidence, support-aware cohort transition memory, and patient-adaptive revision-size decoding.

This repository contains the EDIT-Med model implementation, the training and evaluation runner, and the data processing pipeline for the four reported benchmark settings.

## Project layout

```text
methods/editmed/
  editmed/                   # EDIT-Med package
    config.py                #   training configuration, model variants, experiment registry
    data.py                  #   patient records, prescription-transition examples, batching
    benchmark.py             #   loading the processed benchmark files and the fixed split
    encoders.py              #   patient-context encoders, medication-specific evidence retrieval
    cohort.py                #   training-only cohort transition memory
    model.py                 #   EDIT-Med model: Keep/Add scoring and revision-size heads
    losses.py                #   directional supervision and revision-level consistency
    decoding.py              #   revision-size calibration and prescription decoding
    evaluation.py            #   metrics, DDI diagnostics, bootstrap evaluation, result tables
    trainer.py               #   training loop and the full train/evaluate pipeline
    utils.py                 #   I/O, seeding, device, and environment helpers
  editmed_run.py             # Command-line entry: train, evaluate, synthetic smoke test
  config.json                # Model and training configuration
runners/run_editmed.py       # Convenience training entry point
preprocessing/
  build_four_datasets.py     # Command-line entry for data preparation
  mimic_prep/                # MIMIC-III/MIMIC-IV preparation package
    config.py                #   configuration dataclasses
    extraction.py            #   admissions, diagnoses, procedures, prescriptions
    resources.py             #   NDC/RxNorm/ATC mappings and molecular structures
    cohort.py                #   shared cohort, visit records, patient-level split
    graphs.py                #   EHR co-occurrence graphs and DDI matrices
    export.py                #   exporting the four benchmark datasets
    audit.py                 #   statistics, audits, cross-dataset checks
    codes.py, io_utils.py    #   code normalization and file helpers
    cli.py                   #   check / build / audit / crosscheck commands
  run_pipeline.py            # One-command preparation, audit, and summary
  smoke_test.py              # Preprocessing test on synthetic records
configs/
  preprocessing.example.json
requirements.txt
data/README.md               # Data availability and handling
CITATION.cff
appendix/                    # Appendix of the paper (PDF)
```

## Paper appendix

The appendix referenced in the paper is provided in [`appendix/EDIT-Med_Appendix.pdf`](appendix/EDIT-Med_Appendix.pdf).

## Installation

Python 3.10+ is recommended. Create a clean environment and install dependencies, including a PyTorch build suitable for your CPU or NVIDIA GPU.

```bash
python -m pip install -r requirements.txt
```

### Quick functionality check (no clinical data required)

```bash
python methods/editmed/editmed_run.py smoke --output outputs/smoke
python preprocessing/smoke_test.py
```

These commands exercise model training/evaluation and preprocessing on **synthetic records only**. They do not reproduce the reported MIMIC results.

## Prepare the benchmark data

Acquire MIMIC-III v1.4 and MIMIC-IV v2.2 through their authorized access channels, together with the medication mapping and DDI resources required by the preprocessing pipeline. Raw and processed clinical records are **not included** in this repository and must not be publicly committed.

1. Copy `configs/preprocessing.example.json` to `configs/preprocessing.json`.
2. Edit its `paths` entries to point to your local MIMIC datasets and mapping resources. The default output directory is `data/processed` relative to the repository root.
3. Run from the repository root:

```bash
python preprocessing/run_pipeline.py check --config configs/preprocessing.json
python preprocessing/run_pipeline.py all --config configs/preprocessing.json
```

The pipeline generates:

- `data/processed/mimiciii_atc3/`
- `data/processed/mimiciii_atc4/`
- `data/processed/mimiciv22_atc3/`
- `data/processed/mimiciv22_atc4/`

Each dataset contains the medication records, vocabulary, fixed patient split (`split_manifest.json`), and associated resources. Audits and cross-dataset summaries are saved alongside the processed files. ATC3 and ATC4 share the same patient-level split within each source dataset.

**Protocol.** A patient contributes one supervised example, its final eligible prescription transition; earlier visits are available only as context. The patient-level train/validation/test ratio is 4:1:1, with seed 1203. This is **not ten-fold cross-validation**. Model selection and the decoding calibration use validation data; test evaluation follows the frozen selection. Reported uncertainty uses 10 patient-level bootstrap samples (80% sample fraction, with replacement).

## Train and evaluate EDIT-Med

After data preparation, run from the repository root:

```bash
python runners/run_editmed.py --dataset mimiciii_atc3 --experiment main --seed 1203
```

To select a device explicitly:

```bash
python runners/run_editmed.py --dataset mimiciii_atc3 --experiment main --seed 1203 --device cuda:0
```

Other supported datasets: `mimiciii_atc4`, `mimiciv22_atc3`, and `mimiciv22_atc4`.

Default model/training settings are in `methods/editmed/config.json`: embedding/hidden dimension 96, AdamW, learning rate 4e-4, batch size 40, up to 80 epochs, and early stopping patience 8. The model includes candidate-specific retrieval over historical visits and clinical codes, direction-specific Keep/Add scoring, train-only cohort memory, and learned Remove/Add cardinalities.

Outputs are written under `outputs/editmed/` and include training logs, validation-derived calibration, checkpoints, predictions, and evaluation summaries. Actual results depend on the data and execution environment; the repository does **not** contain pretrained weights or saved paper-result artifacts.

## Reproducibility and responsible data use

- Use the supplied preprocessing configuration and its generated `split_manifest.json` consistently across runs. Do not mix artifacts from other MIMIC preprocessing pipelines with different medication vocabularies or patient sets.
- The cohort transition memory is built from the training split. Model and decoder selection operate on the validation split.
- MIMIC access, medication maps and third-party resources are subject to their respective licenses and data use agreements.
- This code is intended for retrospective machine learning research, **not clinical decision-making**.

## Citation

If you use EDIT-Med in your research, please cite:

```bibtex
@inproceedings{du2027editmed,
  title={EDIT-Med: Prescription Editing Decisions Informed by Individualized Context and Cohort Transition Memory},
  author={Du, Houji and Liu, Qidong and Chen, Luodi and Zhu, Yuanshao and Zhang, Ni and Li, Chen and Li, Ye},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

Results may vary slightly across hardware, CUDA, and library versions.
