"""EDIT-Med: prescription editing for longitudinal medication recommendation.

Modules
-------
config      training configuration, model variants, experiment registry
data        canonical patient records, transition examples, batching
benchmark   loading the processed benchmark files and the fixed split
encoders    patient-context encoders and medication-specific evidence retrieval
cohort      training-only cohort transition memory
model       the EDIT-Med model (Keep/Add scoring and revision-size heads)
losses      directional supervision and revision-level consistency objectives
decoding    revision-size calibration and prescription decoding
evaluation  metrics, DDI diagnostics, bootstrap evaluation, result tables
trainer     training loop and the full train/evaluate pipeline
utils       shared I/O, seeding, device, and environment helpers
"""
from .benchmark import (
    load_ddi_tensor,
    load_mrdtr_processed_bundle,
    mrdtr_official_split,
    mrdtr_processed_filenames,
)
from .config import (
    ARCHITECTURE_VERSION,
    ExperimentDefinition,
    ModelVariantConfig,
    TrainingConfig,
    apply_overrides,
    experiment_registry,
)
from .data import CanonicalBundle, CanonicalPatient, CanonicalVisit
from .model import EditMedModel
from .trainer import train_fold_experiment

__all__ = [
    "ARCHITECTURE_VERSION",
    "CanonicalBundle",
    "CanonicalPatient",
    "CanonicalVisit",
    "EditMedModel",
    "ExperimentDefinition",
    "ModelVariantConfig",
    "TrainingConfig",
    "apply_overrides",
    "experiment_registry",
    "load_ddi_tensor",
    "load_mrdtr_processed_bundle",
    "mrdtr_official_split",
    "mrdtr_processed_filenames",
    "train_fold_experiment",
]
