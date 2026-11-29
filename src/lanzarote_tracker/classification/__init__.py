"""Clasificacion frente/espaldas y deduccion de llegada o salida."""

from __future__ import annotations

from lanzarote_tracker.classification.annotations import (
    ClipLabel,
    append_label,
    frames_by_clip,
    load_labels,
    usable_labels,
)
from lanzarote_tracker.classification.arrival_departure import (
    FlightPhase,
    PhaseDecider,
    PhaseDecision,
    infer_phase,
)
from lanzarote_tracker.classification.base import Orientation, OrientationClassifier
from lanzarote_tracker.classification.bow import BowOrientationClassifier
from lanzarote_tracker.classification.cnn import CnnOrientationClassifier
from lanzarote_tracker.classification.factory import create_classifier
from lanzarote_tracker.classification.metrics import (
    balanced_accuracy,
    by_clip,
    confusion,
    majority_baseline,
    mean_and_deviation,
)

__all__ = [
    "ClipLabel",
    "append_label",
    "frames_by_clip",
    "load_labels",
    "usable_labels",
    "FlightPhase",
    "PhaseDecider",
    "PhaseDecision",
    "infer_phase",
    "Orientation",
    "OrientationClassifier",
    "BowOrientationClassifier",
    "CnnOrientationClassifier",
    "create_classifier",
    "balanced_accuracy",
    "by_clip",
    "confusion",
    "majority_baseline",
    "mean_and_deviation",
]
