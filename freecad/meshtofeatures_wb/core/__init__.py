# SPDX-License-Identifier: LGPL-2.1-or-later
"""meshtofeatures: reverse-engineer analytic surfaces from triangle meshes.

FreeCAD-independent geometry core of a (working title) FreeCAD
reverse-engineering addon. Pipeline: mesh -> smooth-region segmentation ->
per-segment primitive fitting with model selection.
"""

from .primitives import Plane, Sphere, Cylinder, Cone, Primitive
from .fitting import FitResult, fit_plane, fit_sphere, fit_cylinder, fit_cone, fit_best
from .segmentation import Segment, segment_mesh
from .pipeline import RecognizedSurface, ReconstructionReport, reconstruct
from .snapping import SnapConfig, SnapAction, SnapResult, snap_report
from .emission import PatchSpec, plan_patches
from .conditioning import (ConditioningReport, RepairReport, condition_mesh,
                           repair_solid)
from .scan import (MIN_SCAN_FACES, NOISE_TRIGGER_FRACTION,
                   estimate_scan_noise, smooth_scan)
from .features import Feature, FeatureReport, detect_features
from .patterns import Pattern, PatternReport, detect_patterns
from .history import (BuildPlan, SketchArc, SketchCircle, SketchLine,
                      fillet_edge_matches, hole_op_properties,
                      loop_to_sketch, plan_history)
from .standards import identify_metric
from .segmentation import (adaptive_angle_threshold, face_curvature,
                           split_by_channels, split_by_curvature,
                           split_by_planes)
from .solidify import (CorrectionOp, add_corrections, apply_corrections,
                       boolean_engine_available, plan_corrections,
                       plan_to_mesh)
from .status import (ExecutionLedger, FeatureRow, attribute_corrections,
                     feature_report, format_feature_report)

__version__ = "0.20.0"
__all__ = [
    "Plane", "Sphere", "Cylinder", "Cone", "Primitive",
    "FitResult", "fit_plane", "fit_sphere", "fit_cylinder", "fit_cone", "fit_best",
    "Segment", "segment_mesh",
    "RecognizedSurface", "ReconstructionReport", "reconstruct",
    "SnapConfig", "SnapAction", "SnapResult", "snap_report",
    "PatchSpec", "plan_patches",
    "ConditioningReport", "condition_mesh",
    "RepairReport", "repair_solid",
    "estimate_scan_noise", "smooth_scan",
    "MIN_SCAN_FACES", "NOISE_TRIGGER_FRACTION",
    "Feature", "FeatureReport", "detect_features",
    "Pattern", "PatternReport", "detect_patterns",
    "BuildPlan", "SketchLine", "SketchArc", "SketchCircle",
    "loop_to_sketch", "plan_history", "hole_op_properties",
    "fillet_edge_matches",
    "identify_metric",
    "adaptive_angle_threshold", "face_curvature", "split_by_curvature",
    "split_by_planes", "split_by_channels",
    "CorrectionOp", "boolean_engine_available", "plan_to_mesh",
    "plan_corrections", "apply_corrections", "add_corrections",
    "ExecutionLedger", "FeatureRow", "attribute_corrections",
    "feature_report", "format_feature_report",
]
