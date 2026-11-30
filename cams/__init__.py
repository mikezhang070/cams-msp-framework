"""CAMS: Condition-Aware Measurement Stability Framework."""

from .core import (
    analyze,
    fit_hls_reml,
    cams_rhb_test,
    compute_core_stats,
    multiverse_audit,
    design_power_check,
)

__all__ = [
    "analyze",
    "fit_hls_reml",
    "cams_rhb_test",
    "compute_core_stats",
    "multiverse_audit",
    "design_power_check",
    "__version__",
]
__version__ = "1.0.0"
