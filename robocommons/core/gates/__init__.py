"""Static gates on authored task code, run before or alongside validation.

The gates are in :mod:`robocommons.core.gates.structural_gates`; the scans
they share, including :func:`analyze_code`, are in
:mod:`robocommons.core.gates.spatial_analyzer`. The goal-strategy check on
the plan itself is in ``TaskPlan.validate``.
"""
from robocommons.core.gates.spatial_analyzer import (
    ContainmentViolation,
    LiteralZViolation,
    SpatialAnalysis,
    WorkspaceViolation,
    analyze_code,
    scan_container_relative_placements,
    scan_literal_z_placements,
    scan_workspace_placements,
)
from robocommons.core.gates.structural_gates import (
    GateResult,
    run_g2_codegen_gate,
    run_g3_phase5_gate,
    run_g3b_literal_z_gate,
    run_g3_workspace_gate,
    run_g4_containment_gate,
    run_g5_commit_gate,
)

__all__ = [
    "ContainmentViolation",
    "LiteralZViolation",
    "SpatialAnalysis",
    "WorkspaceViolation",
    "analyze_code",
    "scan_container_relative_placements",
    "scan_literal_z_placements",
    "scan_workspace_placements",
    "GateResult",
    "run_g2_codegen_gate",
    "run_g3_phase5_gate",
    "run_g3b_literal_z_gate",
    "run_g3_workspace_gate",
    "run_g4_containment_gate",
    "run_g5_commit_gate",
]
