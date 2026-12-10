"""Micro-batch gradient accumulation, norm clipping, and alkali dosage advisor."""

from .contracts import (
    AlkaliDosageAdvice,
    BatchExecutionRequest,
    BatchStepResult,
    PlannedFormulaUpdate,
    ScrubScheduleConfig,
)
from .service import (
    ScrubSchedulerService,
    clip_gradient_vector,
    compute_decayed_lr,
)

__all__ = [
    "AlkaliDosageAdvice",
    "BatchExecutionRequest",
    "BatchStepResult",
    "PlannedFormulaUpdate",
    "ScrubScheduleConfig",
    "ScrubSchedulerService",
    "clip_gradient_vector",
    "compute_decayed_lr",
]
