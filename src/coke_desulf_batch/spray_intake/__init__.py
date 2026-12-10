"""Spray-stage telemetry intake, bypass masking, and meter-window slicing."""

from .contracts import (
    IntakeSummary,
    IntakeWindowPolicy,
    MaskedMicroBatch,
    SprayReading,
)
from .service import (
    SprayIntakeService,
    canonical_reading_key,
    coerce_spray_reading,
    is_slot_active,
    make_bypass_padding_slot,
)

__all__ = [
    "IntakeSummary",
    "IntakeWindowPolicy",
    "MaskedMicroBatch",
    "SprayIntakeService",
    "SprayReading",
    "canonical_reading_key",
    "coerce_spray_reading",
    "is_slot_active",
    "make_bypass_padding_slot",
]
