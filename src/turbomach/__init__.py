"""turbomach: jet-engine Brayton-cycle station solver and cutaway thermal-flow visualizer."""

from .physics import EngineResult, Station, isa_atmosphere, solve_engine
from .presets import (
    PRESET_KEYS,
    PRESET_LIST,
    Preset,
    analysis_json,
    get_preset,
    list_presets,
    simulate,
    telemetry,
)

__version__ = "1.0.0"
__all__ = [
    "PRESET_KEYS", "PRESET_LIST", "EngineResult", "Preset", "Station", "analysis_json", "get_preset",
    "isa_atmosphere", "list_presets", "simulate", "solve_engine", "telemetry",
]
