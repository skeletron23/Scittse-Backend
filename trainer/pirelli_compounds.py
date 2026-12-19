"""Pirelli compound (C0-C6) mappings, regulation eras, and circuit priors (2020-2026).

FastF1 exposes only the weekend-relative labels (SOFT / MEDIUM / HARD /
INTERMEDIATE / WET). Mapping those labels to Pirelli's actual compound spec
lets the tyre degradation model share physical wear rates across circuits
(for example, HARD at Silverstone is C1, whereas HARD at Monaco is C3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Default nominal dry allocation when an event isn't listed explicitly
# (HARD, MEDIUM, SOFT)
DEFAULT_ALLOCATION = ("C2", "C3", "C4")

# Known typical circuit allocations (HARD, MEDIUM, SOFT) for 2020-2026.
# Year-specific overrides below handle years where Pirelli shifted a step softer/harder.
CIRCUIT_BASE_ALLOCATIONS: dict[str, tuple[str, str, str]] = {
    "bahrain": ("C1", "C2", "C3"),
    "sakhir": ("C2", "C3", "C4"),
    "saudi_arabian": ("C2", "C3", "C4"),
    "australian": ("C2", "C3", "C4"),
    "japanese": ("C1", "C2", "C3"),
    "chinese": ("C2", "C3", "C4"),
    "miami": ("C2", "C3", "C4"),
    "emilia_romagna": ("C3", "C4", "C5"),
    "monaco": ("C3", "C4", "C5"),
    "spanish": ("C1", "C2", "C3"),
    "canadian": ("C3", "C4", "C5"),
    "austrian": ("C3", "C4", "C5"),
    "styrian": ("C2", "C3", "C4"),
    "british": ("C1", "C2", "C3"),
    "70th_anniversary": ("C2", "C3", "C4"),
    "hungarian": ("C3", "C4", "C5"),
    "belgian": ("C2", "C3", "C4"),
    "dutch": ("C1", "C2", "C3"),
    "italian": ("C3", "C4", "C5"),
    "tuscan": ("C1", "C2", "C3"),
    "russian": ("C3", "C4", "C5"),
    "eifel": ("C2", "C3", "C4"),
    "portuguese": ("C1", "C2", "C3"),
    "turkish": ("C1", "C2", "C3"),
    "azerbaijan": ("C3", "C4", "C5"),
    "singapore": ("C3", "C4", "C5"),
    "french": ("C2", "C3", "C4"),
    "united_states": ("C2", "C3", "C4"),
    "mexico_city": ("C3", "C4", "C5"),
    "mexican": ("C2", "C3", "C4"),
    "sao_paulo": ("C2", "C3", "C4"),
    "brazilian": ("C2", "C3", "C4"),
    "las_vegas": ("C3", "C4", "C5"),
    "qatar": ("C1", "C2", "C3"),
    "abu_dhabi": ("C3", "C4", "C5"),
    "madrid": ("C2", "C3", "C4"),
}

# Notable year-specific Pirelli nomination overrides
YEAR_OVERRIDES: dict[tuple[int, str], tuple[str, str, str]] = {
    (2023, "australian"): ("C2", "C3", "C4"),
    (2024, "australian"): ("C3", "C4", "C5"),
    (2025, "australian"): ("C3", "C4", "C5"),
    (2025, "emilia_romagna"): ("C4", "C5", "C6"),
    (2025, "monaco"): ("C4", "C5", "C6"),
    (2025, "canadian"): ("C4", "C5", "C6"),
    (2025, "british"): ("C2", "C3", "C4"),
    (2025, "belgian"): ("C1", "C3", "C4"),
    (2023, "hungarian"): ("C3", "C4", "C5"),
    (2023, "italian"): ("C3", "C4", "C5"),
    (2023, "belgian"): ("C2", "C3", "C4"),
    (2023, "dutch"): ("C1", "C2", "C3"),
    (2023, "united_states"): ("C2", "C3", "C4"),
    (2023, "mexico_city"): ("C3", "C4", "C5"),
    (2023, "sao_paulo"): ("C2", "C3", "C4"),
    (2023, "qatar"): ("C1", "C2", "C3"),
}

# Numeric hardness ordinal (lower = softer/faster/higher deg, higher = harder/more durable)
C_COMPOUND_HARDNESS: dict[str, int] = {
    "C6": 0,
    "C5": 1,
    "C4": 2,
    "C3": 3,
    "C2": 4,
    "C1": 5,
    "C0": 6,
    "INTERMEDIATE": -1,
    "WET": -2,
}

# Domain prior: surface abrasiveness & lateral/thermal tyre stress (0.65 low - 1.35 high)
CIRCUIT_ABRASIVENESS: dict[str, float] = {
    "bahrain": 1.35,
    "spanish": 1.30,
    "japanese": 1.30,
    "british": 1.25,
    "qatar": 1.28,
    "dutch": 1.18,
    "tuscan": 1.22,
    "portuguese": 1.12,
    "french": 1.15,
    "united_states": 1.15,
    "sao_paulo": 1.10,
    "belgian": 1.12,
    "chinese": 1.10,
    "hungarian": 1.05,
    "austrian": 1.02,
    "styrian": 1.02,
    "emilia_romagna": 0.96,
    "australian": 0.92,
    "miami": 0.90,
    "italian": 0.85,
    "saudi_arabian": 0.82,
    "azerbaijan": 0.80,
    "singapore": 0.85,
    "canadian": 0.78,
    "las_vegas": 0.75,
    "mexico_city": 0.82,
    "abu_dhabi": 0.95,
    "monaco": 0.65,
}

# Typical green-flag pit lane loss in seconds (entry -> exit delta vs. racing lap)
CIRCUIT_PIT_LOSS_S: dict[str, float] = {
    "bahrain": 23.0,
    "saudi_arabian": 20.5,
    "australian": 19.5,
    "japanese": 23.0,
    "chinese": 22.5,
    "miami": 21.0,
    "emilia_romagna": 28.0,
    "monaco": 19.5,
    "spanish": 22.0,
    "canadian": 19.5,
    "austrian": 21.0,
    "british": 21.0,
    "hungarian": 21.5,
    "belgian": 22.5,
    "dutch": 19.0,
    "italian": 24.5,
    "azerbaijan": 20.5,
    "singapore": 29.0,
    "united_states": 21.0,
    "mexico_city": 22.0,
    "sao_paulo": 21.5,
    "las_vegas": 20.5,
    "qatar": 24.0,
    "abu_dhabi": 21.5,
}


@dataclass(frozen=True)
class CircuitProfile:
    key: str
    reg_era: str
    abrasiveness: float
    pit_loss_s: float
    allocation_hms: tuple[str, str, str]  # (HARD, MEDIUM, SOFT)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def get_reg_era(year: int) -> str:
    if year <= 2021:
        return "HYBRID_13IN"
    if year <= 2025:
        return "GROUND_EFFECT_18IN"
    return "ACTIVE_AERO_2026"


def _match_circuit_key(event_name: str) -> str:
    slug = slugify(event_name)
    for key in sorted(CIRCUIT_BASE_ALLOCATIONS.keys(), key=len, reverse=True):
        if key in slug:
            return key
    return slug.replace("_grand_prix", "")


def get_circuit_profile(year: int, event_name: str) -> CircuitProfile:
    key = _match_circuit_key(event_name)
    alloc = YEAR_OVERRIDES.get((year, key), CIRCUIT_BASE_ALLOCATIONS.get(key, DEFAULT_ALLOCATION))
    return CircuitProfile(
        key=key,
        reg_era=get_reg_era(year),
        abrasiveness=CIRCUIT_ABRASIVENESS.get(key, 1.0),
        pit_loss_s=CIRCUIT_PIT_LOSS_S.get(key, 22.0),
        allocation_hms=alloc,
    )


def map_to_c_compound(year: int, event_name: str, relative_compound: str | None) -> tuple[str | None, int | None]:
    """Map FastF1 relative compound label to (c_compound, hardness_ordinal)."""
    if not relative_compound:
        return None, None
    comp = str(relative_compound).strip().upper()
    if comp in ("INTERMEDIATE", "WET"):
        return comp, C_COMPOUND_HARDNESS[comp]
    profile = get_circuit_profile(year, event_name)
    hard_c, med_c, soft_c = profile.allocation_hms
    mapping = {"HARD": hard_c, "MEDIUM": med_c, "SOFT": soft_c}
    c_comp = mapping.get(comp)
    if c_comp is None:
        return None, None
    return c_comp, C_COMPOUND_HARDNESS.get(c_comp)


def estimate_fuel_burn_s_per_lap(total_laps: int) -> float:
    """Approximate fuel-mass lap-time sensitivity (s/lap) assuming ~105 kg start fuel.

    F1 rule of thumb: ~0.030-0.035 s/kg (~1.6-2.0 kg/lap -> ~0.032-0.055 s/lap on
    typical 50-72 lap Grands Prix, slightly lower on very short sprint-length races).
    """
    if total_laps <= 0:
        return 0.035
    fuel_kg_per_lap = 105.0 / float(max(30, total_laps))
    # ~0.022s/kg blended conservatively across modern power units
    return round(max(0.025, min(0.065, fuel_kg_per_lap * 0.022)), 4)
