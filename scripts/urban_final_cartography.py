"""Publication cartography for existing urban priority-infrastructure products.

This module changes presentation only. Source vectors and rasters are read-only.
"""
from __future__ import annotations

from matplotlib.ticker import FuncFormatter


LEGEND_CONTRACTS = {
    "priority_percent_vector": {"label": "Superficie coincidente (%)", "units": "%", "limits": (0.0, 100.0)},
    "ssp_fraction": {"label": "Fracción de escenarios coincidentes (adimensional, 0–1)", "units": "adimensional", "limits": (0.0, 1.0)},
    "ice": {"label": "ICE experimental (adimensional, 0–1)", "units": "adimensional", "limits": (0.0, 1.0)},
    "hand": {"label": "HAND (m)", "units": "m", "limits": None},
}

POINT_LABELS = {
    "road_stream_intersection_candidate": "Cruce geométrico vialidad–cauce",
    "road_through_priority_sector": "Vialidad dentro de sector prioritario",
    "sector_interior_representative": "Punto representativo del sector",
    "nearest_stream_to_sector_candidate": "Punto del cauce próximo al sector",
}

POINT_STYLES = {
    "road_stream_intersection_candidate": ("#d7191c", "X"),
    "road_through_priority_sector": ("#762a83", "o"),
    "sector_interior_representative": ("#1a9641", "s"),
    "nearest_stream_to_sector_candidate": ("#2c7bb6", "^"),
}


def validate_legend_contract(variable: str, *, units: str, vmin=None, vmax=None) -> dict:
    """Validate semantic agreement between a displayed variable, units and scale."""
    if variable not in LEGEND_CONTRACTS:
        raise ValueError(f"Unknown cartographic variable: {variable}")
    contract = LEGEND_CONTRACTS[variable]
    if units != contract["units"]:
        raise ValueError(f"{variable} requires units {contract['units']!r}, got {units!r}")
    limits = contract["limits"]
    if limits is not None and (vmin, vmax) != limits:
        raise ValueError(f"{variable} requires display limits {limits}")
    if limits is None and ((vmin is None) != (vmax is None) or
                           (vmin is not None and vmin >= vmax)):
        raise ValueError("HAND visual limits must be supplied as an increasing pair")
    return dict(contract)


def short_sector_label(sector_id: str) -> str:
    """Map a stable full sector ID to its requested short map label."""
    value = str(sector_id)
    suffix = value.rsplit("S", 1)[-1]
    if not suffix.isdigit() or len(suffix) != 3:
        raise ValueError(f"Unexpected sector ID: {value}")
    return f"S{suffix}"


def metric_tick_formatter():
    """Return a Spanish thousands formatter for projected metric coordinates."""
    return FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "."))


def point_categories(criteria: str) -> list[str]:
    """Translate all retained point criteria without dropping multi-criteria."""
    tokens = [x.strip() for x in str(criteria).split(";") if x.strip()]
    return [POINT_LABELS[x] for x in tokens if x in POINT_LABELS]
