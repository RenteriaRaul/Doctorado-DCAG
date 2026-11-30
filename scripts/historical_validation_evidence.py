"""Point/polygon coverage helpers for historical flood evidence audits.

These helpers report the spatial support of evidence without rasterizing it,
altering source geometries, or treating missing observations as non-events.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from shapely.ops import unary_union


def _projected_union(boundaries: gpd.GeoDataFrame, metric_crs: str | int):
    if boundaries.crs is None:
        raise ValueError("municipal boundaries must declare a CRS")
    projected = boundaries.to_crs(metric_crs)
    geom = unary_union([g for g in projected.geometry if g is not None and not g.is_empty])
    if geom.is_empty or geom.area <= 0:
        raise ValueError("municipal boundary geometry is empty or has no area")
    return projected, geom


def point_coverage(points: gpd.GeoDataFrame, boundaries: gpd.GeoDataFrame,
                   metric_crs: str | int = "EPSG:6368") -> gpd.GeoDataFrame:
    """Return projected evidence points with inside flag and distance to boundary.

    Distances are metres in the requested projected CRS. Point coverage is not
    converted to areal coverage.
    """
    if points.crs is None:
        raise ValueError("evidence points must declare a CRS")
    _, boundary = _projected_union(boundaries, metric_crs)
    projected = points.to_crs(metric_crs).copy()
    projected["inside_municipality"] = projected.geometry.map(boundary.covers)
    projected["distance_to_municipality_m"] = projected.geometry.map(boundary.distance)
    return projected


def polygon_coverage(evidence: gpd.GeoDataFrame, boundaries: gpd.GeoDataFrame,
                     metric_crs: str | int = "EPSG:6368") -> dict:
    """Return intersection area and municipal coverage for polygon evidence."""
    if evidence.crs is None:
        raise ValueError("evidence polygons must declare a CRS")
    _, boundary = _projected_union(boundaries, metric_crs)
    projected = evidence.to_crs(metric_crs)
    evidence_union = unary_union([g for g in projected.geometry if g is not None and not g.is_empty])
    if evidence_union.is_empty:
        return {"municipal_area_m2": float(boundary.area), "intersection_area_m2": 0.0,
                "coverage_pct": 0.0, "n_evidence_polygons": 0}
    area = float(boundary.intersection(evidence_union).area)
    return {"municipal_area_m2": float(boundary.area), "intersection_area_m2": area,
            "coverage_pct": 100.0 * area / float(boundary.area),
            "n_evidence_polygons": int(len(evidence))}


def plot_point_evidence_map(boundaries: gpd.GeoDataFrame, points: gpd.GeoDataFrame,
                            output_path: str | Path, *, title: str,
                            note: str, metric_crs: str | int = "EPSG:6368",
                            label_column: str | None = None) -> Path:
    """Plot municipal boundary and point evidence; never implies area coverage."""
    projected_boundary, _ = _projected_union(boundaries, metric_crs)
    projected_points = point_coverage(points, boundaries, metric_crs)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 8))
    projected_boundary.plot(ax=ax, facecolor="#f3f1e9", edgecolor="#263746", linewidth=1.4)
    if not projected_points.empty:
        if "evidence_type" in projected_points.columns:
            colors = projected_points.evidence_type.map({"rain_gauge": "#b33b32", "event_grid_point": "#176b87"}).fillna("#7c5aa6")
        else:
            colors = "#176b87"
        ax.scatter(projected_points.geometry.x, projected_points.geometry.y, c=colors,
                   s=36, edgecolors="white", linewidths=.5, zorder=3)
        if label_column and label_column in projected_points.columns:
            for _, row in projected_points.iterrows():
                ax.annotate(str(row[label_column]), (row.geometry.x, row.geometry.y),
                            xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_xlabel(f"Este (m), {metric_crs}")
    ax.set_ylabel("Norte (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=.2)
    ax.text(.02, .02, note, transform=ax.transAxes, va="bottom", ha="left",
            fontsize=8, bbox={"facecolor": "white", "alpha": .9, "edgecolor": "#aaa"})
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output
