"""Small reusable operations for the municipal urban cartography stage."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from rasterio.features import geometry_mask
from scipy.ndimage import label


def select_by_geostat_keys(frame, keys: Mapping[str, str]):
    """Select exact geo-statistical codes as strings, preserving source columns."""
    selected = frame
    for column, value in keys.items():
        if column not in selected.columns:
            raise KeyError(f"Missing geo-statistical key: {column}")
        selected = selected[selected[column].astype(str).str.strip().str.zfill(len(str(value))) == str(value)]
    return selected.copy()


def reproject_clip(frame, target_crs, clip_geometry=None):
    """Reproject, then select intersecting features without changing attributes."""
    if frame.crs is None:
        raise ValueError("Source vector has no CRS")
    out = frame.to_crs(target_crs).copy()
    if clip_geometry is not None:
        out = out.loc[out.geometry.intersects(clip_geometry)].copy()
        out.geometry = out.geometry.intersection(clip_geometry)
        out = out.loc[out.geometry.notna() & ~out.geometry.is_empty].copy()
    return out


def center_mask(geometries: Sequence, out_shape, transform):
    """Rasterize polygon membership by pixel center (all_touched=False)."""
    return geometry_mask([g.__geo_interface__ for g in geometries if g is not None and not g.is_empty],
                         out_shape=out_shape, transform=transform, invert=True, all_touched=False)


def categorical_area_summary(values, valid, domain, *, cell_area_m2):
    """Return category, valid-zero and NoData areas for an explicitly rasterized domain."""
    values = np.asarray(values)
    valid = np.asarray(valid, dtype=bool) & np.asarray(domain, dtype=bool)
    domain = np.asarray(domain, dtype=bool)
    if values.shape != valid.shape or values.shape != domain.shape:
        raise ValueError("values, valid and domain must have identical shapes")
    out = []
    for code in sorted(np.unique(values[valid]).tolist()):
        cells = int(np.count_nonzero(valid & (values == code)))
        out.append({"category": int(code) if np.issubdtype(type(code), np.integer) else code,
                    "cells": cells, "area_km2": cells * cell_area_m2 / 1_000_000,
                    "domain_percent": 100 * cells / max(int(domain.sum()), 1)})
    nodata = int(np.count_nonzero(domain & ~valid))
    out.append({"category": "NoData", "cells": nodata,
                "area_km2": nodata * cell_area_m2 / 1_000_000,
                "domain_percent": 100 * nodata / max(int(domain.sum()), 1)})
    return out


def connected_components(mask, *, connectivity=8):
    """Label priority-cell clusters; 8-connectivity joins diagonal neighbors."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    if connectivity == 8:
        structure[:] = 1
    labels, count = label(mask, structure=structure)
    clusters = []
    for cid in range(1, count + 1):
        rows, cols = np.where(labels == cid)
        clusters.append({"component": cid, "cells": int(len(rows)),
                         "row_min": int(rows.min()), "row_max": int(rows.max()),
                         "col_min": int(cols.min()), "col_max": int(cols.max()),
                         "row_mean": float(rows.mean()), "col_mean": float(cols.mean())})
    clusters.sort(key=lambda row: (-row["cells"], row["row_min"], row["col_min"]))
    return labels, clusters


def pixel_center_xy(transform, row: float, col: float):
    return transform * (col + 0.5, row + 0.5)
