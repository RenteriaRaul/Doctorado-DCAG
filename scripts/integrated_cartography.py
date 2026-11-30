"""Small, auditable raster operations for integrated cartography (Stage 4.8.3).

This module only derives masks/statistics from existing aligned products. It does
not fit models, interpolate, or change any source raster.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import rasterio
from rasterio.features import rasterize


def index_scenario_products(records: Iterable[dict], *, variable: str) -> dict[tuple[str, str, int], dict]:
    """Index one product family by explicit scenario/window/return-period metadata."""
    result = {}
    for row in records:
        if row.get("variable") != variable:
            continue
        scenario, window, period = row.get("scenario"), row.get("window"), row.get("return_period_years")
        if not scenario or not window or period is None:
            continue
        key = (str(scenario), str(window), int(period))
        if key in result:
            raise ValueError(f"Duplicate scenario product key: {key}")
        result[key] = row
    return result


def shared_period_limits(index: dict[tuple[str, str, int], dict], period: int) -> tuple[float, float]:
    """Read a catalog-declared common precipitation color range for one return period."""
    rows = [row for key, row in index.items() if key[2] == int(period)]
    if not rows:
        raise ValueError(f"No scenario/window products for T{period}")
    lower, upper = [], []
    for row in rows:
        try:
            a, b = float(row["vmin"]), float(row["vmax"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing documented shared color limits for T{period}") from exc
        if not (np.isfinite(a) and np.isfinite(b) and b > a):
            raise ValueError(f"Invalid catalog color limits for T{period}: {(a, b)}")
        lower.append(a); upper.append(b)
    return min(lower), max(upper)


def validate_grid(reference: dict, candidate: dict, *, label="candidate") -> None:
    """Fail closed unless CRS, shape and affine transform are exactly equal."""
    if reference["crs"] != candidate["crs"]:
        raise ValueError(f"CRS mismatch for {label}: {candidate['crs']} != {reference['crs']}")
    if tuple(reference["shape"]) != tuple(candidate["shape"]):
        raise ValueError(f"Shape mismatch for {label}: {candidate['shape']} != {reference['shape']}")
    if not np.allclose(tuple(reference["transform"]), tuple(candidate["transform"]), rtol=0, atol=0):
        raise ValueError(f"Transform mismatch for {label}")


def classify_index(values, valid=None, breaks=(0.2, 0.4, 0.6, 0.8)):
    """Apply the project's existing five equal-width 0–1 thematic classes."""
    x = np.asarray(values, dtype=np.float32)
    mask = np.isfinite(x) if valid is None else np.asarray(valid, dtype=bool) & np.isfinite(x)
    if x.shape != mask.shape:
        raise ValueError("Values and validity mask must have the same shape")
    if np.any((x[mask] < 0) | (x[mask] > 1)):
        raise ValueError("Index classes require valid values in [0, 1]")
    out = np.zeros(x.shape, dtype=np.uint8)
    out[mask] = np.digitize(x[mask], np.asarray(breaks), right=False).astype(np.uint8) + 1
    return out, mask


def high_hazard_mask(classes, valid=None, high_codes=(4, 5)):
    """Return high/very-high cells and an explicit valid mask."""
    c = np.asarray(classes)
    m = np.isfinite(c) if valid is None else np.asarray(valid, dtype=bool) & np.isfinite(c)
    return np.isin(c, tuple(high_codes)) & m, m


def scenario_coincidence(class_arrays: Sequence, valid_masks: Sequence, *, threshold=4):
    """Count high/very-high classifications on cells valid in every scenario.

    Returns count (uint8, 255 outside common coverage), fraction (float32,
    NaN outside common coverage), and the common seven-scenario mask.
    """
    if len(class_arrays) != 7 or len(valid_masks) != 7:
        raise ValueError("Persistence requires exactly seven SSP scenario arrays")
    arrays = [np.asarray(a) for a in class_arrays]
    masks = [np.asarray(m, dtype=bool) for m in valid_masks]
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays) or any(m.shape != shape for m in masks):
        raise ValueError("All scenario arrays and masks must share one grid")
    common = np.logical_and.reduce(masks)
    count = np.zeros(shape, dtype=np.uint8)
    for a in arrays:
        count += ((a >= threshold) & common).astype(np.uint8)
    count[~common] = 255
    fraction = np.full(shape, np.nan, dtype=np.float32)
    fraction[common] = count[common] / 7.0
    return count, fraction, common


def combine_masks(masks: Sequence, valid_masks: Sequence | None = None):
    """Intersect boolean criteria without treating unavailable data as false."""
    if not masks:
        raise ValueError("At least one criterion mask is required")
    ms = [np.asarray(m, dtype=bool) for m in masks]
    if any(m.shape != ms[0].shape for m in ms):
        raise ValueError("Criterion masks must share one grid")
    if valid_masks is None:
        valid = np.ones(ms[0].shape, dtype=bool)
    else:
        vs = [np.asarray(v, dtype=bool) for v in valid_masks]
        if len(vs) != len(ms) or any(v.shape != ms[0].shape for v in vs):
            raise ValueError("Each criterion requires a matching validity mask")
        valid = np.logical_and.reduce(vs)
    result = np.logical_and.reduce(ms) & valid
    return result, valid


def rasterize_urban(geometries: Iterable, *, shape, transform, all_touched=False):
    """Rasterize official urban polygons onto the reference grid."""
    geoms = [g for g in geometries if g is not None and not g.is_empty]
    if not geoms:
        raise ValueError("No valid urban geometries supplied")
    return rasterize(((g, 1) for g in geoms), out_shape=shape, transform=transform,
                     fill=0, dtype="uint8", all_touched=all_touched).astype(bool)


def area_summary(mask, valid, *, cell_area_m2, domain_mask=None):
    """Cell area summary, with coverage and denominator stated explicitly."""
    m = np.asarray(mask, dtype=bool)
    v = np.asarray(valid, dtype=bool)
    if m.shape != v.shape:
        raise ValueError("Mask and validity arrays must share one grid")
    domain = np.ones(m.shape, dtype=bool) if domain_mask is None else np.asarray(domain_mask, bool)
    if domain.shape != m.shape:
        raise ValueError("Domain mask must share the raster grid")
    valid_domain = v & domain
    n_domain = int(domain.sum())
    n_valid = int(valid_domain.sum())
    n_hit = int((m & valid_domain).sum())
    return {"celdas_dominio": n_domain, "celdas_validas": n_valid, "celdas_objetivo": n_hit,
            "superficie_objetivo_km2": n_hit * cell_area_m2 / 1e6,
            "porcentaje_dominio": 100.0 * n_hit / n_domain if n_domain else None,
            "porcentaje_cobertura_valida": 100.0 * n_valid / n_domain if n_domain else None}


def write_aligned_raster(path, values, reference_path, *, valid, nodata, dtype,
                         description, lineage, tags=None):
    """Write one new aligned GeoTIFF; refuse overwriting every existing path."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite: {path}")
    data = np.asarray(values, dtype=dtype)
    valid = np.asarray(valid, dtype=bool)
    if data.shape != valid.shape:
        raise ValueError("Values and validity mask must share one grid")
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(reference_path) as ref:
        profile = ref.profile.copy()
        if data.shape != (ref.height, ref.width):
            raise ValueError("Output shape does not match reference raster")
        use_tiles = ref.width >= 16 and ref.height >= 16
        profile.update(driver="GTiff", count=1, dtype=np.dtype(dtype).name, nodata=nodata,
                       compress="LZW", tiled=use_tiles, BIGTIFF="IF_SAFER")
        if use_tiles:
            profile.update(blockxsize=min(256, max(16, (ref.width // 16) * 16)),
                           blockysize=min(256, max(16, (ref.height // 16) * 16)))
        else:
            profile.pop("blockxsize", None); profile.pop("blockysize", None)
        out = np.full(data.shape, nodata, dtype=dtype)
        out[valid] = data[valid]
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(out, 1)
            dst.set_band_description(1, description)
            dst.update_tags(AREA_OR_POINT="Area", lineage_json=json.dumps(lineage, ensure_ascii=False))
            if tags:
                dst.update_tags(**{str(k): str(v) for k, v in tags.items()})
    return path

