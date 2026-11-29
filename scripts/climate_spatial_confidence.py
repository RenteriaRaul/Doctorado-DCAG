"""Spatial interpolation and confidence helpers for Sustax climate surfaces.

Uses SciPy methods and keeps extrapolated predictions distinguishable from
convex-hull interpolation. This module does not clip or repair predictions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator, griddata
from scipy.spatial import Delaunay, QhullError, cKDTree


def discover_scenarios(scenario_values):
    """Return dynamically discovered SSP names and independent ERA5 flag."""
    values = sorted({str(x).strip().upper() for x in scenario_values
                     if pd.notna(x) and str(x).strip()})
    return {"ssp": [x for x in values if x.startswith("SSP")],
            "era5_present": "ERA5" in values,
            "other": [x for x in values if x != "ERA5" and not x.startswith("SSP")]}


def _validate(points, values=None):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3 or not np.isfinite(p).all():
        raise ValueError("points must be a finite (n>=3, 2) array")
    if len(np.unique(p, axis=0)) != len(p):
        raise ValueError("points must have unique coordinates")
    if values is not None:
        v = np.asarray(values, dtype=float)
        if v.ndim != 1 or len(v) != len(p) or not np.isfinite(v).all():
            raise ValueError("values must be a finite vector aligned with points")
    return p, None if values is None else v


def inside_convex_hull(points, queries):
    p, _ = _validate(points)
    q = np.asarray(queries, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError("queries must have shape (m, 2)")
    try:
        return Delaunay(p).find_simplex(q) >= 0
    except QhullError as exc:
        raise ValueError("point geometry cannot define a 2D convex hull") from exc


def idw_predict(points, values, queries, power=2.0):
    p, v = _validate(points, values)
    q = np.asarray(queries, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("queries must be a finite (m, 2) array")
    if not np.isfinite(power) or power <= 0:
        raise ValueError("power must be positive and finite")
    distances, indices = cKDTree(p).query(q, k=len(p))
    out = np.empty(len(q), dtype=float)
    exact = distances[:, 0] <= 1e-10
    out[exact] = v[indices[exact, 0]]
    if (~exact).any():
        d = np.maximum(distances[~exact], np.finfo(float).tiny)
        weights = d ** (-power)
        weights /= weights.sum(axis=1, keepdims=True)
        out[~exact] = np.sum(weights * v[indices[~exact]], axis=1)
    return out


def linear_predict(points, values, queries):
    p, v = _validate(points, values)
    q = np.asarray(queries, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2:
        raise ValueError("queries must have shape (m, 2)")
    # Same scipy.griddata linear method used by scripts.interpolation.
    try:
        return np.asarray(griddata(p, v, q, method="linear"), dtype=float)
    except (QhullError, ValueError) as exc:
        raise ValueError(f"linear interpolation failed: {exc}") from exc


def rbf_predict(points, values, queries, kernel="thin_plate_spline", smoothing=0.0):
    p, v = _validate(points, values)
    q = np.asarray(queries, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("queries must be a finite (m, 2) array")
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("smoothing must be finite and nonnegative")
    center = p.mean(axis=0)
    scale = p.std(axis=0)
    if np.any(scale <= 0):
        raise ValueError("point coordinates must span both axes")
    model = RBFInterpolator((p-center)/scale, v, kernel=kernel,
                            smoothing=smoothing, degree=1)
    return np.asarray(model((q-center)/scale), dtype=float)


def validate_return_levels(levels, periods=(2, 5, 10, 25, 50, 100), atol=1e-8):
    vals = np.asarray([levels[str(t)] if str(t) in levels else levels[t]
                       for t in periods], dtype=float)
    finite = bool(np.isfinite(vals).all())
    nonnegative = finite and bool((vals >= 0).all())
    monotone = finite and bool((np.diff(vals) >= -atol).all())
    return {"finite": finite, "nonnegative": nonnegative,
            "monotone": monotone, "values": vals}


def ice_index(components, weights=None):
    """Weighted mean of normalized confidence components, preserving NaN."""
    names = ("proximity", "support", "cv_performance", "method_concordance")
    if any(name not in components for name in names):
        raise ValueError("all four ICE components are required")
    arrays = [np.asarray(components[n], dtype=float) for n in names]
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("ICE components must share shape")
    if weights is None:
        w = np.full(4, .25, dtype=float)
    else:
        w = np.asarray([weights[n] for n in names], dtype=float)
    if not np.isfinite(w).all() or (w < 0).any() or not np.isclose(w.sum(), 1):
        raise ValueError("ICE weights must be finite, nonnegative, and sum to 1")
    valid = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    if any(((a[valid] < 0) | (a[valid] > 1)).any() for a in arrays):
        raise ValueError("ICE components must be normalized to [0, 1]")
    out = np.full(arrays[0].shape, np.nan, dtype=np.float32)
    if valid.any():
        out[valid] = np.average(np.stack([a[valid] for a in arrays]), axis=0, weights=w)
    return out


def normalize_asymptotic(precipitation, threshold=50.0, k=317.0748596191406):
    """Asymptotic precipitation normalization; NaN remains missing."""
    threshold, k = float(threshold), float(k)
    if not np.isfinite([threshold, k]).all() or threshold < 0 or k <= 0:
        raise ValueError("threshold must be nonnegative and k positive and finite")
    p = np.asarray(precipitation, dtype=float)
    out = np.full(p.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(p)
    x = np.maximum(p[valid] - threshold, 0.0)
    out[valid] = (x / (x + k)).astype(np.float32)
    return out


def _ice_arrays(components):
    names = ("proximity", "support", "cv_performance", "method_concordance")
    if any(name not in components for name in names):
        raise ValueError("all four ICE components are required")
    arrays = [np.asarray(components[name], dtype=float) for name in names]
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("ICE components must share shape")
    valid = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    if any(((a[valid] < 0) | (a[valid] > 1)).any() for a in arrays):
        raise ValueError("ICE components must be normalized to [0, 1]")
    return arrays, valid


def ice_geometric(components):
    """Geometric four-component ICE; this retains zero local support as zero."""
    arrays, valid = _ice_arrays(components)
    out = np.full(arrays[0].shape, np.nan, dtype=np.float32)
    if valid.any():
        stack = np.stack([a[valid] for a in arrays])
        out[valid] = np.prod(stack, axis=0) ** 0.25
    return out


def ice_local_global(components):
    """Separate local support mean from global-performance mean, then multiply."""
    arrays, valid = _ice_arrays(components)
    out = np.full(arrays[0].shape, np.nan, dtype=np.float32)
    if valid.any():
        local = (arrays[0][valid] + arrays[1][valid]) / 2.0
        global_performance = (arrays[2][valid] + arrays[3][valid]) / 2.0
        out[valid] = local * global_performance
    return out


def classify_ice(values):
    """Classes 1..5 for [0,.2), [.2,.4), [.4,.6), [.6,.8), [.8,1]."""
    a = np.asarray(values, dtype=float)
    out = np.zeros(a.shape, dtype=np.uint8)
    valid = np.isfinite(a) & (a >= 0) & (a <= 1)
    out[valid] = np.searchsorted(np.array([.2, .4, .6, .8]), a[valid], side="right") + 1
    return out


def error_metrics(observed, predicted):
    obs, pred = np.asarray(observed, float), np.asarray(predicted, float)
    ok = np.isfinite(obs) & np.isfinite(pred)
    if not ok.any():
        return {"n_valid": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan}
    e = pred[ok] - obs[ok]
    return {"n_valid": int(ok.sum()), "mae": float(np.mean(np.abs(e))),
            "rmse": float(np.sqrt(np.mean(e**2))), "bias": float(np.mean(e))}


def leave_one_out_predictions(points, values, method):
    """LOO predictions and support flags for linear, IDW, or RBF."""
    p, v = _validate(points, values)
    if method not in {"linear", "idw", "rbf"}:
        raise ValueError("method must be linear, idw, or rbf")
    pred = np.full(len(p), np.nan, dtype=float)
    inside = np.zeros(len(p), dtype=bool)
    predictor = {"linear": linear_predict, "idw": idw_predict,
                 "rbf": rbf_predict}[method]
    for i in range(len(p)):
        keep = np.arange(len(p)) != i
        train_p, train_v, query = p[keep], v[keep], p[i:i+1]
        try:
            inside[i] = bool(inside_convex_hull(train_p, query)[0])
        except ValueError:
            inside[i] = False
        try:
            pred[i] = float(predictor(train_p, train_v, query)[0])
        except (ValueError, QhullError, np.linalg.LinAlgError):
            pass
    return {"predictions": pred, "inside_remaining_hull": inside,
            "observed": v.copy(), "errors": pred-v}
