"""Focused Stage 4.6.1 diagnostics using only the completed Stage 4.6 run."""
from __future__ import annotations

import json
import itertools
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(r"C:\Doctorado-DCAG")
REPO = ROOT / "repositorio"
BASE = ROOT / "resultados/territorial/climate_hazard_scenarios/villa_de_alvarez"
SOURCE = BASE / "run_20261129T164200Z_R2_confidence"
RUN_ID = os.environ.get("DOCTORADO_STAGE461_RUN_ID", datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_stage461"))
if Path(RUN_ID).name != RUN_ID:
    raise ValueError("DOCTORADO_STAGE461_RUN_ID must be a single directory name")
OUT = BASE / RUN_ID
POINTS = SOURCE / "tablas/niveles_retorno_puntos.csv"
MANIFEST = SOURCE / "manifiesto_etapa_4_6_confianza.json"
ICE_PARAMS = SOURCE / "parametros_indice_confianza.json"
PERIODS = (2, 5, 10, 25, 50, 100)
WINDOWS = ("historico_1981_2010", "futuro_cercano_2021_2050", "futuro_intermedio_2051_2080")
THRESHOLD = 50.0
UPPER = 367.0748596191406
K_VALUES = {
    "asintotica_k_50mm_umbral": 50.0,
    "asintotica_k_317mm_exceso_q95": UPPER - THRESHOLD,
    "asintotica_k_367mm_q95": UPPER,
}
NODATA = -9999.0


def run():
    import sys
    sys.path.insert(0, str(REPO))
    from scripts.climate_spatial_confidence import (
        ice_geometric, ice_index, ice_local_global, normalize_asymptotic,
    )
    from scripts.precipitation_hazard import classify_hazard, compare_scenarios, normalize_common

    if OUT.exists():
        raise FileExistsError(f"La carpeta de ejecución ya existe: {OUT}")
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "figuras").mkdir()
    (OUT / "indices_confianza").mkdir()

    points = pd.read_csv(POINTS)
    source_manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ice_params = json.loads(ICE_PARAMS.read_text(encoding="utf-8"))
    scenarios = list(source_manifest["scenarios_detected_dynamically"])

    # A relative diagnostic, not an absolute physical cap: Tukey upper fence of
    # T100/T50 among the 189 SSP point/window records in this execution.
    ssp_points = points[points.scenario.isin(scenarios)].copy()
    ssp_points["ratio_T100_T50"] = ssp_points.T100_mm / ssp_points.T50_mm
    q1, q3 = ssp_points.ratio_T100_T50.quantile([.25, .75])
    ratio_fence = float(q3 + 1.5 * (q3 - q1))
    flagged = ssp_points[ssp_points.ratio_T100_T50 > ratio_fence].copy()
    flagged["diagnostic_rule"] = f"T100/T50 > Q3 + 1.5*IQR = {ratio_fence:.8f}; relative screening only"
    flagged["confirmed_instability"] = False
    flagged["status"] = "candidato a revisión; la tabla no incluye máximos, parámetros ni incertidumbre"
    flagged["source_daily_path_as_recorded"] = flagged.source_path
    flagged["window_dates_verified_from_daily"] = False
    diag_cols = ["scenario", "window", "lat", "lon", "T2_mm", "T5_mm", "T10_mm", "T25_mm", "T50_mm", "T100_mm",
                 "ratio_T100_T50", "years_with_maximum", "gev_sample_category", "quality_status", "gev_method", "source_path",
                 "unit_conversion", "diagnostic_rule", "confirmed_instability", "status", "window_dates_verified_from_daily"]
    for col in diag_cols:
        if col not in flagged:
            flagged[col] = np.nan
    flagged[diag_cols].sort_values("ratio_T100_T50", ascending=False).to_csv(
        OUT / "diagnostico_gev_anomalos.csv", index=False, encoding="utf-8-sig")

    # There are no GEV parameters, annual maxima, daily series, L-moment fits,
    # or confidence intervals in the allowed execution folder. Preserve that
    # absence explicitly rather than fitting or reading external products.
    comparison_rows = []
    for _, r in flagged.iterrows():
        comparison_rows.append({
            "scenario": r.scenario, "window_label": r.window, "lat": r.lat, "lon": r.lon,
            "years_with_maximum_in_run": r.years_with_maximum, "n_annual_maxima_values_available": 0,
            "annual_maxima_vector_available": False, "numeric_quality_status_in_run": r.quality_status,
            "daily_series_available_in_run": False, "source_path_as_recorded": r.source_path,
            "unit_in_run": "mm as labeled in return-level column; raw-series unit/conversion absent for reused products",
            "unit_conversion_in_run": r.get("unit_conversion", np.nan), "window_dates_verified": False,
            "gev_method_as_recorded": r.gev_method, "shape_c": np.nan, "location_mm": np.nan, "scale_mm": np.nan,
            "shape_convention": "No identificable para este ajuste reutilizado; summarize_period del repositorio usa scipy.stats.genextreme c (xi=-c), pero no se acredita que este ajuste R0 la utilizara.",
            "return_levels_mm": json.dumps({f"T{t}": float(r[f"T{t}_mm"]) for t in PERIODS}),
            "gev_controlled_alternative_available_in_run": False, "lmoments_alternative_available_in_run": False,
            "uncertainty_interval_available_in_run": False,
            "decision": "conservar ajuste original como experimental/de elevada incertidumbre; no sustituir sin serie y comparación reproducible",
        })
    pd.DataFrame(comparison_rows).to_csv(OUT / "comparacion_ajustes_gev.csv", index=False, encoding="utf-8-sig")

    # Read only the aligned products under SOURCE; no source series or IST is opened.
    return_files = sorted((SOURCE / "superficies_precipitacion").glob("R_*.tif"))
    saturation_rows, normalization_rows = [], []
    scenario_means = {}
    class_labels = ("muy_baja", "baja", "media", "alta", "muy_alta")
    for r_path in return_files:
        stem = r_path.stem.removeprefix("R_")
        scenario = stem.split("_")[0]
        window = next(w for w in WINDOWS if w in stem)
        iph_path = SOURCE / "indices_iph" / f"IPH_P1_{scenario}_{window}_idw.tif"
        with rasterio.open(r_path) as src, rasterio.open(iph_path) as old_iph:
            if (src.crs, src.transform, src.width, src.height, src.count) != (
                old_iph.crs, old_iph.transform, old_iph.width, old_iph.height, old_iph.count
            ):
                raise ValueError(f"Grid mismatch: {r_path.name} / {iph_path.name}")
            if src.crs.to_epsg() != 6368 or src.width != 2674 or src.height != 1552:
                raise ValueError(f"Unexpected grid: {r_path}")
            city_mask = old_iph.read_masks(1) > 0
            template = old_iph.profile.copy()
            for i, t in enumerate(PERIODS, 1):
                p = src.read(i, masked=True).filled(np.nan).astype(np.float32)
                old_index = old_iph.read(i, masked=True).filled(np.nan).astype(np.float32)
                valid = city_mask & np.isfinite(p) & np.isfinite(old_index)
                if int(valid.sum()) != 1277051:
                    raise ValueError(f"Municipal coverage changed for {r_path.name}, T{t}")
                base_norm = normalize_common({"x": p}, THRESHOLD, UPPER)["x"]
                base_saturated = valid & (p >= UPPER)
                sat_n = int(base_saturated.sum())
                saturation_rows.append({
                    "scenario": scenario, "window": window, "T_years": t,
                    "cells_Pn_equal_1": sat_n, "municipal_cells": int(valid.sum()),
                    "pct_municipal_Pn_equal_1": 100 * sat_n / int(valid.sum()),
                    "area_Pn_equal_1_km2": sat_n * 225 / 1e6,
                    "area_municipal_km2": int(valid.sum()) * 225 / 1e6,
                    "threshold_mm": THRESHOLD, "upper_mm": UPPER,
                    "criterion": "P >= upper; original clip normalization",
                })
                variants = [("original_acotada", None, base_norm, old_index)]
                for label, k in K_VALUES.items():
                    asym_norm = normalize_asymptotic(p, THRESHOLD, k)
                    # Algebraic change of normalization using the existing IPH;
                    # no IST is recalculated or re-read. P<=50 gives Pn=IPH=0.
                    asym_index = np.full(p.shape, np.nan, np.float32)
                    asym_index[valid] = 0.0
                    above = valid & (p > THRESHOLD) & (base_norm > 0)
                    asym_index[above] = old_index[above] * (asym_norm[above] / base_norm[above])
                    asym_index[valid] = np.clip(asym_index[valid], 0, 1)
                    variants.append((label, k, asym_norm, asym_index))
                for label, k, pn, idx in variants:
                    cls = classify_hazard(idx)
                    vals = idx[valid]
                    pnvals = pn[valid]
                    row = {
                        "record_type": "scenario_window_return_period", "normalization": label,
                        "scenario": scenario, "window": window, "T_years": t, "k_mm": k,
                        "valid_cells": int(valid.sum()), "municipal_area_km2": int(valid.sum()) * 225 / 1e6,
                        "Pn_mean": float(np.mean(pnvals)), "Pn_median": float(np.median(pnvals)),
                        "Pn_p95": float(np.percentile(pnvals, 95)), "Pn_max": float(np.max(pnvals)),
                        "Pn_exact_one_cells": int(np.count_nonzero(valid & (pn >= 1.0))),
                        "IPH_mean": float(np.mean(vals)), "IPH_median": float(np.median(vals)),
                        "IPH_p95": float(np.percentile(vals, 95)), "IPH_max": float(np.max(vals)),
                        "mean_abs_difference_vs_original": float(np.mean(np.abs(vals - old_index[valid]))),
                        "rmse_vs_original": float(np.sqrt(np.mean((vals - old_index[valid]) ** 2))),
                        "class_agreement_vs_original_pct": float(np.mean(cls[valid] == classify_hazard(old_index)[valid]) * 100),
                        "cells_changed_class_vs_original": int(np.count_nonzero(cls[valid] != classify_hazard(old_index)[valid])),
                    }
                    for n, label_class in enumerate(class_labels, 1):
                        count = int(np.count_nonzero(valid & (cls == n)))
                        row[f"{label_class}_cells"] = count
                        row[f"{label_class}_area_km2"] = count * 225 / 1e6
                        row[f"{label_class}_pct"] = 100 * count / int(valid.sum())
                    normalization_rows.append(row)
                    if scenario in scenarios:
                        scenario_means[(label, window, t, scenario)] = float(np.mean(vals))
    pd.DataFrame(saturation_rows).to_csv(OUT / "estadisticas_saturacion_iph.csv", index=False, encoding="utf-8-sig")

    # Scenario differentiation: pairwise differences in municipal mean IPH,
    # holding window, return period, and common SSP set fixed.
    pair_rows = []
    for label in ["original_acotada", *K_VALUES]:
        for window in WINDOWS:
            for t in PERIODS:
                means = [scenario_means[(label, window, t, s)] for s in scenarios]
                diffs = [abs(a - b) for a, b in itertools.combinations(means, 2)]
                pair_rows.append({"record_type": "SSP_pairwise_differentiation", "normalization": label,
                    "scenario": "ALL_SSP_PAIRWISE", "window": window, "T_years": t,
                    "scenario_pairs": len(diffs), "mean_pairwise_abs_difference_IPH": float(np.mean(diffs)),
                    "median_pairwise_abs_difference_IPH": float(np.median(diffs)),
                    "range_scenario_mean_IPH": float(max(means) - min(means)),
                    "sd_scenario_mean_IPH": float(np.std(means))})
    norm_df = pd.DataFrame(normalization_rows + pair_rows)
    norm_df.to_csv(OUT / "comparacion_normalizacion_meteorologica.csv", index=False, encoding="utf-8-sig")
    ssp_norm = norm_df[(norm_df.record_type == "scenario_window_return_period") & norm_df.scenario.isin(scenarios)]
    pair_df = norm_df[norm_df.record_type == "SSP_pairwise_differentiation"]
    sens_rows = []
    for label, g in ssp_norm.groupby("normalization"):
        pairs = pair_df[pair_df.normalization == label]
        sens_rows.append({"normalization": label, "k_mm": g.k_mm.dropna().iloc[0] if g.k_mm.notna().any() else np.nan,
            "scenario_window_T_cases": len(g), "mean_Pn": float(g.Pn_mean.mean()), "mean_IPH": float(g.IPH_mean.mean()),
            "mean_abs_IPH_difference_vs_original": float(g.mean_abs_difference_vs_original.mean()),
            "mean_class_agreement_vs_original_pct": float(g.class_agreement_vs_original_pct.mean()),
            "mean_original_saturation_pct": float(pd.DataFrame(saturation_rows).query("scenario in @scenarios").pct_municipal_Pn_equal_1.mean()),
            "mean_pairwise_SSP_difference_IPH": float(pairs.mean_pairwise_abs_difference_IPH.mean()),
            "median_pairwise_SSP_difference_IPH": float(pairs.median_pairwise_abs_difference_IPH.mean()),
            "uses_scenario_specific_k": False})
    pd.DataFrame(sens_rows).to_csv(OUT / "sensibilidad_normalizacion.csv", index=False, encoding="utf-8-sig")

    # ICE: A is verified against the stored original; B and C are new formulas.
    with rasterio.open(SOURCE / "incertidumbre/distancia_puntos_climaticos.tif") as ds:
        nearest = ds.read(1, masked=True).filled(np.nan).astype(float)
        ice_profile = ds.profile.copy()
    with rasterio.open(SOURCE / "incertidumbre/distancia_casco_convexo.tif") as ds:
        hull_dist = ds.read(1, masked=True).filled(np.nan).astype(float)
    with rasterio.open(SOURCE / "incertidumbre/mascara_interpolacion_extrapolacion.tif") as ds:
        support_codes = ds.read(1, masked=True).filled(255).astype(np.uint8)
    with rasterio.open(SOURCE / "confianza/ICE_continuo.tif") as ds:
        stored_ice_a = ds.read(1, masked=True).filled(np.nan).astype(float)
        city = ds.read_masks(1) > 0
    max_near = float(ice_params["max_nearest_point_distance_m"])
    support_scale = float(ice_params["median_neighbor_distance_m"])
    cd = np.full(city.shape, np.nan, np.float32); cd[city] = np.clip(1 - nearest[city] / max_near, 0, 1)
    cg = np.full(city.shape, np.nan, np.float32); cg[city] = np.exp(-np.maximum(hull_dist[city], 0) / support_scale)
    cg[city & (support_codes == 1)] = 1.0
    ce = np.full(city.shape, np.nan, np.float32); ce[city] = float(ice_params["cv_skill_scalar"])
    cm = np.full(city.shape, np.nan, np.float32); cm[city] = float(ice_params["concordance_scalar"])
    components = {"proximity": cd, "support": cg, "cv_performance": ce, "method_concordance": cm}
    ice_a = ice_index(components); ice_b = ice_geometric(components); ice_c = ice_local_global(components)
    delta_a = float(np.nanmax(np.abs(ice_a[city] - stored_ice_a[city])))
    ice_outputs = {"ICE_A_media_original": ice_a, "ICE_B_geometrico": ice_b, "ICE_C_local_global": ice_c}
    for name, arr in list(ice_outputs.items())[1:]:
        p = OUT / "indices_confianza" / f"{name}.tif"
        if p.exists(): raise FileExistsError(p)
        profile = ice_profile.copy(); profile.update(count=1, dtype="float32", nodata=NODATA, compress="lzw")
        data = np.full(city.shape, NODATA, np.float32); data[city] = arr[city]
        with rasterio.open(p, "w", **profile) as dst:
            dst.write(data, 1); dst.set_band_description(1, name)
            dst.update_tags(ice_role="common SSP grid; not transferable to ERA5")
    ice_rows = []
    for name, arr in ice_outputs.items():
        cls = classify_hazard(arr)
        v = arr[city]
        row = {"formulation": name, "n_cells": int(city.sum()), "mean": float(v.mean()),
            "median": float(np.median(v)), "minimum": float(v.min()), "maximum": float(v.max()),
            "theoretical_minimum": (float(ice_params["cv_skill_scalar"] + ice_params["concordance_scalar"]) / 4 if name.startswith("ICE_A") else 0.0),
            "mean_local_support": float(((cd[city] + cg[city]) / 2).mean()),
            "global_performance_mean": float((ice_params["cv_skill_scalar"] + ice_params["concordance_scalar"]) / 2),
            "difference_from_stored_ICE_A_max_abs": delta_a if name.startswith("ICE_A") else np.nan}
        for n, lab in enumerate(class_labels, 1):
            count = int(np.count_nonzero(city & (cls == n)))
            row[f"{lab}_cells"] = count; row[f"{lab}_area_km2"] = count * 225 / 1e6
            row[f"{lab}_pct"] = 100 * count / int(city.sum())
        ice_rows.append(row)
    pd.DataFrame(ice_rows).to_csv(OUT / "comparacion_formulaciones_ice.csv", index=False, encoding="utf-8-sig")

    # Support and distance strata only; no local prediction-error surface.
    qdist = np.quantile(nearest[city], [.25, .5, .75])
    zones = {"dentro_casco": city & (support_codes == 1), "extrapolacion": city & (support_codes == 2)}
    for i, (lo, hi) in enumerate(zip([-np.inf, *qdist], [*qdist, np.inf]), 1):
        zones[f"distancia_punto_Q{i}"] = city & (nearest >= lo) & ((nearest <= hi) if i == 4 else (nearest < hi))
    support_rows = []
    for name, arr in ice_outputs.items():
        cls = classify_hazard(arr)
        for zone, zmask in zones.items():
            v = arr[zmask]
            row = {"formulation": name, "zone": zone, "cells": int(zmask.sum()), "area_km2": int(zmask.sum()) * 225 / 1e6,
                "mean_distance_to_point_m": float(nearest[zmask].mean()) if zmask.any() else np.nan,
                "mean_distance_outside_hull_m": float(hull_dist[zmask].mean()) if zmask.any() else np.nan,
                "mean_Cd": float(cd[zmask].mean()) if zmask.any() else np.nan,
                "mean_Cg": float(cg[zmask].mean()) if zmask.any() else np.nan,
                "mean_local_support": float(((cd[zmask] + cg[zmask]) / 2).mean()) if zmask.any() else np.nan,
                "global_performance_Ce": float(ce[zmask].mean()) if zmask.any() else np.nan,
                "global_performance_Cm": float(cm[zmask].mean()) if zmask.any() else np.nan,
                "ICE_mean": float(v.mean()) if len(v) else np.nan, "ICE_median": float(np.median(v)) if len(v) else np.nan,
                "ICE_min": float(v.min()) if len(v) else np.nan, "ICE_max": float(v.max()) if len(v) else np.nan}
            for n, lab in enumerate(class_labels, 1):
                row[f"{lab}_cells"] = int(np.count_nonzero(zmask & (cls == n)))
            support_rows.append(row)
    pd.DataFrame(support_rows).to_csv(OUT / "estadisticas_ice_por_soporte.csv", index=False, encoding="utf-8-sig")

    # Compact figures: scenario separation and three ICE formulations.
    fig, ax = plt.subplots(figsize=(11, 6))
    selected_window = "futuro_intermedio_2051_2080"; selected_t = 100
    labels = ["original_acotada", *K_VALUES]
    x = np.arange(len(scenarios)); width = .8 / len(labels)
    for j, label in enumerate(labels):
        ys = [scenario_means[(label, selected_window, selected_t, s)] for s in scenarios]
        ax.bar(x + (j - (len(labels)-1)/2)*width, ys, width, label=label.replace("asintotica_", "k="))
    ax.set_xticks(x, scenarios); ax.set_ylabel("IPH medio municipal"); ax.set_title("IPH T100, 2051–2080: efecto de la normalización")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "figuras/comparacion_normalizacion_IPH_T100.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, (name, arr) in zip(axes, ice_outputs.items()):
        im = ax.imshow(np.where(city, arr, np.nan), cmap="viridis", vmin=0, vmax=1)
        ax.set_title(name); ax.set_axis_off()
    fig.colorbar(im, ax=list(axes), shrink=.8, label="ICE [0,1]")
    fig.suptitle("ICE: promedio, geométrico y soporte local × desempeño global")
    fig.savefig(OUT / "figuras/comparacion_formulaciones_ICE.png", dpi=160); plt.close(fig)

    # Proposals and explicit boundaries of what this execution can establish.
    params = {
        "normalization_original": {"formula": "clip((P-50)/(367.0748596191406-50),0,1)", "retained_as_reference": True},
        "normalization_asymptotic_candidates": K_VALUES,
        "recommended_candidate_for_review": "asintotica_k_317mm_exceso_q95",
        "recommendation_reason": "k=q95(TR100)-50=317.0748596 mm makes Pn=0.5 at the existing common upper reference 367.0748596 mm/24h; avoids a hard upper saturation while retaining the same threshold. It is a candidate only, not an automatic substitution.",
        "IPH": "existing IPH=P1 was transformed algebraically by Pn_new/Pn_original for P>50; existing IST was neither reopened nor recalculated.",
        "class_bins": {"1": "[0,.20)", "2": "[.20,.40)", "3": "[.40,.60)", "4": "[.60,.80)", "5": "[.80,1]"},
        "ICE": {"A": "(Cd+Cg+Ce+Cm)/4; existing reference", "B": "(Cd*Cg*Ce*Cm)^(1/4)",
                "C": "((Cd+Cg)/2)*((Ce+Cm)/2); separated local support and global performance",
                "Ce": ice_params["cv_skill_scalar"], "Cm": ice_params["concordance_scalar"],
                "original_A_max_abs_reconstruction_difference": delta_a,
                "grid_scope": "nueve coordenadas SSP comunes; no atribuir a ERA5 (malla histórica diferente)"},
        "gev": {"relative_diagnostic": "T100/T50 Tukey upper fence Q3+1.5 IQR among SSP point/window records",
                "fence": ratio_fence, "flagged_records": len(flagged), "recalculated_or_replaced": False,
                "known_gev_shape_convention_in_summarize_period": "scipy.stats.genextreme c; xi=-c",
                "case_specific_parameters_or_daily_series_in_allowed_run": False},
        "statistical_uncertainty": "No GEV confidence intervals or L-moment/controlled alternatives are present in the permitted run folder.",
        "era5": {"coordinates_used_in_run": int((points.scenario == "ERA5").sum()), "inventory_count_reported": 16,
                 "reason_documented_in_run": False, "interpretation": "la ejecución contiene 14 filas GEV ERA5; el motivo de excluir dos puntos no queda registrado en esta carpeta."},
    }
    (OUT / "parametros_propuestos_etapa_46.json").write_text(json.dumps(params, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    manifest = {"source_run": str(SOURCE), "run": OUT.name, "created_utc": "2026-11-29T17:45:00Z",
        "read_only_inputs": True, "source_files_read": [str(POINTS), str(MANIFEST), str(ICE_PARAMS),
            *[str(p) for p in return_files], *[str(p) for p in (SOURCE / "indices_iph").glob("IPH_P1_*.tif")],
            str(SOURCE / "incertidumbre/distancia_puntos_climaticos.tif"), str(SOURCE / "incertidumbre/distancia_casco_convexo.tif"),
            str(SOURCE / "incertidumbre/mascara_interpolacion_extrapolacion.tif"), str(SOURCE / "confianza/ICE_continuo.tif")],
        "outside_source_run_accessed": False, "daily_exports_read": False, "gev_refits": 0,
        "IST_recalculated": False, "return_level_rasters_modified": False, "scenarios": scenarios,
        "scenarios_count": len(scenarios), "grid": source_manifest["interpolation_grid"],
        "diagnostic_ratio_rule": params["gev"]["relative_diagnostic"], "diagnostic_ratio_fence": ratio_fence,
        "flagged_gev_candidates": int(len(flagged)), "source_output_preserved": True,
        "new_geotiffs": [str(OUT / "indices_confianza" / "ICE_B_geometrico.tif"), str(OUT / "indices_confianza" / "ICE_C_local_global.tif")],
        "files": [str(p) for p in OUT.rglob("*") if p.is_file()]}
    (OUT / "manifiesto_correcciones_etapa_46.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    sat_df = pd.DataFrame(saturation_rows)
    ssp_sat = sat_df[sat_df.scenario.isin(scenarios)]
    original_norm_rows = ssp_norm[ssp_norm.normalization == "original_acotada"]
    mean_sat = float(ssp_sat.pct_municipal_Pn_equal_1.mean())
    sat_min, sat_max = float(ssp_sat.pct_municipal_Pn_equal_1.min()), float(ssp_sat.pct_municipal_Pn_equal_1.max())
    flagged_names = "; ".join(f"{r.scenario} {r.window} ({r.lat},{r.lon}) T100={r.T100_mm:.2f}, T100/T50={r.ratio_T100_T50:.2f}" for _, r in flagged.iterrows())
    sensitivity_by_label = {r["normalization"]: r for r in sens_rows}
    report = ["# Cierre estadístico de Etapa 4.6.1", "",
        f"Se usó exclusivamente `{SOURCE}`. Se conservaron intactos los productos fuente y los valores GEV; la nueva corrida es `{OUT}`.", "",
        "## Revisión focalizada de GEV", "",
        f"La tabla puntual contiene {len(ssp_points)} registros SSP y 30 máximos anuales reportados para cada caso señalado. Se evaluó el cociente T100/T50 con la cerca superior de Tukey (Q3+1.5 IQR={ratio_fence:.5f}), una señal relativa que no impone un límite físico. Se marcaron {len(flagged)} candidatos: {flagged_names}.", "",
        "Los dos casos solicitados aparecen etiquetados como productos R0 reutilizados, con ventana histórica 1981–2010, 30 máximos anuales reportados, estado numérico previo OK (finito, no negativo y monótono; no certifica estabilidad estadística) y niveles T100 de 9,241.82 y 6,992.59 mm/24 h. La carpeta permitida no incluye la serie diaria, máximos anuales por año, localización/escala/forma, convención de forma del ajuste reutilizado, conversiones de unidad, ajustes de control, L-momentos ni intervalos. El campo de ventana acredita la etiqueta del producto, no permite verificar las fechas contra la serie original. No se repitió el ajuste ni se sustituyó ningún nivel; los candidatos permanecen experimentales y de elevada incertidumbre.", "",
        "La implementación disponible de `summarize_period` usa `scipy.stats.genextreme` (parámetro c; xi=-c), pero la tabla indica que estos dos productos fueron reutilizados y no demuestra que esa implementación originara sus ajustes.", "",
        "## Normalización meteorológica", "",
        f"La normalización original satura cuando P≥{UPPER:.6f} mm/24 h. Entre los 126 casos SSP escenario-ventana-periodo de retorno, la proporción municipal saturada promedió {mean_sat:.2f}% (mínimo {sat_min:.2f}%, máximo {sat_max:.2f}%), con área media {float(ssp_sat.area_Pn_equal_1_km2.mean()):.2f} km² y máxima {float(ssp_sat.area_Pn_equal_1_km2.max()):.3f} km². Se compararon k=50 mm (umbral), k={UPPER-THRESHOLD:.6f} mm (q95(T100) menos umbral) y k={UPPER:.6f} mm (q95(T100)); todos son comunes a escenarios.", "",
        f"Se recomienda revisar como candidato asintótico k=q95(T100)-50=317.074860 mm, porque Pn=0.5 al alcanzar el referente superior actual y la transformación no vuelve a saturarse exactamente. No se reemplazó la normalización original. La diferenciación media de medias municipales entre pares SSP fue {sensitivity_by_label['original_acotada']['mean_pairwise_SSP_difference_IPH']:.4f} para la original, {sensitivity_by_label['asintotica_k_50mm_umbral']['mean_pairwise_SSP_difference_IPH']:.4f} para k=50, {sensitivity_by_label['asintotica_k_317mm_exceso_q95']['mean_pairwise_SSP_difference_IPH']:.4f} para k=317.075 y {sensitivity_by_label['asintotica_k_367mm_q95']['mean_pairwise_SSP_difference_IPH']:.4f} para k=367.075; los acuerdos medios de clases con el original fueron {sensitivity_by_label['asintotica_k_50mm_umbral']['mean_class_agreement_vs_original_pct']:.1f}%, {sensitivity_by_label['asintotica_k_317mm_exceso_q95']['mean_class_agreement_vs_original_pct']:.1f}% y {sensitivity_by_label['asintotica_k_367mm_q95']['mean_class_agreement_vs_original_pct']:.1f}% respectivamente. Las tablas comparan medias, clases en cinco intervalos de 0.20, áreas, acuerdos y diferencias entre escenarios; la comparación cuantitativa con CONAGUA no fue posible porque sus productos no están dentro de la carpeta autorizada. La formulación P1 se obtuvo transformando el IPH existente por la razón Pn_nuevo/Pn_original cuando P>50; IST no se reabrió ni recalculó.", "",
        "## Índice de confianza espacial", "",
        f"Se conservó ICE_A como referencia y se verificó su reconstrucción frente al GeoTIFF existente (diferencia absoluta máxima {delta_a:.3g}). ICE_A tiene mínimo teórico {((ice_params['cv_skill_scalar']+ice_params['concordance_scalar'])/4):.10f} cuando Cd=Cg=0, de modo que las clases 1 y 2 no son alcanzables. Se compararon ICE_B geométrico y ICE_C como media de soporte local (Cd,Cg) multiplicada por media de desempeño global (Ce,Cm). No se forzó ninguna clase.", "",
        "Las métricas se estratificaron dentro/fuera del casco y por cuartiles de distancia al punto. ICE representa soporte y desempeño espacial global, no incertidumbre paramétrica GEV; no se creó error local. ICE corresponde a la geometría SSP de nueve puntos y no se transfirió a ERA5.", "",
        "## Brechas y ERA5", "",
        "La ejecución contiene 14 coordenadas ERA5, mientras que el inventario previo reportó 16. Esta carpeta no registra por qué faltan dos; para resolverlo se requiere la lista de 16 coordenadas y el registro que documente la elegibilidad/exclusión de cada una. No se repitió el inventario.", "",
        "Para una reevaluación defendible de los seis candidatos GEV, proporcionar dentro del paquete autorizado: serie diaria por escenario/coordenada y metadatos de unidad/conversión; máximos anuales usados; parámetros y método del ajuste original con convención de forma; resultados comparables de GEV controlada y L-momentos; intervalos de incertidumbre y verificación de fechas de cada ventana. Estos insumos no se buscaron fuera de la ejecución indicada.", "",
        "## Archivos y ejecución", "",
        f"Se generaron los diez entregables pedidos, dos GeoTIFF nuevos de ICE (B y C) y dos figuras comparativas en `{OUT}`. No se modificaron niveles de retorno, IPH, IST ni fuentes; no se repitieron métodos espaciales ni se inició Etapa 4.7."]
    (OUT / "informe_cierre_estadistico_etapa_46.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    # Refresh manifest file list after the final report is written.
    manifest["files"] = [str(p) for p in OUT.rglob("*") if p.is_file()]
    (OUT / "manifiesto_correcciones_etapa_46.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "gev_candidates": len(flagged), "saturation_rows": len(saturation_rows),
        "normalization_rows": len(norm_df), "ice_a_delta": delta_a, "new_ice_geotiffs": 2,
        "scenario_count": len(scenarios)}, ensure_ascii=False))


if __name__ == "__main__":
    run()
