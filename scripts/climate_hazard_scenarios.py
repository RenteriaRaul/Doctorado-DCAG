"""Integración reproducible de series Sustax ERA5/SSP para Etapa 4.6.

Orquesta utilidades permanentes del proyecto. No modifica fuentes ni identifica
modelos/miembros que no estén documentados en los metadatos disponibles.
"""
from __future__ import annotations

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import genextreme

from scripts.sustax.projection import _preparar_serie_proyeccion
from scripts.gev_fit import ajustar_gev_multinicio


PERIODS = {"historico_1981_2010": (1981, 2010),
           "futuro_cercano_2021_2050": (2021, 2050),
           "futuro_intermedio_2051_2080": (2051, 2080)}
RETURN_PERIODS = (2, 5, 10, 25, 50, 100)


def summarize_period(df: pd.DataFrame, value_col: str, start: int, end: int,
                     threshold_mm: float = 50.0,
                     annual_completeness_min: float = 0.90) -> dict:
    """E50, máximos anuales, cobertura de fechas y ajuste GEV del periodo."""
    if end < start or threshold_mm < 0:
        raise ValueError("Ventana o umbral no válidos")
    lo, hi = pd.Timestamp(start, 1, 1), pd.Timestamp(end, 12, 31)
    sub = df.loc[df.date.between(lo, hi), ["date", value_col]].copy()
    duplicate_dates = int(sub.date.duplicated(keep=False).sum())
    sub = sub.drop_duplicates("date", keep=False)
    x = pd.to_numeric(sub[value_col], errors="coerce")
    ok = x.notna() & np.isfinite(x) & (x >= 0)
    sub = sub.loc[ok].copy()
    sub[value_col] = x.loc[ok].to_numpy()
    expected = pd.date_range(lo, hi, freq="D")
    valid_dates = pd.DatetimeIndex(sub.date.drop_duplicates())
    sub["year"] = sub.date.dt.year
    counts = sub.groupby("year").date.nunique()
    expected_by_year = pd.Series({year: len(pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D"))
                                  for year in range(start, end + 1)})
    annual_pct = (counts.reindex(expected_by_year.index, fill_value=0) / expected_by_year) * 100
    admitted_years = annual_pct[annual_pct >= annual_completeness_min * 100].index
    maxima = sub[sub.year.isin(admitted_years)].groupby("year")[value_col].max()
    result = {
        "period_start": start, "period_end": end,
        "expected_days": len(expected), "valid_days": len(valid_dates.intersection(expected)),
        "daily_completeness_pct": 100 * len(valid_dates.intersection(expected)) / len(expected),
        "duplicate_date_rows": duplicate_dates,
        "years_at_90pct_completeness": int((annual_pct >= annual_completeness_min * 100).sum()),
        "minimum_annual_completeness_pct": float(annual_pct.min()),
        "annual_completeness_threshold_pct": annual_completeness_min * 100,
        "years_with_maximum": int(maxima.size),
        "gev_sample_category": ("A" if maxima.size >= 30 else "B" if maxima.size >= 20
                                else "C" if maxima.size >= 10 else "D"),
        "e50_period_eligible_90pct": (100 * len(valid_dates.intersection(expected)) / len(expected)) >= 90,
        "e50_events": int((sub[value_col] >= threshold_mm).sum()),
        "e50_frequency_per_valid_day": float((sub[value_col] >= threshold_mm).mean()) if len(sub) else np.nan,
        "e50_days_per_year": float((sub[value_col] >= threshold_mm).sum() / maxima.size) if maxima.size else np.nan,
        "annual_maxima": maxima.to_dict(),
        "p95_mm": float(sub[value_col].quantile(.95)) if len(sub) else np.nan,
        "p99_mm": float(sub[value_col].quantile(.99)) if len(sub) else np.nan,
        "rx1day_mean_annual_mm": float(maxima.mean()) if maxima.size else np.nan,
    }
    if maxima.size < 10:
        result.update(gev_shape=np.nan, gev_location_mm=np.nan, gev_scale_mm=np.nan,
                      return_levels_mm={str(t): np.nan for t in RETURN_PERIODS},
                      gev_note="Menos de diez máximos anuales admisibles; sin ajuste GEV")
        return result
    try:
        shape, loc, scale = ajustar_gev_multinicio(maxima.to_numpy())
        levels = {str(t): float(genextreme.ppf(1 - 1 / t, shape, loc=loc, scale=scale))
                  for t in RETURN_PERIODS}
        result.update(gev_shape=shape, gev_location_mm=loc, gev_scale_mm=scale,
                      return_levels_mm=levels,
                      gev_note="Estimación experimental; sin incertidumbre de ajuste recuperada")
    except Exception as exc:
        result.update(gev_shape=np.nan, gev_location_mm=np.nan, gev_scale_mm=np.nan,
                      return_levels_mm={str(t): np.nan for t in RETURN_PERIODS},
                      gev_note=f"Ajuste fallido: {exc}")
    return result


def normalize_common(values, lower: float, upper: float) -> dict[str, np.ndarray]:
    """Normalización común, acotada a [0,1] y con NaN preservado."""
    if not np.isfinite([lower, upper]).all() or upper <= lower:
        raise ValueError("Límites de normalización no válidos")
    out = {}
    shape = None
    for key, value in values.items():
        arr = np.asarray(value, dtype=np.float32)
        if shape is not None and arr.shape != shape:
            raise ValueError("Las superficies deben compartir dimensiones")
        shape = arr.shape
        valid = np.isfinite(arr)
        dst = np.full(arr.shape, np.nan, np.float32)
        dst[valid] = np.clip((arr[valid] - lower) / (upper - lower), 0, 1)
        out[key] = dst
    return out


def common_change(a, b):
    """Diferencia absoluta y máscara común, sin reemplazar NoData."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape:
        raise ValueError("Las superficies no están alineadas")
    valid = np.isfinite(x) & np.isfinite(y)
    delta = np.full(x.shape, np.nan, np.float32)
    delta[valid] = (y[valid] - x[valid]).astype(np.float32)
    return delta, valid


def transition_matrix(a, b, valid=None, classes=5):
    """Matriz origen×destino para clases enteras 1..classes."""
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        raise ValueError("Las clases no están alineadas")
    mask = np.isfinite(x) & np.isfinite(y)
    if valid is not None:
        mask &= np.asarray(valid, bool)
    mask &= (x >= 1) & (x <= classes) & (y >= 1) & (y <= classes)
    return np.histogram2d(x[mask], y[mask], bins=classes,
                          range=((.5, classes + .5), (.5, classes + .5)))[0].astype(np.int64)


def parse_point(stem: str) -> str:
    """Quita opcionalmente ID-#### y sufijos sin alterar la coordenada."""
    value = re.sub(r"^ID-\d+_", "", stem)
    return re.sub(r"__(ERA5|SSP\d+)__mm$", "", value)


def run_tables(catalog_csv: str, out_dir: str, production_fragment: str,
               scenarios=None) -> pd.DataFrame:
    """Procesa rutas catalogadas y detecta dinámicamente todos los escenarios SSP."""
    catalog = pd.read_csv(catalog_csv)
    keep = catalog.ruta_copia.astype(str).str.contains(production_fragment, regex=False)
    selected = catalog.loc[keep & catalog.nombre.astype(str).str.endswith(".csv")].copy()
    rows = []
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for item in selected.to_dict("records"):
        name = str(item["nombre"])
        era = "__ERA5__mm.csv" in name
        match = re.search(r"__(ERA5|SSP\d+)__mm\.csv$", name, flags=re.IGNORECASE)
        scenario = match.group(1).upper() if match else None
        if scenario is None:
            continue
        if scenario != "ERA5" and scenarios is not None:
            allowed = {str(value).upper() for value in scenarios}
            if scenario not in allowed:
                continue
        try:
            df, col = _preparar_serie_proyeccion(str(item["ruta_copia"]))
            if "lat" not in df or "lon" not in df:
                raise ValueError("lat/lon ausentes")
            point = parse_point(Path(name).stem)
            for window, (y0, y1) in PERIODS.items():
                if era and window != "historico_1981_2010":
                    continue
                summary = summarize_period(df, col, y0, y1)
                rows.append({"source": scenario, "scenario": scenario,
                             "point": point, "lat": float(df.lat.iloc[0]),
                             "lon": float(df.lon.iloc[0]), "period": window,
                             "source_path": str(item["ruta_copia"]),
                             "original_path": str(item.get("ruta_original", "")),
                             "catalog_sha256": str(item.get("sha256", "")),
                             "declared_units_from_filename": "mm (filename token); provenance not verified",
                             "model_id": "not documented", "member_id": "not documented",
                             "bias_correction": "not documented", "precip_column": col,
                             **{k: v for k, v in summary.items() if k != "annual_maxima"},
                             "annual_maxima_json": json.dumps(summary["annual_maxima"], ensure_ascii=False),
                             "return_levels_json": json.dumps(summary["return_levels_mm"], ensure_ascii=False)})
        except Exception as exc:
            rows.append({"source": scenario, "scenario": scenario,
                         "point": parse_point(Path(name).stem), "period": "ERROR",
                         "source_path": str(item["ruta_copia"]), "error": str(exc)})
    result = pd.DataFrame(rows)
    result.to_csv(out / "estadisticas_series_puntos.csv", index=False, encoding="utf-8-sig")
    return result


def finalize_stage(stats_csv: str, catalog_csv: str, out_dir: str,
                   susceptibility_raster: str, contribution_raster: str) -> dict:
    """Write traceability, period summaries, sampled point support and report."""
    import rasterio
    from pyproj import Transformer
    out = Path(out_dir)
    stats = pd.read_csv(stats_csv)
    stats = stats.loc[stats.period != "ERROR"].copy()
    catalog = pd.read_csv(catalog_csv)
    production = catalog.loc[
        catalog.ruta_copia.astype(str).str.contains(r"results\streamlit\sustax\BY_SCENARIO", regex=False)
        & catalog.categoria.isin(["ERA5 series", "SSP climate series"])
        & catalog.nombre.astype(str).str.endswith(".csv")
        & catalog.nombre.astype(str).str.contains(r"__(?:ERA5|SSP\d+)__mm\.csv$", regex=True)
    ].copy()
    product_path = out / "evaluacion" / "catalogo_productos_utilizados.csv"
    production.to_csv(product_path, index=False, encoding="utf-8-sig")

    summary = (stats.groupby(["source", "period"], dropna=False)
        .agg(points=("point", "nunique"), mean_daily_completeness_pct=("daily_completeness_pct", "mean"),
             min_daily_completeness_pct=("daily_completeness_pct", "min"),
             max_daily_completeness_pct=("daily_completeness_pct", "max"),
             e50_points_at_least_90pct=("e50_period_eligible_90pct", "sum"),
             annual_maxima_min=("years_with_maximum", "min"),
             annual_maxima_max=("years_with_maximum", "max"))
        .reset_index())
    summary.to_csv(out / "evaluacion" / "resumen_fuente_ventana.csv", index=False, encoding="utf-8-sig")
    gev = (stats.groupby(["source", "period", "gev_sample_category"])
           .size().rename("points").reset_index())
    gev.to_csv(out / "evaluacion" / "categorias_muestra_gev.csv", index=False, encoding="utf-8-sig")

    points = stats[["source", "point", "lat", "lon"]].drop_duplicates()
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:6368", always_xy=True)
    xs, ys = transformer.transform(points.lon.to_numpy(), points.lat.to_numpy())
    points["x_6368"], points["y_6368"] = xs, ys
    supports = []
    with rasterio.open(susceptibility_raster) as muni, rasterio.open(contribution_raster) as contrib:
        muni_data = muni.read(1)
        contrib_data = contrib.read(1)
        for rec in points.to_dict("records"):
            mx, my = rec["x_6368"], rec["y_6368"]
            muni_value = np.nan
            if muni.bounds.left <= mx <= muni.bounds.right and muni.bounds.bottom <= my <= muni.bounds.top:
                rr, cc = muni.index(mx, my)
                value = muni_data[rr, cc]
                if value != muni.nodata and np.isfinite(value):
                    muni_value = float(value)
            contribution = None
            if contrib.bounds.left <= mx <= contrib.bounds.right and contrib.bounds.bottom <= my <= contrib.bounds.top:
                rr, cc = contrib.index(mx, my)
                v = int(contrib_data[rr, cc])
                contribution = v if v != contrib.nodata else None
            supports.append({**rec, "sampled_inside_municipal_grid": bool(np.isfinite(muni_value)),
                             "sampled_susceptibility": muni_value,
                             "contribution_raster_value": contribution,
                             "sampled_in_contributing_area": contribution == 1})
    support = pd.DataFrame(supports)
    support.to_csv(out / "dominio_contribuyente" / "soporte_puntual.csv", index=False, encoding="utf-8-sig")

    sets = {name: set(g.point) for name, g in points.groupby("source")}
    ssp_names = sorted(name for name in sets if name.startswith("SSP"))
    ssp_common = set.intersection(*(sets[name] for name in ssp_names)) if ssp_names else set()
    all_common = ssp_common & sets.get("ERA5", set())
    ssp_label = "-".join(ssp_names) if ssp_names else "none"
    pd.DataFrame([{"comparison": f"all-{ssp_label}", "common_points": len(ssp_common),
                   "points": ";".join(sorted(ssp_common))},
                  {"comparison": f"ERA5-and-all-{ssp_label}", "common_points": len(all_common),
                   "points": ";".join(sorted(all_common))}]).to_csv(
        out / "comparaciones" / "puntos_comunes.csv", index=False, encoding="utf-8-sig")

    def pct(v):
        return "ND" if pd.isna(v) else f"{v:.1f}%"
    lines = [
        "# Etapa 4.6 — Integración ERA5 y escenarios SSP",
        "",
        "## Resultado ejecutado",
        "",
        f"Se procesaron {len(stats)} registros fuente-ventana a partir de {len(production)} CSV de producción catalogados. No se accedió a G: ni se recalcularon productos de etapas anteriores.",
        "",
        "Se reutilizaron `scripts/sustax/projection.py` para lectura/normalización de fechas y columna de precipitación, y `scripts/gev_fit.py` para ajustes GEV solo cuando hubo al menos 10 máximos anuales admisibles. Las superficies CONAGUA y susceptibilidad H2–B–T2 se conservaron sin modificación.",
        "",
        "## Cobertura temporal y resultados puntuales",
        "",
    ]
    for row in summary.to_dict("records"):
        lines.append(f"- {row['source']} / {row['period']}: {row['points']} puntos; completitud diaria media {pct(row['mean_daily_completeness_pct'])} (rango {pct(row['min_daily_completeness_pct'])}–{pct(row['max_daily_completeness_pct'])}); puntos E50 con ≥90%: {int(row['e50_points_at_least_90pct'])}; máximos anuales admisibles: {int(row['annual_maxima_min'])}–{int(row['annual_maxima_max'])}.")
    lines += [
        "",
        "Los niveles de retorno por punto y ventana están en `estadisticas_series_puntos.csv`. Los ajustes son experimentales y no contienen intervalos de confianza recuperados. Categorías A/B son candidatas bajo el umbral de muestra, no aprobación estadística; C solo exploratoria y D sin ajuste. TR100 no se considera validado por disponer de 30 máximos.",
        "",
        "## Soporte espacial y comparabilidad",
        "",
        f"Hay {len(ssp_common)} puntos comunes a los escenarios SSP disponibles ({', '.join(ssp_names)}) y {len(all_common)} comunes además con ERA5. El soporte puntual se muestreó contra la cuadrícula municipal H2–B–T2 y el ráster D8 existente; los conteos están en `dominio_contribuyente/soporte_puntual.csv`. Son conteos de puntos, no porcentajes de área cubierta.",
        "",
        "No se generaron superficies interpoladas, índices P1 ni mapas: los CSV son series puntuales de una malla climática gruesa, y no hay una validación espacial documentada para estos indicadores ERA5/SSP. La rasterización a 15 m no convertiría la escala meteorológica original en 15 m. Esta limitación impide reportar coberturas areales municipales/regionales de ERA5/SSP sin presentar precisión no respaldada.",
        "",
        "## Procedencia y atribución",
        "",
        "Los nombres de archivo declaran `mm`; el módulo permanente también trata BY_SCENARIO como mm. No se recuperó documentación de conversión, identidad de modelo/miembro ni corrección de sesgo en los metadatos disponibles. Se registran literalmente como no documentados; los archivos no se combinan como ensamble.",
        "",
        f"Las series SSP comparten {len(ssp_common)} coordenadas entre escenarios, pero no se atribuye a cambio climático la diferencia entre periodos porque no hay identidad documentada de modelo histórico/futuro. ERA5 se mantiene como referencia de reanálisis independiente. La comparación cuantitativa ERA5–CONAGUA previa no se regeneró; el catálogo consultado no proporciona sus métricas para esta salida.",
        "",
        "## Productos y pendientes",
        "",
        "Se generaron resumen de series por punto, resúmenes por fuente/ventana, categorías de muestra GEV, catálogo de archivos utilizados, puntos comunes y soporte puntual D8/municipal. Se necesitan metadatos oficiales de unidad/conversión y modelo/miembro, además de resultados previos verificables de validación ERA5–CONAGUA, antes de atribuir cambios o producir mapas espaciales comparativos. No se inicia la Etapa 4.7.",
    ]
    report_path = out / "informe_etapa_4_6.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {
        "run_id": out.name, "catalog": str(catalog_csv), "stats_csv": str(stats_csv),
        "susceptibility_reference": str(susceptibility_raster),
        "contribution_reference": str(contribution_raster),
        "periods": PERIODS, "scenarios": ssp_names, "era5_independent_reference": "ERA5" in sets,
        "threshold_mm_day": 50, "annual_maximum_admission": "year >=90% daily valid dates",
        "gev_categories": {"A": ">=30", "B": "20-29", "C": "10-19", "D": "<10"},
        "spatial_surfaces_generated": False,
        "model_member_bias_correction": "not documented; no inference",
        "input_files_catalogued": int(len(production)),
        "result_rows": int(len(stats)), "common_points_all_ssp": len(ssp_common),
        "common_points_era5_and_all_ssp": len(all_common),
        "products": [str(product_path), str(out / "estadisticas_series_puntos.csv"),
                     str(out / "evaluacion" / "resumen_fuente_ventana.csv"),
                     str(out / "evaluacion" / "categorias_muestra_gev.csv"),
                     str(out / "dominio_contribuyente" / "soporte_puntual.csv"),
                     str(out / "comparaciones" / "puntos_comunes.csv"), str(report_path)],
    }
    (out / "manifiesto_etapa_4_6.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
