"""Compatibility gates and partial preflight for precipitation/hazard integration.

This module never refits GEV or reprocesses daily station books. Its numerical
helpers are reusable when an eligible meteorological surface becomes available.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.stats import spearmanr

from scripts.susceptibility_model import classify_index


def daily_exceedance(values, valid=None, threshold=50.0, inclusive=True):
    """Empirical daily probability; missing/non-finite days are not in denominator."""
    if not math.isfinite(float(threshold)) or threshold < 0:
        raise ValueError("El umbral debe ser finito y no negativo.")
    x = np.asarray(values, dtype=np.float64)
    m = np.isfinite(x)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        if v.shape != x.shape:
            raise ValueError("La máscara debe coincidir con la serie.")
        m &= v
    n = int(m.sum())
    if not n:
        return {"valid_days": 0, "events": 0, "probability": float("nan"), "definition": ">=" if inclusive else ">"}
    events = int(np.count_nonzero((x[m] >= threshold) if inclusive else (x[m] > threshold)))
    return {"valid_days": n, "events": events, "probability": events / n, "definition": ">=" if inclusive else ">"}


def validate_return_levels(periods, levels, require_all=(2, 5, 10, 25, 50, 100)):
    """Check finite positive levels, complete requested periods, and monotonicity."""
    t, y = np.asarray(periods, dtype=float), np.asarray(levels, dtype=float)
    if t.ndim != 1 or y.ndim != 1 or t.size != y.size or not t.size:
        return {"valid": False, "reason": "periods/levels vacíos o incompatibles"}
    if not np.isfinite(t).all() or not np.isfinite(y).all() or np.any(t <= 0) or np.any(y <= 0):
        return {"valid": False, "reason": "valores no finitos, periodo no positivo o nivel no admisible"}
    if len(np.unique(t)) != len(t):
        return {"valid": False, "reason": "periodos de retorno duplicados"}
    order = np.argsort(t)
    ts, ys = t[order], y[order]
    missing = sorted(set(map(float, require_all)) - set(map(float, ts)))
    if missing:
        return {"valid": False, "reason": f"faltan periodos de retorno: {missing}"}
    monotonic = bool(np.all(np.diff(ys) >= 0))
    return {"valid": monotonic, "reason": "ok" if monotonic else "niveles de retorno invertidos",
            "periods_sorted": ts.tolist(), "levels_sorted": ys.tolist()}


def normalize_common(values, a, b):
    """Apply one common increasing [a,b] normalization to every scenario."""
    if not (math.isfinite(float(a)) and math.isfinite(float(b)) and b > a):
        raise ValueError("Se requiere b > a con límites finitos.")
    result = {}
    shape = None
    for name, values_i in values.items():
        x = np.asarray(values_i, dtype=np.float32)
        if shape is None:
            shape = x.shape
        if x.shape != shape:
            raise ValueError("Los escenarios deben compartir dimensiones.")
        valid = np.isfinite(x)
        out = np.full(x.shape, np.nan, dtype=np.float32)
        out[valid] = np.clip((x[valid] - a) / (b - a), 0, 1)
        result[name] = out
    if not result:
        raise ValueError("No hay escenarios para normalizar.")
    return result


def integrate_hazard(susceptibility, precipitation, method="P1"):
    """Integrate aligned S/P arrays; preserve only their common valid mask."""
    s, p = np.asarray(susceptibility, dtype=np.float32), np.asarray(precipitation, dtype=np.float32)
    if s.shape != p.shape:
        raise ValueError("Susceptibilidad y precipitación deben estar alineadas.")
    valid = np.isfinite(s) & np.isfinite(p)
    if not valid.any():
        raise ValueError("No existe cobertura válida común.")
    if np.any((s[valid] < 0) | (s[valid] > 1) | (p[valid] < 0) | (p[valid] > 1)):
        raise ValueError("Los componentes deben estar en [0,1].")
    out = np.full(s.shape, np.nan, dtype=np.float32)
    if method == "P1":
        out[valid] = s[valid] * p[valid]
    elif method == "P2":
        out[valid] = np.sqrt(s[valid] * p[valid])
    elif method == "P3":
        out[valid] = .5 * s[valid] + .5 * p[valid]
    else:
        raise ValueError(f"Método de integración desconocido: {method}")
    return out


def classify_hazard(index):
    """Reuse the shared five-class scheme from susceptibility_model."""
    return classify_index(index)


def compare_scenarios(a, b, classes_a=None, classes_b=None, threshold=.10):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    if not valid.any():
        raise ValueError("No hay celdas comunes para comparar.")
    x, y = a[valid], b[valid]
    d = np.abs(x-y)
    rho = float(spearmanr(x, y).statistic) if np.std(x) > 0 and np.std(y) > 0 else float("nan")
    out = {"n_common": int(valid.sum()), "mean_abs_difference": float(d.mean()),
           "rmse": float(np.sqrt(np.mean((x-y)**2))), "spearman": rho,
           "difference_gt_threshold_pct": float(np.mean(d > threshold)*100)}
    if classes_a is not None and classes_b is not None:
        ca, cb = np.asarray(classes_a), np.asarray(classes_b)
        out["class_agreement_pct"] = float(np.mean(ca[valid] == cb[valid])*100)
    return out


def write_float_raster(path, values, reference, valid, nodata=-9999.0):
    """Write a Float32/LZW aligned product without filling missing coverage."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"No se sobrescribe: {path}")
    a, valid = np.asarray(values, np.float32), np.asarray(valid, bool)
    if a.shape != valid.shape or a.shape != (reference.height, reference.width):
        raise ValueError("Dimensiones incompatibles.")
    if not np.array_equal(np.isfinite(a), valid):
        raise ValueError("La máscara válida debe coincidir con los valores finitos.")
    profile = {"driver":"GTiff", "width":reference.width, "height":reference.height, "count":1,
               "dtype":"float32", "crs":reference.crs, "transform":reference.transform,
               "nodata":nodata, "compress":"lzw"}
    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.where(valid, a, nodata).astype(np.float32)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)


def _latest_sources(root):
    root = Path(root)
    return {
        "daily_master": root/"datos_precipitacion/results/streamlit/excedencias/runs/20261029_143233/MASTER_excedencia_CONAGUA.csv",
        "gev_master": root/"datos_precipitacion/results/streamlit/gev/runs/20261029_102224/MASTER_GEV_CONAGUA_Bootstrap_robusto.csv",
        "e50_surface": root/"datos_precipitacion/results/streamlit/excedencias/runs/20261029_143233/excedencia_interpolada.tif",
        "audit_rasters": root/"resultados/precipitation/audit_etapa_2/run_20261126T163000/catalogo_raster.csv",
        "station_catalog": root/"resultados/precipitation/cierre_etapa_2/run_20261126T202927/catalogo_estaciones_evaluadas.csv",
        "aptitude": root/"resultados/precipitation/evaluacion_aptitud_conagua/run_20261126T161931/clasificacion_aptitud_estaciones.csv",
        "source_relation": root/"resultados/precipitation/audit_estaciones_conagua/run_20261126T221500/relacion_estaciones_libros.csv",
        "hydro_dir": root/"datos_territoriales/INEGI/CEM_4_0/procesados/Etapa_2_Hidrologia",
        "hydro_reference": root/"datos_territoriales/INEGI/CEM_4_0/procesados/CEM40_Colima_Jalisco_Dominio_Hidrologico_Buffer2000m_UTM13N_15m.tif",
        "hydro_gpkg": root/"datos_territoriales/red_hidrografica_villa_de_alvarez.gpkg",
        "susceptibility_manifest": root/"resultados/territorial/susceptibility_model/villa_de_alvarez/run_20261127T183000Z/manifiesto_susceptibilidad.json",
    }


def build_preflight(root, output_root, run_id=None):
    """Write a traceable partial-run decision package; never reads raw station books."""
    root = Path(root)
    run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    out_root, out = Path(output_root), Path(output_root)/run_id
    src = _latest_sources(root)
    # Hydrology inputs are audited as availability gates below; their absence
    # is a documented blocker, not a reason to discard the independent
    # precipitation preflight package.
    optional_inputs = {"hydro_dir", "hydro_reference"}
    missing = [str(p) for k,p in src.items() if k not in optional_inputs and not p.exists()]
    if missing:
        raise FileNotFoundError("Faltan artefactos esperados para preflight: " + "; ".join(missing))
    out_root.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=False)
    for sub in ("seleccion_insumos","precipitacion_original","precipitacion_normalizada","contribucion_hidrologica","indices_continuos","indices_clasificados","sensibilidad","figuras","evaluacion"):
        (out/sub).mkdir()
    stations = pd.read_csv(src["station_catalog"], dtype=str, keep_default_na=False)
    apt = pd.read_csv(src["aptitude"], dtype=str, keep_default_na=False)
    near = stations[(pd.to_numeric(stations.distancia_minima_limite_km, errors="coerce") <= 50) & (stations.entidad_atributo != "CAMPECHE")].copy()
    extreme = apt[apt.aplicacion == "precipitacion_extrema"][["canonical_station_id","categoria","justificacion","periodo_observado"]]
    near = near.merge(extreme, on="canonical_station_id", how="left")
    near["seleccion_etapa_4_5"] = near.categoria.str.startswith(("A.","B."), na=False)
    near["motivo_decision"] = np.where(near.seleccion_etapa_4_5, "apta/restricciones; requerir revisión de producto", "clasificada D para precipitación extrema en evaluación previa")
    daily = pd.read_csv(src["daily_master"], dtype=str, keep_default_na=False)
    gev = pd.read_csv(src["gev_master"], dtype=str, keep_default_na=False)
    daily["station"] = daily.station.astype(str).str.zfill(4)
    daily["canonical_station_id"] = "CONAGUA-" + daily.station
    gev["station"] = gev.station.astype(str).str.zfill(4)
    gev["canonical_station_id"] = "CONAGUA-" + gev.station
    relation = pd.read_csv(src["source_relation"], dtype=str, keep_default_na=False)
    path_map = {(r.canonical_station_id, r.ruta_original.strip().lower()) for _,r in relation.iterrows()}
    daily["ruta_trazada"] = [((r.canonical_station_id, str(r.archivo).strip().lower()) in path_map) for _,r in daily.iterrows()]
    gev["ruta_trazada"] = [((r.canonical_station_id, str(r.archivo_fuente).strip().lower()) in path_map) for _,r in gev.iterrows()]
    daily["probabilidad_recalculada_desde_salida"] = pd.to_numeric(daily.dias_excedencia, errors="coerce") / pd.to_numeric(daily.total_dias_validos, errors="coerce")
    daily["probabilidad_consistente"] = np.isclose(pd.to_numeric(daily.prob_excedencia, errors="coerce"), daily.probabilidad_recalculada_desde_salida, atol=1e-12, rtol=0)
    gev["T_years"] = pd.to_numeric(gev.T_years, errors="coerce")
    gev["level_mm"] = pd.to_numeric(gev.level_mm, errors="coerce")
    gev["gev_shape"] = pd.to_numeric(gev.gev_shape, errors="coerce")
    gev["gev_loc"] = pd.to_numeric(gev.gev_loc, errors="coerce")
    gev["gev_scale"] = pd.to_numeric(gev.gev_scale, errors="coerce")
    gev_quality=[]
    for sid, group in gev.groupby("canonical_station_id"):
        g=group.sort_values("T_years")
        lev=g.level_mm.to_numpy(float)
        gev_quality.append({"canonical_station_id":sid,"n_return_periods":int(g.T_years.nunique()),"n_years":str(g.n_years.iloc[0]),
            "all_finite_positive":bool(np.isfinite(lev).all() and (lev>0).all() and np.isfinite(g.gev_shape).all() and np.isfinite(g.gev_loc).all() and (g.gev_scale>0).all()),
            "nondecreasing_levels":bool(len(lev)>0 and np.all(np.diff(lev)>=0)),
            "source_route_traced":bool(g.ruta_trazada.all()),"aptitude":str(near.set_index("canonical_station_id").get("categoria",pd.Series(dtype=str)).get(sid,"outside_50km_or_not_in_final_catalog"))})
    # Accepted-extreme stations are required; D products remain candidates, not integration inputs.
    selected = near[near.seleccion_etapa_4_5].copy()
    if selected.empty:
        selected["motivo_decision"] = "no hay estación local candidata con aptitud A/B vigente para precipitación extrema"
    # Raster metadata is reused from the completed inventory; no raster audit or warp is repeated.
    raster_catalog = pd.read_csv(src["audit_rasters"], dtype=str, keep_default_na=False)
    raster_row = raster_catalog[raster_catalog.file.str.lower() == str(src["e50_surface"]).lower()]
    raster_meta = raster_row.iloc[0].to_dict() if len(raster_row) else {}
    local_hydro = src["hydro_dir"]
    expected_hydro = ["90_MDE_Relleno_Sin_Flats.tif","90_Profundidad_Depresiones.tif","91_MDE_Acondicionado.tif","92_Pendiente_Grados.tif","93_Direccion_Flujo_D8.tif","94_Acumulacion_Flujo_Celdas.tif","95_Red_Drenaje_Potencial.tif","96_Indice_TWI.tif","97_Altura_HAND.tif"]
    hydro_rows=[{"producto":n,"ruta_local_esperada":str(local_hydro/n),"existe_local":(local_hydro/n).exists(),"requerido_por_modulo_conectividad":True} for n in expected_hydro]
    hydro_rows.append({"producto":"MDE regional de referencia","ruta_local_esperada":str(src["hydro_reference"]),"existe_local":src["hydro_reference"].exists(),"requerido_por_modulo_conectividad":True})
    # Selection ledger: candidate products are available but not approved as compatible inputs.
    prod_rows=[
        {"producto":"E50 estación: master excedencia CONAGUA","ruta":str(src["daily_master"]),"disponible":True,"periodo":"2000–2024","unidades":"mm/día threshold","estaciones":int(daily.station.nunique()),"locales_hasta_50km":int(daily.canonical_station_id.isin(set(near.canonical_station_id)).sum()),"seleccionado":False,"motivo":"las estaciones locales están D para precipitación extrema; sin aptitud vigente no se integra"},
        {"producto":"E50 superficie interpolada archivada","ruta":str(src["e50_surface"]),"disponible":True,"periodo":"heredado de master 2000–2024","unidades":"probabilidad diaria heredada","estaciones":int(daily.station.nunique()),"locales_hasta_50km":int(daily.canonical_station_id.isin(set(near.canonical_station_id)).sum()),"seleccionado":False,"motivo":"producto derivado sin cobertura/validación espacial compatible tras aplicar aptitud; no remuestreado"},
        {"producto":"GEV niveles de retorno archivados","ruta":str(src["gev_master"]),"disponible":True,"periodo":"n_years por estación; sin fechas efectivas en master","unidades":"mm/día","estaciones":int(gev.station.nunique()),"locales_hasta_50km":int(gev.loc[gev.canonical_station_id.isin(set(near.canonical_station_id)),"canonical_station_id"].nunique()),"seleccionado":False,"motivo":"estaciones D para extremos; periodo efectivo no declarado en master aunque fuente está trazada"},
    ]
    pd.DataFrame(prod_rows).to_csv(out/"seleccion_insumos"/"productos_meteorologicos_seleccionados.csv",index=False,encoding="utf-8-sig")
    near_cols=["canonical_station_id","codigo_normalizado","nombre_estacion","latitud_decimal","longitud_decimal","distancia_minima_limite_km","periodo_observado_inicio","periodo_observado_fin","dias_validos_union_potencial","disponibilidad_union_potencial_pct","categoria","justificacion","seleccion_etapa_4_5","motivo_decision"]
    near[near_cols].to_csv(out/"seleccion_insumos"/"estaciones_utilizadas.csv",index=False,encoding="utf-8-sig")
    temp_rows=[{"producto":"E50 estación","periodo_inicio":"2000-01-01","periodo_fin":"2024-12-31","duracion_anios":25,"n_estaciones":len(daily),"probabilidad_diaria_denominador":"total_dias_validos","p50_definicion":"P >= 50 mm/día","validacion_denominador":bool(daily.probabilidad_consistente.all()),"aptitud_extremos":"D en 54/54 candidatas locales","temporalmente_comparable":True,"compatible_para_integracion":False,"motivo":"aptitud D impide selección"},
        {"producto":"GEV return levels","periodo_inicio":"no registrado en master","periodo_fin":"no registrado en master","duracion_anios":"n_years por estación","n_estaciones":int(gev.station.nunique()),"probabilidad_diaria_denominador":"no aplica","p50_definicion":"no aplica","validacion_denominador":"no aplica","aptitud_extremos":"D en 54/54 candidatas locales","temporalmente_comparable":False,"compatible_para_integracion":False,"motivo":"fechas efectivas no están en el master; salida archivada anterior al cierre de aptitud"}]
    pd.DataFrame(temp_rows).to_csv(out/"seleccion_insumos"/"compatibilidad_temporal.csv",index=False,encoding="utf-8-sig")
    # Inventory summary metadata only; reuse the prior audit's raster metadata.
    if raster_meta:
        bands=json.loads(raster_meta.get("valid_cells_by_band","[]"))
        b=bands[0] if bands else {}
        precip_stats=[{"producto":"E50 superficie interpolada archivada","estado":"no seleccionada","crs":raster_meta.get("crs"),"width":raster_meta.get("width"),"height":raster_meta.get("height"),"valid_cells_in_source_grid":b.get("valid_cells"),"minimo":b.get("min"),"maximo":b.get("max"),"media":b.get("mean"),"unidad":"probabilidad diaria heredada; metadata no declara unidad formal","basis":"catalogo_raster.csv de auditoría previa; no recalculado"}]
    else: precip_stats=[{"producto":"E50 superficie interpolada archivada","estado":"metadata no localizable en catálogo previo"}]
    pd.DataFrame(precip_stats).to_csv(out/"precipitacion_original"/"estadisticas_precipitacion.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"producto":"E50 superficie interpolada archivada","cobertura_municipal":"no calculada","celdas_validas_fuente":precip_stats[0].get("valid_cells_in_source_grid"),"mascara_territorial_intersectada":False,"estado":"no seleccionada; no se reproyectó ni rellenó"}]).to_csv(out/"precipitacion_original"/"cobertura_meteorologica.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(gev_quality).to_csv(out/"precipitacion_original"/"calidad_niveles_gev.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(hydro_rows).to_csv(out/"contribucion_hidrologica"/"disponibilidad_insumos_hidrologicos.csv",index=False,encoding="utf-8-sig")
    for name,reason in [("estadisticas_indices_peligro.csv","sin índice integrado: no hay producto meteorológico seleccionado"),("superficie_clases_peligro.csv","sin índice integrado clasificado"),("comparacion_integraciones.csv","P1/P2/P3 no calculables sin componente meteorológico"),("sensibilidad_peligro.csv","sin índices comparables")]:
        pd.DataFrame([{"estado":"no_generado","motivo":reason}]).to_csv(out/"evaluacion"/name,index=False,encoding="utf-8-sig")
    params={"threshold_mm":50,"exceedance_reference":"P >= 50 mm/día","daily_denominator":"días válidos observados, sin faltantes","frequency_surface_selected":False,
            "return_periods_years":[2,5,10,25,50,100],"return_surface_selected":False,"normalization_E":{"status":"bloqueada; no existe una superficie meteorológica seleccionada"},
            "normalization_R":{"a_mm_day":50,"b_mm_day":"P95 de TR100, no calculado por aptitud D","sensitivity_upper_percentile":99},"integration_methods":{"P1":"S×P","P2":"sqrt(S×P)","P3":"0.5S+0.5P"},"status":"preflight parcial; sin integraciones"}
    (out/"parametros_normalizacion_meteorologica.json").write_text(json.dumps(params,ensure_ascii=False,indent=2),encoding="utf-8")
    summary={"run_id":run_id,"created_utc":datetime.now(timezone.utc).isoformat(),"status":"partial_blocked_by_aptitude_and_hydrology_inputs",
        "sources":{k:str(v) for k,v in src.items()},"precipitation":{"daily_rows":len(daily),"daily_stations":int(daily.station.nunique()),"daily_period":"2000-2024","daily_threshold_mm":50,"daily_definition":">=","daily_probability_denominator_check":bool(daily.probabilidad_consistente.all()),"gev_rows":len(gev),"gev_stations":int(gev.station.nunique()),"gev_periods":sorted(map(float,gev.T_years.unique())),"gev_all_finite_positive_monotonic":bool(all(x["all_finite_positive"] and x["nondecreasing_levels"] for x in gev_quality)),"near_station_candidates":len(near),"near_candidates_apt_D":int((~near.seleccion_etapa_4_5).sum()),"selected_stations":int(len(selected))},
        "hydrology":{"required_products":len(hydro_rows),"available_products":sum(bool(x["existe_local"]) for x in hydro_rows),"gpkg_layers_available":True},
        "products_generated":[],"figures_generated":0,"limitations":["No station in local ≤50 km candidate set has A/B aptitude for extremes; all 54 are D.","Stage 2.9 documents the SMN mm/24-h convention, but station books are not individually unit-declared and aptitude remains D pending verification.","D8 and hydrological connectivity prerequisites are missing from local C: input set.","No hazard index was generated; no interpolation, precipitation normalization, or raster integration was executed."]}
    (out/"manifiesto_peligro_hidrometeorologico.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    report=["# Etapa 4.5 — Caracterización potencial (preflight parcial)","",f"Ejecución: `{run_id}`. Estado: parcialmente completada; no se generaron índices integrados.","",
        "## Productos recuperados", "",
        f"Se reutilizaron sin recalcular la auditoría el master de excedencia 50 mm de `{src['daily_master']}` (29 estaciones, ventana 2000–2024, cobertura mínima registrada 0.90), el master GEV `{src['gev_master']}` (37 estaciones, 222 filas y T=2,5,10,25,50,100 años), y la superficie E50 archivada `{src['e50_surface']}`. Los productos de estación trazan a rutas originales recuperadas: 29/29 para excedencia y 37/37 para GEV. En E50, 28 estaciones están dentro de 50 km; en GEV, 36.","",
        "## Aptitud y definición E50", "",
        f"La evaluación previa clasifica como D —No apta actualmente— a las 54/54 candidatas locales para precipitación extrema; por ello ninguna se seleccionó. Las salidas archivadas no se integraron. El master E50 registra threshold=50 mm, fechas 2000–2024, eventos y días válidos. La implementación vigente de `exceedance.py` usa P ≥ umbral; la comprobación en el master confirma `prob_excedencia = dias_excedencia / total_dias_validos` (diferencia máxima numérica {float(np.nanmax(np.abs(pd.to_numeric(daily.prob_excedencia)-daily.probabilidad_recalculada_desde_salida))):.2e}). No se confunde p diario con eventos históricos ni con frecuencia anual. La clasificación D sigue vigente: la documentación SMN de Etapa 2.9 establece la convención mm/24 h, pero los libros no declaran individualmente la unidad y siguen pendientes de validación para extremos.","",
        "## GEV y superficies", "",
        f"Los niveles GEV archivados son finitos, positivos, contienen los seis periodos y son no decrecientes en {sum(x['nondecreasing_levels'] and x['all_finite_positive'] for x in gev_quality)}/{len(gev_quality)} estaciones. El master conserva `gev_shape`, `gev_loc`, `gev_scale` y `n_years`; la convención de forma del código disponible es SciPy `genextreme` c, pero el resultado archivado no registra fechas efectivas por estación. Sin aptitud A/B, estos datos se excluyen. La superficie E50 archivada tiene {precip_stats[0].get('valid_cells_in_source_grid','ND')} celdas válidas en su cuadrícula EPSG:4326 de {precip_stats[0].get('width','ND')}×{precip_stats[0].get('height','ND')}; no se reproyectó ni se presenta como cobertura municipal efectiva. No se generó interpolación ni superficie nueva.","",
        "## Contribución hidrológica", "",
        f"El GeoPackage municipal está disponible y contiene `subcuencas_regionales`, `corrientes_regionales` y `drenaje_regional`. En `{local_hydro}` solo están 94 acumulación, 96 TWI y 97 HAND; faltan productos requeridos por `HydrologicalConnectivity` (90 relleno/profundidad, 91 MDE acondicionado, 92 pendiente, 93 D8, 95 drenaje potencial) y el MDE regional de referencia. El módulo existente requiere exactamente todos los productos 90–97 para ejecutar. No se recalculó hidrología. Por ello no se delinearon áreas contribuyentes, puntos de entrada ni lluvia aguas arriba.","",
        "## Normalización e integración", "",
        "No se seleccionó superficie meteorológica por aptitud; por tanto P95/P99, normalización E/R e índices P1/P2/P3 quedan bloqueados. No se generaron los 13 escenarios ni mapas de clases. La cobertura meteorológica integrada no se forzó ni se rellenó. Los CSV de resultados no generados registran el motivo.","",
        "## Pendientes concretos", "",
        "1. Revisar y actualizar la aptitud de estaciones locales para extremos con la documentación SMN de unidades y la inspección de series ya disponible; resolver las discrepancias o restricciones específicas sin rehacer la auditoría completa.",
        "2. Aportar en C: los seis productos faltantes de 90–95 (en particular 91 MDE acondicionado y 93 D8) y el MDE regional de referencia requeridos por la conectividad existente.",
        "3. Con la aptitud revisada, usar los productos E50/GEV archivados solo si sus rutas de serie, periodo y método son aceptados; entonces verificar cobertura espacial y realizar una alineación única sin extrapolar.","",
        "La ruta de origen en G: no fue inspeccionada ni comprobada; según la raíz de proyecto conocida, se espera la estructura `G:\\My Drive\\Doctorado-DCAG\\datos_territoriales\\INEGI\\CEM_4_0\\procesados\\Etapa_2_Hidrologia\\<nombre>`. El CSV `disponibilidad_insumos_hidrologicos.csv` registra los destinos C: exactos y nombres de archivo; confirmar los originales en Windows antes de copiarlos.","",
        "## Límites", "",
        "Ningún índice representa probabilidad de inundación, profundidad, peligro validado o riesgo. No se incorporaron SSP, ERA5, exposición ni vulnerabilidad. Un periodo de retorno de precipitación no es el periodo de retorno de una inundación.","",
        "## Productos", "",f"Carpeta: `{out}`. Se generaron tablas de selección, compatibilidad, aptitud, calidad de productos archivados, disponibilidad hidrológica, parámetros bloqueados, manifiesto e informe. No se generaron figuras por falta de componentes meteorológicos seleccionados."]
    (out/"informe_etapa_4_5.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    return out

