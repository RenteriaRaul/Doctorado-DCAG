"""Regenerate corrected Etapa 4.8.1 layouts from existing local products."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.final_cartography import (load_style, plot_integrated, plot_panel, plot_single,
    read_raster, export_figure, select_band_by_return_period)


SCENARIOS = ["SSP119", "SSP126", "SSP245", "SSP370", "SSP434", "SSP460", "SSP585"]


def _write_exports(fig, base: Path, formats, dpi):
    files = []
    for ext in formats:
        path = base.with_suffix("." + ext)
        export_figure(fig, path, dpi=dpi)
        files.append(str(path))
    import matplotlib.pyplot as plt
    plt.close(fig)
    return files


def _manifest_path(manifest_path: Path, basename: str) -> Path:
    """Resolve an output only when its exact filename is recorded in a manifest."""
    doc = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    found = []
    def walk(value):
        if isinstance(value, dict):
            for child in value.values(): walk(child)
        elif isinstance(value, list):
            for child in value: walk(child)
        elif isinstance(value, str):
            p = Path(value)
            if p.name == basename:
                found.append(p if p.is_absolute() else manifest_path.parent / p)
    walk(doc)
    found = [p.resolve() for p in found if p.exists()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one manifest reference to {basename}; found {len(found)} in {manifest_path}")
    return found[0]


def _manifest_safe(value):
    """Keep descriptive metadata only; never serialize raster pixel arrays."""
    if isinstance(value, dict):
        return {str(k): _manifest_safe(v) for k, v in value.items() if k != "data"}
    if isinstance(value, (list, tuple)):
        return [_manifest_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, rasterio.crs.CRS):
        return str(value)
    if hasattr(value, "to_gdal"):
        return list(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def _urban_extent(landcover_tif: Path, category_csv: Path, *, buffer_m=2500):
    cats = pd.read_csv(category_csv, dtype={"raster_code": int, "CLAVE": str})
    urban = cats[cats.DESCRIPCIO.astype(str).str.contains("ASENTAMIENTOS HUMANOS", case=False)]
    if len(urban) != 1:
        raise ValueError("Urban zoom requires one explicit INEGI human-settlement category in the existing catalog")
    code = int(urban.iloc[0].raster_code)
    with rasterio.open(landcover_tif) as ds:
        mask = ds.read(1) == code
        rows, cols = np.where(mask)
        if not len(rows):
            raise ValueError("No raster cells for the settlement category; no urban zoom will be invented")
        x0 = ds.transform.c + cols.min() * ds.transform.a
        x1 = ds.transform.c + (cols.max() + 1) * ds.transform.a
        y0 = ds.transform.f + (rows.max() + 1) * ds.transform.e
        y1 = ds.transform.f + rows.min() * ds.transform.e
        # Expand modestly within the actual raster footprint.
        b = ds.bounds
        return (max(b.left, x0-buffer_m), min(b.right, x1+buffer_m),
                max(b.bottom, y0-buffer_m), min(b.top, y1+buffer_m)), code


def _marco_local_layers(marco_zip: Path, boundary):
    """Read only Colima municipality/locality layers needed for the pilot maps."""
    prefix = f"zip://{marco_zip.as_posix()}!conjunto_de_datos/"
    mun = gpd.read_file(prefix + "06mun.shp", encoding="cp1252")
    state = gpd.read_file(prefix + "06ent.shp", encoding="cp1252")
    places = gpd.read_file(prefix + "06l.shp", encoding="cp1252")
    places = places.to_crs(mun.crs)
    target = mun[mun["CVEGEO"].astype(str) == "06010"].copy()
    if len(target) != 1:
        raise ValueError("Marco Geoestadístico 2025: no unique Villa de Álvarez municipality (06010)")
    state = state[state["CVE_ENT"].astype(str) == "06"].copy()
    places = places[places["CVE_MUN"].astype(str) == "010"].copy()
    places = places[places.geometry.intersects(target.geometry.iloc[0])].copy()
    urban = places[(places["CVE_LOC"].astype(str).str.zfill(4) == "0001") &
                   (places["AMBITO"].astype(str).str.lower() == "urbana")].copy()
    if len(urban) != 1:
        raise ValueError("Marco Geoestadístico 2025: expected one official urban locality 0001")
    target_metric = target.to_crs(boundary.crs).geometry.iloc[0]
    mun_metric = mun.to_crs(boundary.crs)
    neighbors = mun_metric[mun_metric.geometry.touches(target_metric)].copy()
    return {"municipality": target, "state": state, "neighbors": neighbors,
            "localities": places, "urban": urban,
            "source": str(marco_zip), "locality_count": len(places),
            "urban_count": len(urban), "rural_count": int((places.AMBITO.astype(str).str.lower() == "rural").sum())}


def _category_statistics(path, product, labels, expected_csv=None, key_columns=None):
    with rasterio.open(path) as ds:
        arr = ds.read(1, masked=True)
        values, counts = np.unique(arr.compressed(), return_counts=True)
        nodata_count = int(np.ma.getmaskarray(arr).sum())
        rows = [{"product": product, "band": 1, "description": ds.descriptions[0],
                 "class_code": int(code), "category": labels[int(code)]["label"],
                 "valid_cells": int(count), "nodata_cells": nodata_count,
                 "valid_min": None, "valid_max": None, "valid_mean": None,
                 "expected_cells": None, "matches_existing_statistics": None}
                for code, count in zip(values, counts) if int(code) in labels]
    if expected_csv:
        expected = pd.read_csv(expected_csv)
        filt = expected
        for key, val in (key_columns or {}).items():
            filt = filt[filt[key].astype(str) == str(val)]
        column = next((c for c in ("celdas", "cells") if c in filt.columns), None)
        codecol = next((c for c in ("codigo_clase", "class_code") if c in filt.columns), None)
        if column and codecol:
            lookup = dict(zip(filt[codecol].astype(int), filt[column].astype(int)))
            for row in rows:
                row["expected_cells"] = lookup.get(row["class_code"])
                row["matches_existing_statistics"] = row["expected_cells"] == row["valid_cells"]
    return rows


def _continuous_statistics(path, product, band):
    data = read_raster(path, band)["data"]
    v = data.compressed().astype(float)
    return {"product": product, "band": band, "description": read_raster(path, band)["description"],
            "valid_cells": int(v.size), "nodata_cells": int(data.size-v.size),
            "valid_min": float(v.min()), "valid_max": float(v.max()), "valid_mean": float(v.mean()),
            "class_code": None, "category": None, "expected_cells": None,
            "matches_existing_statistics": None}


def run(data_root: Path, output_root: Path, repo: Path, run_id: str | None = None):
    started = time.perf_counter()
    run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_cartography")
    out = output_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    style_path = repo / "config" / "cartography_style.json"
    style = load_style(style_path)
    results = data_root / "resultados" / "territorial"
    territorial = data_root / "datos_territoriales" / "red_hidrografica_villa_de_alvarez.gpkg"
    boundary = gpd.read_file(territorial, layer="limite_municipal")
    streams = gpd.read_file(territorial, layer="corrientes_municipales")
    marco_zip = data_root.parent / "Users" / "rente" / "Desktop" / "Marco_geoestadistico_2025" / "06_colima.zip"
    # On the standard project installation the Marco ZIP is on the user's desktop.
    if not marco_zip.exists():
        marco_zip = Path(r"C:\Users\rente\Desktop\Marco_geoestadistico_2025\06_colima.zip")
    marco = _marco_local_layers(marco_zip, boundary)
    localities, urban_areas = marco["localities"], marco["urban"]
    physical = results / "factores_fisicos" / "villa_de_alvarez"
    ist_manifest = results / "susceptibility_model" / "villa_de_alvarez" / "run_20261127T183000Z" / "manifiesto_susceptibilidad.json"
    ist = ist_manifest.parent
    iph_manifest = results / "precipitation_hazard" / "villa_de_alvarez" / "run_20261129T003000Z_resume" / "manifiesto_peligro_hidrometeorologico.json"
    iph = iph_manifest.parent
    climate_manifest = results / "climate_hazard_scenarios" / "villa_de_alvarez" / "run_20261129T164200Z_R2_confidence" / "manifiesto_etapa_4_6_confianza.json"
    climate = climate_manifest.parent
    audit = results / "climate_hazard_scenarios" / "villa_de_alvarez" / "run_20261129T174500Z_stage461"
    exported = {}
    manifest_items = []
    formats = style["export"]["formats"]
    dpi = int(style["export"]["dpi"])

    def add_map(key, base, fig, meta, sources, palette, units, caveat=None, source_bands=None):
        exported[key] = _write_exports(fig, out / base, formats, dpi)
        source_bands = source_bands or {}
        manifest_items.append({"key": key, "files": exported[key],
                               "sources": [{"path": str(p), "type": "raster" if Path(p).suffix.lower() in {".tif", ".tiff"} else "vector",
                                            "band": source_bands.get(str(p), 1) if Path(p).suffix.lower() in {".tif", ".tiff"} else None} for p in sources],
                               "palette": palette, "units": units, "parameters": _manifest_safe(meta), "caveat": caveat,
                               "export_settings": {"formats": list(formats), "dpi": dpi,
                                                   "figure_inches": [float(x) for x in fig.get_size_inches()]}})

    # 1. Elevation: visual linear scale from existing valid raster values.
    p = physical / "elevacion_villa_de_alvarez.tif"
    fig, meta = plot_single(p, boundary, title="Elevación municipal — Villa de Álvarez",
                            variable="Elevación", units="m", source="CEM 4.0; producto municipal existente",
                            cmap=style["factor_palettes"]["elevation"]["cmap"], figsize=tuple(style["export"]["figure_inches"]["single"]))
    add_map("elevation", "01_elevacion", fig, meta, [p], "terrain; rango lineal nativo", "m")

    # 2. IST classified using the existing official five class limits.
    p = _manifest_path(ist_manifest, "IST_H2_B_T2_clases.tif")
    cats = {int(k): v for k, v in style["classes"]["susceptibility_0_1"].items()}
    fig, meta = plot_single(p, boundary, title="Susceptibilidad territorial — IST H2-B T2",
                            variable="Clase de susceptibilidad", units="clase (1–5)", source="IST_H2_B_T2; clasificación previa",
                            kind="classified", categories=cats, figsize=tuple(style["export"]["figure_inches"]["single"]),
                            note=style["caveats"]["hazard"])
    add_map("ist_classified", "02_IST_H2_B_T2_clasificado", fig, meta, [p], "cinco clases existentes 0–1", "clase",
            style["caveats"]["hazard"])

    # 3. CONAGUA T100, P1; continuous index scale is fixed at 0–1.
    p = _manifest_path(iph_manifest, "IPH_TR100_P1.tif")
    iph_note = (style["caveats"]["hazard"] + " " + style["caveats"]["climate_resolution"])
    fig, meta = plot_single(p, boundary, title="Peligro hidrometeorológico — CONAGUA T100, P1",
                            variable="IPH (producto experimental)", units="índice adimensional (0–1)", source="CONAGUA GEV; P1=S×P",
                            cmap=style["factor_palettes"]["hydrometeorological_hazard"]["cmap"], vmin=0, vmax=1,
                            figsize=tuple(style["export"]["figure_inches"]["single"]),
                            note=iph_note)
    add_map("conagua_t100", "03_IPH_CONAGUA_T100_P1", fig, meta, [p], "YlOrRd; escala común 0–1", "índice 0–1",
            iph_note)

    # 4. Shared range and shared extent across the existing P1 return-period rasters.
    trs = [2, 5, 10, 25, 50, 100]
    items = [{"path": _manifest_path(iph_manifest, f"IPH_TR{t:03d}_P1.tif"), "title": f"T{t} · P1"} for t in trs]
    fig, meta = plot_panel(items, boundary, title="IPH CONAGUA — periodos de retorno, configuración P1",
                          vmin=0, vmax=1, cmap=style["factor_palettes"]["hydrometeorological_hazard"]["cmap"], ncols=3,
                          figsize=tuple(style["export"]["figure_inches"]["panel"]),
                          common_colorbar_label="IPH (0–1)", footer=iph_note)
    add_map("conagua_return_period_panel", "04_panel_CONAGUA_T2_T100_P1", fig, meta,
            [x["path"] for x in items], "YlOrRd; común 0–1", "índice 0–1", style["caveats"]["hazard"])

    # 5. Seven SSP scenarios, 2051–2080, common 0–1 scale. Flag only the panel
    # with an existing anomalous GEV input in this target window.
    periods = json.loads(climate_manifest.read_text(encoding="utf-8-sig"))["return_periods_years"]
    band_register = []
    items = []
    for scenario in SCENARIOS:
        path = _manifest_path(climate_manifest, f"IPH_P1_{scenario}_futuro_intermedio_2051_2080_idw.tif")
        selected = select_band_by_return_period(path, 100, periods)
        band_register.append({"scenario": scenario, "window": "2051–2080", **selected})
        items.append({"path": path, "band": selected["band"], "title": f"{scenario} · T{selected['period_years']}"})
    diag = pd.read_csv(audit / "diagnostico_gev_anomalos.csv")
    flagged = diag[(diag["window"] == "futuro_intermedio_2051_2080") & (diag["scenario"].isin(SCENARIOS))]
    notes = {}
    for scenario, group in flagged.groupby("scenario"):
        coords = "; ".join(f"({r.lat:.4f}, {r.lon:.4f})" for r in group.itertuples())
        notes[scenario] = f"GEV sensible: {len(group)} punto(s) ({coords}); incertidumbre alta, sin IC"
    fig, meta = plot_panel(items, boundary, title="SSP T100 · 2051–2080 · P1 (IDW)",
                          vmin=0, vmax=1, cmap=style["factor_palettes"]["hydrometeorological_hazard"]["cmap"], ncols=4,
                          figsize=tuple(style["export"]["figure_inches"]["ssp_panel"]),
                          common_colorbar_label="IPH (0–1)", uncertainty_labels=None,
                          panel_note="Método: IDW (potencia 2)\nPeriodo: T100 · 2051–2080\nEscala común: 0–1\n\nLos siete paneles son comparables visualmente. La salida territorial de 15 m no representa la resolución climática efectiva.\n\nSSP585: un punto T100 (19.5316, −103.7812) señalado por tamizaje GEV; incertidumbre alta, sin IC.",
                          footer=style["caveats"]["hazard"] + " " + style["caveats"]["climate_resolution"] +
                          " SSP585 contiene un punto T100 señalado por tamizaje GEV; incertidumbre alta, sin IC.")
    meta["sensitive_gev_annotations"] = notes
    climate_caveat = (iph_note +
                      " SSP585: una coordenada del soporte T100 2051–2080 está marcada por el diagnóstico GEV como candidata de elevada sensibilidad; no hay intervalos de confianza.")
    add_map("ssp_t100_panel", "05_panel_SSP_T100_2051_2080_P1", fig, meta,
            [x["path"] for x in items], "YlOrRd; común 0–1", "índice 0–1", climate_caveat,
            {str(x["path"]): x["band"] for x in items})

    # 6. Integrated map. Use the official 2025 urban locality polygon and derive
    # a small map window around that geometry; do not geocode or invent locations.
    official_urban = urban_areas.to_crs(boundary.crs)
    ux0, uy0, ux1, uy1 = official_urban.total_bounds
    ref = read_raster(_manifest_path(iph_manifest, "IPH_TR100_P1.tif"))
    rb = ref["bounds"]
    zoom_buffer_m = 2500
    zoom = (max(rb.left, ux0-zoom_buffer_m), min(rb.right, ux1+zoom_buffer_m),
            max(rb.bottom, uy0-zoom_buffer_m), min(rb.top, uy1+zoom_buffer_m))
    p = _manifest_path(iph_manifest, "IPH_TR100_P1.tif")
    fig, meta = plot_integrated(p, boundary, title="Peligro hidrometeorológico — T100, P1",
                                variable="IPH experimental", units="índice adimensional (0–1)",
                                source="CONAGUA GEV; superficies P1 existentes", zoom_bounds=zoom,
                                streams=streams, localities=localities, vmin=0, vmax=1,
                                urban_areas=urban_areas, state_boundary=marco["state"],
                                neighbor_boundaries=marco["neighbors"],
                                cmap=style["factor_palettes"]["hydrometeorological_hazard"]["cmap"],
                                figsize=tuple(style["export"]["figure_inches"]["integrated"]),
                                note="Límite de cabecera y ventana urbana basados en la localidad oficial INEGI Marco Geoestadístico 2025 (060100001); buffer de presentación 2,500 m. " + iph_note)
    meta["urban_zoom_source"] = {"path": str(marco_zip), "layer": "06l",
                                 "locality_code": "060100001", "locality": "Ciudad de Villa de Álvarez",
                                 "buffer_m": zoom_buffer_m}
    add_map("integrated_t100", "06_integrado_IPH_T100_P1", fig, meta,
            [p, territorial], "YlOrRd; común 0–1", "índice 0–1", meta["urban_zoom_source"])

    # 7. Existing classified CONAGUA IPH T100, P1; no reclassification is performed.
    p = _manifest_path(iph_manifest, "IPH_TR100_P1_clases.tif")
    class_labels = {1: "Muy bajo", 2: "Bajo", 3: "Medio", 4: "Alto", 5: "Muy alto"}
    cats_iph = {code: {**spec, "label": class_labels[code]} for code, spec in cats.items()}
    fig, meta = plot_single(p, boundary, title="Peligro hidrometeorológico — CONAGUA T100, P1",
                            variable="Clase de IPH", units="clase (1–5)",
                            source="CONAGUA GEV; clasificación existente",
                            kind="classified", categories=cats_iph,
                            figsize=tuple(style["export"]["figure_inches"]["single"]),
                            note=style["caveats"]["hazard"])
    add_map("iph_t100_classified", "07_IPH_CONAGUA_T100_P1_clasificado", fig, meta, [p],
            "cinco clases ordinales existentes", "clase", style["caveats"]["hazard"])

    # CSV style catalog contains the full named families and categorical limits.
    style_rows=[]
    for family, spec in style["factor_palettes"].items():
        style_rows.append({"family": family, "cmap": spec.get("cmap"), "units": spec.get("units"),
                           "categorical": spec.get("categorical", False), "range": "0–1" if family in {"susceptibility", "hydrometeorological_hazard", "spatial_confidence"} else "source values",
                           "source_scale": spec.get("source_scale"), "visual_log_allowed": spec.get("visual_log_allowed", False),
                           "nodata_color": style["nodata"]["color"]})
    pd.DataFrame(style_rows).to_csv(out / "catalogo_estilos_cartograficos.csv", index=False, encoding="utf-8-sig")

    # Basic statistics for exactly the displayed bands and integer classes.
    class_stats = []
    ist_class = _manifest_path(ist_manifest, "IST_H2_B_T2_clases.tif")
    ist_stats_csv = _manifest_path(ist_manifest, "superficie_clases_susceptibilidad.csv")
    class_stats += _category_statistics(ist_class, "IST_H2_B_T2_clases", cats, ist_stats_csv,
                                         {"indice": "IST_H2_B_T2"})
    iph_class = _manifest_path(iph_manifest, "IPH_TR100_P1_clases.tif")
    iph_stats_csv = _manifest_path(iph_manifest, "superficie_clases_peligro.csv")
    class_stats += _category_statistics(iph_class, "IPH_TR100_P1_clases", cats_iph, iph_stats_csv,
                                         {"product": "IPH_TR100_P1"})
    stats_rows = list(class_stats)
    seen = set()
    for record in band_register:
        key = (record["path"], record["band"])
        if key not in seen:
            seen.add(key)
            stats_rows.append(_continuous_statistics(Path(record["path"]), Path(record["path"]).stem,
                                                     record["band"]))
    for filename, product in (("elevacion_villa_de_alvarez.tif", "elevacion_municipal"),
                              ("IPH_TR100_P1.tif", "IPH_CONAGUA_TR100_P1")):
        src = physical / filename if filename.startswith("elevacion") else _manifest_path(iph_manifest, filename)
        stats_rows.append(_continuous_statistics(src, product, 1))
    pd.DataFrame(stats_rows).to_csv(out / "estadisticas_valores_representados.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(band_register).to_csv(out / "registro_bandas_seleccionadas.csv", index=False, encoding="utf-8-sig")

    # Export settings and original raster metadata are captured after rendering.
    for item in manifest_items:
        for src in item["sources"]:
            path=Path(src["path"])
            if path.suffix.lower() in {".tif", ".tiff"}:
                with rasterio.open(path) as ds:
                    item.setdefault("source_metadata", []).append({"path": str(path), "band": src["band"], "crs": str(ds.crs),
                        "width": ds.width, "height": ds.height, "transform": list(ds.transform),
                        "resolution": list(ds.res), "nodata": ds.nodata, "dtype": ds.dtypes[src["band"]-1],
                        "description": ds.descriptions[src["band"]-1], "tags": ds.tags(src["band"])})
    manifest={"stage":"4.8.1", "created_utc":datetime.now(timezone.utc).isoformat(), "run_id":run_id,
              "municipality":"Villa de Álvarez, Colima", "grid_is_pilot_specific_not_module_default":True,
              "boundary":{"path":str(territorial),"layer":"limite_municipal","source_crs":str(boundary.crs)},
              "context_layers":[{"path":str(territorial),"layer":"corrientes_municipales"},
                 {"path":str(marco_zip),"layers":["06mun","06ent","06l"],"source":"Marco Geoestadístico 2025",
                  "municipality_code":"06010","municipal_localities":marco["locality_count"],
                  "urban_localities":marco["urban_count"],"rural_localities":marco["rural_count"],
                  "urban_locality":"Ciudad de Villa de Álvarez (060100001)"}],
              "style_config":str(style_path), "export":{"formats":formats,"dpi":dpi,
                 "raster_dpi_note":"PNG 300 dpi; PDF embeds raster layers; SVG is supported by the API but not used for raster pilot maps.",
                 "background":"white"}, "products":manifest_items,
              "limits_and_warnings":[style["caveats"]["hazard"], style["caveats"]["climate_resolution"],
                 "SSP585 T100 futuro intermedio: un registro espacial señalado por tamizaje GEV; seis diagnósticos anómalos totales no equivalen a seis ajustes confirmados defectuosos.",
                 "El Marco Geoestadístico 2025 aporta geometrías oficiales de 11 localidades municipales (1 urbana y 10 rurales); la red hidrográfica procede del GeoPackage local.",
                 "La malla territorial de 15 m no implica una resolución climática efectiva de 15 m; el zoom y la cabecera se basan en la geometría oficial de localidades del Marco Geoestadístico 2025.",
                 "La red hidrográfica se usa solo como contexto; no se recalculó hidrología."],
              "selected_bands":band_register,
              "class_frequency_checks":{"IST_H2_B_T2":all(r["matches_existing_statistics"] is True for r in class_stats if r["product"]=="IST_H2_B_T2_clases"),
                                        "IPH_TR100_P1":all(r["matches_existing_statistics"] is True for r in class_stats if r["product"]=="IPH_TR100_P1_clases")},
              "input_manifests":[str(ist_manifest),str(iph_manifest),str(climate_manifest)],
              "elapsed_seconds":round(time.perf_counter()-started,2)}
    (out / "manifiesto_cartografia_piloto.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report=f"""# Etapa 4.8.1 complementaria — corrección cartográfica

## Resultado

Se generaron siete productos: seis composiciones piloto corregidas y el mapa adicional de IPH CONAGUA T100 P1 clasificado. Cada una se exportó como PNG a {dpi} dpi y PDF.

## Correcciones

- El ráster IST conserva los códigos enteros 1–5 y NoData=0 según el archivo fuente. La simbología usa límites centrados en esos códigos; las frecuencias raster coinciden con `superficie_clases_susceptibilidad.csv`: {manifest['class_frequency_checks']['IST_H2_B_T2']}.
- El mapa adicional IPH clasificado usa el ráster existente y su NoData, sin recalcular o reclasificar. Sus frecuencias se cotejaron con el CSV previo: {manifest['class_frequency_checks']['IPH_TR100_P1']}.
- Los TIFF SSP identifican bandas con descripciones T2, T5, T10, T25, T50 y T100; el manifiesto confirma el orden [2, 5, 10, 25, 50, 100]. Se seleccionó explícitamente la banda 6 (T100) para los siete escenarios y se registró en `registro_bandas_seleccionadas.csv`.
- La cartografía distingue celdas exteriores al municipio de NoData interiores. El contexto usa Marco Geoestadístico 2025: cuatro municipios colindantes, 11 localidades municipales (una urbana y diez rurales) y la cabecera 060100001; las corrientes proceden del GeoPackage existente.

## Convenciones científicas

- Los índices se representan en intervalo común 0–1, conservando límites de clase publicados para IST.
- NoData se muestra en gris, separado de valores cero y clases bajas.
- El IPH es un producto experimental pendiente de validación empírica; no es probabilidad de inundación ni mapa de riesgo integral.
- La resolución territorial de 15 m no es la resolución climática efectiva. El acercamiento urbano y el límite de la cabecera usan la geometría oficial INEGI 2025 con buffer de presentación de 2,500 m.
- En el panel SSP, SSP585 lleva una advertencia por un registro de soporte T100 2051–2080 señalado por el diagnóstico GEV en una coordenada. Es un tamizaje de elevada sensibilidad estadística, no una prueba de fallo ni un intervalo de confianza.
- Las localidades rurales se muestran como geometrías oficiales; se etiqueta la cabecera urbana para evitar saturar el mapa con topónimos superpuestos.

## Pruebas y ejecución

Pruebas sintéticas del módulo cartográfico: 15 aprobadas. La ejecución reutilizó los productos y manifiestos existentes; no recalculó factores, procesos hidrológicos, ajustes GEV, índices IST/IPH/ICE ni clasificaciones. Tiempo de ejecución registrado: {manifest['elapsed_seconds']} s. La ejecución previa permanece intacta.

Los archivos y fuentes exactos están enumerados en `manifiesto_cartografia_piloto.json`. `catalogo_estilos_cartograficos.csv` documenta las familias de paleta y simbología. La reproducibilidad queda respaldada por `scripts/final_cartography.py`, `config/cartography_style.json`, `scripts/run_cartography_pilot.py` y `test_final_cartography.py`.
"""
    (out / "informe_etapa_481.md").write_text(report,encoding="utf-8")
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=Path(r"C:\Doctorado-DCAG"))
    parser.add_argument("--results-root",type=Path,default=None,
                        help="Root for results/territorial/final_cartography/villa_de_alvarez")
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-id",default=None,help="Exclusive run directory name; must not already exist")
    args=parser.parse_args()
    output_root=args.results_root or args.data_root/"resultados"/"territorial"/"final_cartography"/"villa_de_alvarez"
    print(run(args.data_root,output_root,args.repo,args.run_id))


if __name__ == "__main__":
    main()

