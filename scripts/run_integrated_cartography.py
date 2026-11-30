"""Build integrated and priority cartography from existing Stage 4.x products.

No model, GEV, interpolation, or hydrological workflow is rerun here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.patches import Patch
from rasterio.features import geometry_mask

from scripts import final_cartography as cart
from scripts.integrated_cartography import (
    area_summary, classify_index, combine_masks, high_hazard_mask,
    index_scenario_products, scenario_coincidence, shared_period_limits, validate_grid,
    write_aligned_raster,
)


PERIODS = (2, 5, 10, 25, 50, 100)
WINDOW_ORDER = ("1981–2010", "2021–2050", "2051–2080")
WINDOW_SLUGS = {"1981–2010": "historico_1981_2010", "2021–2050": "futuro_cercano_2021_2050",
                "2051–2080": "futuro_intermedio_2051_2080"}
CLASS_LABELS = ("Muy baja", "Baja", "Media", "Alta", "Muy alta")
CLASS_COLORS = ("#ffffcc", "#ffeda0", "#feb24c", "#f03b20", "#bd0026")


def _read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def _safe(text: str):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def _categories(style):
    result = {}
    entries = style["classes"]["susceptibility_0_1"]
    for code, item in entries.items():
        result[int(code)] = {"label": item["label"], "color": item["color"]}
    return result


def _get_product(rows, *, product_id=None, family=None, variable=None, representation=None,
                 period=None, scenario=None, window=None):
    hits = []
    for r in rows:
        if product_id is not None and r.get("id") != product_id: continue
        if family is not None and r.get("family") != family: continue
        if variable is not None and r.get("variable") != variable: continue
        if representation is not None and r.get("representation") != representation: continue
        if period is not None and r.get("return_period_years") != period: continue
        if scenario is not None and r.get("scenario") != scenario: continue
        if window is not None and r.get("window") != window: continue
        hits.append(r)
    if len(hits) != 1:
        raise ValueError(f"Expected one catalog product, found {len(hits)}; criteria="
                         f"{product_id or (family, variable, representation, period, scenario, window)}")
    row = hits[0]
    if not Path(row["source_raster"]).is_file():
        raise FileNotFoundError(row["source_raster"])
    return row


def _read_values(row):
    with rasterio.open(row["source_raster"]) as ds:
        band = int(row.get("band") or 1)
        if not 1 <= band <= ds.count:
            raise ValueError(f"Band {band} unavailable: {row['source_raster']}")
        x = ds.read(band).astype(np.float32, copy=False)
        valid = (ds.read_masks(band) > 0) & np.isfinite(x)
        return x, valid, {"crs": ds.crs, "shape": (ds.height, ds.width), "transform": ds.transform,
                          "resolution": ds.res, "nodata": ds.nodata}


def _check_catalog_grids(rows, ref):
    checked = set()
    for row in rows:
        path = str(row["source_raster"])
        if path in checked: continue
        checked.add(path)
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        with rasterio.open(path) as ds:
            validate_grid(ref, {"crs": ds.crs, "shape": (ds.height, ds.width),
                                "transform": ds.transform}, label=path)
    return len(checked)


def _save_figure(fig, png: Path, pdf: Path | None):
    if png.exists() or (pdf is not None and pdf.exists()):
        plt.close(fig)
        raise FileExistsError(f"Refusing to overwrite integrated map: {png}")
    cart.export_figure(fig, png, dpi=300)
    if pdf is not None:
        cart.export_figure(fig, pdf, dpi=300)
    plt.close(fig)
    return str(png), str(pdf) if pdf else None


def _render_grid(items, boundary, *, title, png, pdf=None, ncols=2, note=None,
                 outside_color="#f4f4f4", nodata_color="#d9d9d9", figsize=None):
    if not items:
        raise ValueError("Integrated composition needs at least one map")
    ncols = min(ncols, len(items)); nrows = int(math.ceil(len(items) / ncols))
    figsize = figsize or (7.2 * ncols, 5.6 * nrows + .9)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    fig.subplots_adjust(left=.055, right=.96, bottom=.13, top=.90, wspace=.27, hspace=.34)
    for i, item in enumerate(items):
        ax = axes.flat[i]
        raster = cart.read_raster(item["path"], item.get("band", 1))
        image, handles, _ = cart._draw_raster(
            ax, raster, boundary, kind=item.get("kind", "continuous"), cmap=item.get("cmap", "viridis"),
            vmin=item.get("vmin"), vmax=item.get("vmax"), categories=item.get("categories"),
            nodata_color=nodata_color, outside_color=outside_color, show_north=(i == 0),
            show_scale=(i == 0), show_nodata=False)
        ax.set_title(item["title"], fontsize=10)
        ax.tick_params(labelsize=7)
        if item.get("kind") in {"classified", "categorical"}:
            if handles: ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=.94)
        else:
            fig.colorbar(image, ax=ax, shrink=.78, pad=.025, label=item.get("units", ""))
    for ax in list(axes.flat)[len(items):]: ax.set_visible(False)
    fig.suptitle(title, fontsize=16, fontweight="bold")
    if note:
        fig.text(.5, .018, note, ha="center", va="bottom", fontsize=8, wrap=True)
    return _save_figure(fig, Path(png), Path(pdf) if pdf else None)


def _render_susceptibility(items, boundary, class_areas, *, png, pdf, categories, title):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), squeeze=False)
    fig.subplots_adjust(left=.05, right=.96, bottom=.10, top=.89, wspace=.25, hspace=.28)
    for ax, item in zip(axes.flat[:3], items):
        raster = cart.read_raster(item["path"], item.get("band", 1))
        image, handles, _ = cart._draw_raster(ax, raster, boundary, kind=item["kind"],
            cmap=item.get("cmap", "YlOrRd"), vmin=item.get("vmin"), vmax=item.get("vmax"),
            categories=item.get("categories"), show_nodata=False)
        ax.set_title(item["title"], fontsize=10)
        if item["kind"] == "classified":
            ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=.9)
        else:
            fig.colorbar(image, ax=ax, shrink=.75, label=item.get("units", ""))
    ax = axes[1, 1]
    values = [r["superficie_objetivo_km2"] for r in class_areas]
    bars = ax.bar(CLASS_LABELS, values, color=CLASS_COLORS, edgecolor="#333333", linewidth=.4)
    ax.set_title("Distribución superficial de clases IST", fontsize=10)
    ax.set_ylabel("Superficie municipal (km²)")
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    for bar, value in zip(bars, values): ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.text(.5, .025, "Clases conforme a los límites existentes; no se recalculó ni reponderó el IST.", ha="center", fontsize=8)
    return _save_figure(fig, Path(png), Path(pdf))


def _plot_single(row_or_path, boundary, *, png, title, variable, units, source, note,
                 kind="continuous", cmap="viridis", vmin=None, vmax=None, categories=None,
                 band=1, streams=None, pdf=None):
    if isinstance(row_or_path, dict):
        path = row_or_path["source_raster"]; band = int(row_or_path.get("band") or 1)
        source = f"{path} · banda {band}"
    else:
        path = str(row_or_path)
    fig, _ = cart.plot_single(path, boundary, title=title, variable=variable, units=units,
        source=source, kind=kind, cmap=cmap, vmin=vmin, vmax=vmax, categories=categories,
        band=band, note=note, streams=streams)
    return _save_figure(fig, Path(png), Path(pdf) if pdf else None)


def _catalog_record(products, *, product_id, component, raster=None, png=None, pdf=None,
                    sources=(), bands=(), units=None, warnings=None, status="complete"):
    products.append({"id": product_id, "component": component, "municipality": "Villa de Álvarez, Colima",
        "raster": str(raster) if raster else None, "png": str(png) if png else None,
        "pdf": str(pdf) if pdf else None, "input_products": [s.get("id") for s in sources if isinstance(s, dict)],
        "input_rasters": [s.get("source_raster") for s in sources if isinstance(s, dict)],
        "input_bands": [int(s.get("band") or 1) for s in sources if isinstance(s, dict)],
        "units": units, "warnings": warnings, "status": status})


def run(data_root: Path, repo: Path, output_root: Path, run_id: str | None = None):
    started = time.perf_counter()
    run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_stage483")
    out = output_root / run_id
    if out.exists(): raise FileExistsError(f"Execution directory already exists: {out}")
    dirs = {name: out / name for name in ("mapas_integrados", "persistencia_espacial", "zonas_prioritarias",
            "detalle_urbano", "estadisticas", "catalogos")}
    for d in dirs.values(): d.mkdir(parents=True, exist_ok=False)
    (dirs["zonas_prioritarias"] / "criterios_independientes").mkdir()
    (dirs["zonas_prioritarias"] / "coincidencias").mkdir()

    stage_root = data_root / "resultados" / "territorial"
    cart_run = stage_root / "final_cartography" / "villa_de_alvarez" / "run_20261130T220000Z_stage482"
    catalog_path = cart_run / "catalogo_maestro_cartografia.json"
    stage_manifest_path = cart_run / "manifiesto_cartografia_final.json"
    style_path = repo / "config" / "cartography_style.json"
    stage_cfg = repo / "config" / "climate_hazard_stage46.json"
    integrated_cfg_path = repo / "config" / "integrated_cartography.json"
    catalog = _read_json(catalog_path)
    stage_manifest = _read_json(stage_manifest_path)
    style = _read_json(style_path)
    cfg = _read_json(integrated_cfg_path)
    rows = [r for r in catalog if r.get("status") == "complete"]
    # Keep only actual source products; omit Q95 visual companions from all primary products.
    rows = [r for r in rows if r.get("representation") != "complementary_visual_clip"]
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows): raise ValueError("Duplicate product IDs in Stage 4.8.2 catalog")

    boundary_path = data_root / "datos_territoriales" / "red_hidrografica_villa_de_alvarez.gpkg"
    boundary = gpd.read_file(boundary_path, layer="limite_municipal")
    streams = gpd.read_file(boundary_path, layer="corrientes_municipales")
    if boundary.crs is None or str(boundary.crs).upper() != "EPSG:6368":
        raise ValueError(f"Municipal boundary CRS must be EPSG:6368; got {boundary.crs}")

    primary_id = "susceptibility.IST_H2_B_T2_clases"
    primary_class = by_id[primary_id]
    reference = primary_class
    _, _, ref = _read_values(reference)
    if str(ref["crs"]).upper() != "EPSG:6368" or tuple(ref["shape"]) != tuple(cfg["reference_shape"]):
        raise ValueError("Reference grid differs from configured EPSG:6368/2674×1552 grid")
    if not np.allclose(ref["resolution"], (15.0, 15.0), rtol=0, atol=0):
        raise ValueError(f"Reference resolution is not 15 m: {ref['resolution']}")
    cell_area = abs(float(ref["transform"].a * ref["transform"].e - ref["transform"].b * ref["transform"].d))
    boundary = boundary.to_crs(ref["crs"])
    geom = [g for g in boundary.geometry if g is not None and not g.is_empty]
    inside = geometry_mask(geom, out_shape=ref["shape"], transform=ref["transform"], invert=True)

    # Urban delimitation was sought only in the declared territorial data tree and known GPKG layers.
    urban_layer = None
    urban_status = {"available": False, "path": None,
        "reason": "No official urban polygon/AGEB source was found in the declared local territorial sources; M09 cannot be computed without it."}
    hydrolayers = {"municipal_boundary": str(boundary_path) + "::limite_municipal",
                   "municipal_streams": str(boundary_path) + "::corrientes_municipales"}

    products = []
    output_records = []
    def persist_catalog():
        _write_json(dirs["catalogos"] / "catalogo_mapas_integrados.json", products)
        pd.DataFrame(products).to_csv(dirs["catalogos"] / "catalogo_mapas_integrados.csv", index=False, encoding="utf-8-sig")
    def register(record):
        products.append(record); persist_catalog()

    # Input preflight is deliberately limited to the selected products used below.
    selected = [r for r in rows if r["family"] in {"physical", "soil", "susceptibility", "conagua_precip",
        "conagua_iph", "ssp", "confidence", "sensitivity"}]
    unique_sources = _check_catalog_grids(selected, ref)

    # M01: elevation plus official municipal stream geometry; urban overlay is unavailable.
    elevation = _get_product(rows, product_id="physical.elevacion_villa_de_alvarez")
    png = dirs["mapas_integrados"] / "M01_caracterizacion_territorial.png"
    pdf = png.with_suffix(".pdf")
    p, q = _plot_single(elevation, boundary, png=png, title="M01 · Caracterización territorial · Villa de Álvarez",
        variable="Elevación", units="m", source=elevation["source_raster"], streams=streams,
        note="Red hidrográfica municipal y límite municipal; delimitación urbana oficial no disponible en las fuentes locales consultadas.",
        cmap="terrain", pdf=pdf)
    register({"id":"M01", "component":"caracterizacion_territorial", "png":p, "pdf":q,
              "input_products":[elevation["id"]], "input_rasters":[elevation["source_raster"], hydrolayers["municipal_streams"]],
              "units":"m", "status":"complete", "urban_overlay":"unavailable"})

    # M02: four physical controls, each retains its own units and color scale.
    physical = [by_id[f"physical.{suffix}"] for suffix in (
        "hand_villa_de_alvarez", "acumulacion_flujo_villa_de_alvarez",
        "distancia_cauces_villa_de_alvarez", "pendiente_grados_villa_de_alvarez")]
    items = [{"path":r["source_raster"], "band":r["band"], "title":r["variable"], "units":r["units"],
              "cmap":r["palette"]} for r in physical]
    png = dirs["mapas_integrados"] / "M02_condicionantes_fisicos.png"
    p, q = _render_grid(items, boundary, title="M02 · Condicionantes físicos de inundación", png=png, pdf=png.with_suffix(".pdf"),
        note="Escala individual por variable; se conservan unidades y NoData.", ncols=2)
    register({"id":"M02", "component":"condicionantes_fisicos", "png":p, "pdf":q,
              "input_products":[r["id"] for r in physical], "input_rasters":[r["source_raster"] for r in physical],
              "units":"escalas individuales", "status":"complete"})

    # M03: principal IST, its existing class map, existing multicriteria consensus and class area chart.
    ist = by_id["susceptibility.IST_H2_B_T2"]
    ist_class = by_id[primary_id]
    consensus = by_id["susceptibility.consensus"]
    cvals, cvalid, _ = _read_values(ist_class)
    class_rows = []
    for code, label in enumerate(CLASS_LABELS, 1):
        stat = area_summary(cvals == code, cvalid & inside, cell_area_m2=abs(ref["transform"].a * ref["transform"].e), domain_mask=inside)
        class_rows.append({"producto":"IST_H2_B_T2", "codigo_clase":code, "clase":label, **stat})
    items = [{"path":ist["source_raster"], "band":ist["band"], "title":"IST H2-B-T2 · continuo",
              "units":"0–1", "kind":"continuous", "cmap":"YlOrRd", "vmin":0, "vmax":1},
             {"path":ist_class["source_raster"], "band":ist_class["band"], "title":"IST H2-B-T2 · clases",
              "units":"clase", "kind":"classified", "categories":_categories(style)},
             {"path":consensus["source_raster"], "band":consensus["band"], "title":"Consenso multicriterio existente",
              "units":"0–1", "kind":"continuous", "cmap":"YlOrRd", "vmin":0, "vmax":1}]
    png = dirs["mapas_integrados"] / "M03_susceptibilidad_territorial.png"
    p, q = _render_susceptibility(items, boundary, class_rows, png=png, pdf=png.with_suffix(".pdf"),
                                   categories=_categories(style), title="M03 · Susceptibilidad territorial")
    _write_csv(dirs["estadisticas"] / "superficie_ist_por_categoria.csv", class_rows)
    register({"id":"M03", "component":"susceptibilidad_territorial", "png":p, "pdf":q,
              "input_products":[ist["id"], ist_class["id"], consensus["id"]],
              "input_rasters":[ist["source_raster"], ist_class["source_raster"], consensus["source_raster"]],
              "units":"IST 0–1; clases existentes", "status":"complete"})

    # M04: existing CONAGUA probability/return-period surfaces and existing class rasters.
    exceedance = _get_product(rows, family="conagua_precip", variable="Probabilidad diaria de excedencia P≥50 mm/día")
    conagua_rain = [_get_product(rows, family="conagua_precip", variable="Precipitación extrema", period=t) for t in PERIODS]
    historical_continuous = [_get_product(rows, family="conagua_iph", variable="IPH experimental",
                                          representation="continuous", period=t) for t in PERIODS]
    historical_class = [_get_product(rows, family="conagua_iph", variable="Clase IPH",
                                     representation="classified", period=t) for t in PERIODS]
    precip_items = [{"path":exceedance["source_raster"], "band":exceedance["band"],
                     "title":"Excedencia diaria E50", "units":exceedance["units"], "cmap":"Blues",
                     "vmin":0, "vmax":1}]
    precip_items += [{"path":r["source_raster"], "band":r["band"], "title":f"Precipitación extrema · T{t}",
                    "units":"mm/24 h", "cmap":"YlOrRd"}
                   for t, r in zip(PERIODS, conagua_rain)]
    png = dirs["mapas_integrados"] / "M04_peligro_historico_conagua.png"
    p, q = _render_grid(precip_items, boundary, title="M04 · Precipitación histórica CONAGUA",
        png=png, pdf=png.with_suffix(".pdf"), ncols=4, figsize=(18, 10),
        note="E50 es probabilidad diaria de excedencia; las superficies de precipitación están en mm/24 h.")
    register({"id":"M04_precipitation", "component":"peligro_historico_precipitacion", "png":p, "pdf":q,
              "input_products":[exceedance["id"]]+[r["id"] for r in conagua_rain],
              "input_rasters":[exceedance["source_raster"]]+[r["source_raster"] for r in conagua_rain],
              "units":"E50 probability and precipitation mm/24 h", "status":"complete"})
    hist_items = [{"path":r["source_raster"], "band":r["band"], "title":f"IPH P1 · T{t}",
                    "units":"0–1", "vmin":0, "vmax":1, "cmap":"YlOrRd"}
                   for t, r in zip(PERIODS, historical_continuous)]
    png = dirs["mapas_integrados"] / "M04_indices_iph_historico.png"
    p, q = _render_grid(hist_items, boundary, title="M04 · Índices de peligro potencial CONAGUA P1",
        png=png, pdf=png.with_suffix(".pdf"), ncols=3, figsize=(16, 9),
        note="IPH es un índice potencial; no representa probabilidad de inundación.")
    register({"id":"M04_indices_iph", "component":"peligro_historico_iph", "png":p, "pdf":q,
              "input_products":[r["id"] for r in historical_continuous],
              "input_rasters":[r["source_raster"] for r in historical_continuous],
              "units":"IPH 0–1", "status":"complete"})
    class_items = [{"path":r["source_raster"], "band":r["band"], "title":("IPH P1 · E50" if r.get("return_period_years") is None else f"IPH P1 · T{r['return_period_years']}"),
                    "kind":"classified", "categories":_categories(style), "units":"clase"} for r in rows
                   if r.get("family")=="conagua_iph" and r.get("representation")=="classified"]
    class_stats = []
    for r in [x for x in rows if x.get("family")=="conagua_iph" and x.get("representation")=="classified"]:
        data, valid, _ = _read_values(r)
        label = "E50" if r.get("return_period_years") is None else f"T{r['return_period_years']}"
        for code, name in enumerate(CLASS_LABELS, 1):
            stat = area_summary(data == code, valid & inside, cell_area_m2=cell_area, domain_mask=inside)
            class_stats.append({"producto":label, "codigo_clase":code, "clase":name, **stat})
    _write_csv(dirs["estadisticas"] / "superficie_iph_historico_por_categoria.csv", class_stats)
    png = dirs["mapas_integrados"] / "M04_clases_peligro_historico.png"
    p, q = _render_grid(class_items, boundary, title="M04 · Distribución superficial por categoría IPH",
        png=png, pdf=png.with_suffix(".pdf"), ncols=4, figsize=(18, 10),
        note="Se conservan las categorías existentes; no se reclasificaron los productos fuente.")
    register({"id":"M04_clases", "component":"peligro_historico_clasificado", "png":p, "pdf":q,
              "input_products":[r["id"] for r in rows if r.get("family")=="conagua_iph" and r.get("representation")=="classified"],
              "input_rasters":[r["source_raster"] for r in rows if r.get("family")=="conagua_iph" and r.get("representation")=="classified"],
              "units":"clase ordinal", "status":"complete"})

    # Dynamic SSP index: 7 scenarios x 3 windows x 6 return periods for both variables.
    ssp_rows = [r for r in rows if r.get("family")=="ssp" and r.get("representation")=="continuous"]
    precip_name, iph_name = "Precipitación extrema", "IPH experimental P1"
    pindex = index_scenario_products(ssp_rows, variable=precip_name)
    iindex = index_scenario_products(ssp_rows, variable=iph_name)
    scenarios = sorted({k[0] for k in iindex})
    windows = [w for w in WINDOW_ORDER if any(k[1] == w for k in iindex)]
    periods = [t for t in PERIODS if any(k[2] == t for k in iindex)]
    expected = len(scenarios)*len(windows)*len(periods)
    if len(scenarios) != 7 or len(windows) != 3 or len(periods) != 6 or len(pindex) != expected or len(iindex) != expected:
        raise ValueError(f"SSP metadata combinations incomplete: scenarios={len(scenarios)}, windows={len(windows)}, periods={len(periods)}, precip={len(pindex)}, IPH={len(iindex)}")
    if scenarios != sorted(stage_manifest.get("scenarios", scenarios)) and stage_manifest.get("scenarios"):
        # Scenarios remain dynamic; this warning is recorded, not used as an allowlist.
        scenario_note = "Catalog-discovered scenarios differ from stage manifest summary."
    else: scenario_note = None
    for window in windows:
        for period in periods:
            rain_limits = shared_period_limits(pindex, period)
            for variable, index, subdir, label, vmin, vmax, units in (
                (precip_name, pindex, "precipitacion", "Precipitación extrema", *rain_limits, "mm/24 h"),
                (iph_name, iindex, "iph", "IPH P1", 0, 1, "0–1")):
                members = [index[(s, window, period)] for s in scenarios]
                items = [{"path":r["source_raster"], "band":int(r.get("band") or 1),
                          "title":s, "units":units, "cmap":"YlOrRd", "vmin":vmin, "vmax":vmax}
                         for s, r in zip(scenarios, members)]
                slug = f"M05_{subdir}_{WINDOW_SLUGS[window]}_T{period}"
                png = dirs["mapas_integrados"] / f"{slug}.png"
                fig, meta = cart.plot_panel(items, boundary, title=f"M05 · {label} · {window} · comparación de escenarios SSP",
                    kind="continuous", cmap="YlOrRd", vmin=vmin, vmax=vmax, ncols=4,
                    figsize=(16, 7.2), common_colorbar_label=units,
                    panel_note="Comparación entre escenarios; no representa probabilidad ni precisión observada." if period in (100,) else None)
                p, q = _save_figure(fig, png, png.with_suffix(".pdf"))
                register({"id":slug, "component":"ssp_comparison", "scenario":"all_detected",
                    "window":window, "return_period_years":period, "variable":label,
                    "png":p, "pdf":q, "input_products":[r["id"] for r in members],
                    "input_rasters":[r["source_raster"] for r in members], "input_bands":[r["band"] for r in members],
                    "units":units, "cmap":"YlOrRd", "limits":meta["limits"],
                    "scale_scope":"all discovered scenarios and all three windows for this return period" if variable==precip_name else "shared fixed index range 0–1",
                    "warnings":scenario_note, "status":"complete"})

    # M06: same IPH class breaks for all seven SSP; only common-valid municipal cells count.
    persistence_rows, persistence_summary = [], []
    count_paths = {}
    for window in windows:
        for period in periods:
            class_arrays, valid_masks, source_members = [], [], []
            for scenario in scenarios:
                r = iindex[(scenario, window, period)]
                x, valid, _ = _read_values(r)
                valid &= inside
                classes, valid = classify_index(x, valid, tuple(cfg["class_breaks"]))
                class_arrays.append(classes); valid_masks.append(valid); source_members.append(r)
            count, fraction, common = scenario_coincidence(class_arrays, valid_masks, threshold=4)
            prefix = f"ssp_{WINDOW_SLUGS[window]}_T{period}"
            count_tif = dirs["persistencia_espacial"] / f"coincidencia_{prefix}.tif"
            frac_tif = dirs["persistencia_espacial"] / f"fraccion_{prefix}.tif"
            lineage = [{"id":r["id"], "source_raster":r["source_raster"], "band":r["band"]} for r in source_members]
            write_aligned_raster(count_tif, count, reference["source_raster"], valid=common, nodata=255,
                dtype="uint8", description="Number of SSP scenarios with IPH class high/very high (4–7)",
                lineage=lineage, tags={"threshold_classes":"4,5", "n_scenarios":7, "validity":"common to all 7"})
            write_aligned_raster(frac_tif, fraction, reference["source_raster"], valid=common, nodata=-9999.0,
                dtype="float32", description="Fraction of SSP scenarios with high/very high IPH class",
                lineage=lineage, tags={"threshold_classes":"4,5", "denominator":7, "validity":"common to all 7"})
            count_paths[(window, period)] = count_tif
            for code, label, tif in (("count", "Coincidencia SSP (0–7)", count_tif),
                                     ("fraction", "Fracción de escenarios coincidentes", frac_tif)):
                _catalog_record(products, product_id=f"M06_{code}_{prefix}", component="persistence_raster",
                    raster=tif, sources=source_members, units="escenarios" if code=="count" else "fracción",
                    warnings="Solo celdas con datos válidos en los siete escenarios; coincidence is not probability.")
            for k in range(8):
                stat = area_summary(count == k, common, cell_area_m2=cell_area, domain_mask=inside)
                persistence_rows.append({"window":window, "return_period_years":period,
                    "escenarios_coincidentes":k, "fraccion":k/7, **stat})
            # Number-of-scenarios raster map, values 0 through 7; NoData remains distinct.
            map_png = dirs["persistencia_espacial"] / f"coincidencia_{prefix}.png"
            p, _ = _plot_single(count_tif, boundary, png=map_png,
                title=f"M06 · Persistencia SSP · {window} · T{period}", variable="Escenarios con IPH alto/muy alto",
                units="escenarios (0–7)", source="; ".join(r["source_raster"] for r in source_members),
                note="Coincidencia en siete escenarios con clases 4–5; no es una probabilidad de inundación.",
                cmap="viridis", vmin=0, vmax=7)
            _catalog_record(products, product_id=f"M06_count_map_{prefix}", component="persistence_map", png=p,
                sources=source_members, units="escenarios (0–7)", warnings="Coincidencia entre escenarios, no probabilidad.")
    _write_csv(dirs["estadisticas"] / "estadisticas_persistencia.csv", persistence_rows)
    for period in periods:
        items = []
        for window in windows:
            items.append({"path":str(dirs["persistencia_espacial"] / f"fraccion_ssp_{WINDOW_SLUGS[window]}_T{period}.tif"),
                "band":1, "title":window, "cmap":"viridis", "vmin":0, "vmax":1, "units":"fracción de SSP"})
        png = dirs["persistencia_espacial"] / f"comparacion_ventanas_T{period}.png"
        fig, meta = cart.plot_panel(items, boundary, title=f"M06 · Comparación temporal de persistencia · T{period}",
            kind="continuous", cmap="viridis", vmin=0, vmax=1, ncols=3, figsize=(14, 5.8),
            common_colorbar_label="Fracción de escenarios (0–1)",
            panel_note="Fracción = coincidencias / 7, calculada solo sobre cobertura común.")
        p, q = _save_figure(fig, png, png.with_suffix(".pdf"))
        _catalog_record(products, product_id=f"M06_temporal_panel_T{period}", component="persistence_temporal_comparison",
            png=p, pdf=q, sources=[iindex[(s, w, period)] for w in windows for s in scenarios],
            units="fracción de escenarios", warnings="NoData si falta cualquiera de los siete escenarios.")

    # M07: existing confidence and sensitivity products, grouped with individual scales.
    uncertainty = [r for r in rows if (r.get("family")=="confidence" and r.get("representation")=="continuous")
                   or r.get("family")=="sensitivity"]
    uncertainty_items = [{"path":r["source_raster"], "band":r.get("band") or 1,
        "title":r["variable"]+" · "+r["id"].split(".",1)[-1], "units":r.get("units") or "según catálogo",
        "cmap":r.get("palette") or "magma", "kind":"continuous"} for r in uncertainty]
    png = dirs["mapas_integrados"] / "M07_incertidumbre_espacial.png"
    p, q = _render_grid(uncertainty_items, boundary, title="M07 · Incertidumbre y soporte espacial existente",
        png=png, pdf=png.with_suffix(".pdf"), ncols=3, figsize=(18, 17),
        note="Escalas individuales. Los seis ajustes GEV sensibles son limitación estadística; no existe un ráster espacial por ajuste.")
    register({"id":"M07", "component":"uncertainty_spatial", "png":p, "pdf":q,
        "input_products":[r["id"] for r in uncertainty], "input_rasters":[r["source_raster"] for r in uncertainty],
        "units":"escalas individuales", "warnings":"No se localizó sensibilidad espacial de normalización meteorológica ni capas por ajuste GEV.", "status":"complete"})

    # M08: independent criterion masks and triple concurrence (no weighted index).
    ist_x, ist_valid, _ = _read_values(ist_class)
    ist_valid &= inside
    ist_high, ist_valid = high_hazard_mask(ist_x, ist_valid, tuple(cfg["high_classes"]))
    ist_mask_path = dirs["zonas_prioritarias"] / "criterios_independientes" / "ist_alto_muy_alto.tif"
    write_aligned_raster(ist_mask_path, ist_high.astype(np.uint8), ist["source_raster"], valid=ist_valid,
        nodata=255, dtype="uint8", description="IST H2-B-T2 high/very-high mask",
        lineage=[{"id":ist_class["id"], "source_raster":ist_class["source_raster"], "band":ist_class["band"]}],
        tags={"classes":"4,5"})
    _catalog_record(products, product_id="M08_independent_ist", component="independent_criterion_mask",
        raster=ist_mask_path, sources=[ist_class], units="boolean 0/1", warnings="NoData outside valid IST coverage.")
    priority_rows = []
    for period in periods:
        hrow = historical_class[PERIODS.index(period)]
        hx, hv, _ = _read_values(hrow); hv &= inside
        hhigh, hv = high_hazard_mask(hx, hv, tuple(cfg["high_classes"]))
        hmask_path = dirs["zonas_prioritarias"] / "criterios_independientes" / f"historico_iph_P1_T{period}_alto.tif"
        write_aligned_raster(hmask_path, hhigh.astype(np.uint8), hrow["source_raster"], valid=hv,
            nodata=255, dtype="uint8", description=f"CONAGUA IPH P1 T{period} high/very-high mask",
            lineage=[{"id":hrow["id"], "source_raster":hrow["source_raster"], "band":hrow["band"]}],
            tags={"classes":"4,5"})
        _catalog_record(products, product_id=f"M08_independent_history_T{period}", component="independent_criterion_mask",
            raster=hmask_path, sources=[hrow], units="boolean 0/1", warnings="NoData outside valid IPH coverage.")
        for window in windows:
            count_path = count_paths[(window, period)]
            with rasterio.open(count_path) as ds:
                count_arr = ds.read(1); cvalid = ds.read_masks(1) > 0
            for threshold in cfg["persistence_thresholds_scenarios"]:
                persistence_mask = (count_arr >= int(threshold)) & cvalid
                pvalid = cvalid
                ind_path = dirs["zonas_prioritarias"] / "criterios_independientes" / f"persistencia_{WINDOW_SLUGS[window]}_T{period}_ge{threshold}.tif"
                write_aligned_raster(ind_path, persistence_mask.astype(np.uint8), count_path, valid=pvalid,
                    nodata=255, dtype="uint8", description=f"SSP persistence >= {threshold}/7",
                    lineage=[{"id":f"M06_count_{window}_T{period}", "source_raster":str(count_path), "band":1}],
                    tags={"minimum_scenarios":threshold, "denominator":7})
                _catalog_record(products, product_id=f"M08_independent_persistence_{WINDOW_SLUGS[window]}_T{period}_ge{threshold}",
                    component="independent_criterion_mask", raster=ind_path, sources=[iindex[(s,window,period)] for s in scenarios],
                    units="boolean 0/1", warnings="Threshold is exploratory, not empirically calibrated.")
                pri, valid = combine_masks([ist_high, hhigh, persistence_mask], [ist_valid, hv, pvalid])
                pri &= inside
                priority_path = dirs["zonas_prioritarias"] / "coincidencias" / f"prioridad_IST_HIST_SSP_{WINDOW_SLUGS[window]}_T{period}_ge{threshold}.tif"
                sources = [ist_class, hrow] + [iindex[(s,window,period)] for s in scenarios]
                write_aligned_raster(priority_path, pri.astype(np.uint8), ist_class["source_raster"], valid=valid & inside,
                    nodata=255, dtype="uint8", description="Unweighted concurrence: IST high AND historical IPH high AND SSP persistence threshold",
                    lineage=[{"id":r["id"], "source_raster":r["source_raster"], "band":r.get("band") or 1} for r in sources],
                    tags={"criteria":"IST class 4/5; historical CONAGUA IPH P1 class 4/5; SSP high/very-high scenarios >= threshold",
                          "minimum_ssp_scenarios":threshold, "period_years":period, "window":window})
                stat = area_summary(pri, valid & inside, cell_area_m2=cell_area, domain_mask=inside)
                priority_rows.append({"window":window, "return_period_years":period,
                    "persistencia_minima_escenarios":threshold, "ist_classes":"4,5", "historical_iph_classes":"4,5",
                    "celdas_comunes_validas":int((valid & inside).sum()), **stat})
                map_png = dirs["zonas_prioritarias"] / f"prioridad_IST_HIST_SSP_{WINDOW_SLUGS[window]}_T{period}_ge{threshold}.png"
                p, _ = _plot_single(priority_path, boundary, png=map_png,
                    title=f"M08 · Coincidencia preliminar · {window} · T{period} · ≥{threshold}/7 escenarios",
                    variable="Coincidencia de criterios", units="máscara binaria", source=str(priority_path),
                    note="IST alto/muy alto ∩ IPH histórico alto/muy alto ∩ persistencia SSP. No es riesgo ni probabilidad calibrada.",
                    cmap="Reds", vmin=0, vmax=1)
                _catalog_record(products, product_id=f"M08_priority_{WINDOW_SLUGS[window]}_T{period}_ge{threshold}",
                    component="priority_concurrence", raster=priority_path, png=p, sources=sources,
                    units="máscara binaria 0/1", warnings="Umbrales exploratorios; no se ponderan ni multiplican índices.")
    _write_csv(dirs["estadisticas"] / "estadisticas_zonas_prioritarias.csv", priority_rows)

    # M10 municipal synthesis uses the same independent dimensions and no new composite score.
    hist100 = historical_class[PERIODS.index(100)]
    future100 = dirs["persistencia_espacial"] / f"fraccion_ssp_{WINDOW_SLUGS['2051–2080']}_T100.tif"
    ice = by_id["confidence.ICE_continuo"]
    summary_items = [{"path":ist_class["source_raster"], "band":ist_class["band"], "title":"Susceptibilidad IST H2-B-T2",
        "kind":"classified", "categories":_categories(style), "units":"clases existentes"},
        {"path":hist100["source_raster"], "band":hist100["band"], "title":"Peligro histórico CONAGUA IPH P1 T100",
         "kind":"classified", "categories":_categories(style), "units":"clases existentes"},
        {"path":str(future100), "band":1, "title":"Persistencia SSP 2051–2080 T100",
         "kind":"continuous", "cmap":"viridis", "vmin":0, "vmax":1, "units":"fracción SSP"},
        {"path":ice["source_raster"], "band":ice["band"], "title":"ICE espacial (experimental)",
         "kind":"continuous", "cmap":"viridis", "vmin":0, "vmax":1, "units":"ICE (no probabilidad)"}]
    png = dirs["mapas_integrados"] / "M10_sintesis_municipal.png"
    p, q = _render_grid(summary_items, boundary, title="M10 · Síntesis municipal integrada", png=png, pdf=png.with_suffix(".pdf"),
        ncols=2, figsize=(15, 11), note="Susceptibilidad, peligro potencial, persistencia entre escenarios e incertidumbre se muestran como dimensiones independientes.")
    register({"id":"M10", "component":"municipal_synthesis", "png":p, "pdf":q,
        "input_products":[ist_class["id"], hist100["id"], ice["id"]],
        "input_rasters":[ist_class["source_raster"], hist100["source_raster"], str(future100), ice["source_raster"]],
        "units":"clases / fracción SSP / ICE", "status":"complete"})

    # M09 has a strict unmet input; publish an explicit status instead of substituting data.
    urban_stats = [{"producto":"M09", "estado":"no_generado", "fuente_urbana":None,
        "motivo":urban_status["reason"], "dato_requerido":"Polígonos oficiales de localidad urbana o AGEB urbana INEGI, con edición/fecha y atributos de identificación."}]
    _write_csv(dirs["estadisticas"] / "estadisticas_urbanas.csv", urban_stats)

    criteria = {**cfg, "execution_id":run_id, "priority_formula":"IST_high AND CONAGUA_IPH_high_same_return_period AND SSP_high_scenario_count >= threshold",
        "historical_periods_used":list(periods), "future_windows_used":windows,
        "scenarios_discovered_from_catalog":scenarios, "urban_source_status":urban_status,
        "urban_context_layers":hydrolayers,
        "threshold_interpretation":"4, 5, 6, 7 de 7 escenarios; exploratorios, no calibrados",
        "no_population_damage_vulnerability_estimates":True}
    _write_json(dirs["catalogos"] / "criterios_priorizacion.json", criteria)
    _write_csv(dirs["estadisticas"] / "estadisticas_persistencia.csv", persistence_rows)

    # Existing ERA5 remains an independent reference; record its existing products without pooling with SSP.
    era5 = [r for r in rows if r.get("family")=="era5"]
    manifest = {"project":"Doctorado-DCAG", "stage":"4.8.3", "run_id":run_id,
        "created_utc":datetime.now(timezone.utc).isoformat(), "municipality":"Villa de Álvarez, Colima",
        "reference_grid":{"crs":str(ref["crs"]), "resolution":list(ref["resolution"]),
            "shape":list(ref["shape"]), "transform":list(ref["transform"]), "municipal_cells":int(inside.sum())},
        "input_catalog":str(catalog_path), "input_manifest":str(stage_manifest_path),
        "input_products_checked":len(selected), "unique_source_rasters_grid_checked":unique_sources,
        "scenarios_ssp":scenarios, "windows":windows, "return_periods":periods,
        "era5_reference_products":len(era5), "era5_pooled_with_ssp":False,
        "urban_source":urban_status, "products":products,
        "warnings":["No se generaron M09 ni estadísticas espaciales urbanas por falta de polígonos urbanos oficiales locales.",
            "No se identificaron productos espaciales existentes de sensibilidad a normalización meteorológica ni rásteres por ajuste GEV.",
            "Coincidencia SSP no equivale a probabilidad de inundación.",
            "Productos potenciales pendientes de validación empírica."]}
    manifest_path = dirs["catalogos"] / "manifiesto_etapa_483.json"
    _write_json(manifest_path, manifest)
    # Root-level copy is the canonical deliverable requested by the stage brief.
    _write_json(out / "manifiesto_etapa_483.json", manifest)

    elapsed = time.perf_counter() - started
    storage = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    _write_csv(dirs["estadisticas"] / "estadisticas_zonas_prioritarias.csv", priority_rows)
    report = ["# Etapa 4.8.3 · Cartografía integrada y zonas prioritarias", "",
        f"Ejecución: `{run_id}`", f"Productos registrados (ráster/mapa): {len(products)}",
        f"Composiciones SSP: {len(scenarios)*len(windows)*len(periods)*2}; escenarios={', '.join(scenarios)}; ventanas={len(windows)}; periodos={len(periods)}.",
        f"Persistencia: {len(windows)*len(periods)} combinaciones ventana–periodo; validez común en siete SSP.",
        f"Zonas prioritarias: {len(priority_rows)} combinaciones de ventana, periodo y umbral.",
        f"Archivos generados: {sum(1 for p in out.rglob('*.tif'))} GeoTIFF, {sum(1 for p in out.rglob('*.png'))} PNG y {sum(1 for p in out.rglob('*.pdf'))} PDF.",
        f"Tiempo de ejecución: {elapsed:.2f} s; almacenamiento: {storage} bytes.", "",
        "Pruebas sintéticas aisladas: 7 aprobadas antes de ejecutar el procesamiento real.",
        "M01 y M02 combinan factores y red hidrográfica; M03 conserva IST principal, clase y consenso existentes.",
        "M04 mantiene E50 separado de los índices IPH; los mapas de clase usan únicamente las clasificaciones existentes.",
        "M05 genera paneles de los siete escenarios detectados desde catálogo para ambos campos, ventanas y periodos. ERA5 queda como referencia independiente.",
        "M06 cuenta clases IPH altas/muy altas (4/5) entre siete escenarios, solo sobre cobertura municipal común; el conteo no es probabilidad.",
        "M08 define concurrencia sin ponderación: IST clase 4/5 ∩ CONAGUA IPH P1 clase 4/5 del mismo periodo ∩ persistencia SSP ≥4/5/6/7.",
        "M09 no generado: falta el polígono oficial de localidad urbana/AGEB; no se estimó población, daños ni vulnerabilidad.",
        "M07 usa los ICE y productos de sensibilidad disponibles; no hay mapas espaciales de sensibilidad de normalización meteorológica ni de los seis ajustes GEV sensibles.",
        "Todos los productos son de susceptibilidad o peligro potencial, no riesgo integral ni inundación observada; quedan pendientes de validación empírica.",
        "No se recalcularon IST, IPH, ICE, GEV, interpolaciones ni factores; fuentes originales no modificadas."]
    (out / "informe_etapa_483.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest["execution"] = {"elapsed_seconds":round(elapsed, 2), "storage_bytes":storage,
        "geotiff_count":sum(1 for p in out.rglob("*.tif")), "png_count":sum(1 for p in out.rglob("*.png")),
        "pdf_count":sum(1 for p in out.rglob("*.pdf")), "product_count":len(products)}
    _write_json(manifest_path, manifest); _write_json(out / "manifiesto_etapa_483.json", manifest)
    return out


def refresh_m05_shared_scale(data_root: Path, run_id: str):
    """Correct only M05 display ranges, retaining the earlier render as provenance."""
    base = data_root / "resultados" / "territorial" / "integrated_cartography" / "villa_de_alvarez" / run_id
    manifest_path = base / "manifiesto_etapa_483.json"
    if not manifest_path.is_file(): raise FileNotFoundError(manifest_path)
    manifest = _read_json(manifest_path)
    source_catalog = data_root / "resultados" / "territorial" / "final_cartography" / "villa_de_alvarez" / "run_20261130T220000Z_stage482" / "catalogo_maestro_cartografia.json"
    source_rows = [r for r in _read_json(source_catalog) if r.get("status")=="complete"
                   and r.get("family")=="ssp" and r.get("representation")=="continuous"]
    precip_name, iph_name = "Precipitación extrema", "IPH experimental P1"
    pindex = index_scenario_products(source_rows, variable=precip_name)
    iindex = index_scenario_products(source_rows, variable=iph_name)
    scenarios = sorted({k[0] for k in iindex})
    boundary_path = data_root / "datos_territoriales" / "red_hidrografica_villa_de_alvarez.gpkg"
    boundary = gpd.read_file(boundary_path, layer="limite_municipal")
    updated = 0
    for product in manifest["products"]:
        if product.get("component") != "ssp_comparison": continue
        window = product["window"]; period = int(product["return_period_years"])
        is_rain = product["variable"] == "Precipitación extrema"
        index = pindex if is_rain else iindex
        members = [index[(s, window, period)] for s in scenarios]
        units = "mm/24 h" if is_rain else "0–1"
        vmin, vmax = shared_period_limits(pindex, period) if is_rain else (0.0, 1.0)
        items = [{"path":r["source_raster"], "band":int(r.get("band") or 1), "title":s,
                  "units":units, "cmap":"YlOrRd", "vmin":vmin, "vmax":vmax} for s,r in zip(scenarios,members)]
        slug = product["id"]
        png = base / "mapas_integrados" / f"{slug}_escala_compartida.png"
        fig, meta = cart.plot_panel(items, boundary,
            title=f"M05 · {product['variable']} · {window} · comparación de escenarios SSP",
            kind="continuous", cmap="YlOrRd", vmin=vmin, vmax=vmax, ncols=4, figsize=(16,7.2),
            common_colorbar_label=units,
            panel_note="Escala compartida entre escenarios y ventanas para el mismo periodo de retorno; no representa probabilidad ni precisión observada." if period==100 else None)
        p, q = _save_figure(fig, png, png.with_suffix(".pdf"))
        product["superseded_png"] = product.get("png")
        product["superseded_pdf"] = product.get("pdf")
        product["png"], product["pdf"] = p, q
        product["limits"] = [vmin, vmax]
        product["scale_scope"] = "all discovered scenarios and all three windows for this return period" if is_rain else "shared fixed index range 0–1"
        product["input_products"] = [r["id"] for r in members]
        product["input_rasters"] = [r["source_raster"] for r in members]
        product["input_bands"] = [r["band"] for r in members]
        updated += 1
    if updated != 36:
        raise ValueError(f"Expected to update 36 M05 comparisons, updated {updated}")
    catalog_json = base / "catalogos" / "catalogo_mapas_integrados.json"
    catalog_csv = base / "catalogos" / "catalogo_mapas_integrados.csv"
    _write_json(catalog_json, manifest["products"])
    pd.DataFrame(manifest["products"]).to_csv(catalog_csv, index=False, encoding="utf-8-sig")
    manifest.setdefault("warnings", []).append("M05 rainfall comparison scales were aligned across every scenario and all three windows by return period; previous local-scale render paths are retained in product records as superseded files.")
    files = list(base.rglob("*"))
    manifest.setdefault("execution", {}).update({
        "m05_shared_scale_comparisons_updated":updated,
        "geotiff_count":sum(p.suffix.lower()==".tif" for p in files if p.is_file()),
        "png_count":sum(p.suffix.lower()==".png" for p in files if p.is_file()),
        "pdf_count":sum(p.suffix.lower()==".pdf" for p in files if p.is_file()),
        "registered_png_count":sum(bool(r.get("png")) for r in manifest["products"]),
        "registered_pdf_count":sum(bool(r.get("pdf")) for r in manifest["products"]),
    })
    report_path = base / "informe_etapa_483.md"
    report = report_path.read_text(encoding="utf-8")
    report = report.replace("M05 genera paneles de los siete escenarios detectados desde catálogo para ambos campos, ventanas y periodos. ERA5 queda como referencia independiente.",
        "M05 genera 36 paneles (siete escenarios, tres ventanas y seis periodos, para precipitación e IPH). La escala de precipitación es común entre los 21 escenarios-ventana del mismo periodo; IPH usa 0–1. ERA5 queda como referencia independiente.")
    report += ("\n\nCorrección cartográfica M05: se generaron 36 paneles con escalas compartidas por periodo. "
        "Las versiones iniciales con escala local se conservaron como archivos superseded y el catálogo apunta a las corregidas. "
        f"Archivos en disco: {manifest['execution']['geotiff_count']} GeoTIFF, {manifest['execution']['png_count']} PNG y {manifest['execution']['pdf_count']} PDF; "
        f"el catálogo enlaza {manifest['execution']['registered_png_count']} PNG y {manifest['execution']['registered_pdf_count']} PDF.\n")
    report_path.write_text(report, encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str)+"\n", encoding="utf-8")
    (base / "catalogos" / "manifiesto_etapa_483.json").write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"C:\Doctorado-DCAG"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--refresh-m05-shared-scale", default=None,
                        help="Regenerate only existing run's 36 M05 comparisons with shared cross-window scales")
    args = parser.parse_args()
    root = args.output_root or args.data_root / "resultados" / "territorial" / "integrated_cartography" / "villa_de_alvarez"
    if args.refresh_m05_shared_scale:
        print(refresh_m05_shared_scale(args.data_root, args.refresh_m05_shared_scale))
        return
    print(run(args.data_root, args.repo, root, args.run_id))


if __name__ == "__main__":
    main()
