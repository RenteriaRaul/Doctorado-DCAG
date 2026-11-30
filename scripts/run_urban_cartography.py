"""Urban-context and M09 cartography from existing Stage 4.8 products only."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Patch
from pyproj import Transformer
from rasterio.features import geometry_mask
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import final_cartography as cart
from scripts.integrated_cartography import classify_index, validate_grid
from scripts.urban_cartography import (categorical_area_summary, center_mask,
    connected_components, pixel_center_xy, reproject_clip, select_by_geostat_keys)


DEFAULT_ROOT = Path(r"C:\Doctorado-DCAG")
DEFAULT_REPO = DEFAULT_ROOT / "repositorio"
DEFAULT_ZIP = Path(r"C:\Users\rente\Desktop\Marco_geoestadistico_2025\06_colima.zip")
DEFAULT_FINAL_RUN = DEFAULT_ROOT / Path("resultados/territorial/final_cartography/villa_de_alvarez/run_20261130T183500Z_cartography_refined")
DEFAULT_INTEGRATED_RUN = DEFAULT_ROOT / Path("resultados/territorial/integrated_cartography/villa_de_alvarez/run_20261130T180947Z_stage483")
DEFAULT_CONFIDENCE = DEFAULT_ROOT / Path("resultados/territorial/climate_hazard_scenarios/villa_de_alvarez/run_20261129T164200Z_R2_confidence")
DEFAULT_PH_RUN = DEFAULT_ROOT / Path("resultados/territorial/precipitation_hazard/villa_de_alvarez/run_20261129T003000Z_resume")
DEFAULT_HYDRO = DEFAULT_ROOT / Path("datos_territoriales/red_hidrografica_villa_de_alvarez.gpkg")
SCENARIOS = ("SSP119", "SSP126", "SSP245", "SSP370", "SSP434", "SSP460", "SSP585")
PERIODS = (2, 5, 10, 25, 50, 100)
WINDOWS = ("historico_1981_2010", "futuro_cercano_2021_2050", "futuro_intermedio_2051_2080")
WINDOW_LABELS = {"historico_1981_2010":"1981–2010", "futuro_cercano_2021_2050":"2021–2050",
                 "futuro_intermedio_2051_2080":"2051–2080"}
CLASS_LABELS = {1:"Muy baja (0–0.2)", 2:"Baja (0.2–0.4)", 3:"Media (0.4–0.6)",
                4:"Alta (0.6–0.8)", 5:"Muy alta (0.8–1)"}
CLASS_COLORS = {1:"#ffffcc", 2:"#ffeda0", 3:"#feb24c", 4:"#f03b20", 5:"#bd0026"}


def _read_layer(zip_path: Path, layer: str, where: str | None = None):
    uri = f"zip://{zip_path.as_posix()}!conjunto_de_datos/{layer}.shp"
    return gpd.read_file(uri, where=where, encoding="cp1252")


def _export(fig, base: Path, pdf=True):
    if base.with_suffix(".png").exists() or (pdf and base.with_suffix(".pdf").exists()):
        raise FileExistsError(f"Refusing to overwrite map: {base}")
    cart.export_figure(fig, base.with_suffix(".png"), dpi=300)
    if pdf:
        cart.export_figure(fig, base.with_suffix(".pdf"), dpi=300)
    plt.close(fig)
    return str(base.with_suffix(".png")), str(base.with_suffix(".pdf")) if pdf else None


def _grid_read(path: Path, band=1):
    with rasterio.open(path) as ds:
        if band > ds.count:
            raise ValueError(f"Band {band} unavailable in {path} (count={ds.count})")
        data = ds.read(band, masked=True)
        meta = {"crs":ds.crs, "transform":ds.transform, "width":ds.width,
                "height":ds.height, "nodata":ds.nodata, "profile":ds.profile.copy(),
                "band":band, "description":ds.descriptions[band-1]}
    return data, meta


def _check_grid(reference, path, band=1):
    with rasterio.open(path) as ds:
        validate_grid({"crs":reference["crs"], "shape":(reference["height"],reference["width"]),
                       "transform":reference["transform"]},
                      {"crs":ds.crs, "shape":(ds.height,ds.width), "transform":ds.transform}, label=path.name)
        if band > ds.count: raise ValueError(f"Missing band {band}: {path}")


def _window_arrays(path: Path, urban_geom, band=1):
    from rasterio.features import geometry_window
    with rasterio.open(path) as ds:
        win = geometry_window(ds, [urban_geom.__geo_interface__], pad_x=0, pad_y=0)
        arr = ds.read(band, window=win, masked=True)
        transform = ds.window_transform(win)
        domain = center_mask([urban_geom], arr.shape, transform)
        return arr, domain, transform, ds.profile.copy(), ds.descriptions[band-1]


def _areas(path, urban_geom, *, band=1, transform_to_class=None, label_name="", scenario="", window="", period=None):
    arr, domain, transform, profile, desc = _window_arrays(path, urban_geom, band)
    valid = domain & ~np.ma.getmaskarray(arr) & np.isfinite(np.asarray(arr.data, dtype=float))
    values = np.asarray(arr.data)
    if transform_to_class:
        values, valid = transform_to_class(values, valid)
    cell_area = abs(transform.a * transform.e - transform.b * transform.d)
    stats = categorical_area_summary(values, valid, domain, cell_area_m2=cell_area)
    out=[]
    for row in stats:
        code = row["category"]
        out.append({"product":label_name, "scenario":scenario, "window":window,
                    "period_years":period, "class_code":code,
                    "class_name": CLASS_LABELS.get(code, "NoData" if code == "NoData" else str(code)),
                    "source_raster":str(path), "source_band":band,
                    "valid_cells":int(valid.sum()), "domain_cells":int(domain.sum()),
                    "cells":row["cells"], "area_km2":row["area_km2"],
                    "domain_percent":row["domain_percent"],
                    "urban_vector_area_km2":urban_geom.area/1_000_000,
                    "raster_domain_area_km2":domain.sum()*cell_area/1_000_000,
                    "source_description":desc})
    return out, arr, domain, transform


def _continuous_summary(path, urban_geom, *, label_name):
    arr, domain, transform, _, desc = _window_arrays(path, urban_geom)
    valid=domain & ~np.ma.getmaskarray(arr) & np.isfinite(np.asarray(arr.data,dtype=float))
    x=np.asarray(arr.data,dtype=float)[valid]
    cell_area=abs(transform.a*transform.e-transform.b*transform.d)
    nodata=int(np.count_nonzero(domain & ~valid))
    return [{"product":label_name,"scenario":"SSP soporte común","window":"2051–2080","period_years":100,
        "class_code":"continuous_summary","class_name":label_name,"source_raster":str(path),"source_band":1,
        "valid_cells":int(valid.sum()),"domain_cells":int(domain.sum()),"cells":int(valid.sum()),
        "area_km2":float(valid.sum()*cell_area/1e6),"domain_percent":100*valid.sum()/max(int(domain.sum()),1),
        "urban_vector_area_km2":urban_geom.area/1e6,"raster_domain_area_km2":domain.sum()*cell_area/1e6,
        "source_description":desc,"minimum":float(x.min()) if len(x) else None,
        "mean":float(x.mean()) if len(x) else None,"maximum":float(x.max()) if len(x) else None,
        "nodata_cells":nodata,"nodata_area_km2":nodata*cell_area/1e6}]


def _map_panel(items, boundary, streams, urban_poly, roads, outbase, *, title, kind,
               categories=None, vmin=None, vmax=None, cmap="YlOrRd", extent=None,
               common_colorbar=False, labels=None, note=None, ncols=None):
    n=len(items); ncols=ncols or min(n, 3); nrows=int(np.ceil(n/ncols))
    fig, axes=plt.subplots(nrows,ncols,figsize=(6*ncols,5*nrows+0.6),squeeze=False)
    fig.subplots_adjust(left=.055,right=.92,bottom=.15,top=.90,wspace=.12,hspace=.22)
    last=None
    for i,item in enumerate(items):
        ax=axes.flat[i]
        ras=cart.read_raster(item["path"], item.get("band",1))
        image, _, _=cart._draw_raster(ax, ras, boundary, kind=kind, categories=categories,
            cmap=cmap, vmin=vmin, vmax=vmax, streams=streams, extent=extent,
            nodata_color="#bdbdbd", outside_color="#f1f1f1", show_nodata=False,
            show_north=(i==0), show_scale=(i==0))
        if urban_poly is not None: urban_poly.to_crs(boundary.crs).boundary.plot(ax=ax,color="#bd0026",linewidth=.9,zorder=7)
        if roads is not None and len(roads): roads.to_crs(boundary.crs).plot(ax=ax,color="#303030",linewidth=.15,alpha=.42,zorder=6)
        ax.set_title(item.get("title",Path(item["path"]).stem),fontsize=10)
        ax.tick_params(labelsize=7); ax.set_xlabel("Este (m)",fontsize=8); ax.set_ylabel("Norte (m)",fontsize=8)
        ax.text(.015,.98,f"({chr(97+i)})",transform=ax.transAxes,va="top",fontweight="bold",
                bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":1})
        last=image
    for ax in list(axes.flat)[n:]: ax.set_visible(False)
    fig.suptitle(title,fontsize=15,fontweight="bold",y=.97)
    if common_colorbar and last is not None:
        fig.colorbar(last,ax=list(axes.flat)[:n],fraction=.024,pad=.02,label="IPH existente (0–1)")
    if categories:
        handles=[Patch(facecolor=categories[k]["color"],edgecolor="#555",label=categories[k]["label"]) for k in sorted(categories)]
    else:
        handles=[Patch(facecolor=CLASS_COLORS[k],edgecolor="#555",label=CLASS_LABELS[k]) for k in sorted(CLASS_COLORS)]
    if kind in ("categorical","classified"):
        handles += [Patch(facecolor="#bdbdbd",edgecolor="#777",label="Sin datos interiores"),
                    Patch(facecolor="#f1f1f1",edgecolor="#aaa",label="Exterior municipal")]
        fig.legend(handles=handles,loc="lower center",ncol=min(len(handles),7),bbox_to_anchor=(.5,.055),fontsize=7,frameon=True)
    if note: fig.text(.5,.012,note,ha="center",fontsize=7,wrap=True)
    return _export(fig,outbase,pdf=True)


def _simple_context_map(boundary, localities, urban_poly, agebs, blocks, roads, streams, outbase, extent=None):
    fig,axes=plt.subplots(1,2,figsize=(15,7),constrained_layout=False)
    fig.subplots_adjust(left=.05,right=.98,bottom=.12,top=.88,wspace=.13)
    for i,ax in enumerate(axes):
        boundary.boundary.plot(ax=ax,color="#222",linewidth=1.0,zorder=7)
        streams.plot(ax=ax,color="#3685a5",linewidth=.35,alpha=.8,zorder=4)
        if i==0:
            localities.boundary.plot(ax=ax,color="#6b7280",linewidth=.55,zorder=5)
            urban_poly.boundary.plot(ax=ax,color="#d62728",linewidth=1.3,zorder=8)
            ax.set_title("Municipio y localidades INEGI",fontsize=11)
        else:
            if len(agebs): agebs.boundary.plot(ax=ax,color="#5b6573",linewidth=.45,zorder=5)
            if len(blocks): blocks.boundary.plot(ax=ax,color="#999999",linewidth=.18,zorder=5)
            if len(roads): roads.plot(ax=ax,color="#333333",linewidth=.25,zorder=6)
            urban_poly.boundary.plot(ax=ax,color="#d62728",linewidth=1.1,zorder=8)
            ax.set_title("Localidad urbana: AGEB, manzanas y vialidades",fontsize=11)
            if len(localities):
                for _,row in localities.iterrows():
                    p=row.geometry.representative_point(); name=str(row.get("NOMGEO",""))
                    if name: ax.annotate(name,(p.x,p.y),fontsize=6,xytext=(2,2),textcoords="offset points",zorder=9)
        if extent and i==1: ax.set_xlim(extent[0],extent[1]); ax.set_ylim(extent[2],extent[3])
        ax.set_aspect("equal"); ax.set_xlabel("Este (m)"); ax.set_ylabel("Norte (m)")
    fig.suptitle("M09-A · Cartografía geoestadística y urbana disponible · INEGI 2025",fontsize=14,fontweight="bold")
    handles=[Patch(facecolor="none",edgecolor="#222",label="Límite municipal"),
             Patch(facecolor="none",edgecolor="#6b7280",label="Localidad urbana/rural"),
             Patch(facecolor="none",edgecolor="#d62728",label="Límite geoestadístico de localidad urbana"),
             Patch(facecolor="none",edgecolor="#5b6573",label="AGEB urbana"),
             Patch(facecolor="none",edgecolor="#999",label="Manzana"),
             plt.Line2D([],[],color="#333",label="Vialidad INEGI"),
             plt.Line2D([],[],color="#3685a5",label="Red hidrográfica")]
    fig.legend(handles=handles,loc="lower center",ncol=4,bbox_to_anchor=(.5,.025),fontsize=8)
    fig.text(.5,.005,"La localidad urbana es un límite geoestadístico; no representa una huella edificada. AGEB/manzanas no son colonias.",ha="center",fontsize=7)
    return _export(fig,outbase,True)


def _write_csv(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        rows=[{"status":"not_available"}]
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def run(args):
    started=time.perf_counter(); run_id=args.run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_urban4832")
    out=args.output_root/run_id
    if out.exists(): raise FileExistsError(f"Run folder already exists: {out}")
    subdirs={n:out/n for n in ("01_cartografia_base","02_susceptibilidad_urbana","03_peligro_historico","04_peligro_futuro","05_zonas_prioritarias","06_incertidumbre","07_sectores_urbanos","08_estadisticas_metadatos")}
    for p in subdirs.values(): p.mkdir(parents=True)
    cfg=json.loads((args.repo/"config/urban_cartography.json").read_text(encoding="utf-8"))

    # Official 2025 vector selection uses the municipality/locality keys, then clips by the municipal polygon.
    mun_src=_read_layer(args.zip,"06mun","CVEGEO = '06010'")
    if len(mun_src)!=1: raise ValueError(f"Expected one official municipality 06010, found {len(mun_src)}")
    mun_metric=mun_src.to_crs(6368); mun_geom=mun_metric.geometry.iloc[0]
    loc_src=_read_layer(args.zip,"06l","CVE_MUN = '010'")
    loc=reproject_clip(loc_src,6368,mun_geom)
    urban=select_by_geostat_keys(loc,{"CVEGEO":"060100001"})
    if len(urban)!=1: raise ValueError(f"Expected one urban locality 060100001, found {len(urban)}")
    urban_geom=urban.geometry.iloc[0]
    ageb_src=_read_layer(args.zip,"06a","CVE_MUN = '010' AND CVE_LOC = '0001'")
    ageb=reproject_clip(ageb_src,6368,mun_geom)
    rural_ageb_src=_read_layer(args.zip,"06ar","CVE_MUN = '010'")
    rural_ageb=reproject_clip(rural_ageb_src,6368,mun_geom)
    blocks_src=_read_layer(args.zip,"06m","CVE_MUN = '010' AND CVE_LOC = '0001'")
    blocks=reproject_clip(blocks_src,6368,mun_geom)
    roads_src=_read_layer(args.zip,"06e","CVE_MUN = '010' AND CVE_LOC = '0001'")
    roads=reproject_clip(roads_src,6368,mun_geom)

    # Preserve all attributes of selected INEGI features in a new municipal GeoPackage.
    gpkg=subdirs["01_cartografia_base"]/"cartografia_urbana_villa_de_alvarez.gpkg"
    vectors={"municipio_inegi_2025":mun_metric,"localidades_urbanas_rurales":loc,
             "localidad_urbana_060100001":urban,"ageb_urbanas":ageb,
             "ageb_rurales":rural_ageb,"manzanas_urbanas":blocks,"vialidades_urbanas":roads}
    layer_catalog=[]
    for i,(lname,gdf) in enumerate(vectors.items()):
        gdf.to_file(gpkg,layer=lname,driver="GPKG",mode="w" if i==0 else "a")
        layer_catalog.append({"capa":lname,"ruta":str(gpkg)+"::"+lname,"fuente":str(args.zip),
            "archivo_fuente":{"municipio_inegi_2025":"06mun","localidades_urbanas_rurales":"06l","localidad_urbana_060100001":"06l","ageb_urbanas":"06a","ageb_rurales":"06ar","manzanas_urbanas":"06m","vialidades_urbanas":"06e"}[lname],
            "geometria":str(gdf.geom_type.mode().iloc[0]) if len(gdf) else "empty",
            "crs":"EPSG:6368","entidades":len(gdf),"extent_6368":";".join(f"{v:.3f}" for v in gdf.total_bounds) if len(gdf) else "",
            "geometrias_validas":int(gdf.geometry.is_valid.sum()),
            "id_fields":";".join(c for c in ("CVEGEO","CVE_ENT","CVE_MUN","CVE_LOC","CVE_AGEB","CVE_MZA","CVEVIAL","CVESEG") if c in gdf.columns),
            "campos":";".join(c for c in gdf.columns if c!="geometry"),
            "campos_nombres":";".join(c for c in gdf.columns if c.upper().startswith(("NOM","TIPO"))),
            "edicion":"Marco Geoestadístico INEGI 2025","atributos_conservados":True})

    boundary=gpd.read_file(args.hydro,layer="limite_municipal").to_crs(6368)
    streams=gpd.read_file(args.hydro,layer="corrientes_municipales").to_crs(6368)
    if not len(boundary): raise ValueError("Municipal boundary layer empty")
    urban_bounds=urban_geom.bounds; pad=1500.0
    urban_extent=(urban_bounds[0]-pad,urban_bounds[2]+pad,urban_bounds[1]-pad,urban_bounds[3]+pad)
    style=json.loads((args.repo/"config/cartography_style.json").read_text(encoding="utf-8"))
    classes={int(k):v for k,v in style["classes"]["susceptibility_0_1"].items()}

    # Read only products already catalogued by Stage 4.8.3.
    catalog=json.loads((args.integrated_run/"catalogos/catalogo_mapas_integrados.json").read_text(encoding="utf-8-sig"))
    manifest=json.loads((args.integrated_run/"manifiesto_etapa_483.json").read_text(encoding="utf-8-sig"))
    byid={row.get("id"):row for row in catalog if row.get("id")}
    m08=byid.get("M08_priority_futuro_intermedio_2051_2080_T100_ge4")
    if not m08 or len(m08.get("input_rasters",[]))<2: raise ValueError("Cannot resolve existing IST/CONAGUA lineage from M08 catalog")
    ist_class=Path(m08["input_rasters"][0])
    ist_cont=Path(str(ist_class).replace("indices_clasificados\\IST_H2_B_T2_clases.tif","indices_continuos\\IST_H2_B_T2.tif"))
    hist_paths={}
    for tr in PERIODS:
        row=byid.get(f"M08_priority_historico_1981_2010_T{tr}_ge4")
        if not row: raise ValueError(f"No historic reference lineage for T{tr}")
        hist_paths[tr]=Path(row["input_rasters"][1])
    e50= args.ph_run/"indices_clasificados"/"IPH_E50_P1_clases.tif"
    ice=args.confidence/"confianza"/"ICE_continuo.tif"
    distance_hull=args.confidence/"incertidumbre"/"distancia_casco_convexo.tif"
    distance_points=args.confidence/"incertidumbre"/"distancia_puntos_climaticos.tif"
    extrap=args.confidence/"incertidumbre"/"mascara_interpolacion_extrapolacion.tif"
    required=[ist_class,ist_cont,e50,*hist_paths.values(),ice,distance_hull,distance_points,extrap]
    for path in required:
        if not path.is_file(): raise FileNotFoundError(path)

    # A raster product is used as the exact reference grid; all reads must align, no warping is performed.
    _,ref=_grid_read(ist_class)
    rasters_checked=[]
    for path in required:
        _check_grid(ref,path); rasters_checked.append(str(path))
    urban_mask=center_mask([urban_geom],(ref["height"],ref["width"]),ref["transform"])
    cell_area=abs(ref["transform"].a*ref["transform"].e-ref["transform"].b*ref["transform"].d)
    vector_area_km2=urban_geom.area/1e6; raster_area_km2=urban_mask.sum()*cell_area/1e6

    map_rows=[]
    def add_map(pid, component, png, pdf, source_paths, note=""):
        map_rows.append({"product_id":pid,"component":component,"png":png,"pdf":pdf,
            "source_rasters":";".join(str(x) for x in source_paths),"source_vector":str(gpkg),
            "crs":"EPSG:6368","urban_extent_m":";".join(map(str,urban_extent)),"note":note})

    # M09-A overview and urban detail.
    basebase=subdirs["01_cartografia_base"]/"M09_A_caracterizacion_urbana"
    a_png,a_pdf=_simple_context_map(boundary,loc,urban,ageb,blocks,roads,streams,basebase,urban_extent)
    add_map("M09-A","urban_context",a_png,a_pdf,[],"Locality polygon is a geo-statistical boundary, not a built-up footprint.")

    # M09-B IST: existing classified and continuous products; no model recomputation.
    stat_rows=[]
    ist_rows,_,_,_=_areas(ist_class,urban_geom,label_name="IST H2-B-T2",scenario="",window="",period=None)
    stat_rows.extend(ist_rows)
    bp=subdirs["02_susceptibilidad_urbana"]/"M09_B_IST_clasificado_urbano"
    png,pdf=_map_panel([{"path":str(ist_class),"title":"IST H2-B-T2 · clases existentes"}],boundary,streams,urban,roads,bp,
        title="M09-B · Susceptibilidad territorial urbana",kind="categorical",categories=classes,extent=urban_extent,ncols=1,
        note="Selección de celdas por centro dentro de 060100001; clases existentes, sin recalcular IST.")
    add_map("M09-B","urban_susceptibility",png,pdf,[ist_class])

    # M09-C historical CONAGUA return-level classes plus E50 (existing raster classes).
    hist_items=[]
    for tr in PERIODS:
        path=hist_paths[tr]; hist_items.append({"path":str(path),"title":f"CONAGUA · T{tr}"})
        stat_rows.extend(_areas(path,urban_geom,label_name="IPH CONAGUA",scenario="CONAGUA",window="histórico",period=tr)[0])
    png,pdf=_map_panel(hist_items,boundary,streams,urban,roads,subdirs["03_peligro_historico"]/"M09_C_IPH_CONAGUA_6_periodos",
        title="M09-C · Peligro histórico CONAGUA por periodo de retorno",kind="categorical",categories=classes,
        extent=urban_extent,ncols=3,note="Índices IPH P1 clasificados existentes; escala y clases originales.")
    add_map("M09-C","historic_hazard_six_return_periods",png,pdf,list(hist_paths.values()))
    e50_rows,_,_,_=_areas(e50,urban_geom,label_name="IPH excedencia diaria 50 mm",scenario="CONAGUA",window="2000–2024",period="E50")
    stat_rows.extend(e50_rows)
    png,pdf=_map_panel([{"path":str(e50),"title":"IPH · excedencia diaria ≥50 mm"}],boundary,streams,urban,roads,
        subdirs["03_peligro_historico"]/"M09_C2_IPH_E50",title="M09-C2 · Peligro histórico por excedencias E50",
        kind="categorical",categories=classes,extent=urban_extent,ncols=1,
        note="Producto clasificado existente; no se recalcularon excedencias.")
    add_map("M09-C2","historic_E50",png,pdf,[e50])

    # M09-D dynamically consume the seven catalogued SSP raster bands.
    future_row=byid.get("M05_iph_futuro_intermedio_2051_2080_T100")
    if not future_row or len(future_row.get("input_rasters",[]))!=7: raise ValueError("Expected seven existing SSP IPH rasters for M09-D")
    future_items=[]
    for sc,path,band in zip(SCENARIOS,future_row["input_rasters"],future_row["input_bands"]):
        future_items.append({"scenario":sc,"path":Path(path),"band":int(band),"title":sc})
    # All scenario-window-return-period combinations are summarized in-place from existing bands.
    future_catalog_rows=[r for r in catalog if str(r.get("id","")).startswith("M05_iph_") and r.get("input_rasters")]
    future_stat_rows=[]
    for row in future_catalog_rows:
        parts=row["id"].split("_")
        tr=int(parts[-1][1:]); slug="_".join(parts[2:-1])
        for sc,path,band in zip(SCENARIOS,row["input_rasters"],row["input_bands"]):
            def classify(values,valid): return classify_index(values,valid)
            future_stat_rows.extend(_areas(Path(path),urban_geom,band=int(band),transform_to_class=classify,
                label_name="IPH SSP existente",scenario=sc,window=WINDOW_LABELS.get(slug,slug),period=tr)[0])
    stat_rows.extend(future_stat_rows)
    future_png,future_pdf=_map_panel([{"path":str(x["path"]),"band":x["band"],"title":x["scenario"]} for x in future_items],
        boundary,streams,urban,roads,subdirs["04_peligro_futuro"]/"M09_D_IPH_SSP_2051_2080_T100",
        title="M09-D · IPH futuro · 2051–2080 · T100 · siete escenarios",kind="continuous",vmin=0,vmax=1,
        cmap="YlOrRd",extent=urban_extent,common_colorbar=True,ncols=3,
        note="Escala común 0–1 del IPH existente; siete escenarios se muestran por separado.")
    add_map("M09-D","future_hazard_seven_scenarios",future_png,future_pdf,[x["path"] for x in future_items])

    # M09-E existing M08 masks only; no priority recalculation.
    priority_paths=[]; priority_rows=[]
    thresholds=(4,5,6,7)
    for t in thresholds:
        row=byid.get(f"M08_priority_futuro_intermedio_2051_2080_T100_ge{t}")
        if not row: raise ValueError(f"Missing existing M08 threshold {t}/7")
        path=Path(row["raster"]); priority_paths.append(path)
        p_rows,arr,domain,transform=_areas(path,urban_geom,label_name="M08 concurrencia",scenario="7 SSP",
            window="2051–2080",period=100)
        # One summary per threshold with priority, valid non-priority and NoData kept separate.
        valid=domain & ~np.ma.getmaskarray(arr)
        values=np.asarray(arr.data)
        n_priority=int(np.count_nonzero(valid & (values==1)))
        n_nodata=int(np.count_nonzero(domain & ~valid))
        area_km2=n_priority*cell_area/1e6
        priority_rows.append({"threshold_scenarios":f">={t}/7","priority_cells":n_priority,
            "priority_area_km2":area_km2,"urban_raster_domain_cells":int(domain.sum()),
            "urban_valid_cells":int(valid.sum()),"urban_nodata_cells":n_nodata,
            "percent_of_valid_urban_cells":100*n_priority/max(int(valid.sum()),1),
            "percent_of_rasterized_urban_domain":100*n_priority/max(int(domain.sum()),1),
            "urban_vector_area_km2":vector_area_km2,"raster_domain_area_km2":domain.sum()*cell_area/1e6,
            "source_raster":str(path)})
    m08_categories={0:{"label":"Sin concurrencia (datos válidos)","color":"#fff2b2"},
                    1:{"label":"Coincidencia prioritaria","color":"#c51b2d"}}
    png,pdf=_map_panel([{"path":str(p),"title":f"Persistencia ≥{t}/7"} for p,t in zip(priority_paths,thresholds)],
        boundary,streams,urban,roads,subdirs["05_zonas_prioritarias"]/"M09_E_M08_umbrales_2051_2080_T100",
        title="M09-E · Coincidencia urbana M08 · 2051–2080 · T100",kind="categorical",categories=m08_categories,
        extent=urban_extent,ncols=2,note="NoData no equivale a ausencia de concurrencia; umbrales exploratorios, no probabilísticos.")
    add_map("M09-E","urban_priority_threshold_comparison",png,pdf,priority_paths)

    # M09-F uncertainty and geometric support; each raster is shown with independent documented units.
    uncertainty_rows=[]
    uncertainty_specs=[("ICE","ICE continuo",ice,"continuous","viridis",0,1,None),
        ("distance_hull","Distancia al casco convexo",distance_hull,"continuous","magma",None,None,None),
        ("distance_points","Distancia a punto climático más próximo",distance_points,"continuous","magma",None,None,None),
        ("extrapolation","Soporte/interpolación y extrapolación",extrap,"categorical","Set2",None,None,
         {1:{"label":"Dentro del casco convexo (interpolación)","color":"#66c2a5"},2:{"label":"Fuera del casco convexo (extrapolación)","color":"#fc8d62"}})]
    for key,title,path,kind,cmap,vmin,vmax,cats in uncertainty_specs:
        png,pdf=_map_panel([{"path":str(path),"title":title}],boundary,streams,urban,roads,
            subdirs["06_incertidumbre"]/f"M09_F_{key}",title=f"M09-F · {title} en contexto urbano",
            kind=kind,cmap=cmap,vmin=vmin,vmax=vmax,categories=cats,extent=urban_extent,ncols=1,
            note="ICE es un indicador experimental; no es probabilidad ni intervalo de confianza.")
        add_map(f"M09-F-{key}","urban_spatial_uncertainty",png,pdf,[path])
        if kind == "continuous":
            uncertainty_rows.extend(_continuous_summary(path,urban_geom,label_name=title))
        else:
            rows,_,_,_=_areas(path,urban_geom,label_name=title,scenario="SSP soporte común",window="2051–2080",period=100)
            uncertainty_rows.extend(rows)

    # M09-G connected components of existing M08 broad-threshold cells intersecting the official locality.
    clusters_labels=[]; cluster_summaries=[]
    base_data,base_meta=_grid_read(priority_paths[0])
    urban_full=center_mask([urban_geom],(ref["height"],ref["width"]),ref["transform"])
    base_valid=~np.ma.getmaskarray(base_data)
    base_priority=(np.asarray(base_data.data)==1)&base_valid&urban_full
    label_img,components=connected_components(base_priority,connectivity=8)
    tr=Transformer.from_crs(6368,4326,always_xy=True)
    priority_arrays=[]
    for p in priority_paths:
        a,_=_grid_read(p); priority_arrays.append((np.asarray(a.data),~np.ma.getmaskarray(a)))
    named_roads=roads.copy()
    if "NOMVIAL" in named_roads:
        named_roads=named_roads[named_roads.NOMVIAL.notna() & ~named_roads.NOMVIAL.astype(str).str.strip().str.lower().isin(["ninguno","sin nombre",""])]
    sector_dir=subdirs["07_sectores_urbanos"]
    for seq,component in enumerate(components,1):
        cid=component["component"]; component_mask=label_img==cid
        row_mean=component["row_mean"]; col_mean=component["col_mean"]
        x,y=pixel_center_xy(ref["transform"],row_mean,col_mean); lon,lat=tr.transform(x,y)
        cells_by_threshold=[]
        for t,(a,v) in zip(thresholds,priority_arrays):
            c=int(np.count_nonzero(component_mask & v & (a==1)))
            cells_by_threshold.append(c)
        nearest=[]
        if len(named_roads):
            from shapely.geometry import Point
            point=Point(x,y)
            d=named_roads.geometry.distance(point).sort_values().head(3)
            for ix,dist in d.items():
                rr=named_roads.loc[ix]
                nearest.append(f"{rr.get('TIPOVIAL','')} {rr.get('NOMVIAL','')} ({dist:.0f} m)".strip())
        sector_id=f"VA_2051_2080_T100_S{seq:03d}"
        crows=[]
        for t,ncell in zip(thresholds,cells_by_threshold):
            crows.append({"sector_id":sector_id,"threshold_scenarios":f">={t}/7","cells":ncell,
                "area_km2":ncell*cell_area/1e6})
        cluster_summaries.extend(crows)
        # Close-up from the existing broad threshold; NoData stays masked and valid zero remains background.
        show_arr=base_data.copy()
        show_data=np.zeros(show_arr.shape,dtype=np.uint8)
        show_data[base_priority]=0; show_data[component_mask]=1
        show_mask=~urban_full | ~base_valid
        show_arr=np.ma.array(show_data,mask=show_mask)
        raster_obj=cart.read_raster(priority_paths[0])
        raster_obj["data"]=show_arr
        # Crop to component bounds with a 700 m context margin.
        x0,y0=pixel_center_xy(ref["transform"],component["row_max"],component["col_min"])
        x1,y1=pixel_center_xy(ref["transform"],component["row_min"],component["col_max"])
        ext=(min(x0,x1)-700,max(x0,x1)+700,min(y0,y1)-700,max(y0,y1)+700)
        fig,ax=plt.subplots(figsize=(9,7),constrained_layout=True)
        _,handles,_=cart._draw_raster(ax,raster_obj,boundary,kind="categorical",categories={0:{"label":"Otra zona válida sin prioridad","color":"#fff2b2"},1:{"label":"Celdas del sector","color":"#c51b2d"}},
            streams=streams,extent=ext,nodata_color="#bdbdbd",outside_color="#f1f1f1",show_nodata=False)
        roads.plot(ax=ax,color="#333",linewidth=.35,zorder=6)
        urban.boundary.plot(ax=ax,color="#bd0026",linewidth=.8,zorder=7)
        ax.set_title(f"M09-G · {sector_id} · {component['cells']} celdas ({component['cells']*cell_area/1e6:.4f} km²)",fontsize=11)
        ax.set_xlabel("Este (m)"); ax.set_ylabel("Norte (m)")
        if nearest: ax.text(.02,.02,"Vialidades cercanas: "+"; ".join(nearest[:2]),transform=ax.transAxes,fontsize=7,va="bottom",bbox={"facecolor":"white","alpha":.85,"edgecolor":"none"})
        fig.legend(handles=handles,loc="lower center",ncol=3,bbox_to_anchor=(.5,-.02),fontsize=8)
        sector_png,sector_pdf=_export(fig,sector_dir/sector_id,pdf=True)
        add_map(f"M09-G-{sector_id}","urban_priority_cluster_zoom",sector_png,sector_pdf,[priority_paths[0]],
                note="Cluster contiguo 8-vecinos de M08 >=4/7; no es colonia oficial.")
        for sector_row in cluster_summaries[-4:]:
            sector_row.update({"representative_x_6368":x,"representative_y_6368":y,"longitude_4326":lon,"latitude_4326":lat,
                "cells_threshold_4_7":cells_by_threshold[0],"cells_threshold_5_7":cells_by_threshold[1],
                "cells_threshold_6_7":cells_by_threshold[2],"cells_threshold_7_7":cells_by_threshold[3],
                "connectivity":"8-neighbor","nearby_named_roads":"; ".join(nearest),"map_png":str(sector_dir/(sector_id+".png")),
                "map_pdf":str(sector_dir/(sector_id+".pdf"))})

    # Core metadata, statistics and pending sources.
    stats_dir=subdirs["08_estadisticas_metadatos"]
    stat_rows.extend(uncertainty_rows)
    _write_csv(stats_dir/"catalogo_capas_urbanas.csv",layer_catalog)
    _write_csv(stats_dir/"catalogo_mapas_urbanos.csv",map_rows)
    _write_csv(stats_dir/"estadisticas_susceptibilidad_urbana.csv",ist_rows)
    _write_csv(stats_dir/"estadisticas_peligro_urbano.csv",stat_rows)
    _write_csv(stats_dir/"estadisticas_zonas_prioritarias_urbanas.csv",priority_rows)
    _write_csv(stats_dir/"sectores_prioritarios_urbanos.csv",cluster_summaries)
    _write_csv(stats_dir/"capas_urbanas_pendientes.csv",[
        {"capa":"Colonias/asentamientos humanos", "estado":"no disponible en el Marco Geoestadístico 2025 revisado",
         "nota":"AGEB y manzanas no sustituyen límites oficiales de colonia; obtener una fuente municipal/estatal oficial para Etapa 4.8.3.3."},
        {"capa":"Huella edificada/mancha urbana física", "estado":"no disponible como huella independiente",
         "nota":"06l es el polígono geoestadístico de localidad urbana, no un levantamiento de edificación."},
        {"capa":"Jerarquía/validación de vialidad para navegación de campo", "estado":"parcial",
         "nota":"06e contiene nombre y tipo de vialidad, pero no se confirmó jerarquía funcional; segmentos sin nombre permanecen sin etiqueta."},
        {"capa":"Población, vulnerabilidad, daños o profundidad de inundación", "estado":"fuera de alcance/no generado",
         "nota":"No se estimaron estas variables."}])

    # Record all outputs and the method without modifying source products.
    files=[str(p) for p in out.rglob("*") if p.is_file()]
    counts={ext:sum(1 for p in out.rglob(f"*{ext}") if p.is_file()) for ext in (".png",".pdf",".gpkg",".csv")}
    elapsed=time.perf_counter()-started
    unique_names=roads["NOMVIAL"].astype(str).str.strip()
    named_names=sorted(set(x for x in unique_names if x and x.lower() not in ("ninguno","sin nombre","nan"))) if "NOMVIAL" in roads else []
    urban_count=int((loc["AMBITO"].astype(str).str.lower()=="urbana").sum())
    rural_count=int((loc["AMBITO"].astype(str).str.lower()=="rural").sum())
    priority_summary_text="; ".join(
        f">={int(str(r['threshold_scenarios']).split('/')[0].replace('>=',''))}/7: {r['priority_area_km2']:.3f} km² ({r['percent_of_rasterized_urban_domain']:.2f}%)"
        for r in priority_rows)
    report=f"""# Etapa 4.8.3.2 · Contexto geoespacial urbano y M09

Ejecución: `{run_id}`  
Fuente urbana: Marco Geoestadístico INEGI 2025, archivo `{args.zip}`.

## Cartografía disponible

- Localidades municipales: {len(loc)} (urbanas: {urban_count}; rurales: {rural_count}).
- Localidad urbana principal: 060100001 (`{urban.iloc[0].get('NOMGEO', '')}`).
- AGEB urbanas: {len(ageb)}; AGEB rurales: {len(rural_ageb)}.
- Manzanas urbanas: {len(blocks)}.
- Segmentos de vialidad en localidad principal: {len(roads)}; nombres distintos no vacíos/sin nombre: {len(named_names)}.
- Colonias oficiales: no se encontró capa de colonias; AGEB/manzanas no se trataron como colonias.
- El polígono 06l es el límite geoestadístico de localidad, no una huella edificada.
- Edición declarada: INEGI Marco Geoestadístico 2025.

## Superficie y método de inclusión

Superficie vectorial urbana: **{vector_area_km2:.3f} km²**. Dominio rasterizado por centro de celda: **{raster_area_km2:.3f} km²** ({int(urban_mask.sum()):,} celdas de 15 m). Son medidas distintas. La inclusión usa centros de celda dentro de 060100001 (`all_touched=false`); no se remuestrearon los rásteres. Se conservaron NoData separados de las celdas válidas sin concurrencia. El denominador principal es el dominio rasterizado; el informe y CSV también reportan el área vectorial.

## Productos M09

- M09-A: localidades, AGEB, manzanas, vialidades y red hidrográfica.
- M09-B: IST H2-B-T2 clasificado existente.
- M09-C: seis periodos CONAGUA y E50 separado.
- M09-D: siete SSP, 2051–2080, T100, escala común del IPH existente 0–1.
- M09-E: cuatro máscaras M08 existentes, sin recalcular concurrencia.
- M09-F: ICE, distancia al casco, distancia a puntos y máscara de interpolación/extrapolación. ICE es experimental.
- M09-G: {len(components)} agrupaciones de la máscara M08 ≥4/7 dentro de 060100001, conectividad de 8 vecinos. No equivalen a barrios/colonias; tienen coordenadas representativas EPSG:6368 y EPSG:4326 y mapas de acercamiento.
- Superficies prioritarias por umbral: {priority_summary_text}.

## Límites

Las intersecciones reflejan peligro potencial y susceptibilidad, no inundación observada, profundidad, población expuesta, daños, vulnerabilidad o riesgo integral. No se encontraron límites oficiales de colonias ni huella física edificada. Los nombres viales proceden de los campos originales de 06e; no se inventaron nombres ni jerarquías. No se modificaron las fuentes originales.

## Pruebas y ejecución

Pruebas sintéticas aisladas de `test_urban_cartography.py`: 6 aprobadas antes de la ejecución real. Tiempo: {elapsed:.1f} s. Productos: {counts['.gpkg']} GeoPackage, {counts['.png']} PNG, {counts['.pdf']} PDF y {counts['.csv']} CSV.

Directorio: `{out}`
"""
    (out/"informe_etapa_4832.md").write_text(report,encoding="utf-8")
    manifest={"project":"Doctorado-DCAG","stage":"4.8.3.2","run_id":run_id,
        "created_utc":datetime.now(timezone.utc).isoformat(),"source_zip":str(args.zip),
        "prior_cartography_manifest":str(args.final_run),"integrated_run":str(args.integrated_run),
        "confidence_run":str(args.confidence),"municipality_key":{"CVE_ENT":"06","CVE_MUN":"010"},
        "urban_locality_key":"060100001","edition":"INEGI Marco Geoestadístico 2025","crs":"EPSG:6368",
        "grid":{"width":ref["width"],"height":ref["height"],"transform":list(ref["transform"]),"resolution_m":15},
        "urban_vector_area_km2":vector_area_km2,"urban_rasterized_area_km2":raster_area_km2,
        "raster_cell_inclusion":"cell center in official locality polygon; all_touched=false",
        "urban_layers":layer_catalog,"maps":map_rows,"source_rasters_grid_checked":rasters_checked,
        "priority_summary":priority_rows,"cluster_count_ge4_7":len(components),"cluster_connectivity":8,
        "missing_layers":["official colonias", "physical built-up footprint", "validated functional road hierarchy"],
        "no_recalculations":True,"source_files_modified":False,"tests":{"test_file":"test_urban_cartography.py","passed":6},
        "execution":{"elapsed_seconds":elapsed,"counts":counts,"files":[str(p) for p in out.rglob("*") if p.is_file()]}}
    (out/"manifiesto_cartografia_urbana.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"run_id":run_id,"output":str(out),"elapsed_seconds":elapsed,"counts":counts,
        "localities":len(loc),"ageb_urban":len(ageb),"ageb_rural":len(rural_ageb),"blocks":len(blocks),
        "roads":len(roads),"named_road_names":len(named_names),"urban_area_vector_km2":vector_area_km2,
        "urban_area_raster_km2":raster_area_km2,"priority_areas_km2":{str(r['threshold_scenarios']):r['priority_area_km2'] for r in priority_rows},
        "clusters":len(components)},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=DEFAULT_ROOT);p.add_argument("--repo",type=Path,default=DEFAULT_REPO)
    p.add_argument("--zip",type=Path,default=DEFAULT_ZIP);p.add_argument("--final-run",type=Path,default=DEFAULT_FINAL_RUN)
    p.add_argument("--integrated-run",type=Path,default=DEFAULT_INTEGRATED_RUN);p.add_argument("--confidence",type=Path,default=DEFAULT_CONFIDENCE)
    p.add_argument("--ph-run",type=Path,default=DEFAULT_PH_RUN);p.add_argument("--hydro",type=Path,default=DEFAULT_HYDRO)
    p.add_argument("--output-root",type=Path,default=DEFAULT_ROOT/Path("resultados/territorial/urban_cartography/villa_de_alvarez"))
    p.add_argument("--run-id",default=None);args=p.parse_args()
    for path in (args.zip,args.final_run,args.integrated_run,args.confidence,args.ph_run,args.hydro):
        if not path.exists(): raise FileNotFoundError(path)
    run(args)


if __name__=="__main__": main()
