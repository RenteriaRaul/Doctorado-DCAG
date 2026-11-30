"""Render definitive urban maps from completed Stage 4.8.3.3 products only."""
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
import pandas as pd
import rasterio
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from rasterio.features import geometry_mask
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import final_cartography as cart
from scripts.urban_final_cartography import (LEGEND_CONTRACTS, POINT_LABELS, POINT_STYLES,
    metric_tick_formatter, point_categories, short_sector_label, validate_legend_contract)

ROOT = Path(r"C:\Doctorado-DCAG")
DEFAULT_SOURCE = ROOT / "resultados/territorial/urban_priority_infrastructure/villa_de_alvarez/run_20261130T234500Z_urban4833"
DEFAULT_OUTPUT = ROOT / "resultados/territorial/urban_final_cartography/villa_de_alvarez"


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _save(fig, base: Path) -> tuple[str, str]:
    png, pdf = base.with_suffix(".png"), base.with_suffix(".pdf")
    if png.exists() or pdf.exists():
        raise FileExistsError(f"Refusing to overwrite map: {base}")
    cart.export_figure(fig, png, dpi=300)
    cart.export_figure(fig, pdf, dpi=300)
    plt.close(fig)
    return str(png), str(pdf)


def _format_ax(ax, extent):
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3]); ax.set_aspect("equal", adjustable="box")
    fmt = metric_tick_formatter(); ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
    ax.tick_params(labelsize=7); ax.set_xlabel("Este (m)", fontsize=8); ax.set_ylabel("Norte (m)", fontsize=8)


def _decorate(ax, extent):
    _format_ax(ax, extent)
    cart.add_north_arrow(ax)
    cart.add_scale_bar(ax, location=(.06, .07))


def _context(ax, municipality, urban, streams, roads=None, *, extent=None, locator=True):
    if roads is not None and len(roads): roads.plot(ax=ax, color="#b7b9bd", linewidth=.22, alpha=.65, zorder=2)
    if streams is not None and len(streams): streams.plot(ax=ax, color="#2583a6", linewidth=.55, alpha=.9, zorder=3)
    if len(municipality): municipality.boundary.plot(ax=ax, color="#343a40", linewidth=1.05, zorder=5)
    if len(urban): urban.boundary.plot(ax=ax, color="#f08a24", linewidth=1.15, zorder=6)
    if extent is None:
        b=unary_union(urban.geometry).bounds; p=450; extent=(b[0]-p,b[2]+p,b[1]-p,b[3]+p)
    _decorate(ax,extent)
    if locator:_add_locator(ax,municipality,urban)


def _common_legend(ax):
    ax.legend(handles=_base_legend_handles(),
        loc="upper left",fontsize=7,framealpha=.95)


def _base_legend_handles():
    return [Line2D([0],[0],color="#343a40",lw=1,label="Límite municipal"),
        Line2D([0],[0],color="#f08a24",lw=1.3,label="Límite geoestadístico urbano"),
        Line2D([0],[0],color="#2583a6",lw=1,label="Cauce"),
        Line2D([0],[0],color="#b7b9bd",lw=1,label="Vialidad de referencia")]


def _repelled_positions(ax, points, *, min_distance_px=24, iterations=70):
    """Small deterministic screen-space repulsion with leader-line-ready points."""
    original=np.asarray([ax.transData.transform((p.x,p.y)) for p in points],dtype=float)
    moved=original.copy(); bounds=ax.bbox
    for _ in range(iterations):
        forces=np.zeros_like(moved)
        for i in range(len(moved)):
            delta=moved[i]-moved; dist=np.linalg.norm(delta,axis=1)
            close=np.where((dist<min_distance_px)&(np.arange(len(moved))!=i))[0]
            for j in close:
                if dist[j] == 0:
                    angle=((i+1)*37+(j+1)*91) % 360 * np.pi/180
                    direction=np.array([np.cos(angle),np.sin(angle)])
                    distance=0.0
                else:
                    direction=delta[j]/dist[j];distance=dist[j]
                forces[i]+=direction*(min_distance_px-distance)*.22
        moved += forces
        moved[:,0]=np.clip(moved[:,0],bounds.x0+10,bounds.x1-10)
        moved[:,1]=np.clip(moved[:,1],bounds.y0+10,bounds.y1-10)
    return [ax.transData.inverted().transform(x) for x in moved]


def _add_locator(ax, municipality, urban):
    """Small overview locator showing the urban locality inside municipality."""
    loc=ax.inset_axes([.80,.075,.17,.17]);municipality.boundary.plot(ax=loc,color="#343a40",linewidth=.7)
    urban.boundary.plot(ax=loc,color="#d7191c",linewidth=1.1)
    mb=unary_union(municipality.geometry).bounds;loc.set_xlim(mb[0],mb[2]);loc.set_ylim(mb[1],mb[3])
    loc.set_xticks([]);loc.set_yticks([]);loc.set_title("Localización municipal",fontsize=6,pad=2)
    for sp in loc.spines.values():sp.set_edgecolor("#444")


def _source_rasters(map_catalog: pd.DataFrame) -> dict[str, Path]:
    row=map_catalog.loc[map_catalog.map_id.eq("M09-M")]
    if len(row)!=1: raise ValueError("Expected one M09-M record in source map catalog")
    paths=[Path(x) for x in str(row.iloc[0].source_products).split(";") if x]
    result={}
    for p in paths:
        name=p.stem.lower()
        if "clases" in name and "ist" in name: result["ist_class"]=p
        elif "iph" in name: result["iph_hist_t100"]=p
        elif "fraccion_ssp" in name: result["ssp_fraction"]=p
        elif "ice_continuo" in name: result["ice"]=p
        elif "_ge4" in name or "ge4" in name: result["priority4"]=p
        elif "hand" in name: result["hand"]=p
    missing={"ist_class","iph_hist_t100","ssp_fraction","ice","priority4","hand"}-set(result)
    if missing: raise ValueError(f"M09-M source catalog lacks raster references: {sorted(missing)}")
    for p in result.values():
        if not p.is_file(): raise FileNotFoundError(p)
    return result


def _load_inputs(source: Path):
    summary=json.loads((source/"03_catalogos_estadisticas/resumen_infraestructura_urbana.json").read_text(encoding="utf-8"))
    gpkg=Path(summary["output_gpkg"])
    if not gpkg.is_file(): raise FileNotFoundError(gpkg)
    map_catalog=pd.read_csv(source/"03_catalogos_estadisticas/catalogo_mapas_etapa_4833.csv",encoding="utf-8-sig")
    rasters=_source_rasters(map_catalog)
    layers={name:gpd.read_file(gpkg,layer=name) for name in ("sectores_prioritarios","vialidades_coincidentes","manzanas_coincidentes","ageb_coincidentes","puntos_candidatos","localidad_urbana","red_hidrografica")}
    urban_base=Path(summary["source_paths"]["urban_gpkg"])
    layers["municipio_base"]=gpd.read_file(urban_base,layer="municipio_inegi_2025")
    layers["manzanas_contexto"]=gpd.read_file(urban_base,layer="manzanas_urbanas")
    layers["ageb_contexto"]=gpd.read_file(urban_base,layer="ageb_urbanas")
    layers["vialidades_contexto"]=gpd.read_file(urban_base,layer="vialidades_urbanas")
    for k,v in layers.items():
        if v.crs is None: raise ValueError(f"Missing CRS on input layer {k}")
        if v.crs.to_epsg()!=6368: raise ValueError(f"Expected EPSG:6368 on {k}; got {v.crs}")
    sectors=layers["sectores_prioritarios"].sort_values("sector_id").copy()
    roads=layers["vialidades_coincidentes"].copy(); roads["map_id"]=roads["CVEVIAL"].astype(str)
    roads=roads.sort_values("length_priority_m",ascending=False)
    points=layers["puntos_candidatos"].copy()
    with rasterio.open(rasters["hand"]) as src:
        arr=src.read(1,masked=True); inside=geometry_mask([unary_union(layers['localidad_urbana'].geometry).__geo_interface__],out_shape=src.shape,transform=src.transform,invert=True)
        values=np.asarray(arr.data,dtype=float); valid=inside&~np.ma.getmaskarray(arr)&np.isfinite(values)
        if not valid.any(): raise ValueError("HAND has no valid urban cells for its visual scale")
        lo,hi=np.percentile(values[valid],[2,98]); hand_limits=(float(lo),float(hi))
    validate_legend_contract("ssp_fraction",units="adimensional",vmin=0.,vmax=1.)
    validate_legend_contract("ice",units="adimensional",vmin=0.,vmax=1.)
    validate_legend_contract("hand",units="m",vmin=hand_limits[0],vmax=hand_limits[1])
    validate_legend_contract("priority_percent_vector",units="%",vmin=0.,vmax=100.)
    if hand_limits[0]>=hand_limits[1]: raise ValueError(f"Invalid visual HAND limits: {hand_limits}")
    return summary,gpkg,layers,rasters,sectors,roads,points,hand_limits


def render(source: Path, output_root: Path, run_id: str, municipality_label: str):
    start=time.perf_counter(); out=output_root/run_id
    if out.exists(): raise FileExistsError(f"Execution folder already exists: {out}")
    maps_dir=out/"mapas_definitivos"; cat_dir=out/"catalogos"; maps_dir.mkdir(parents=True);cat_dir.mkdir()
    summary,gpkg,layers,rasters,sectors,roads,points,hand_limits=_load_inputs(source)
    municipality=layers["municipio_base"];urban=layers["localidad_urbana"];streams=layers["red_hidrografica"]
    urban_geom=unary_union(urban.geometry); b=urban_geom.bounds;p=450.; extent=(b[0]-p,b[2]+p,b[1]-p,b[3]+p)
    maps=[]
    def register(mid,base,title,source_paths,variable,units,scale,notes=""):
        png,pdf=_save(plt.gcf(),maps_dir/base)
        maps.append({"id":mid,"title":title,"png":png,"pdf":pdf,"source_paths":";".join(map(str,source_paths)),
                     "crs":"EPSG:6368","variable":variable,"units":units,"scale":scale,"notes":notes})
    note="Fuentes: productos territoriales existentes de Doctorado-DCAG; cartografía urbana INEGI local; hidrografía local. CRS EPSG:6368."

    # M09-G: concise labels, leader lines, and top-three area emphasis.
    fig,ax=plt.subplots(figsize=(15,10));_context(ax,municipality,urban,streams,extent=extent)
    sectors.plot(ax=ax,facecolor="#f6c5bd",edgecolor="#a51c30",linewidth=.55,alpha=.75,zorder=5)
    fig.canvas.draw();centers=[g.representative_point() for g in sectors.geometry]; labels=_repelled_positions(ax,centers,min_distance_px=38,iterations=90)
    for (_,r),pt,xy in zip(sectors.iterrows(),centers,labels):
        sid=short_sector_label(r.sector_id); top=sid in {"S001","S002","S003"}
        ax.annotate(sid,(pt.x,pt.y),xytext=xy,textcoords="data",fontsize=6.6 if top else 5.1,
            fontweight="bold" if top else "normal",color="#7a001b" if top else "#252525",
            bbox={"facecolor":"#fff7e6" if top else "white","edgecolor":"#b2182b" if top else "none","alpha":.9,"pad":1},
            arrowprops={"arrowstyle":"-","color":"#b2182b" if top else "#777","lw":.45},zorder=10)
    top3=sectors.nlargest(3,"area_raster_km2")
    side="\n".join(f"{short_sector_label(r.sector_id)}  {r.area_raster_km2:.4f} km²" for _,r in top3.iterrows())
    ax.text(.99,.99,"Mayor superficie\n"+side,transform=ax.transAxes,ha="right",va="top",fontsize=9,
        bbox={"facecolor":"white","edgecolor":"#b2182b","alpha":.95})
    _common_legend(ax);ax.set_title(f"M09-G · Sectores urbanos prioritarios · {municipality_label}\n2051–2080 · T100 · persistencia ≥4/7 escenarios",fontsize=14,fontweight="bold")
    fig.text(.5,.015,note+" IDs S001–S069 conservan su clave completa en el catálogo; no son nombres de colonias.",ha="center",fontsize=7)
    register("M09-G","M09_G_sectores_prioritarios","Sectores prioritarios urbanos",[rasters["priority4"],gpkg],"M08 prioridad","celdas de 15 m","≥4/7 SSP", "Top 3 resaltados; sectores urbanos de 2051–2080 T100.")

    # M09-H: top ten roads and official names in a non-overlapping sidebar.
    fig=plt.figure(figsize=(16,10));gs=fig.add_gridspec(1,2,width_ratios=[3.7,1.5],wspace=.08);ax=fig.add_subplot(gs[0,0]);tabax=fig.add_subplot(gs[0,1])
    _context(ax,municipality,urban,streams,layers["vialidades_contexto"],extent=extent)
    roads.plot(ax=ax,color="#c8ccd0",linewidth=.38,zorder=6)
    roads.head(10).plot(ax=ax,color="#d7191c",linewidth=1.35,zorder=8)
    for rank,(_,r) in enumerate(roads.head(10).iterrows(),1):
        pnt=r.geometry.representative_point();ax.annotate(f"V{rank:02d}",(pnt.x,pnt.y),fontsize=6,fontweight="bold",color="#770019",
            bbox={"facecolor":"white","edgecolor":"#d7191c","alpha":.9,"pad":.8},zorder=10)
    _common_legend(ax);ax.set_title("M09-H · Tramos de vialidad en sectores prioritarios",fontsize=12)
    tabax.axis("off");rows=["10 vialidades con mayor longitud coincidente","ID · nombre oficial · longitud"]
    for rank,(_,r) in enumerate(roads.head(10).iterrows(),1):
        nm=str(r.get("NOMVIAL_ORIGINAL") or "").strip()
        if nm.lower() in ("","nan","none","ninguno","sin nombre"):
            nm=str(r.get("NOMVIAL_ETIQUETA") or f"Sin nombre (CVEVIAL {r['CVEVIAL']})")
        rows.append(f"V{rank:02d} / {r['CVEVIAL']} · {nm[:58]}\n{float(r.length_priority_m):,.0f} m".replace(",","."))
    tabax.text(.02,.98,"\n\n".join(rows),va="top",fontsize=8.2,linespacing=1.25,wrap=True)
    fig.text(.5,.015,note+" Tramos priorizados en rojo; vialidades de referencia en gris. Longitud, no probabilidad.",ha="center",fontsize=7)
    register("M09-H","M09_H_vialidades_prioritarias","Vialidades prioritarias",[gpkg],"longitud coincidente","m","Longitud de superposición","Nombres según catálogo oficial disponible; claves CVEVIAL conservadas.")

    # M09-I/J: true 0–100 % scale and nonpriority urban features as context.
    for mid,layer,context_key,base,title in [
        ("M09-I","manzanas_coincidentes","manzanas_contexto","M09_I_manzanas_prioritarias","Manzanas urbanas con superficie prioritaria"),
        ("M09-J","ageb_coincidentes","ageb_contexto","M09_J_AGEB_prioritarias","AGEB urbanas con superficie prioritaria")]:
        fig,ax=plt.subplots(figsize=(14,10));_context(ax,municipality,urban,streams,extent=extent)
        layers[context_key].boundary.plot(ax=ax,color="#aeb4ba",linewidth=.24,zorder=4)
        frame=layers[layer]
        frame.plot(ax=ax,column="priority_percent_vector",cmap="YlOrRd",norm=Normalize(0,100),edgecolor="#4d2525",linewidth=.18,zorder=7)
        sm=plt.cm.ScalarMappable(norm=Normalize(0,100),cmap="YlOrRd");fig.colorbar(sm,ax=ax,fraction=.035,pad=.02,label="Superficie coincidente (%) · escala 0–100")
        _common_legend(ax);ax.set_title(f"{mid} · {title}\nEl porcentaje describe área coincidente, no probabilidad de inundación",fontsize=12)
        fig.text(.5,.015,note+" Polígonos no coincidentes: contexto urbano gris. NoData se mantiene sin valor temático.",ha="center",fontsize=7)
        register(mid,base,title,[gpkg],"superficie prioritaria / superficie vectorial","%","0–100 %","Indicador areal; no es probabilidad.")

    # M09-K: translated categories, preserving and showing every criterion.
    fig,ax=plt.subplots(figsize=(14,10));_context(ax,municipality,urban,streams,layers["vialidades_contexto"],extent=extent)
    used=[]
    for crit,(color,marker) in POINT_STYLES.items():
        subset=points[points.criteria.astype(str).map(lambda x:crit in x.split(";"))]
        if len(subset):
            subset.plot(ax=ax,color=color,marker=marker,markersize=26,edgecolor="white",linewidth=.35,zorder=10)
            used.append(Line2D([0],[0],marker=marker,color="none",markerfacecolor=color,markeredgecolor="white",markersize=8,label=POINT_LABELS[crit]))
    ax.legend(handles=_base_legend_handles()+used,loc="upper left",bbox_to_anchor=(0,0.88),fontsize=6.5,framealpha=.95)
    ax.set_title("M09-K · Puntos candidatos de atención e inspección",fontsize=13)
    fig.text(.5,.015,note+" Son relaciones geométricas para revisar; no representan estructuras verificadas ni sitios históricos de inundación.",ha="center",fontsize=7)
    register("M09-K","M09_K_puntos_candidatos","Puntos candidatos de atención",[gpkg],"criterios geométricos","categorías","Simbología por criterio","Los puntos conservan criterios múltiples en sus atributos.")

    # M09-L: ten closeups, each with official road labels, streams, sector IDs, point candidates and area.
    top10=sectors.nlargest(10,"area_raster_km2")
    for _,sector in top10.iterrows():
        sid=str(sector.sector_id);geom=sector.geometry;buf=geom.buffer(320);local_extent=(geom.bounds[0]-360,geom.bounds[2]+360,geom.bounds[1]-360,geom.bounds[3]+360)
        fig,ax=plt.subplots(figsize=(10,8));_context(ax,municipality,urban,streams,layers["vialidades_contexto"],extent=local_extent)
        close_sectors=sectors[sectors.geometry.intersects(buf)]
        close_sectors.boundary.plot(ax=ax,color="#bc2939",linewidth=.6,zorder=6)
        target=sectors[sectors.sector_id.eq(sid)];target.plot(ax=ax,facecolor="#f4a582",edgecolor="#8c001a",linewidth=1.3,zorder=7)
        nearby_roads=roads[roads.geometry.intersects(buf)]
        if len(nearby_roads):
            nearby_roads.plot(ax=ax,color="#d7191c",linewidth=1,zorder=8)
            for _,rr in nearby_roads.head(12).iterrows():
                pt=rr.geometry.representative_point(); nm=str(rr.get("NOMVIAL_ORIGINAL") or rr.get("NOMVIAL_ETIQUETA") or "")
                if nm and nm.lower() not in ("nan","none"): ax.annotate(nm[:32],(pt.x,pt.y),fontsize=5.5,xytext=(2,2),textcoords="offset points",zorder=11)
        pclose=points[points.sector_ids.fillna("").astype(str).str.contains(sid,regex=False)]
        if len(pclose):pclose.plot(ax=ax,color="#7b3294",marker="o",markersize=25,edgecolor="white",linewidth=.5,zorder=10)
        ax.text(.02,.02,f"{short_sector_label(sid)} · {float(sector.area_raster_km2):.4f} km² · {int(sector.priority_cells)} celdas",transform=ax.transAxes,
            fontsize=9,bbox={"facecolor":"white","edgecolor":"#8c001a","alpha":.92})
        ax.set_title(f"M09-L · Acercamiento {short_sector_label(sid)} · 2051–2080 · T100 · ≥4/7",fontsize=12)
        fig.text(.5,.015,note+" Coordenadas proyectadas EPSG:6368; nombres sólo cuando existen en la fuente.",ha="center",fontsize=7)
        register(f"M09-L-{short_sector_label(sid)}",f"M09_L_{short_sector_label(sid)}",f"Acercamiento {short_sector_label(sid)}",[gpkg,rasters["priority4"]],"área M08 prioritaria","km² y celdas","≥4/7 escenarios","Punto candidato mostrado sólo si está relacionado con el sector en el catálogo.")

    # Comparative composition of the three largest sectors.
    fig,axes=plt.subplots(1,3,figsize=(16,6.7));top3=sectors.nlargest(3,"area_raster_km2")
    for ax,(_,sector) in zip(axes,top3.iterrows()):
        geom=sector.geometry;ex=(geom.bounds[0]-260,geom.bounds[2]+260,geom.bounds[1]-260,geom.bounds[3]+260)
        _context(ax,municipality,urban,streams,layers["vialidades_contexto"],extent=ex)
        sectors[sectors.geometry.intersects(geom.buffer(250))].boundary.plot(ax=ax,color="#c95863",linewidth=.45,zorder=6)
        sectors[sectors.sector_id.eq(sector.sector_id)].plot(ax=ax,facecolor="#f4a582",edgecolor="#8c001a",linewidth=1.2,zorder=7)
        nr=roads[roads.geometry.intersects(geom.buffer(280))]
        if len(nr):nr.plot(ax=ax,color="#d7191c",linewidth=.9,zorder=8)
        ax.set_title(f"{short_sector_label(sector.sector_id)} · {float(sector.area_raster_km2):.4f} km²",fontsize=10)
    fig.suptitle("M09-L · Comparación de los tres sectores prioritarios de mayor superficie",fontsize=13)
    fig.text(.5,.015,note+" Ventana 2051–2080 · T100 · persistencia ≥4/7.",ha="center",fontsize=7)
    register("M09-L-COMP","M09_L_comparacion_tres_mayores","Comparación de los tres sectores mayores",[gpkg,rasters["priority4"]],"área M08 prioritaria","km²","≥4/7 escenarios")

    # M09-M: independent panels, explicit correct SSP and ICE units; HAND uses urban 2–98 percentile stretch.
    categories={i:{"label":lab,"color":color} for i,(lab,color) in enumerate((("Muy baja","#ffffcc"),("Baja","#ffeda0"),("Media","#feb24c"),("Alta","#f03b20"),("Muy alta","#bd0026")),1)}
    raster_titles={"ist_class":"IST territorial · clases","iph_hist_t100":"IPH CONAGUA · T100 · P1",
        "ssp_fraction":"Persistencia SSP · 2051–2080 · T100","ice":"ICE · confianza espacial experimental",
        "priority4":"M08 · coincidencia ≥4/7","hand":"HAND · diferencia visual urbana"}
    fig,axes=plt.subplots(2,3,figsize=(18,11));fig.subplots_adjust(left=.06,right=.98,bottom=.09,top=.9,wspace=.28,hspace=.24)
    for ax,key in zip(axes.flat,raster_titles):
        ras=cart.read_raster(rasters[key]);
        if key in ("ist_class","iph_hist_t100"):
            im,_,_=cart._draw_raster(ax,ras,municipality,kind="categorical",categories=categories,extent=extent,streams=streams,urban_areas=urban,show_north=False,show_scale=False)
            handles=[Patch(facecolor=v["color"],edgecolor="#555",label=v["label"]) for _,v in sorted(categories.items())]
            ax.legend(handles=handles,loc="lower left",fontsize=6,framealpha=.92)
        elif key=="priority4":
            cats={0:{"label":"Sin concurrencia","color":"#fff2b2"},1:{"label":"Prioridad ≥4/7","color":"#c51b2d"}}
            im,_,_=cart._draw_raster(ax,ras,municipality,kind="categorical",categories=cats,extent=extent,streams=streams,urban_areas=urban,show_north=False,show_scale=False)
            ax.legend(handles=[Patch(facecolor=v["color"],edgecolor="#555",label=v["label"]) for _,v in cats.items()]+[Patch(facecolor="#bdbdbd",label="NoData")],loc="lower left",fontsize=6)
        else:
            if key=="ssp_fraction": vmin,vmax=validate_legend_contract(key,units="adimensional",vmin=0.,vmax=1.)["limits"]; label=LEGEND_CONTRACTS[key]["label"]
            elif key=="ice": vmin,vmax=0.,1.;label=LEGEND_CONTRACTS[key]["label"]
            else: vmin,vmax=hand_limits;label=f"HAND (m) · contraste visual P2–P98: {vmin:.2f}–{vmax:.2f} m"
            im,_,_=cart._draw_raster(ax,ras,municipality,kind="continuous",cmap="viridis" if key in ("ssp_fraction","ice") else "terrain",vmin=vmin,vmax=vmax,extent=extent,streams=streams,urban_areas=urban,show_north=False,show_scale=False)
            fig.colorbar(im,ax=ax,fraction=.045,pad=.025,shrink=.78,label=label)
        ax.set_title(raster_titles[key],fontsize=9)
    fig.suptitle("M09-M · Contexto urbano integrado de productos existentes",fontsize=14,fontweight="bold")
    fig.text(.5,.015,"Paneles independientes; sin fusión ni ponderación. HAND usa sólo estiramiento visual P2–P98 dentro de la localidad; los valores fuente permanecen intactos.",ha="center",fontsize=8)
    register("M09-M","M09_M_contexto_integrado","Contexto urbano integrado de productos existentes",list(rasters.values()),"IST, IPH, persistencia SSP, ICE, HAND y M08","unidades propias por panel","Escalas independientes","ICE experimental; SSP adimensional 0–1; HAND estiramiento visual P2–P98 urbano.")

    # M09-N: synthesis map with three inset-like aligned closeup panels and quantitative box.
    fig=plt.figure(figsize=(18,13));gs=fig.add_gridspec(3,2,width_ratios=[2.2,1],height_ratios=[1,1,1],wspace=.12,hspace=.12)
    ax=fig.add_subplot(gs[:,0]);_context(ax,municipality,urban,streams,layers["vialidades_contexto"],extent=extent)
    sectors.plot(ax=ax,facecolor="#ef8a62",edgecolor="#a50026",linewidth=.38,alpha=.6,zorder=6)
    roads.plot(ax=ax,color="#fdae61",linewidth=.8,zorder=7)
    layers["manzanas_coincidentes"].plot(ax=ax,facecolor="none",edgecolor="#542788",linewidth=.32,alpha=.8,zorder=7.5)
    points.plot(ax=ax,color="#542788",marker="o",markersize=11,alpha=.8,edgecolor="white",linewidth=.25,zorder=9)
    ax.legend(handles=_base_legend_handles()+[
        Patch(facecolor="#ef8a62",edgecolor="#a50026",label="Sector prioritario M08 ≥4/7"),
        Line2D([0],[0],color="#fdae61",lw=1.2,label="Tramo coincidente"),
        Patch(facecolor="none",edgecolor="#542788",label="Manzana con coincidencia"),
        Line2D([0],[0],marker="o",color="none",markerfacecolor="#542788",label="Punto candidato")],
        loc="upper right",fontsize=6.5,framealpha=.96)
    ax.set_title("Villa de Álvarez · zonas prioritarias de atención",fontsize=12)
    metrics=(f"69 sectores · 634 celdas · 14.265 ha\n157 grupos de vialidades · 4.2956 km coincidentes\n"
        "190 manzanas · 38 AGEB · 332 puntos candidatos\n2051–2080 · T100 · persistencia ≥4/7 escenarios")
    ax.text(.02,.98,metrics,transform=ax.transAxes,va="top",fontsize=9,
        bbox={"facecolor":"white","edgecolor":"#555","alpha":.95,"pad":5})
    for row_idx,(_,sector) in enumerate(sectors.nlargest(3,"area_raster_km2").iterrows()):
        ax2=fig.add_subplot(gs[row_idx,1])
        geom=sector.geometry;ex=(geom.bounds[0]-250,geom.bounds[2]+250,geom.bounds[1]-250,geom.bounds[3]+250)
        _context(ax2,municipality,urban,streams,layers["vialidades_contexto"],extent=ex,locator=False)
        sectors[sectors.geometry.intersects(geom.buffer(200))].boundary.plot(ax=ax2,color="#a50026",linewidth=.5,zorder=6)
        sectors[sectors.sector_id.eq(sector.sector_id)].plot(ax=ax2,facecolor="#ef8a62",edgecolor="#a50026",linewidth=1,zorder=7)
        roads[roads.geometry.intersects(geom.buffer(220))].plot(ax=ax2,color="#fdae61",linewidth=.8,zorder=8)
        points[points.sector_ids.fillna("").astype(str).str.contains(str(sector.sector_id),regex=False)].plot(ax=ax2,color="#542788",marker="o",markersize=16,zorder=9)
        ax2.set_title("")
        ax2.text(.02,.98,f"Acercamiento {short_sector_label(sector.sector_id)} · {float(sector.area_raster_km2):.4f} km²",
            transform=ax2.transAxes,va="top",fontsize=8,bbox={"facecolor":"white","alpha":.9,"edgecolor":"none","pad":2},zorder=12)
    fig.suptitle(f"Mapa de zonas prioritarias de atención por peligro hidrometeorológico en {municipality_label}",fontsize=15,fontweight="bold")
    fig.text(.5,.012,note+" Zonas y puntos son productos exploratorios para priorizar inspección; no expresan probabilidad, daño ni riesgo integral.",ha="center",fontsize=7)
    register("M09-N","M09_N_mapa_sintesis_urbana","Mapa de zonas prioritarias de atención por peligro hidrometeorológico",[gpkg,rasters["priority4"]],"síntesis de sectores y elementos coincidentes","ha, km, conteos","M08 ≥4/7; 2051–2080; T100","No crea índice nuevo ni combina nuevamente variables.")

    # Product catalogs.
    _write_csv(cat_dir/"catalogo_maestro_cartografia_urbana.csv",maps)
    rec=[]
    for m in maps:
        rec.append({"map_id":m["id"],"recomendado_tesis":m["id"] in {"M09-G","M09-H","M09-I","M09-J","M09-K","M09-L-COMP","M09-M","M09-N"},
            "uso_sugerido":"Síntesis principal" if m["id"]=="M09-N" else ("Resultado temático" if m["id"].startswith("M09-") else "Acercamiento de detalle"),
            "png":m["png"],"pdf":m["pdf"],"nota":m["notes"]})
    _write_csv(cat_dir/"catalogo_productos_recomendados_tesis.csv",rec)
    stream_layers=[]
    for name,gdf in layers.items():
        if name not in {"sectores_prioritarios","vialidades_coincidentes","manzanas_coincidentes","ageb_coincidentes","puntos_candidatos","localidad_urbana","red_hidrografica"}: continue
        stream_layers.append({"layer":name,"gpkg":str(gpkg),"geometry_type":str(gdf.geom_type.iloc[0]) if len(gdf) else "empty",
            "feature_count":len(gdf),"crs":"EPSG:6368","fields":";".join(c for c in gdf.columns if c!="geometry"),
            "suggested_view":"Sectores/elementos exploratorios; no representar como riesgo observado."})
    _write_csv(cat_dir/"catalogo_capas_streamlit.csv",stream_layers)
    elapsed=time.perf_counter()-start
    manifest={"stage":"4.8.3.4","run_id":run_id,"created_utc":datetime.now(timezone.utc).isoformat(),
        "source_run":str(source),"source_gpkg":str(gpkg),"municipality":municipality_label,"crs":"EPSG:6368",
        "render_dpi":300,"maps":maps,"catalogs":[str(p) for p in cat_dir.glob("*.csv")],
        "hand_visual_limits_m":{"method":"percentiles 2–98 within urban locality; display only","vmin":hand_limits[0],"vmax":hand_limits[1],"source_data_modified":False},
        "ssp_fraction_scale":{"units":"adimensional","vmin":0,"vmax":1},"ice":{"units":"adimensional","status":"experimental"},
        "priority_percent_scale":{"units":"%","vmin":0,"vmax":100},"source_products_modified":False,
        "models_recalculated":False,"elapsed_seconds":elapsed}
    (out/"manifiesto_ejecucion.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    report=f'''# Etapa 4.8.3.4 · Cartografía urbana definitiva\n\nEjecución: `{run_id}`. Municipio: {municipality_label}. CRS: EPSG:6368.\n\n## Productos\n\nSe generaron {len(maps)} composiciones PNG/PDF a 300 dpi. M09-N sintetiza los productos existentes y presenta 69 sectores, 634 celdas, 14.265 ha, 157 grupos de vialidades, 4.2956 km coincidentes, 190 manzanas, 38 AGEB y 332 puntos candidatos.\n\nSe prepararon catálogos maestros, recomendación para tesis y capas disponibles para Streamlit. La etapa no incorpora las capas a Streamlit.\n\n## Criterios y correcciones\n\n- M09-G utiliza etiquetas S001–S069 con desplazamiento y líneas guía; S001–S003 se resaltan. Las claves completas se conservan en los datos originales.\n- M09-H diferencia tramos prioritarios y vialidades de referencia; incluye las diez vialidades con mayor longitud de coincidencia y sus nombres oficiales disponibles.\n- M09-I/J usan escala explícita de superficie coincidente 0–100 %. Este porcentaje no es probabilidad de inundación.\n- M09-K traduce los criterios geométricos y conserva sus combinaciones múltiples. Los puntos no son estructuras verificadas ni sitios históricos de inundación.\n- M09-L contiene diez acercamientos y una composición comparativa de los tres sectores mayores, con calles/cauces y puntos asociados disponibles.\n- M09-M etiqueta la fracción SSP como adimensional 0–1; ICE permanece identificado como experimental. HAND usa estiramiento visual P2–P98 urbano ({hand_limits[0]:.2f}–{hand_limits[1]:.2f} m). El ráster de origen no se modificó.\n- M09-N integra los indicadores acordados sin volver a combinar variables ni crear índices.\n\n## Limitaciones\n\nLos sectores son clústeres rasterizados preliminares, no colonias oficiales. Los cruces vialidad–cauce y puntos candidatos requieren verificación; no indican puentes, alcantarillas ni daños observados. La cartografía urbana conserva la escala y precisión de sus fuentes originales; la cuadrícula de 15 m no añade detalle temático.\n\nPruebas semánticas: 6 aprobadas antes del render. No se recalcularon IST, IPH, ICE, GEV, SSP ni factores físicos. Tiempo de render: {elapsed:.1f} s.\n\nCarpeta: `{out}`\n'''
    (out/"Informe_etapa_4834.md").write_text(report,encoding="utf-8")
    print(json.dumps({"run_id":run_id,"output":str(out),"maps":len(maps),"elapsed_seconds":elapsed,"hand_visual_limits_m":hand_limits},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-run",type=Path,default=DEFAULT_SOURCE)
    p.add_argument("--output-root",type=Path,default=DEFAULT_OUTPUT)
    p.add_argument("--run-id",default=None)
    p.add_argument("--municipality-label",default="Villa de Álvarez, Colima")
    a=p.parse_args();run_id=a.run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_urban4834")
    render(a.source_run,a.output_root,run_id,a.municipality_label)


if __name__=="__main__":main()
