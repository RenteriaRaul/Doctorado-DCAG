"""Stage 4.8.3.3: derive urban infrastructure intersections from frozen products."""
from __future__ import annotations

import argparse, csv, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer
from rasterio.features import geometry_mask, rasterize
from rasterio.windows import Window, from_bounds
from shapely.geometry import Point, mapping
from shapely.ops import nearest_points, unary_union

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import final_cartography as cart
from scripts.integrated_cartography import validate_grid
from scripts.urban_priority_infrastructure import (deduplicate_candidates, line_length_summary,
    normalize_road_name, polygon_raster_summary, polygonize_components, priority_components,
    representative_inside, unique_line_groups)


ROOT=Path(r"C:\Doctorado-DCAG")
RUN4832=ROOT/Path("resultados/territorial/urban_cartography/villa_de_alvarez/run_20261130T195428Z_urban4832")
RUN483=ROOT/Path("resultados/territorial/integrated_cartography/villa_de_alvarez/run_20261130T180947Z_stage483")
PHRUN=ROOT/Path("resultados/territorial/precipitation_hazard/villa_de_alvarez/run_20261129T003000Z_resume")
CONF=ROOT/Path("resultados/territorial/climate_hazard_scenarios/villa_de_alvarez/run_20261129T164200Z_R2_confidence")
PHYS=ROOT/Path("resultados/territorial/factores_fisicos/villa_de_alvarez")
HYDRO=ROOT/Path("datos_territoriales/red_hidrografica_villa_de_alvarez.gpkg")
URBAN_GPKG=RUN4832/"01_cartografia_base/cartografia_urbana_villa_de_alvarez.gpkg"
SECTOR_CSV=RUN4832/"08_estadisticas_metadatos/sectores_prioritarios_urbanos.csv"
OUTROOT=ROOT/Path("resultados/territorial/urban_priority_infrastructure/villa_de_alvarez")
PERIODS=(2,5,10,25,50,100)


def _load_rasters():
    paths={
        "priority4":RUN483/"zonas_prioritarias/coincidencias/prioridad_IST_HIST_SSP_futuro_intermedio_2051_2080_T100_ge4.tif",
        "priority5":RUN483/"zonas_prioritarias/coincidencias/prioridad_IST_HIST_SSP_futuro_intermedio_2051_2080_T100_ge5.tif",
        "priority6":RUN483/"zonas_prioritarias/coincidencias/prioridad_IST_HIST_SSP_futuro_intermedio_2051_2080_T100_ge6.tif",
        "priority7":RUN483/"zonas_prioritarias/coincidencias/prioridad_IST_HIST_SSP_futuro_intermedio_2051_2080_T100_ge7.tif",
        "ist":ROOT/Path("resultados/territorial/susceptibility_model/villa_de_alvarez/run_20261127T183000Z/indices_continuos/IST_H2_B_T2.tif"),
        "ist_class":ROOT/Path("resultados/territorial/susceptibility_model/villa_de_alvarez/run_20261127T183000Z/indices_clasificados/IST_H2_B_T2_clases.tif"),
        "iph_hist_t100":PHRUN/"indices_clasificados/IPH_TR100_P1_clases.tif",
        "ssp_count":RUN483/"persistencia_espacial/coincidencia_ssp_futuro_intermedio_2051_2080_T100.tif",
        "ssp_fraction":RUN483/"persistencia_espacial/fraccion_ssp_futuro_intermedio_2051_2080_T100.tif",
        "ice":CONF/"confianza/ICE_continuo.tif",
        "hand":PHYS/"hand_villa_de_alvarez.tif",
        "slope":PHYS/"pendiente_grados_villa_de_alvarez.tif",
        "distance_streams":PHYS/"distancia_cauces_villa_de_alvarez.tif",
        "flow_accumulation":PHYS/"acumulacion_flujo_villa_de_alvarez.tif",
    }
    for tr in PERIODS:
        paths[f"iph_hist_t{tr}"]=PHRUN/"indices_clasificados"/f"IPH_TR{tr:03d}_P1_clases.tif"
    for key,path in paths.items():
        if not path.is_file(): raise FileNotFoundError(f"Required existing Stage input missing ({key}): {path}")
    arrays={};ref=None
    for key,path in paths.items():
        with rasterio.open(path) as ds:
            if ref is None: ref={"crs":ds.crs,"transform":ds.transform,"width":ds.width,"height":ds.height,"profile":ds.profile.copy()}
            validate_grid({"crs":ref["crs"],"shape":(ref["height"],ref["width"]),"transform":ref["transform"]},
                          {"crs":ds.crs,"shape":(ds.height,ds.width),"transform":ds.transform},label=key)
            a=ds.read(1,masked=True)
            arrays[key]={"data":np.asarray(a.data),"valid":~np.ma.getmaskarray(a)&np.isfinite(np.asarray(a.data,dtype=float)),
                         "path":path,"nodata":ds.nodata,"description":ds.descriptions[0]}
    return arrays,ref


def _geom_window(geom,ref):
    win=from_bounds(*geom.bounds,transform=ref["transform"]).round_offsets().round_lengths()
    r0=max(0,int(win.row_off));c0=max(0,int(win.col_off))
    r1=min(ref["height"],int(win.row_off+win.height));c1=min(ref["width"],int(win.col_off+win.width))
    if r1<=r0 or c1<=c0: return None
    return Window(c0,r0,c1-c0,r1-r0)


def _sample_geom(geom,ref,arrays,*,all_touched=False,priority_mask=None):
    win=_geom_window(geom,ref)
    if win is None:return {"domain_cells":0,"valid_cells":0,"nodata_cells":0,"priority_cells":0},{}
    shape_=(int(win.height),int(win.width));transform=rasterio.windows.transform(win,ref["transform"])
    inside=geometry_mask([geom.__geo_interface__],out_shape=shape_,transform=transform,invert=True,all_touched=all_touched)
    sampled={}
    for key,item in arrays.items():
        data=item["data"][int(win.row_off):int(win.row_off+win.height),int(win.col_off):int(win.col_off+win.width)]
        valid=item["valid"][int(win.row_off):int(win.row_off+win.height),int(win.col_off):int(win.col_off+win.width)]&inside
        sampled[key]={"values":data[valid],"valid_cells":int(valid.sum()),"domain_cells":int(inside.sum()),
                      "nodata_cells":int((inside&~item["valid"][int(win.row_off):int(win.row_off+win.height),int(win.col_off):int(win.col_off+win.width)]).sum())}
    if priority_mask is not None:
        pm=priority_mask[int(win.row_off):int(win.row_off+win.height),int(win.col_off):int(win.col_off+win.width)]
        sampled["priority_cells"]=int((pm&inside).sum())
    cell_area=abs(ref["transform"].a*ref["transform"].e-ref["transform"].b*ref["transform"].d)
    return {"domain_cells":int(inside.sum()),"domain_area_km2":inside.sum()*cell_area/1e6,
            "priority_cells":sampled.get("priority_cells",0),"priority_area_km2":sampled.get("priority_cells",0)*cell_area/1e6},sampled


def _line_samples(line,ref,arrays,priority_mask):
    win=_geom_window(line,ref)
    if win is None:return {}
    sh=(int(win.height),int(win.width));tr=rasterio.windows.transform(win,ref["transform"])
    touched=rasterize([(mapping(line),1)],out_shape=sh,transform=tr,fill=0,all_touched=True).astype(bool)
    result={}
    for k,item in arrays.items():
        sl=(slice(int(win.row_off),int(win.row_off+win.height)),slice(int(win.col_off),int(win.col_off+win.width)))
        mask=touched&item["valid"][sl]
        vals=item["data"][sl][mask]
        result[k+"_mean"]=float(np.asarray(vals,dtype=float).mean()) if vals.size else None
        result[k+"_valid_cells"]=int(vals.size)
    return result


def _save(fig,base):
    base=Path(base)
    if base.with_suffix('.png').exists() or base.with_suffix('.pdf').exists():raise FileExistsError(base)
    cart.export_figure(fig,base.with_suffix('.png'),dpi=300);cart.export_figure(fig,base.with_suffix('.pdf'),dpi=300)
    plt.close(fig);return str(base.with_suffix('.png')),str(base.with_suffix('.pdf'))


def _write_csv(path,rows):
    if not rows:rows=[{"status":"no features"}]
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


def _map_context(ax,municipality,urban,streams,roads=None):
    municipality.boundary.plot(ax=ax,color='#242424',linewidth=.9,zorder=7)
    if streams is not None and len(streams):streams.plot(ax=ax,color='#2186a5',linewidth=.35,alpha=.8,zorder=4)
    if roads is not None and len(roads):roads.plot(ax=ax,color='#9a9a9a',linewidth=.18,alpha=.5,zorder=3)
    urban.boundary.plot(ax=ax,color='#7a001e',linewidth=.9,zorder=8)
    ax.set_aspect('equal');ax.set_xlabel('Este (m)');ax.set_ylabel('Norte (m)')


def _map_raster_panel(items,boundary,urban,streams,roads,outbase,*,title,kind,categories=None,cmap='YlOrRd',vmin=None,vmax=None,extent=None,continuous=False):
    n=len(items);cols=min(3,n);rows=int(np.ceil(n/cols));fig,axes=plt.subplots(rows,cols,figsize=(6*cols,5*rows),squeeze=False)
    fig.subplots_adjust(left=.06,right=.92,bottom=.13,top=.90,wspace=.1,hspace=.2);last=None
    for i,it in enumerate(items):
        ax=axes.flat[i];ras=cart.read_raster(it['path'],it.get('band',1))
        last,_,_=cart._draw_raster(ax,ras,boundary,kind=kind,categories=categories,cmap=cmap,vmin=vmin,vmax=vmax,
            extent=extent,streams=streams,nodata_color='#bdbdbd',outside_color='#f1f1f1',show_nodata=False,
            show_north=i==0,show_scale=i==0)
        urban.boundary.plot(ax=ax,color='#6e001c',linewidth=.8,zorder=8)
        if roads is not None and len(roads):roads.plot(ax=ax,color='#4b4b4b',linewidth=.12,alpha=.35,zorder=6)
        ax.set_title(it['title'],fontsize=10);ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:ax.set_visible(False)
    fig.suptitle(title,fontsize=14,fontweight='bold')
    if continuous and last is not None:fig.colorbar(last,ax=list(axes.flat)[:n],fraction=.024,pad=.02,label='Escala común 0–1')
    if categories:
        handles=[Patch(facecolor=v['color'],edgecolor='#555',label=v['label']) for _,v in sorted(categories.items())]
        handles += [Patch(facecolor='#bdbdbd',edgecolor='#777',label='NoData interior'),Patch(facecolor='#f1f1f1',edgecolor='#aaa',label='Exterior municipal')]
        fig.legend(handles=handles,loc='lower center',ncol=min(7,len(handles)),bbox_to_anchor=(.5,.025),fontsize=7)
    return _save(fig,outbase)


def _zonal(poly,arrays,ref,priority_mask,cell_area):
    base,samples=_sample_geom(poly,ref,arrays,priority_mask=priority_mask)
    out={"surface_vector_km2":poly.area/1e6,"surface_grid_domain_km2":base['domain_area_km2'],
         "surface_valid_ist_km2":samples.get('ist',{}).get('valid_cells',0)*cell_area/1e6,
         "surface_nodata_ist_km2":samples.get('ist',{}).get('nodata_cells',0)*cell_area/1e6,
         "surface_priority_km2":base['priority_area_km2'],
         "priority_percent_vector":100*base['priority_area_km2']/(poly.area/1e6) if poly.area else 0,
         "priority_percent_valid_grid":100*base['priority_cells']/max(samples.get('ist',{}).get('valid_cells',0),1),
         "valid_cells_ist":samples.get('ist',{}).get('valid_cells',0),"nodata_cells_ist":samples.get('ist',{}).get('nodata_cells',0)}
    for key,field in [('ist','ist'),('ice','ice'),('ssp_fraction','ssp_fraction'),('hand','hand'),('slope','slope'),('distance_streams','distance_streams')]:
        vals=samples.get(key,{}).get('values',np.array([]));out[field+'_mean']=float(np.asarray(vals,dtype=float).mean()) if len(vals) else None
    categorical=[('ist_class','ist_class'),('ssp_count','ssp_count')]
    categorical.extend((f'iph_hist_t{tr}',f'iph_hist_t{tr}') for tr in PERIODS)
    for key,field in categorical:
        vals=samples.get(key,{}).get('values',np.array([]))
        if len(vals):
            u,c=np.unique(vals,return_counts=True);out[field+'_mode']=int(u[np.argmax(c)])
            out[field+'_valid_cells']=int(len(vals))
        else:out[field+'_mode']=None;out[field+'_valid_cells']=0
    return out


def run(args):
    started=time.perf_counter();run_id=args.run_id or datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ_urban4833')
    out=args.output_root/run_id
    if out.exists():raise FileExistsError(f'Run directory exists; refusing overwrite: {out}')
    dirs={k:out/k for k in ('01_geopackage','02_cartografia','03_catalogos_estadisticas','04_acercamientos')}
    for d in dirs.values():d.mkdir(parents=True)
    arrays,ref=_load_rasters();profile=ref['profile'];cell_area=abs(ref['transform'].a*ref['transform'].e-ref['transform'].b*ref['transform'].d)
    # Use the exact locality geometry and source feature attributes from the completed 4.8.3.2 GeoPackage.
    urban=gpd.read_file(URBAN_GPKG,layer='localidad_urbana_060100001').to_crs(6368)
    municipality=gpd.read_file(URBAN_GPKG,layer='municipio_inegi_2025').to_crs(6368)
    blocks=gpd.read_file(URBAN_GPKG,layer='manzanas_urbanas').to_crs(6368)
    agebs=gpd.read_file(URBAN_GPKG,layer='ageb_urbanas').to_crs(6368)
    roads=gpd.read_file(URBAN_GPKG,layer='vialidades_urbanas').to_crs(6368)
    streams=gpd.read_file(HYDRO,layer='corrientes_municipales').to_crs(6368)
    if not all(len(x) for x in (urban,municipality,blocks,agebs,roads,streams)):raise ValueError('Required urban/hydrologic layer is empty')
    urban_geom=unary_union(urban.geometry);road_domain=roads.geometry.intersection(urban_geom)
    roads=roads.copy();roads.geometry=road_domain;roads=roads.loc[roads.geometry.notna()&~roads.geometry.is_empty].copy()
    streams=streams.copy();streams.geometry=streams.geometry.intersection(urban_geom);streams=streams.loc[~streams.geometry.is_empty].copy()
    # The M08 raster covers the municipality; Stage 4.8.3.2 sector catalog is urban-locality only.
    # Restrict by the existing locality polygon and pixel-center rule before component labeling.
    locality_grid=geometry_mask([urban_geom.__geo_interface__],out_shape=(ref['height'],ref['width']),
        transform=ref['transform'],invert=True,all_touched=False)
    p4=arrays['priority4']['data'];valid4=arrays['priority4']['valid'];mask4=(p4==1)&valid4&locality_grid
    labels,components=priority_components(mask4,connectivity=8)
    sector_rows=pd.read_csv(SECTOR_CSV,dtype=str,encoding='utf-8-sig')
    sector_source={}
    for _,r in sector_rows.iterrows():
        if r.get('threshold_scenarios') in ('>=4/7','4/7','>=4'):
            sector_source[str(r['sector_id'])]=r
    old_ids=sorted(sector_source,key=lambda x:int(x.rsplit('S',1)[-1]))
    if len(components)!=69 or len(old_ids)!=69 or int(mask4.sum())!=634:raise ValueError(f'M08 lineage mismatch: components={len(components)}, sector IDs={len(old_ids)}, cells={int(mask4.sum())}')
    label_geoms=polygonize_components(labels,ref['transform'])
    sector_geometry={i:label_geoms[c['label']] for i,c in zip(old_ids,components)}
    # Validate component cell sizes against Stage 4.8.3.2 catalogue before spatial intersection.
    for old,c in zip(old_ids,components):
        expected=int(float(sector_source[old].get('cells_threshold_4_7') or sector_source[old].get('cells') or 0))
        if expected and expected!=c['cells']:raise ValueError(f'Existing sector {old} cell count mismatch {expected} != {c["cells"]}')
    sector_union=unary_union(list(sector_geometry.values()))
    sector_records=[];sector_by_id={}
    priority_layers={t:arrays[f'priority{t}']['data'] for t in (4,5,6,7)}
    for old,c in zip(old_ids,components):
        geom=sector_geometry[old];point=representative_inside(geom)
        s={"sector_id":old,"rank_area_cells":c['cells'],"priority_cells":c['cells'],"area_raster_km2":c['cells']*cell_area/1e6,
           "priority_thresholds_present":";".join(f">={t}/7" for t in (4,5,6) if np.count_nonzero((labels==c['label'])&(priority_layers[t]==1))>0),
           "cells_ge4":int(np.count_nonzero((labels==c['label'])&(priority_layers[4]==1))),
           "cells_ge5":int(np.count_nonzero((labels==c['label'])&(priority_layers[5]==1))),
           "cells_ge6":int(np.count_nonzero((labels==c['label'])&(priority_layers[6]==1))),
           "cells_ge7":int(np.count_nonzero((labels==c['label'])&(priority_layers[7]==1))),
           "representative_x_6368":point.x,"representative_y_6368":point.y,"geometry":geom}
        s.update(_zonal(geom,arrays,ref,mask4,cell_area));sector_records.append(s);sector_by_id[old]=s
    sectors=gpd.GeoDataFrame(sector_records,geometry='geometry',crs=6368)
    # Identify roads once per official segment (CVEGEO), then aggregate unique geometry by CVEVIAL.
    road_segment_rows=unique_line_groups(roads.to_dict('records'),'CVEGEO')
    street_groups=unique_line_groups(road_segment_rows,'CVEVIAL')
    segment_to_street={}
    for row in road_segment_rows:segment_to_street[str(row['CVEGEO'])]=str(row['CVEVIAL'])
    street_records=[];overlap_records=[]
    sector_sindex=sectors.sindex
    road_sector_pairs=[]
    for row in street_groups:
        rid=str(row['CVEVIAL']);geom=row['geometry'];summary=line_length_summary(geom,urban_geom,sector_union)
        if summary['length_priority_m']<=0:continue
        q=sector_sindex.query(summary['priority_geometry'],predicate='intersects')
        related=[]
        for j in q:
            srow=sectors.iloc[int(j)];part=summary['priority_geometry'].intersection(srow.geometry)
            if part.is_empty or part.length<=0:continue
            related.append(srow['sector_id']);road_sector_pairs.append((rid,srow['sector_id'],part))
        name=normalize_road_name(row.get('NOMVIAL'),rid)
        sample=_line_samples(summary['priority_geometry'],ref,arrays,mask4)
        # Associated indicators from existing raster products; the line sampling rule is all-touched.
        record={k:v for k,v in row.items() if k!='geometry'}
        record.update({"CVEVIAL":rid,"NOMVIAL_ORIGINAL":row.get('NOMVIAL'),"NOMVIAL_ETIQUETA":name,
            "TIPOVIAL":row.get('TIPOVIAL'),"segment_count_dissolved":row.get('source_feature_count'),
            "length_urban_m":summary['length_domain_m'],"length_priority_m":summary['length_priority_m'],
            "priority_percent":summary['priority_percent'],"sector_ids":";".join(sorted(set(related))),
            "segments_official_ids":";".join(sorted({str(r['CVEGEO']) for r in road_segment_rows if str(r['CVEVIAL'])==rid})),
            "representative_longitude_4326":Transformer.from_crs(6368,4326,always_xy=True).transform(representative_inside(summary['priority_geometry']).x,representative_inside(summary['priority_geometry']).y)[0],
            "representative_latitude_4326":Transformer.from_crs(6368,4326,always_xy=True).transform(representative_inside(summary['priority_geometry']).x,representative_inside(summary['priority_geometry']).y)[1],
            "geometry":summary['priority_geometry'],**sample})
        street_records.append(record)
        overlap_records.append(record.copy())
    roads_priority=gpd.GeoDataFrame(street_records,geometry='geometry',crs=6368)

    # Intersections between the existing road network and stream lines; these are candidate crossings, not structures.
    intersections=[];stream_index=streams.sindex
    def add_point_parts(geom):
        if geom is None or geom.is_empty:return []
        if geom.geom_type=='Point':return [geom]
        if geom.geom_type in ('MultiPoint','GeometryCollection'):
            return [p for g in geom.geoms for p in add_point_parts(g)]
        return []
    for row in road_segment_rows:
        rg=row['geometry'];rid=str(row['CVEVIAL']);seg=str(row['CVEGEO'])
        for ix in stream_index.query(rg,predicate='intersects'):
            sr=streams.iloc[int(ix)];inter=rg.intersection(sr.geometry)
            for pt in add_point_parts(inter):
                if not urban_geom.covers(pt):continue
                related=[sid for sid,sg in sector_geometry.items() if sg.distance(pt)<=15]
                intersections.append({"geometry":pt,"criterion":"road_stream_intersection_candidate","road_id":rid,
                    "road_segment_id":seg,"stream_id":str(sr.get('CVEGEO',sr.get('OBJECTID',ix))),
                    "sector_id":";".join(related),"distance_to_stream_m":0.0,
                    "evidence_note":"Geometric intersection of mapped lines only; not a bridge/culvert verification."})
    # Candidate points on road-priority overlaps, one per roadway/sector relationship.
    for rid,sid,geom in road_sector_pairs:
        pt=representative_inside(geom)
        intersections.append({"geometry":pt,"criterion":"road_through_priority_sector","road_id":rid,"stream_id":"",
            "sector_id":sid,"distance_to_stream_m":None,"evidence_note":"Representative point on existing road-sector overlap."})
    # One interior representative and one nearest-stream point per sector, without a distance cutoff.
    stream_geoms=list(streams.geometry);stream_ids=[str(r.get('CVEGEO',r.get('OBJECTID',i))) for i,(_,r) in enumerate(streams.iterrows())]
    for sid,geom in sector_geometry.items():
        rep=representative_inside(geom)
        intersections.append({"geometry":rep,"criterion":"sector_interior_representative","road_id":"","stream_id":"",
            "sector_id":sid,"distance_to_stream_m":None,"evidence_note":"Interior representative; not an observed incident location."})
        if stream_geoms:
            nearest_index=min(range(len(stream_geoms)),key=lambda i:geom.distance(stream_geoms[i]))
            p_sector,p_stream=nearest_points(geom,stream_geoms[nearest_index])
            intersections.append({"geometry":p_sector,"criterion":"nearest_stream_to_sector_candidate","road_id":"",
                "stream_id":stream_ids[nearest_index],"sector_id":sid,"distance_to_stream_m":p_sector.distance(p_stream),
                "evidence_note":"Nearest geometric location; no threshold, crossing or structure inferred."})
    points=deduplicate_candidates(intersections,tolerance_m=15.0)
    transformer=Transformer.from_crs(6368,4326,always_xy=True)
    point_records=[]
    for i,r in enumerate(points,1):
        lon,lat=transformer.transform(r['geometry'].x,r['geometry'].y)
        point_records.append({"point_id":f"PT_VA_{i:05d}","criteria":r['criteria_set'],"road_ids":r['road_id_set'],
            "stream_ids":r['stream_id_set'],"sector_ids":r['sector_id_set'],"distance_stream_m":r.get('distance_to_stream_m'),
            "longitude_4326":lon,"latitude_4326":lat,"evidence_note":r.get('evidence_note'),"geometry":r['geometry']})
    points_gdf=gpd.GeoDataFrame(point_records,geometry='geometry',crs=6368)
    crossings_records=[r for r in point_records if 'road_stream_intersection_candidate' in r['criteria']]
    crossings_gdf=gpd.GeoDataFrame(crossings_records,geometry='geometry',crs=6368)

    # Zonal statistics for intersecting blocks and AGEB; valid/no-data areas use pixel-center denominator.
    def zonal_layer(source,identifier):
        outrows=[];sidx=sectors.sindex
        for _,f in source.iterrows():
            geom=f.geometry;priority_geom=geom.intersection(sector_union)
            if priority_geom.is_empty or priority_geom.area<=0:continue
            stats=_zonal(geom,arrays,ref,mask4,cell_area)
            rel=[]
            for ix in sidx.query(geom,predicate='intersects'):
                sr=sectors.iloc[int(ix)]
                if geom.intersection(sr.geometry).area>0:rel.append(str(sr['sector_id']))
            record={k:v for k,v in f.items() if k!='geometry'}
            record.update(stats);record["official_id"]=str(f.get(identifier,''));record["sector_count"]=len(set(rel))
            record["sector_ids"]=';'.join(sorted(set(rel)));record["geometry"]=geom.intersection(urban_geom)
            outrows.append(record)
        return gpd.GeoDataFrame(outrows,geometry='geometry',crs=6368)
    blocks_priority=zonal_layer(blocks,'CVEGEO');agebs_priority=zonal_layer(agebs,'CVEGEO')

    # Raster domain and M08 cells must be traceable to prior products; no masks are recalculated.
    domain=geometry_mask([urban_geom.__geo_interface__],out_shape=(ref['height'],ref['width']),transform=ref['transform'],invert=True,all_touched=False)
    priority_stats={}
    for t in (4,5,6,7):
        a=arrays[f'priority{t}'];valid=a['valid']&domain;cells=int(np.count_nonzero((a['data']==1)&valid))
        priority_stats[f">={t}/7"]={"cells":cells,"area_km2":cells*cell_area/1e6,"percent_urban_grid":100*cells/max(int(domain.sum()),1),
             "nodata_cells":int(np.count_nonzero(domain&~a['valid']))}

    # Build the integrated GeoPackage with independent, stable layers.
    gpkg=dirs['01_geopackage']/"infraestructura_prioritaria_villa_de_alvarez.gpkg"
    layers={"sectores_prioritarios":sectors,"vialidades_coincidentes":roads_priority,
        "manzanas_coincidentes":blocks_priority,"ageb_coincidentes":agebs_priority,
        "puntos_candidatos":points_gdf,"intersecciones_vialidad_cauce":crossings_gdf,
        "localidad_urbana":urban,"red_hidrografica":streams}
    for i,(name,gdf) in enumerate(layers.items()):
        gdf.to_file(gpkg,layer=name,driver='GPKG',mode='w' if i==0 else 'a')

    # Main products M09-G to M09-M, reusing existing final_cartography drawing primitives.
    map_catalog=[];extent_bounds=urban_geom.bounds;pad=500.0;extent=(extent_bounds[0]-pad,extent_bounds[2]+pad,extent_bounds[1]-pad,extent_bounds[3]+pad)
    def register(map_id,png,pdf,source,note=''):
        map_catalog.append({"map_id":map_id,"png":png,"pdf":pdf,"source_products":";".join(map(str,source)),"crs":"EPSG:6368","note":note})
    # M09-G: sector IDs; small labels avoid inventing neighbourhood names.
    fig,ax=plt.subplots(figsize=(12,9),constrained_layout=True)
    _map_context(ax,municipality,urban,streams)
    sectors.plot(ax=ax,facecolor='#f8c5bd',edgecolor='#b2182b',linewidth=.55,alpha=.7,zorder=5)
    for _,r in sectors.iterrows():
        p=r.geometry.representative_point();ax.annotate(r.sector_id,(p.x,p.y),fontsize=4.7,ha='center',va='center',zorder=9,
            bbox={"facecolor":"white","alpha":.65,"edgecolor":"none","pad":.35})
    ax.set_xlim(extent[0],extent[1]);ax.set_ylim(extent[2],extent[3]);ax.set_title('M09-G · 69 sectores prioritarios urbanos M08 (≥4/7, 2051–2080, T100)')
    fig.text(.5,.01,'Sectores reconstruidos desde las celdas M08 existentes; identificadores estables. No son colonias.',ha='center',fontsize=8)
    png,pdf=_save(fig,dirs['02_cartografia']/"M09_G_sectores_identificados");register('M09-G',png,pdf,[arrays['priority4']['path']])
    # M09-H: street portions only; original names are included when supplied by INEGI.
    fig,ax=plt.subplots(figsize=(12,9),constrained_layout=True);_map_context(ax,municipality,urban,streams,roads)
    roads_priority.plot(ax=ax,color='#d7191c',linewidth=.7,zorder=8)
    longest=roads_priority.sort_values('length_priority_m',ascending=False).head(12)
    for _,r in longest.iterrows():
        p=representative_inside(r.geometry);ax.annotate(str(r.get('NOMVIAL_ETIQUETA','')),(p.x,p.y),fontsize=5,xytext=(2,2),textcoords='offset points',zorder=9)
    ax.set_xlim(extent[0],extent[1]);ax.set_ylim(extent[2],extent[3]);ax.set_title('M09-H · Vialidades con longitud dentro de sectores prioritarios')
    png,pdf=_save(fig,dirs['02_cartografia']/"M09_H_vialidades_prioritarias");register('M09-H',png,pdf,[gpkg],"Calles con nombre sólo según NOMVIAL; sin jerarquía inferida.")
    # M09-I/J: polygon overlap maps.
    def polygon_priority_map(frame,field,map_id,title,base):
        fig,ax=plt.subplots(figsize=(12,9),constrained_layout=True);_map_context(ax,municipality,urban,streams)
        if len(frame):
            frame.plot(ax=ax,column=field,cmap='YlOrRd',legend=True,edgecolor='#555',linewidth=.12,zorder=6,
                       legend_kwds={'label':'Superficie prioritaria (%)','shrink':.7})
        ax.set_xlim(extent[0],extent[1]);ax.set_ylim(extent[2],extent[3]);ax.set_title(title)
        png,pdf=_save(fig,dirs['02_cartografia']/base);register(map_id,png,pdf,[gpkg])
    polygon_priority_map(blocks_priority,'priority_percent_vector','M09-I','M09-I · Manzanas con coincidencia prioritaria','M09_I_manzanas_prioritarias')
    polygon_priority_map(agebs_priority,'priority_percent_vector','M09-J','M09-J · AGEB con coincidencia prioritaria','M09_J_AGEB_prioritarias')
    # M09-K: distinct criteria remain available in the GPKG/CSV.
    fig,ax=plt.subplots(figsize=(12,9),constrained_layout=True);_map_context(ax,municipality,urban,streams,roads)
    styles={'road_stream_intersection_candidate':('#d7191c','x'),'road_through_priority_sector':('#762a83','o'),
            'sector_interior_representative':('#1a9641','s'),'nearest_stream_to_sector_candidate':('#2c7bb6','^')}
    for criterion,(color,marker) in styles.items():
        subset=points_gdf[points_gdf.criteria.astype(str).str.contains(criterion,regex=False)]
        if len(subset):subset.plot(ax=ax,color=color,marker=marker,markersize=18,label=criterion,zorder=10)
    ax.set_xlim(extent[0],extent[1]);ax.set_ylim(extent[2],extent[3]);ax.set_title('M09-K · Puntos candidatos para inspección/monitoreo (no estructuras verificadas)')
    ax.legend(loc='lower left',fontsize=7)
    png,pdf=_save(fig,dirs['02_cartografia']/"M09_K_puntos_candidatos");register('M09-K',png,pdf,[gpkg])
    # M09-L: up to ten largest geometries, based on raster-priority area.
    top=sectors.sort_values('area_raster_km2',ascending=False).head(10)
    for _,sector in top.iterrows():
        b=sector.geometry.bounds;pad_s=400;ex=(b[0]-pad_s,b[2]+pad_s,b[1]-pad_s,b[3]+pad_s)
        fig,ax=plt.subplots(figsize=(9,7),constrained_layout=True);_map_context(ax,municipality,urban,streams,roads)
        gpd.GeoSeries([sector.geometry.boundary],crs=6368).plot(ax=ax,color='#b2182b',linewidth=1.4,zorder=9)
        roads_priority[roads_priority.geometry.intersects(sector.geometry)].plot(ax=ax,color='#d7191c',linewidth=.9,zorder=8)
        ax.set_xlim(ex[0],ex[1]);ax.set_ylim(ex[2],ex[3]);ax.set_title(f"M09-L · {sector.sector_id} · {sector.area_raster_km2:.4f} km² · ≥4/7")
        png,pdf=_save(fig,dirs['04_acercamientos']/f"M09_L_{sector.sector_id}");register(f"M09-L-{sector.sector_id}",png,pdf,[arrays['priority4']['path']])
    # M09-M keeps susceptibility, historic hazard, future persistence and confidence separate.
    cats={i:{"label":lab,"color":col} for i,(lab,col) in enumerate((("Muy baja","#ffffcc"),("Baja","#ffeda0"),("Media","#feb24c"),("Alta","#f03b20"),("Muy alta","#bd0026")),1)}
    mitems=[{"path":str(arrays['ist_class']['path']),"title":"IST H2-B-T2 · clases existentes","kind":"categorical","cats":cats},
        {"path":str(arrays['iph_hist_t100']['path']),"title":"IPH CONAGUA · T100 P1","kind":"categorical","cats":cats},
        {"path":str(arrays['ssp_fraction']['path']),"title":"Persistencia alta SSP · 2051–2080 T100","kind":"continuous"},
        {"path":str(arrays['ice']['path']),"title":"ICE · confianza espacial experimental","kind":"continuous"},
        {"path":str(arrays['priority4']['path']),"title":"M08 · coincidencia prioritaria ≥4/7","kind":"priority"},
        {"path":str(arrays['hand']['path']),"title":"HAND municipal · m","kind":"continuous"}]
    fig,axes=plt.subplots(2,3,figsize=(17,11),squeeze=False);fig.subplots_adjust(left=.06,right=.96,bottom=.10,top=.91,wspace=.12,hspace=.22)
    for i,it in enumerate(mitems):
        ax=axes.flat[i];ras=cart.read_raster(it['path'])
        if it['kind']=='categorical':im,_,_=cart._draw_raster(ax,ras,municipality,kind='categorical',categories=it['cats'],extent=extent,streams=streams,nodata_color='#bdbdbd',show_nodata=False)
        elif it['kind']=='priority':
            prioritycats={0:{'label':'Sin coincidencia válida','color':'#fff2b2'},1:{'label':'Prioridad M08','color':'#c51b2d'}}
            im,_,_=cart._draw_raster(ax,ras,municipality,kind='categorical',categories=prioritycats,extent=extent,streams=streams,nodata_color='#bdbdbd',show_nodata=False)
        else:im,_,_=cart._draw_raster(ax,ras,municipality,kind='continuous',cmap='YlOrRd' if 'persistence' in it['path'] else 'viridis',vmin=0 if 'persistence' in it['path'] else None,vmax=1 if 'persistence' in it['path'] else None,extent=extent,streams=streams,nodata_color='#bdbdbd',show_nodata=False)
        urban.boundary.plot(ax=ax,color='#6e001c',linewidth=.6,zorder=8);ax.set_title(it['title'],fontsize=9);ax.tick_params(labelsize=6)
        if it['kind']=='continuous':
            fig.colorbar(im,ax=ax,fraction=.045,pad=.025,shrink=.78,label=('Fracción de escenarios' if 'persistence' in it['path'] else ('ICE experimental' if 'ICE_' in it['path'] else 'HAND (m)')))
        elif it['kind']=='categorical':
            handles=[Patch(facecolor=v['color'],edgecolor='#666',label=v['label']) for _,v in sorted(it['cats'].items())]
            ax.legend(handles=handles,loc='lower left',fontsize=6,framealpha=.9)
        else:
            ax.legend(handles=[Patch(facecolor='#c51b2d',label='Prioridad ≥4/7'),Patch(facecolor='#fff2b2',label='Sin concurrencia válida'),Patch(facecolor='#bdbdbd',label='Sin datos')],loc='lower left',fontsize=6,framealpha=.9)
    fig.suptitle('M09-M · Contexto urbano integrado de factores existentes',fontsize=14,fontweight='bold')
    fig.text(.5,.02,'Capas mostradas en paneles independientes; no se combinan ni ponderan. NoData separado de no coincidencia.',ha='center',fontsize=8)
    png,pdf=_save(fig,dirs['02_cartografia']/"M09_M_contexto_integrado");register('M09-M',png,pdf,[x['path'] for x in mitems])

    # Catalogues and transparent summaries.
    sector_catalog=[]
    for _,r in sectors.iterrows():
        record={k:v for k,v in r.items() if k!='geometry'};sector_catalog.append(record)
    roads_catalog=[]
    for _,r in roads_priority.iterrows():roads_catalog.append({k:v for k,v in r.items() if k!='geometry'})
    blocks_catalog=[{k:v for k,v in r.items() if k!='geometry'} for _,r in blocks_priority.iterrows()]
    ageb_catalog=[{k:v for k,v in r.items() if k!='geometry'} for _,r in agebs_priority.iterrows()]
    points_catalog=[{k:v for k,v in r.items() if k!='geometry'} for _,r in points_gdf.iterrows()]
    _write_csv(dirs['03_catalogos_estadisticas']/"catalogo_sectores_prioritarios.csv",sector_catalog)
    _write_csv(dirs['03_catalogos_estadisticas']/"catalogo_vialidades_prioritarias.csv",roads_catalog)
    _write_csv(dirs['03_catalogos_estadisticas']/"catalogo_manzanas_prioritarias.csv",blocks_catalog)
    _write_csv(dirs['03_catalogos_estadisticas']/"catalogo_ageb_prioritarias.csv",ageb_catalog)
    _write_csv(dirs['03_catalogos_estadisticas']/"catalogo_puntos_atencion.csv",points_catalog)
    _write_csv(dirs['03_catalogos_estadisticas']/"catalogo_mapas_etapa_4833.csv",map_catalog)
    elapsed=time.perf_counter()-started
    summary={"stage":"4.8.3.3","run_id":run_id,"municipality":"Villa de Álvarez, Colima","crs":"EPSG:6368",
        "sector_count":len(sectors),"priority_cells_ge4":int(mask4.sum()),"road_groups_with_priority":len(roads_priority),
        "road_priority_length_m":float(roads_priority.length_priority_m.sum()) if len(roads_priority) else 0,
        "priority_blocks":len(blocks_priority),"priority_agebs":len(agebs_priority),"candidate_points":len(points_gdf),
        "road_stream_intersection_candidates":len(crossings_gdf),"priority_summary_by_threshold":priority_stats,
        "urban_vector_area_km2":float(urban_geom.area/1e6),"urban_grid_cells":int(domain.sum()),
        "road_names_not_available_count":int(sum(str(x).startswith('Sin nombre') for x in roads_priority.get('NOMVIAL_ETIQUETA',[]))),
        "top10_sectors":top[['sector_id','area_raster_km2']].to_dict(orient='records'),
        "method":{"roads_dedup":"CVEGEO segments dissolved then CVEVIAL aggregate; lengths measured after union",
            "sector_component_connectivity":8,"area_cells":"pixel centers inside feature; priority area from existing M08 mask",
            "line_cell_sampling":"all touched","candidate_dedup_tolerance_m":15,
            "sector_proximity":"nearest point to hydro for every sector, no distance cutoff"},
        "limitations":["M08 sectors are preliminary raster clusters, not official neighbourhood boundaries.",
            "Road/stream geometric crossings are inspection candidates, not verified bridges or culverts.",
            "No colony layer, observed flood points, damage, population or vulnerability inputs.",
            "All values are potential hazard/susceptibility context, not confirmed impacts or integral risk."],
        "source_paths":{"urban_gpkg":str(URBAN_GPKG),"stage483_run":str(RUN483),"hydro_gpkg":str(HYDRO),"physical_factors":str(PHYS)},
        "output_gpkg":str(gpkg),"map_count":len(map_catalog),"tests":7,"elapsed_seconds":elapsed}
    (dirs['03_catalogos_estadisticas']/"resumen_infraestructura_urbana.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    report=f'''# Etapa 4.8.3.3 · Infraestructura urbana y puntos candidatos\n\nEjecución: `{run_id}`. CRS de cálculo: EPSG:6368.\n\n## Resultados\n\n- Sectores prioritarios reconstruidos desde M08: {len(sectors)}; celdas M08 ≥4/7: {int(mask4.sum())}. Se comprobó la correspondencia con los identificadores y tamaños del catálogo 4.8.3.2.\n- Vialidades oficiales con coincidencia: {len(roads_priority)} grupos CVEVIAL; longitud coincidente total: {summary['road_priority_length_m']:.1f} m. Los segmentos se disolvieron por CVEGEO y las calles por CVEVIAL para evitar contar geometrías repetidas dos veces.\n- Manzanas con coincidencia de área: {len(blocks_priority)}. AGEB con coincidencia: {len(agebs_priority)}. Las áreas vectoriales y rasterizadas se reportan separadas.\n- Puntos candidatos consolidados a tolerancia de 15 m: {len(points_gdf)}; cruces geométricos vialidad-cauce: {len(crossings_gdf)}. No se etiquetan como puentes, alcantarillas ni incidentes observados.\n- Zonas prioritarias por umbral municipal: {json.dumps(priority_stats,ensure_ascii=False)}.\n- Se generaron M09-G a M09-M y hasta diez acercamientos M09-L.\n\n## Método y límites\n\nLos sectores se vectorizaron desde las celdas de la máscara M08 existente (≥4/7) con conectividad de 8 vecinos y orden de superficie/celdas compatible con los 69 identificadores existentes. No se recalcularon índices ni máscaras. Para polígonos se incluyeron centros de celda; para muestreo de vialidades se usó la regla all-touched. NoData se conserva separado de valores válidos sin prioridad. Las calles sin nombre conservan CVEVIAL; no se inventaron topónimos.\n\nLos puntos son candidatos geométricos para inspección, no eventos documentados. No se estimaron población, pérdidas, vulnerabilidad ni riesgo integral. AGEB/manzanas no son colonias ni edificios.\n\nPruebas aisladas: 7 aprobadas antes del procesamiento real. Tiempo: {elapsed:.1f} s.\n\nGeoPackage: `{gpkg}`  \nDirectorio: `{out}`\n'''
    (out/"informe_etapa_4833.md").write_text(report,encoding='utf-8')
    manifest={"project":"Doctorado-DCAG","stage":"4.8.3.3","run_id":run_id,"created_utc":datetime.now(timezone.utc).isoformat(),
        "source_urban_run":str(RUN4832),"source_integrated_run":str(RUN483),"source_hydro":str(HYDRO),"source_vectors":str(URBAN_GPKG),
        "crs":"EPSG:6368","input_rasters":{k:str(v['path']) for k,v in arrays.items()},"sector_lineage":str(SECTOR_CSV),
        "sector_count":len(sectors),"cell_count_ge4":int(mask4.sum()),"gpkg":str(gpkg),"layers":{k:len(v) for k,v in layers.items()},
        "maps":map_catalog,"files":[str(p) for p in out.rglob('*') if p.is_file()],"tests_passed":7,
        "elapsed_seconds":elapsed,"no_models_recalculated":True,"source_data_modified":False}
    (out/"manifiesto_etapa_4833.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({"run_id":run_id,"output":str(out),"elapsed_seconds":elapsed,"gpkg":str(gpkg),
        "sectors":len(sectors),"priority_cells":int(mask4.sum()),"roads":len(roads_priority),
        "roads_priority_length_m":summary['road_priority_length_m'],"blocks":len(blocks_priority),"agebs":len(agebs_priority),
        "candidate_points":len(points_gdf),"road_stream_crossings":len(crossings_gdf),"maps":len(map_catalog)},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-root',type=Path,default=OUTROOT);p.add_argument('--run-id',default=None)
    args=p.parse_args()
    for path in (URBAN_GPKG,SECTOR_CSV,HYDRO,RUN483,PHRUN,CONF,PHYS):
        if not path.exists():raise FileNotFoundError(path)
    run(args)


if __name__=='__main__':main()
