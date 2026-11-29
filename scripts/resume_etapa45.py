"""Reproduction driver for the completed Stage 4.5 municipal precipitation run.

Orchestrates existing project helpers. Reads archived E50/GEV products and R3
D8 output; never recalculates station exceedances, GEV fits, or D8 routing.
Each invocation creates a fresh run directory and refuses to overwrite.
"""
from __future__ import annotations
import argparse, json, math, sys
from datetime import datetime, timezone
from pathlib import Path
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.warp import reproject, Resampling
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.precipitation_hazard import normalize_common, integrate_hazard, classify_hazard, write_float_raster, compare_scenarios
from scripts.interpolation import interpolar_superficie

PERIODS=[2,5,10,25,50,100]
NODATA=-9999.0
CLASS_NAMES=["Muy bajo","Bajo","Medio","Alto","Muy alto"]

def summarize(name,a,nmunicipal):
    x=np.asarray(a)[np.isfinite(a)]
    q=np.percentile(x,[5,25,50,75,95]) if x.size else [np.nan]*5
    return {"producto":name,"celdas_validas":int(x.size),"cobertura_pct_municipal":100*x.size/nmunicipal,
        "superficie_valida_km2":x.size*.000225,"min":float(x.min()) if x.size else np.nan,
        "max":float(x.max()) if x.size else np.nan,"media":float(x.mean()) if x.size else np.nan,
        "mediana":float(q[2]),"sd":float(x.std(ddof=1)) if x.size>1 else 0,
        "p05":float(q[0]),"p25":float(q[1]),"p50":float(q[2]),"p75":float(q[3]),"p95":float(q[4])}

def save_indices(out,refpath,indices,nmunicipal):
    stats_rows=[];area_rows=[];classes={}
    with rasterio.open(refpath) as ref:
        for name,a in indices.items():
            valid=np.isfinite(a)
            write_float_raster(out/"indices_continuos"/f"{name}.tif",a,ref,valid)
            codes=classify_hazard(a);classified=np.full(a.shape,65535,dtype=np.uint16)
            classified[valid]=codes[valid];classes[name]=classified
            profile=ref.profile.copy();profile.update(count=1,dtype="uint16",nodata=65535,compress="lzw")
            with rasterio.open(out/"indices_clasificados"/f"{name}_clases.tif","w",**profile) as dst:
                dst.write(classified,1)
                dst.update_tags(classes="1:[0,.2);2:[.2,.4);3:[.4,.6);4:[.6,.8);5:[.8,1]")
            stats_rows.append(summarize(name,a,nmunicipal))
            for code,label in enumerate(CLASS_NAMES,1):
                n=int(np.count_nonzero(valid&(codes==code)))
                area_rows.append({"producto":name,"codigo_clase":code,"clase":label,"celdas":n,
                    "superficie_km2":n*.000225,"porcentaje_municipal":100*n/nmunicipal,
                    "porcentaje_superficie_valida":100*n/max(1,int(valid.sum()))})
    pd.DataFrame(stats_rows).to_csv(out/"evaluacion/estadisticas_indices_peligro.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(area_rows).to_csv(out/"evaluacion/superficie_clases_peligro.csv",index=False,encoding="utf-8-sig")
    return classes

def run(root,run_id=None):
    root=Path(root).resolve()
    run_id=run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ_resume")
    parent=root/"resultados/territorial/precipitation_hazard/villa_de_alvarez"
    r3=parent/"run_20261128T233600Z_R3"
    sus=root/"resultados/territorial/susceptibility_model/villa_de_alvarez/run_20261127T183000Z"
    efile=root/"datos_precipitacion/results/streamlit/excedencias/runs/20261029_143233/MASTER_excedencia_CONAGUA.csv"
    etif=root/"datos_precipitacion/results/streamlit/excedencias/runs/20261029_143233/excedencia_interpolada.tif"
    gfile=root/"datos_precipitacion/results/streamlit/gev/runs/20261029_102224/MASTER_GEV_CONAGUA_Bootstrap_robusto.csv"
    regional=root/"datos_territoriales/INEGI/CEM_4_0/procesados/CEM40_Colima_Jalisco_Dominio_Hidrologico_Buffer2000m_UTM13N_15m.tif"
    catch=r3/"contribucion_hidrologica/area_contribuyente_d8_villa_de_alvarez.tif"
    gpkg=root/"datos_territoriales/red_hidrografica_villa_de_alvarez.gpkg"
    for p in [r3,efile,etif,gfile,regional,catch,gpkg]:
        if not p.exists():raise FileNotFoundError(p)
    out=parent/run_id
    out.mkdir(parents=True,exist_ok=False)
    for d in ["seleccion_insumos","precipitacion_original","precipitacion_normalizada",
              "contribucion_hidrologica","indices_continuos","indices_clasificados",
              "sensibilidad","figuras","evaluacion"]:(out/d).mkdir()
    e_candidates=pd.read_csv(r3/"aptitud_excedencias_e50.csv",dtype=str,encoding="utf-8-sig").fillna("")
    aptitude=pd.read_csv(r3/"aptitud_ajustes_gev.csv",dtype=str,encoding="utf-8-sig").fillna("")
    gev_candidates=aptitude[aptitude.categoria_experimental.isin(["A","B"])]
    ids=set(gev_candidates.estacion)
    if len(e_candidates)!=28 or e_candidates.estacion.nunique()!=28:raise ValueError("Se esperaban 28 candidatas E50.")
    if len(gev_candidates)!=35 or gev_candidates.estacion.nunique()!=35:raise ValueError("Se esperaban 35 candidatas GEV A/B.")
    sources={"B":sus/"indices_continuos/IST_H2_B_T2.tif",
             "A":sus/"sensibilidad/IST_H2_A_T2.tif","C":sus/"sensibilidad/IST_H2_C_T2.tif"}
    with rasterio.open(sources["B"]) as ref:
        transform,crs,width,height,nodata=ref.transform,ref.crs,ref.width,ref.height,ref.nodata
        baseline=ref.read(1).astype(np.float32)
        mask=(ref.read_masks(1)>0)&np.isfinite(baseline)&(baseline!=nodata)
        baseline[~mask]=np.nan
        if (crs.to_epsg(),width,height,ref.res)!=(6368,2674,1552,(15.,15.)):raise ValueError("Cuadrícula H2-B-T2 incompatible.")
        alternatives={}
        for key in ["A","C"]:
            with rasterio.open(sources[key]) as ds:
                if (ds.crs,ds.transform,ds.width,ds.height)!=(crs,transform,width,height):raise ValueError(f"H2-{key}-T2 desalineado.")
                a=ds.read(1).astype(np.float32)
                valid=(ds.read_masks(1)>0)&np.isfinite(a)&(a!=ds.nodata);a[~valid]=np.nan
                alternatives[key]=a
        nmunicipal=int(mask.sum())
        gx=transform.c+(np.arange(width)+.5)*transform.a
        gy=transform.f+(np.arange(height)+.5)*transform.e
        GX,GY=np.meshgrid(gx,gy)
    # Existing E50 surface: one bilinear grid alignment; NoData retained.
    e50out=out/"precipitacion_original/E50_probabilidad_diaria_2000_2024_villa.tif"
    e50regional=out/"precipitacion_original/E50_probabilidad_diaria_2000_2024_regional_15m.tif"
    with rasterio.open(etif) as src:
        raw=src.read(1);sv=(src.read_masks(1)>0)&np.isfinite(raw)&(raw!=src.nodata)
        if not sv.any() or raw[sv].min()<0 or raw[sv].max()>1:raise ValueError("E50 fuera de [0,1].")
        warped=np.full((height,width),NODATA,np.float32)
        with rasterio.open(sources["B"]) as ref:
            reproject(rasterio.band(src,1),warped,src_transform=src.transform,src_crs=src.crs,
                src_nodata=src.nodata,dst_transform=ref.transform,dst_crs=ref.crs,dst_nodata=NODATA,
                resampling=Resampling.bilinear,init_dest_nodata=True)
            evalid=mask&np.isfinite(warped)&(warped!=NODATA)
            e50=np.full((height,width),np.nan,np.float32);e50[evalid]=warped[evalid]
            write_float_raster(e50out,e50,ref,evalid)
        with rasterio.open(regional) as ref:
            profile=ref.profile.copy();profile.update(count=1,dtype="float32",nodata=NODATA,compress="lzw")
            with rasterio.open(e50regional,"w",**profile) as dst:
                reproject(rasterio.band(src,1),rasterio.band(dst,1),src_transform=src.transform,
                    src_crs=src.crs,src_nodata=src.nodata,dst_transform=dst.transform,dst_crs=dst.crs,
                    dst_nodata=NODATA,resampling=Resampling.bilinear,init_dest_nodata=True)
                dst.update_tags(source=str(etif),threshold="P>=50 mm/24h",period="2000-2024",
                                alignment="single bilinear warp; no extrapolation")
    ecoverage=100*int(evalid.sum())/nmunicipal
    # Evaluate coverage of the archived regional E50 only where the R3 D8 mask contributes.
    contributing=covered=0;total=0.0;minimum=math.inf;maximum=-math.inf
    with rasterio.open(e50regional) as ep,rasterio.open(catch) as cp,rasterio.open(regional) as ref:
        if (ep.crs,ep.transform,ep.width,ep.height)!=(ref.crs,ref.transform,ref.width,ref.height):raise ValueError("E50 regional grid mismatch.")
        if (cp.crs,cp.transform,cp.width,cp.height)!=(ref.crs,ref.transform,ref.width,ref.height):raise ValueError("R3 D8 grid mismatch.")
        for _,window in ref.block_windows(1):
            c=cp.read(1,window=window);cm=(cp.read_masks(1,window=window)>0)&(c==1)
            contributing+=int(cm.sum());x=ep.read(1,window=window)
            v=cm&(ep.read_masks(1,window=window)>0)&np.isfinite(x)&(x!=NODATA);covered+=int(v.sum())
            if v.any():
                total+=float(x[v].sum(dtype=np.float64));minimum=min(minimum,float(x[v].min()));maximum=max(maximum,float(x[v].max()))
    upstream_coverage=100*covered/contributing if contributing else 0
    # Reuse archived station-level E50 and GEV outputs.
    em=pd.read_csv(efile,dtype=str,encoding="utf-8-sig").fillna("");em["sid"]="CONAGUA-"+em.station.astype(str).str.zfill(4)
    gev=pd.read_csv(gfile,dtype=str,encoding="utf-8-sig").fillna("");gev["sid"]="CONAGUA-"+gev.station.astype(str).str.zfill(4)
    gev=gev[gev.sid.isin(ids)].copy()
    for col in ["T_years","level_mm","latitud","longitud","n_years"]:gev[col]=pd.to_numeric(gev[col],errors="coerce")
    toxy=Transformer.from_crs(4326,6368,always_xy=True).transform
    station_rows=[];product_rows=[];records=[];tvalues={}
    for sid in sorted(ids):
        z=gev[gev.sid.eq(sid)].sort_values("T_years");q=gev_candidates[gev_candidates.estacion.eq(sid)].iloc[0]
        if z.T_years.nunique()!=6 or set(z.T_years.astype(int))!=set(PERIODS):raise ValueError(f"Faltan niveles GEV {sid}.")
        levels=np.array([float(z.loc[z.T_years.eq(t),"level_mm"].iloc[0]) for t in PERIODS])
        if not np.isfinite(levels).all() or np.any(levels<=0) or np.any(np.diff(levels)<0):raise ValueError(f"Niveles GEV no admisibles {sid}.")
        lon,lat=float(z.longitud.iloc[0]),float(z.latitud.iloc[0]);x,y=toxy(lon,lat);records.append((sid,z.nombre.iloc[0],lon,lat,x,y));tvalues[sid]=levels
        station_rows.append({"estacion":sid,"nombre":z.nombre.iloc[0],"familia":"GEV","candidato":"A/B",
            "periodo_efectivo":q.periodo_efectivo_ajuste,"maximos_anuales":q.n_maximos_anuales_validos,
            "ruta_producto":z.archivo_fuente.iloc[0],"unidad":"mm/24h adoptada; metadatos individuales ausentes"})
        product_rows.append({"familia":"R","estacion":sid,"seleccion":"A/B candidata",
            "producto":"GEV T=2,5,10,25,50,100","periodo":q.periodo_efectivo_ajuste,"unidad":"mm/24h"})
    for _,q in e_candidates.iterrows():
        station_rows.append({"estacion":q.estacion,"nombre":q.nombre,"familia":"E50","candidato":"cercana",
            "periodo_efectivo":"2000-2024","ruta_producto":q.ruta_local_consultada,"unidad":"mm/24h adoptada"})
        product_rows.append({"familia":"E","estacion":q.estacion,"seleccion":"candidata",
            "producto":"E50 P>=50","periodo":"2000-2024","unidad":"probabilidad diaria adimensional",
            "motivo":"El raster existente no embebe su lista exacta de estaciones."})
    for _,q in gev_candidates[~gev_candidates.estacion.isin(ids)].iterrows():
        product_rows.append({"familia":"R","estacion":q.estacion,"seleccion":"excluida","producto":"GEV",
                             "motivo":"CONAGUA-6019; tamaño muestral insuficiente."})
    pd.DataFrame(station_rows).to_csv(out/"seleccion_insumos/estaciones_utilizadas.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(product_rows).to_csv(out/"seleccion_insumos/productos_meteorologicos_seleccionados.csv",index=False,encoding="utf-8-sig")
    # Interpolate six existing GEV levels using project linear griddata, no extrapolation.
    points=np.array([(r[4],r[5]) for r in records]);surfaces={};cvrows=[]
    for j,T in enumerate(PERIODS):
        values=np.array([tvalues[sid][j] for sid,*_ in records]);pred=[];obs=[];outside=0
        for i in range(len(points)):
            keep=np.arange(len(points))!=i
            try:
                p=interpolar_superficie(points[keep],values[keep],np.array([[points[i,0]]]),
                                        np.array([[points[i,1]]]),method="linear").item()
                if np.isfinite(p):pred.append(float(p));obs.append(float(values[i]))
                else:outside+=1
            except Exception:outside+=1
        err=np.asarray(pred)-np.asarray(obs) if pred else np.array([])
        cvrows.append({"T_anios":T,"metodo":"linear existente; leave-one-station-out","estaciones":len(points),
            "predicciones":len(pred),"fuera_casco":outside,"MAE_mm_dia":float(np.mean(abs(err))) if err.size else np.nan,
            "RMSE_mm_dia":float(np.sqrt(np.mean(err**2))) if err.size else np.nan,
            "sesgo_mm_dia":float(np.mean(err)) if err.size else np.nan,
            "interpretacion":"validación descriptiva de superficie, no de inundación"})
        z=interpolar_superficie(points,values,GX,GY,method="linear").astype(np.float32)
        valid=mask&np.isfinite(z);surface=np.full((height,width),np.nan,np.float32);surface[valid]=z[valid]
        surfaces[T]=surface
        with rasterio.open(sources["B"]) as ref:
            write_float_raster(out/f"precipitacion_original/TR{T:03d}_mm_dia_villa.tif",surface,ref,valid)
    pd.DataFrame(cvrows).to_csv(out/"evaluacion/validacion_cruzada_interpolacion_gev.csv",index=False,encoding="utf-8-sig")
    common=np.logical_and.reduce([np.isfinite(surfaces[t]) for t in PERIODS])
    monotonic=bool(common.any() and np.all(np.diff(np.stack([surfaces[t][common] for t in PERIODS]),axis=0)>=-1e-5))
    if not monotonic:raise ValueError("Superficies GEV no monótonas.")
    e05,e95=map(float,np.percentile(e50[evalid],[5,95]));e01,e99=map(float,np.percentile(e50[evalid],[1,99]))
    rv=surfaces[100][np.isfinite(surfaces[100])];r95,r99=map(float,np.percentile(rv,[95,99]))
    if not e95>e05 or not e99>e01 or not r95>50 or not r99>50:raise ValueError("Límites de normalización inválidos.")
    en=normalize_common({"E":e50},e05,e95)["E"]
    rn=normalize_common({str(t):surfaces[t] for t in PERIODS},50,r95)
    r99n=normalize_common({"TR100":surfaces[100]},50,r99)["TR100"]
    with rasterio.open(sources["B"]) as ref:
        write_float_raster(out/"precipitacion_normalizada/E50_normalizada_q05_q95.tif",en,ref,np.isfinite(en))
        for t in PERIODS:write_float_raster(out/f"precipitacion_normalizada/R_TR{t:03d}_normalizada_q95TR100.tif",rn[str(t)],ref,np.isfinite(rn[str(t)]))
        write_float_raster(out/"sensibilidad/R_TR100_normalizada_q99.tif",r99n,ref,np.isfinite(r99n))
    indices={f"IPH_E50_{m}":integrate_hazard(baseline,en,m) for m in ["P1","P2","P3"]}
    indices.update({f"IPH_TR{t:03d}_P1":integrate_hazard(baseline,rn[str(t)],"P1") for t in PERIODS})
    indices["IPH_TR100_P2"]=integrate_hazard(baseline,rn["100"],"P2")
    indices["IPH_TR100_P3"]=integrate_hazard(baseline,rn["100"],"P3")
    indices["IPH_TR100_P1_SA"]=integrate_hazard(alternatives["A"],rn["100"],"P1")
    indices["IPH_TR100_P1_SC"]=integrate_hazard(alternatives["C"],rn["100"],"P1")
    if len(indices)!=13:raise AssertionError("Se esperaban 13 índices.")
    classes=save_indices(out,sources["B"],indices,nmunicipal)
    # Product statistics and effective coverage.
    pstats=[summarize("E50 probability",e50,nmunicipal)]
    pstats += [summarize(f"TR{t} mm/day",surfaces[t],nmunicipal) for t in PERIODS]
    pstats += [summarize("E50 normalized q05-q95",en,nmunicipal)]
    pstats += [summarize(f"R TR{t} common q95",rn[str(t)],nmunicipal) for t in PERIODS]
    pstats += [summarize("R TR100 normalized q99",r99n,nmunicipal)]
    pd.DataFrame(pstats).to_csv(out/"precipitacion_original/estadisticas_precipitacion.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([
        {"producto":"E50 municipal","celdas_municipales":nmunicipal,"celdas_validas":int(evalid.sum()),
         "cobertura_pct":ecoverage,"NoData":nmunicipal-int(evalid.sum()),"alineacion":"bilinear una vez; sin extrapolación"},
        {"producto":"E50 sobre dominio D8","celdas_contribuyentes":contributing,"celdas_validas":covered,
         "cobertura_pct":upstream_coverage,"superficie_valida_km2":covered*.000225,
         "media_p_diaria":total/covered if covered else np.nan,"min":minimum if covered else np.nan,
         "max":maximum if covered else np.nan,"uso":"resumen espacial; no evento simultáneo ni caudal"},
    ]).to_csv(out/"precipitacion_original/cobertura_meteorologica.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([
        {"familia":"E50","estaciones":28,"periodo":"2000-2024","definicion":"P>=50 mm/24h; denominador días válidos",
         "compatibilidad":"superficie existente; NoData retenido; lista exacta raster no embebida"},
        {"familia":"GEV","estaciones":35,"periodo":"efectivo por estación","definicion":"niveles archivados T=2,5,10,25,50,100",
         "compatibilidad":"A/B; interpolación lineal dentro del casco; sin extrapolación"},
    ]).to_csv(out/"seleccion_insumos/compatibilidad_temporal.csv",index=False,encoding="utf-8-sig")
    comparisons=[]
    def compare(label,name_a,array_b,kind,name_b=None):
        array_a=indices[name_a]
        class_a=classes[name_a]
        class_b=classes[name_b] if name_b else classify_hazard(array_b)
        row=compare_scenarios(array_a,array_b,class_a,class_b)
        row.update({"comparacion":label,"tipo":kind});comparisons.append(row)
    for a,b in [("IPH_E50_P1","IPH_E50_P2"),("IPH_E50_P1","IPH_E50_P3"),
                ("IPH_TR100_P1","IPH_TR100_P2"),("IPH_TR100_P1","IPH_TR100_P3")]:
        compare(f"{a} vs {b}",a,indices[b],"integracion",b)
    for t in PERIODS[:-1]:
        a=f"IPH_TR{t:03d}_P1";compare(f"{a} vs TR100",a,indices["IPH_TR100_P1"],"retorno","IPH_TR100_P1")
    for alt in ["SA","SC"]:
        a="IPH_TR100_P1";b=f"IPH_TR100_P1_{alt}";compare(f"{a} vs {b}",a,indices[b],"susceptibilidad",b)
    e99n=normalize_common({"E":e50},e01,e99)["E"];e99i=integrate_hazard(baseline,e99n,"P1")
    r99i=integrate_hazard(baseline,r99n,"P1")
    compare("E q05-q95 vs q01-q99","IPH_E50_P1",e99i,"normalizacion")
    compare("R TR100 q95 vs q99","IPH_TR100_P1",r99i,"normalizacion")
    pd.DataFrame(comparisons).to_csv(out/"evaluacion/comparacion_integraciones.csv",index=False,encoding="utf-8-sig")
    sat=[]
    def add_sat(label,array,lo,hi):
        v=np.asarray(array)[np.isfinite(array)]
        sat.append({"tipo":"distribucion_normalizacion","comparacion":label,"limite_inferior":lo,
                    "limite_superior":hi,"celdas_validas":len(v),
                    "cobertura_pct_municipal":100*len(v)/nmunicipal,
                    "saturacion_cero_pct":100*np.mean(v==0),"saturacion_uno_pct":100*np.mean(v==1)})
    add_sat("E50 q05-q95",en,e05,e95);add_sat("E50 q01-q99",e99n,e01,e99)
    for t in PERIODS:add_sat(f"R TR{t} q95 común",rn[str(t)],50,r95)
    add_sat("R TR100 q99",r99n,50,r99)
    pd.concat([pd.DataFrame(sat),pd.DataFrame(comparisons).assign(tipo="comparacion")],
              ignore_index=True,sort=False).to_csv(out/"evaluacion/sensibilidad_peligro.csv",index=False,encoding="utf-8-sig")
    # Eight consolidated figures.
    polygon=gpd.read_file(gpkg,layer="limite_municipal").to_crs("EPSG:6368")
    extent=[transform.c,transform.c+width*transform.a,transform.f+height*transform.e,transform.f]
    fig,ax=plt.subplots(figsize=(8,7));ax.imshow(np.where(evalid,e50,np.nan),extent=extent,origin="upper",cmap="YlOrRd");polygon.boundary.plot(ax=ax,color="magenta")
    for p in point_rows:ax.scatter(p[4],p[5],c="navy",s=12,marker="^")
    for _,r in em[em.sid.isin(set(e_candidates.estacion))].iterrows():
        x,y=toxy(float(r.longitud),float(r.latitud));ax.scatter(x,y,c="black",s=14)
    ax.set_title("Candidatas y cobertura E50");fig.savefig(out/"figuras/01_estaciones_cobertura.png",dpi=140);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,7));im=ax.imshow(np.where(evalid,e50,np.nan),extent=extent,origin="upper",cmap="YlOrRd");polygon.boundary.plot(ax=ax,color="black");fig.colorbar(im,ax=ax,label="p diaria P>=50 mm/24h");ax.set_title("E50 2000-2024");fig.savefig(out/"figuras/02_E50.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,8),constrained_layout=True);lo=min(np.nanmin(surfaces[t]) for t in PERIODS);hi=max(np.nanmax(surfaces[t]) for t in PERIODS)
    for ax,t in zip(axes.flat,PERIODS):
        im=ax.imshow(surfaces[t],extent=extent,origin="upper",cmap="YlOrRd",vmin=lo,vmax=hi);polygon.boundary.plot(ax=ax,color="black",linewidth=.4);ax.set_title(f"TR{t} mm/24h")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="mm/24h",shrink=.8);fig.savefig(out/"figuras/03_TR.png",dpi=140);plt.close(fig)
    with rasterio.open(catch) as ds:arr=ds.read(1,out_shape=(ds.height//8,ds.width//8),resampling=Resampling.nearest);b=ds.bounds
    fig,ax=plt.subplots(figsize=(8,8));ax.imshow(np.where(arr==1,1,np.nan),extent=[b.left,b.right,b.bottom,b.top],origin="upper",cmap="Blues");polygon.boundary.plot(ax=ax,color="magenta");ax.set_title("Área contribuyente D8 R3");fig.savefig(out/"figuras/04_D8.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    for ax,t in zip(axes.flat,PERIODS):
        im=ax.imshow(indices[f"IPH_TR{t:03d}_P1"],extent=extent,origin="upper",cmap="magma",vmin=0,vmax=1);polygon.boundary.plot(ax=ax,color="white",linewidth=.3);ax.set_title(f"IPH TR{t} P1")
    fig.colorbar(im,ax=axes.ravel().tolist(),label="índice experimental [0,1]",shrink=.8);fig.savefig(out/"figuras/05_indices_TR.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    for ax,name in zip(axes.flat,["IPH_E50_P1","IPH_E50_P2","IPH_E50_P3","IPH_TR100_P1","IPH_TR100_P2","IPH_TR100_P3"]):
        im=ax.imshow(indices[name],extent=extent,origin="upper",cmap="magma",vmin=0,vmax=1);polygon.boundary.plot(ax=ax,color="white",linewidth=.3);ax.set_title(name)
    fig.colorbar(im,ax=axes.ravel().tolist(),label="índice [0,1]",shrink=.8);fig.savefig(out/"figuras/06_integraciones.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    for ax,name in zip(axes.flat,["IPH_TR100_P1_SA","IPH_TR100_P1","IPH_TR100_P1_SC"]):
        ax.imshow(indices[name],extent=extent,origin="upper",cmap="magma",vmin=0,vmax=1);polygon.boundary.plot(ax=ax,color="white",linewidth=.3);ax.set_title(name)
    axes.flat[3].imshow(r99i,extent=extent,origin="upper",cmap="magma",vmin=0,vmax=1);polygon.boundary.plot(ax=axes.flat[3],color="white",linewidth=.3);axes.flat[3].set_title("TR100 P1 q99")
    fig.savefig(out/"figuras/07_sensibilidad.png",dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,8),constrained_layout=True)
    cmap=matplotlib.colors.ListedColormap(["#2c7bb6","#abd9e9","#ffffbf","#fdae61","#d7191c"])
    norm=matplotlib.colors.BoundaryNorm([.5,1.5,2.5,3.5,4.5,5.5],cmap.N)
    for ax,name in zip(axes.flat,["IPH_E50_P1","IPH_TR002_P1","IPH_TR010_P1","IPH_TR025_P1","IPH_TR050_P1","IPH_TR100_P1"]):
        im=ax.imshow(np.where(classes[name]==65535,np.nan,classes[name]),extent=extent,origin="upper",cmap=cmap,norm=norm);ax.set_title(name)
    cb=fig.colorbar(im,ax=axes.ravel().tolist(),ticks=[1,2,3,4,5],shrink=.82);cb.ax.set_yticklabels(CLASS_NAMES);cb.set_label("Clases experimentales IPH")
    fig.savefig(out/"figuras/08_clases.png",dpi=150);plt.close(fig)

    params={"grid":{"crs":"EPSG:6368","resolution_m":15,"width":width,"height":height,"municipal_cells":nmunicipal,"transform":list(transform)[:6]},
        "E50":{"threshold":"P>=50 mm/24h","period":"2000-2024","a_q05":e05,"b_q95":e95,"sensitivity_a_q01":e01,"b_q99":e99,"coverage_pct":ecoverage},
        "R":{"periods_years":PERIODS,"a_mm_day":50,"b_q95_TR100_mm_day":r95,"sensitivity_b_q99_TR100_mm_day":r99},
        "integration":{"P1":"S*P","P2":"sqrt(S*P)","P3":"0.5S+0.5P","reference":"P1"},
        "classes":{"1":"[0,.2)","2":"[.2,.4)","3":"[.4,.6)","4":"[.6,.8)","5":"[.8,1]"},
        "interpolation":"linear griddata existente; no extrapolación"}
    (out/"parametros_normalizacion_meteorologica.json").write_text(json.dumps(params,ensure_ascii=False,indent=2),encoding="utf-8")
    cv_summary="; ".join(f"T{r['T_anios']}: MAE {r['MAE_mm_dia']:.2f}, RMSE {r['RMSE_mm_dia']:.2f}, sesgo {r['sesgo_mm_dia']:.2f} mm/d; {r['predicciones']}/{r['estaciones']} predicciones" for r in cv_rows)
    class_table=pd.read_csv(out/"evaluacion/superficie_clases_peligro.csv")
    high=class_table[class_table.codigo_clase.isin([4,5])].groupby("producto").superficie_km2.sum()
    high_summary="; ".join(f"{name}: {high[name]:.2f} km2" for name in ["IPH_E50_P1","IPH_TR002_P1","IPH_TR005_P1","IPH_TR010_P1","IPH_TR025_P1","IPH_TR050_P1","IPH_TR100_P1","IPH_TR100_P2","IPH_TR100_P3"])
    report=(f"# Etapa 4.5 — peligro hidrometeorológico potencial\n\nEjecución {run_id}. R2/R3 y Etapa 4.4 reutilizadas; sin repetir auditorías, excedencias, GEV ni D8. "
        f"Se adopta precipitación diaria mm/24h por decisión investigadora; los metadatos individuales siguen ausentes.\n\n"
        f"E50 P>=50, 2000-2024: cobertura municipal {ecoverage:.2f}%; NoData preservado. Se usaron 28 candidatas E50 y 35 GEV A/B; 6019 excluida. "
        f"La lista exacta de estaciones del TIFF E50 no está embebida. Se generaron seis superficies lineales dentro del casco convexo; monotonía común {monotonic}. "
        f"LOOCV de las superficies nuevas: {cv_summary}.\n\n"
        f"El dominio D8 R3 se reutilizó. E50 cubre {upstream_coverage:.2f}% del dominio contribuyente ({covered:,}/{contributing:,}); "
        f"su media es espacial/descriptiva, no lluvia simultánea ni caudal. Se generaron 13 índices y 13 mapas de clases. "
        f"Son experimentales y no probabilidades de inundación; TR de precipitación no equivale a TR de inundación.\n")
    (out/"informe_etapa_4_5.md").write_text(report,encoding="utf-8")
    manifest={"run_id":run_id,"created_utc":datetime.now(timezone.utc).isoformat(),"R3":str(r3),
        "susceptibility":str(sources["B"]),"E50_surface":str(etif),"GEV_master":str(gfile),"D8_area_R3":str(catch),
        "researcher_decision":"CONAGUA directo; acumulado diario mm/24h; metadatos individuales ausentes",
        "candidate_counts":{"E50":28,"GEV_AB":35,"GEV_D_excluded":1},"E50_coverage_municipal_pct":ecoverage,
        "E50_upstream_coverage_pct":upstream_coverage,"E50_upstream_mean_p":total/covered if covered else None,
        "GEV_surfaces_monotonic_common_coverage":monotonic,"indices":list(indices),
        "products":[str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.name!="manifiesto_peligro_hidrometeorologico.json"],
        "limitations":["Lista exacta de estaciones E50 no embebida en raster.","Validación E50 heredada no disponible; no repetida.",
        "LOOCV GEV es descriptiva, no valida inundación.","15m es resolución de salida, no resolución meteorológica efectiva.",
        "Índices no son probabilidades de inundación; TR lluvia no es TR inundación.",
        "Estadística aguas arriba no representa tormenta simultánea o caudal.","NoData conservado, sin extrapolación; normalización/clases experimentales."]}
    (out/"manifiesto_peligro_hidrometeorologico.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path(r"C:\Doctorado-DCAG"))
    p.add_argument("--run-id",help="ID nuevo; el destino debe no existir.")
    a=p.parse_args()
    print(run(a.root,a.run_id))

if __name__=="__main__":
    main()


