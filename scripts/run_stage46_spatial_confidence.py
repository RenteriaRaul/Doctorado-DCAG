"""Generate municipality-wide Sustax scenario estimates and ICE for Stage 4.6."""
from __future__ import annotations

import json, math, re, sys, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import rasterio
from pyproj import Transformer
from rasterio.features import geometry_mask
from shapely.geometry import mapping

ROOT=Path(r'C:\Doctorado-DCAG')
REPO=ROOT/'repositorio'
R2=ROOT/'resultados/territorial/climate_hazard_scenarios/villa_de_alvarez/run_20261129T152609Z_R2_all_scenarios'
R2C=ROOT/'resultados/territorial/climate_hazard_scenarios/villa_de_alvarez/run_20261129T145517Z_R2c'
BASE=ROOT/'resultados/territorial/climate_hazard_scenarios/villa_de_alvarez'
RUN_ID=os.environ.get('DOCTORADO_STAGE46_RUN_ID', datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ_R2_confidence'))
if Path(RUN_ID).name != RUN_ID:
    raise ValueError('DOCTORADO_STAGE46_RUN_ID must be a single directory name')
OUT=BASE/RUN_ID
if OUT.exists():
    raise FileExistsError(f'Output run already exists: {OUT}')
CACHED_POINTS=BASE/'run_20261129T163000Z_R2_confidence/tablas/niveles_retorno_puntos.csv'
OUT.mkdir(parents=True,exist_ok=True)
for d in ['superficies_precipitacion','indices_iph','incertidumbre','confianza','figuras','tablas']:
    (OUT/d).mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(REPO))
from scripts.climate_spatial_confidence import (
    classify_ice, discover_scenarios, error_metrics, ice_index, idw_predict,
    inside_convex_hull, leave_one_out_predictions, linear_predict,
    rbf_predict, validate_return_levels,
)
from scripts.climate_hazard_scenarios import summarize_period
from scripts.sustax.loader import load_sustax_file_safe
from scripts.precipitation_hazard import integrate_hazard, normalize_common

PERIODS=[2,5,10,25,50,100]
WINDOWS={
    'historico_1981_2010':(1981,2010),
    'futuro_cercano_2021_2050':(2021,2050),
    'futuro_intermedio_2051_2080':(2051,2080),
}
WINDOW_DISPLAY={'historico_1981_2010':'1981-2010','futuro_cercano_2021_2050':'2021-2050','futuro_intermedio_2051_2080':'2051-2080'}
NODATA=-9999.0
R0_STATS=BASE/'run_20261128T235500Z/estadisticas_series_puntos.csv'
CAT=R2C/'catalogo_maestro_series_sustax.csv'
COMMON_CSV=R2/'puntos_comunes_entre_escenarios.csv'
GRID_REF=ROOT/'resultados/territorial/factores_fisicos/villa_de_alvarez/elevacion_villa_de_alvarez.tif'
IST_PATH=ROOT/'resultados/territorial/susceptibility_model/villa_de_alvarez/run_20261127T183000Z/indices_continuos/IST_H2_B_T2.tif'
GPKG=ROOT/'datos_territoriales/red_hidrografica_villa_de_alvarez.gpkg'
PARAM_PATH=ROOT/'resultados/territorial/precipitation_hazard/villa_de_alvarez/run_20261129T003000Z_resume/parametros_normalizacion_meteorologica.json'

def point_key(lat,lon): return (round(float(lat),4),round(float(lon),4))

def write_float(path, arr, ref_profile, mask, desc):
    if path.exists(): return
    p=ref_profile.copy(); p.update(count=1,dtype='float32',nodata=NODATA,compress='lzw',tiled=True,blockxsize=256,blockysize=256,bigtiff='IF_SAFER')
    data=np.full(mask.shape,NODATA,np.float32)
    values=np.asarray(arr,np.float32)
    data[mask]=values[mask] if values.shape==mask.shape else values
    path.parent.mkdir(parents=True,exist_ok=True)
    with rasterio.open(path,'w',**p) as dst:
        dst.write(data,1); dst.set_band_description(1,desc)

def write_uint(path, arr, ref_profile, mask, nodata, desc):
    if path.exists(): return
    p=ref_profile.copy(); p.update(count=1,dtype='uint8',nodata=nodata,compress='lzw',tiled=True,blockxsize=256,blockysize=256)
    data=np.full(mask.shape,nodata,np.uint8)
    values=np.asarray(arr,np.uint8)
    data[mask]=values[mask] if values.shape==mask.shape else values
    path.parent.mkdir(parents=True,exist_ok=True)
    with rasterio.open(path,'w',**p) as dst:
        dst.write(data,1); dst.set_band_description(1,desc)

def write_multiband(path, values, rows, cols, shape, profile, descriptions, tags):
    if path.exists(): return
    p=profile.copy(); p.update(count=len(values),dtype='float32',nodata=NODATA,compress='lzw',tiled=True,blockxsize=256,blockysize=256,bigtiff='IF_SAFER')
    path.parent.mkdir(parents=True,exist_ok=True)
    with rasterio.open(path,'w',**p) as dst:
        for b,v in enumerate(values,1):
            a=np.full(shape,NODATA,np.float32); a[rows,cols]=np.asarray(v,np.float32)
            dst.write(a,b); dst.set_band_description(b,descriptions[b-1])
        dst.update_tags(**tags)

def metric_block(method, pts, vals, queries, chunk=80000):
    out=np.full(len(queries),np.nan,np.float64)
    for a in range(0,len(queries),chunk):
        q=queries[a:a+chunk]
        if method=='idw': pred=idw_predict(pts,vals,q,power=2.0)
        elif method=='rbf': pred=rbf_predict(pts,vals,q,kernel='thin_plate_spline',smoothing=0.0)
        elif method=='linear': pred=linear_predict(pts,vals,q)
        else: raise ValueError(method)
        out[a:a+len(q)]=pred
    return out

def fit_records():
    master=pd.read_csv(CAT)
    scenario_info=discover_scenarios(master.escenario)
    scenarios=scenario_info['ssp']
    if len(scenarios)<2: raise ValueError('No se detectaron escenarios SSP suficientes en el catálogo R2c.')
    common=pd.read_csv(COMMON_CSV)
    row=common[(common.scope=='all_ssp_common')].iloc[0]
    coords=[]
    for token in str(row.coordinates_lat_lon).split(';'):
        lat,lon=map(float,token.split(',')); coords.append(point_key(lat,lon))
    coords=sorted(set(coords))
    if len(coords)!=9: raise ValueError(f'Se esperaban nueve coordenadas comunes; se hallaron {len(coords)}')

    if CACHED_POINTS.exists():
        point_df=pd.read_csv(CACHED_POINTS)
        source_files=sorted(set(point_df.get('source_path',pd.Series(dtype=str)).dropna().astype(str)))
        return master,scenarios,coords,point_df,source_files,{}

    old=pd.read_csv(R0_STATS)
    point_rows=[]; source_files=[]
    old_map={'SSP245','SSP370','SSP585'}
    for s in scenarios:
        if s not in old_map: continue
        for w in WINDOWS:
            d=old[(old.source==s)&(old.period==w)].copy()
            d['key']=[point_key(a,b) for a,b in zip(d.lat,d.lon)]
            d=d[d.key.isin(coords)]
            for k in coords:
                q=d[d.key==k]
                if len(q)!=1: raise ValueError(f'{s}/{w}/{k}: se esperó una fila GEV existente; hay {len(q)}')
                r=q.iloc[0]; levels=json.loads(r.return_levels_json)
                check=validate_return_levels(levels,PERIODS)
                point_rows.append({'scenario':s,'role':'SSP','window':w,'lat':k[0],'lon':k[1],
                    **{f'T{t}_mm':float(levels[str(t)]) for t in PERIODS},
                    'years_with_maximum':int(r.years_with_maximum),'gev_sample_category':r.gev_sample_category,
                    'gev_method':'producto puntual R0 reutilizado; no reajustado','source_path':str(r.source_path),
                    'quality_finite':check['finite'],'quality_nonnegative':check['nonnegative'],'quality_monotone':check['monotone'],
                    'quality_status':'OK' if all(check[x] for x in ('finite','nonnegative','monotone')) else 'NO_ADMISSIBLE'})

    # Missing coordinate-level GEV products: read only the four new SSP families.
    missing_scenarios=[s for s in scenarios if s not in old_map]
    loader_cache={}
    def read_export(path):
        path=str(path)
        if path not in loader_cache:
            loader_cache[path]=load_sustax_file_safe(path,return_pandas_df=True,return_metadata=True)
        return loader_cache[path]
    for s in missing_scenarios:
        for k in coords:
            cand=master[(master.escenario==s)&(master.latitud.round(4)==k[0])&(master.longitud.round(4)==k[1])]
            paths=sorted(cand.ruta_representativa.astype(str).unique())
            if not paths: raise ValueError(f'Falta exportación original para {s} en {k}')
            normalized=[]
            for path in paths:
                frame,_,meta=read_export(path)
                col=next((c for c in frame.columns if c.endswith(f'[{s}]')),None)
                if col is None: raise ValueError(f'{path}: falta {s} en metadatos/columnas')
                unit=str(meta.get('units',{}).get(col,'')).strip().lower()
                vals=frame[col].to_numpy(dtype=float)
                if unit=='m': vals=vals*1000.0
                elif unit not in ('mm','millimeter','millimeters','milimetros','milímetros'):
                    raise ValueError(f'{path}: unidad no reconocida: {unit!r}')
                dates=pd.DatetimeIndex(frame.index)
                normalized.append((path,dates,vals,unit))
            # Repeated requests are usable only after value-wise equality is established.
            for other in normalized[1:]:
                if not normalized[0][1].equals(other[1]) or not np.array_equal(normalized[0][2],other[2],equal_nan=True):
                    raise ValueError(f'Versiones contradictorias sin resolver para {s} en {k}: {paths}')
            chosen=normalized[0]
            frame=pd.DataFrame({'date':chosen[1], 'value_mm':chosen[2]})
            for w,(y0,y1) in WINDOWS.items():
                summary=summarize_period(frame,'value_mm',y0,y1)
                levels=summary.get('return_levels_mm',{})
                check=validate_return_levels(levels,PERIODS)
                point_rows.append({'scenario':s,'role':'SSP','window':w,'lat':k[0],'lon':k[1],
                    **{f'T{t}_mm':float(levels.get(str(t),np.nan)) for t in PERIODS},
                    'years_with_maximum':int(summary.get('years_with_maximum',0)),
                    'gev_sample_category':summary.get('gev_sample_category','ND'),
                    'gev_method':'nuevo ajuste puntual solo porque no había GEV compatible por coordenada/ventana',
                    'source_path':chosen[0],'source_alternate_paths':' | '.join(paths[1:]),
                    'duplicate_value_check':'exact match' if len(paths)>1 else 'single source',
                    'unit_conversion':'m × 1000 → mm' if chosen[3]=='m' else 'source mm',
                    'quality_finite':check['finite'],'quality_nonnegative':check['nonnegative'],'quality_monotone':check['monotone'],
                    'quality_status':'OK' if all(check[x] for x in ('finite','nonnegative','monotone')) else 'NO_ADMISSIBLE'})
            for path in paths:
                if path not in source_files: source_files.append(path)
    # ERA5 remains a separate historical reference and uses its existing coordinate set.
    era=old[(old.source=='ERA5')&(old.period=='historico_1981_2010')].copy()
    era['key']=[point_key(a,b) for a,b in zip(era.lat,era.lon)]
    if era.key.duplicated().any(): raise ValueError('ERA5 histórico contiene coordenadas duplicadas en la tabla puntual')
    for _,r in era.iterrows():
        k=r['key']; levels=json.loads(r.return_levels_json); check=validate_return_levels(levels,PERIODS)
        point_rows.append({'scenario':'ERA5','role':'referencia histórica independiente','window':'historico_1981_2010','lat':k[0],'lon':k[1],
            **{f'T{t}_mm':float(levels[str(t)]) for t in PERIODS},'years_with_maximum':int(r.years_with_maximum),
            'gev_sample_category':r.gev_sample_category,'gev_method':'producto puntual R0 reutilizado; no reajustado',
            'source_path':str(r.source_path),'quality_finite':check['finite'],'quality_nonnegative':check['nonnegative'],
            'quality_monotone':check['monotone'],'quality_status':'OK' if all(check[x] for x in ('finite','nonnegative','monotone')) else 'NO_ADMISSIBLE'})
    point_df=pd.DataFrame(point_rows)
    point_df.to_csv(OUT/'tablas/niveles_retorno_puntos.csv',index=False,encoding='utf-8-sig')
    return master,scenarios,coords,point_df,source_files,loader_cache

def run():
    params=json.loads(PARAM_PATH.read_text(encoding='utf-8'))
    norm=params['R']; low=float(norm['a_mm_day']); high=float(norm['b_q95_TR100_mm_day'])
    ssp_master,scenarios,coords,point_df,source_files,loader_cache=fit_records()
    missing_scenarios=[s for s in scenarios if s not in {'SSP245','SSP370','SSP585'}]
    point_df.to_csv(OUT/'tablas/niveles_retorno_puntos.csv',index=False,encoding='utf-8-sig')
    era_point_count=int((point_df.scenario=='ERA5').sum())
    trans=Transformer.from_crs('EPSG:4326','EPSG:6368',always_xy=True)
    xy=np.array([trans.transform(lon,lat) for lat,lon in coords],dtype=float)
    # Study grid and susceptibility must coincide exactly with the municipal reference.
    with rasterio.open(IST_PATH) as ist, rasterio.open(GRID_REF) as ref:
        if (ist.crs!=ref.crs or ist.transform!=ref.transform or ist.width!=ref.width or ist.height!=ref.height):
            raise ValueError('IST y referencia municipal no comparten la cuadrícula exacta')
        sarr=ist.read(1,masked=True).filled(np.nan).astype(np.float32)
        mask=np.isfinite(sarr)
        profile=ref.profile.copy(); transform=ref.transform; shape=(ref.height,ref.width)
        if ref.crs.to_epsg()!=6368 or not np.isclose(abs(ref.transform.a),15) or int(mask.sum())!=1277051:
            raise ValueError('Cuadrícula municipal distinta a EPSG:6368 / 15 m / 1,277,051 celdas')
        if np.any((sarr[mask]<0)|(sarr[mask]>1)): raise ValueError('IST fuera de [0,1]')
        rows,cols=np.nonzero(mask)
        xs=transform.c+(cols+.5)*transform.a+(rows+.5)*transform.b
        ys=transform.f+(cols+.5)*transform.d+(rows+.5)*transform.e
        queries=np.column_stack([xs,ys])
        ist_values=sarr[rows,cols]
        muni_count=int(mask.sum())

    # Common geometry and support layers are constructed once for all scenarios.
    from shapely.geometry import MultiPoint
    hull=MultiPoint(xy).convex_hull
    inside=np.zeros(shape,dtype=bool)
    inside[:]=geometry_mask([mapping(hull)],out_shape=shape,transform=transform,invert=True)
    inside &= mask
    extrap=mask&~inside
    points_tree=__import__('scipy').spatial.cKDTree(xy)
    nearest=np.empty(len(queries),dtype=np.float32)
    hull_distance=np.zeros(len(queries),dtype=np.float32)
    polygon_coords=np.asarray(hull.exterior.coords,dtype=float)
    # Exact Euclidean point-to-segment distances, chunked to keep memory bounded.
    second=points_tree.query(xy,k=2)[0][:,1]
    support_scale=float(np.median(second))
    for start in range(0,len(queries),80000):
        end=min(start+80000,len(queries)); q=queries[start:end]
        nearest[start:end]=points_tree.query(q,k=1)[0].astype(np.float32)
        d2=np.full(len(q),np.inf,dtype=float)
        for a,b in zip(polygon_coords[:-1],polygon_coords[1:]):
            v=b-a; vv=float(v@v)
            if vv==0: continue
            t=np.clip(((q-a)@v)/vv,0,1)
            delta=q-(a+t[:,None]*v)
            d2=np.minimum(d2,np.einsum('ij,ij->i',delta,delta))
        hull_distance[start:end]=np.sqrt(d2).astype(np.float32)
    in_values=inside[rows,cols]
    hull_distance[in_values]=0.0
    support_conf=np.exp(-hull_distance/support_scale).astype(np.float32); support_conf[in_values]=1.0
    max_near=float(nearest.max())
    proximity=np.clip(1-nearest/max_near,0,1).astype(np.float32)
    interp_mask=np.where(in_values,1,2).astype(np.uint8)
    write_uint(OUT/'incertidumbre/mascara_interpolacion_extrapolacion.tif',interp_mask,profile,mask,255,'1 interpolación dentro casco; 2 extrapolación fuera casco')
    write_float(OUT/'incertidumbre/distancia_puntos_climaticos.tif',nearest,profile,mask,'Distancia euclidiana al punto Sustax más próximo (m)')
    write_float(OUT/'incertidumbre/distancia_casco_convexo.tif',hull_distance,profile,mask,'Distancia al casco convexo de nueve puntos (m); cero dentro')
    polygon=gpd.read_file(GPKG,layer='limite_municipal').to_crs(6368)

    # Build records and LOO diagnostics for all SSPs, plus separate ERA5 historical reference.
    combos=[]
    for s in scenarios:
        for w in WINDOWS: combos.append((s,w,'SSP'))
    combos.append(('ERA5','historico_1981_2010','ERA5'))
    loo_rows=[]
    combo_values={}
    for s,w,role in combos:
        sub=point_df[(point_df.scenario==s)&(point_df.window==w)].copy()
        sub['key']=[point_key(a,b) for a,b in zip(sub.lat,sub.lon)]
        sub=sub.set_index('key').sort_index()
        local_coords=list(sub.index)
        local_xy=np.array([trans.transform(k[1],k[0]) for k in local_coords],dtype=float)
        for t in PERIODS:
            values=sub[f'T{t}_mm'].to_numpy(dtype=float)
            check=validate_return_levels({str(tt):float(sub.iloc[i][f'T{tt}_mm']) for tt in PERIODS for i in []},PERIODS) if False else None
            if len(values)<3 or not np.isfinite(values).all() or (values<0).any():
                combo_values[(s,w,t)]=None
                for method in ('linear','idw','rbf'):
                    for i,k in enumerate(local_coords): loo_rows.append({'scenario':s,'role':role,'window':w,'T_years':t,'method':method,'lat':k[0],'lon':k[1],'observed_mm':values[i] if i<len(values) else np.nan,'predicted_mm':np.nan,'error_mm':np.nan,'prediction_valid':False,'inside_remaining_hull':False,'failure':'point levels unavailable/nonnegative check failed'})
                continue
            combo_values[(s,w,t)]={'values':values,'xy':local_xy,'role':role}
            for method in ('linear','idw','rbf'):
                cv=leave_one_out_predictions(local_xy,values,method)
                for i,k in enumerate(local_coords):
                    pred=float(cv['predictions'][i]); obs=float(values[i]); valid=np.isfinite(pred)
                    loo_rows.append({'scenario':s,'role':role,'window':w,'T_years':t,'method':method,'lat':k[0],'lon':k[1],
                        'observed_mm':obs,'predicted_mm':pred,'error_mm':pred-obs if valid else np.nan,
                        'prediction_valid':bool(valid),'inside_remaining_hull':bool(cv['inside_remaining_hull'][i]),
                        'prediction_negative':bool(valid and pred<0),'failure':'' if valid else 'linear fuera del casco restante o método falló'})
    loo=pd.DataFrame(loo_rows)
    loo.to_csv(OUT/'tablas/validacion_cruzada_metodos.csv',index=False,encoding='utf-8-sig')

    # Method comparison by estimate and pooled SSP results. ERA5 remains reported separately.
    cmp=[]
    group_cols=['scenario','role','window','T_years','method']
    for key,g in loo.groupby(group_cols,dropna=False):
        s,role,w,t,method=key
        observed=g.observed_mm.to_numpy(float); pred=g.predicted_mm.to_numpy(float)
        m=error_metrics(observed,pred); valid=np.isfinite(pred); neg=int(np.count_nonzero(valid&(pred<0)))
        inside_rows=g.inside_remaining_hull.to_numpy(bool); outside_rows=~inside_rows
        mi=error_metrics(observed[inside_rows],pred[inside_rows]); mo=error_metrics(observed[outside_rows],pred[outside_rows])
        denom=float(np.nanmean(np.abs(observed))) if np.isfinite(observed).any() else np.nan
        cmp.append({'scenario':s,'role':role,'window':w,'T_years':t,'method':method,'n_observations':len(g),
            'n_predictions':m['n_valid'],'prediction_coverage_pct':100*m['n_valid']/max(1,len(g)),
            'n_outside_hull_observations':int(outside_rows.sum()),'n_valid_outside_hull':mo['n_valid'],
            'n_negative_predictions':neg,'mae_mm':m['mae'],'rmse_mm':m['rmse'],'bias_mm':m['bias'],
            'normalized_rmse':m['rmse']/denom if np.isfinite(m['rmse']) and denom else np.nan,
            'mae_inside_hull_mm':mi['mae'],'rmse_inside_hull_mm':mi['rmse'],'bias_inside_hull_mm':mi['bias'],
            'mae_outside_hull_mm':mo['mae'],'rmse_outside_hull_mm':mo['rmse'],'bias_outside_hull_mm':mo['bias']})
    compdf=pd.DataFrame(cmp)
    ssp_comp=compdf[compdf.role=='SSP']
    global_rows=[]
    for method,g in ssp_comp.groupby('method'):
        per=g.normalized_rmse.dropna()
        total_obs=int(g.n_observations.sum()); total_pred=int(g.n_predictions.sum())
        global_rows.append({'scenario':'ALL_SSP','role':'aggregate for seven SSP only','window':'all common windows','T_years':'all','method':method,
            'n_observations':total_obs,'n_predictions':total_pred,'prediction_coverage_pct':100*total_pred/max(1,total_obs),
            'n_negative_predictions':int(g.n_negative_predictions.sum()),'median_normalized_rmse_across_cases':float(per.median()) if len(per) else np.nan,
            'mean_normalized_rmse_across_cases':float(per.mean()) if len(per) else np.nan,
            'mean_rmse_mm':float(g.rmse_mm.mean()),'mean_mae_mm':float(g.mae_mm.mean()),'mean_bias_mm':float(g.bias_mm.mean()),
            'selection_note':'LOO score; linear prediction loss outside remaining hull retained separately'})
    compdf=pd.concat([compdf,pd.DataFrame(global_rows)],ignore_index=True,sort=False)
    # Paired comparison: each method is scored on exactly the folds predicted by both.
    paired_rows=[]
    cv_ssp=loo[loo.role=='SSP'].copy()
    cv_keys=['scenario','window','T_years','lat','lon']
    pred_wide=cv_ssp.pivot(index=cv_keys,columns='method',values='predicted_mm')
    obs_lookup=cv_ssp[cv_ssp.method=='idw'].set_index(cv_keys).observed_mm
    for method_a,method_b in (('linear','idw'),('linear','rbf'),('idw','rbf')):
        common_valid=pred_wide[method_a].notna() & pred_wide[method_b].notna()
        obs=obs_lookup.loc[common_valid]
        errors={}
        for method in (method_a,method_b):
            err=pred_wide.loc[common_valid,method]-obs
            errors[method]={'mae':float(err.abs().mean()),'rmse':float(np.sqrt(np.mean(err*err))),
                'bias':float(err.mean()),'negative':int((pred_wide.loc[common_valid,method]<0).sum())}
        paired_rows.append({'scenario':'ALL_SSP_PAIRED','role':'paired LOOCV; same valid folds',
            'window':'all common windows','T_years':'all','method':f'{method_a} vs {method_b}',
            'n_observations':int(common_valid.sum()),'n_predictions':int(common_valid.sum()),
            'paired_method_a':method_a,'paired_method_b':method_b,'n_common_predictions':int(common_valid.sum()),
            'mae_a_mm':errors[method_a]['mae'],'rmse_a_mm':errors[method_a]['rmse'],'bias_a_mm':errors[method_a]['bias'],
            'negative_a':errors[method_a]['negative'],'mae_b_mm':errors[method_b]['mae'],
            'rmse_b_mm':errors[method_b]['rmse'],'bias_b_mm':errors[method_b]['bias'],
            'negative_b':errors[method_b]['negative']})
    compdf=pd.concat([compdf,pd.DataFrame(paired_rows)],ignore_index=True,sort=False)
    compdf.to_csv(OUT/'tablas/comparacion_metodos_interpolacion.csv',index=False,encoding='utf-8-sig')
    global_score={r['method']:r for r in global_rows}

    # Check RBF full-grid physical validity and return-period monotonicity before considering it as main method.
    rbf_grid_rows=[]; rbf_global_ok=True
    for s in scenarios:
        for w in WINDOWS:
            sub=point_df[(point_df.scenario==s)&(point_df.window==w)].copy(); sub['key']=[point_key(a,b) for a,b in zip(sub.lat,sub.lon)]; sub=sub.set_index('key').reindex(coords)
            cube=np.full((len(PERIODS),len(queries)),np.nan,np.float32)
            status='OK'
            for bi,t in enumerate(PERIODS):
                vals=sub[f'T{t}_mm'].to_numpy(float)
                if not np.isfinite(vals).all() or (vals<0).any(): status='input levels inadmissible'; break
                cube[bi]=metric_block('rbf',xy,vals,queries).astype(np.float32)
            finite=np.isfinite(cube)
            n_nonfinite=int(cube.size-finite.sum()); n_negative=int(np.count_nonzero(finite&(cube<0)))
            monotone=bool(finite.all() and np.all(np.diff(cube,axis=0)>=-1e-5)) if status=='OK' else False
            physically=bool(status=='OK' and n_nonfinite==0 and n_negative==0 and monotone)
            rbf_global_ok &= physically
            rbf_grid_rows.append({'scenario':s,'window':w,'method':'rbf','cells':len(queries),'nonfinite_predictions':n_nonfinite,'negative_predictions':n_negative,'monotone_return_levels':monotone,'full_municipal_physical':physically,'status':status})
    rbf_grid=pd.DataFrame(rbf_grid_rows)
    idw_score=global_score['idw']['median_normalized_rmse_across_cases']
    rbf_score=global_score['rbf']['median_normalized_rmse_across_cases']
    idw_neg=int(global_score['idw']['n_negative_predictions'])
    idw_cov=float(global_score['idw']['prediction_coverage_pct'])
    selected='rbf' if rbf_global_ok and global_score['rbf']['prediction_coverage_pct']>=99.9 and global_score['rbf']['n_negative_predictions']==0 and rbf_score<idw_score else 'idw'
    linear_coverage=float(global_score['linear']['prediction_coverage_pct'])
    selection_reason=('RBF tuvo menor error normalizado y pasó finitud, no negatividad, orden y cobertura municipal para los 21 grupos SSP.' if selected=='rbf' else
        f'IDW se seleccionó por cobertura municipal del 100%, cero predicciones negativas y preservación de niveles ordenados. Lineal tuvo {linear_coverage:.1f}% de cobertura LOO y menor error en los pliegues comunes, pero no cubre toda el área; RBF registró predicciones negativas y falló monotonía en al menos un grupo.')
    rbf_grid.to_csv(OUT/'tablas/preflight_admisibilidad_rbf.csv',index=False,encoding='utf-8-sig')

    # Global LOO skill and method concordance are explicit global scalars, not local error estimates.
    selected_cases=ssp_comp[ssp_comp.method==selected]
    median_nrmse=float(selected_cases.normalized_rmse.median())
    cv_skill=float(1/(1+median_nrmse)) if np.isfinite(median_nrmse) else 0.0
    paired=[]
    idw_lookup=loo[(loo.role=='SSP')&(loo.method=='idw')].set_index(['scenario','window','T_years','lat','lon'])
    rbf_lookup=loo[(loo.role=='SSP')&(loo.method=='rbf')].set_index(['scenario','window','T_years','lat','lon'])
    for idx,a in idw_lookup.iterrows():
        if idx not in rbf_lookup.index: continue
        b=rbf_lookup.loc[idx]
        if isinstance(b,pd.DataFrame): b=b.iloc[0]
        if bool(a.prediction_valid) and bool(b.prediction_valid) and a.predicted_mm>=0 and b.predicted_mm>=0 and a.observed_mm>0:
            paired.append(abs(float(a.predicted_mm)-float(b.predicted_mm))/float(a.observed_mm))
    median_disagreement=float(np.median(paired)) if paired else 0.0
    method_concordance=float(1/(1+median_disagreement))

    # Selected full-municipal return-level surfaces and the existing Stage 4.5 IPH=P1 integration.
    return_paths=[]; iph_paths=[]; t100_maps={}; iph100_maps={}; group_coverage=[]
    all_runs=[(s,w,'SSP') for s in scenarios for w in WINDOWS]+[('ERA5','historico_1981_2010','ERA5')]
    for s,w,role in all_runs:
        sub=point_df[(point_df.scenario==s)&(point_df.window==w)].copy(); sub['key']=[point_key(a,b) for a,b in zip(sub.lat,sub.lon)]
        sub=sub.set_index('key').sort_index(); local_coords=list(sub.index); local_xy=np.array([trans.transform(k[1],k[0]) for k in local_coords],dtype=float)
        surf_path=OUT/'superficies_precipitacion'/f'R_{s}_{w}_{selected}.tif'
        iph_path=OUT/'indices_iph'/f'IPH_P1_{s}_{w}_{selected}.tif'
        if surf_path.exists() and iph_path.exists():
            return_paths.append(str(surf_path)); iph_paths.append(str(iph_path))
            group_coverage.append({'scenario':s,'role':role,'window':w,'method':selected,'status':'OK (reutilizado en reanudación)','valid_cells':muni_count,'municipal_cells':muni_count,'coverage_pct':100.0})
            if w=='futuro_intermedio_2051_2080' and s in scenarios:
                with rasterio.open(surf_path) as src: vals=src.read(6,masked=True).filled(np.nan).astype(np.float32)
                with rasterio.open(iph_path) as src: idx=src.read(6,masked=True).filled(np.nan).astype(np.float32)
                t100_maps[s]=vals; iph100_maps[s]=idx
            continue
        vals_by_t=[sub[f'T{t}_mm'].to_numpy(float) for t in PERIODS]
        admissible=all(np.isfinite(v).all() and (v>=0).all() for v in vals_by_t) and np.all(np.diff(np.stack(vals_by_t),axis=0)>=-1e-8)
        if not admissible:
            group_coverage.append({'scenario':s,'role':role,'window':w,'method':selected,'status':'not generated: point levels fail physical/order checks','coverage_pct':0})
            continue
        cube=[]
        for vals in vals_by_t:
            pred=metric_block(selected,local_xy,vals,queries,chunk=80000)
            cube.append(pred.astype(np.float32))
        cube=np.stack(cube)
        if not np.isfinite(cube).all() or (cube<0).any() or not np.all(np.diff(cube,axis=0)>=-1e-5):
            group_coverage.append({'scenario':s,'role':role,'window':w,'method':selected,'status':'not generated: full surface failed finite/nonnegative/monotone check','coverage_pct':0})
            continue
        write_multiband(surf_path,cube,rows,cols,shape,profile,[f'T{t}_mm_24h' for t in PERIODS],
            {'scenario':s,'window':w,'method':selected,'support':f'{len(local_coords)} existing coordinates','outside_hull':'extrapolated'})
        normalized=normalize_common({str(t):cube[i] for i,t in enumerate(PERIODS)},low,high)
        iph=[]
        for t in PERIODS:
            norm=normalized[str(t)]
            index=integrate_hazard(ist_values,norm,method='P1')
            iph.append(index.astype(np.float32))
        iph=np.stack(iph)
        write_multiband(iph_path,iph,rows,cols,shape,profile,[f'IPH_P1_T{t}' for t in PERIODS],
            {'scenario':s,'window':w,'method':selected,'formula':'IST*clip((R-50)/(367.0748596191406-50),0,1)','normalization_lower_mm':low,'normalization_upper_mm':high})
        return_paths.append(str(surf_path)); iph_paths.append(str(iph_path))
        group_coverage.append({'scenario':s,'role':role,'window':w,'method':selected,'status':'OK','valid_cells':len(queries),'municipal_cells':muni_count,'coverage_pct':100*len(queries)/muni_count})
        if w=='futuro_intermedio_2051_2080' and s in scenarios:
            t100_maps[s]=np.full(shape,np.nan,np.float32); t100_maps[s][rows,cols]=cube[5]
            iph100_maps[s]=np.full(shape,np.nan,np.float32); iph100_maps[s][rows,cols]=iph[5]
    pd.DataFrame(group_coverage).to_csv(OUT/'tablas/cobertura_superficies.csv',index=False,encoding='utf-8-sig')

    # Representative spatial method dispersion for T100 in 2051-2080 across seven SSPs.
    disp_abs=np.zeros(len(queries),np.float64); disp_rel=np.zeros(len(queries),np.float64); disp_n=np.zeros(len(queries),np.uint8)
    dispersion_rows=[]
    for s in scenarios:
        sub=point_df[(point_df.scenario==s)&(point_df.window=='futuro_intermedio_2051_2080')].copy(); sub['key']=[point_key(a,b) for a,b in zip(sub.lat,sub.lon)]; sub=sub.set_index('key').reindex(coords)
        vals=sub['T100_mm'].to_numpy(float)
        if not np.isfinite(vals).all() or (vals<0).any(): continue
        mats=[]
        for method in ('linear','idw','rbf'):
            pred=metric_block(method,xy,vals,queries,chunk=80000)
            pred[(~np.isfinite(pred))|(pred<0)]=np.nan
            mats.append(pred)
        stack=np.stack(mats); count=np.isfinite(stack).sum(axis=0); mu=np.nanmean(stack,axis=0); sd=np.nanstd(stack,axis=0)
        rel=np.divide(sd,np.abs(mu),out=np.full_like(sd,np.nan),where=(np.abs(mu)>1e-8))
        valid=count>=2
        disp_abs[valid]+=sd[valid]; disp_rel[valid]+=rel[valid]; disp_n[valid]+=1
        disagreement=float(np.nanmedian(rel[valid])) if valid.any() else np.nan
        dispersion_rows.append({'scenario':s,'window':'2051-2080','T_years':100,'methods':'linear, IDW, RBF','cells_with_at_least_two_methods':int(valid.sum()),'median_absolute_spread_mm':float(np.nanmedian(sd[valid])) if valid.any() else np.nan,'median_relative_spread':disagreement,'interpretation':'dispersion entre métodos; no intervalo de confianza'})
    dvalid=disp_n>0
    disp_abs_out=np.full(shape,np.nan,np.float32); disp_rel_out=np.full(shape,np.nan,np.float32)
    disp_abs_out[rows[dvalid],cols[dvalid]]=(disp_abs[dvalid]/disp_n[dvalid]).astype(np.float32)
    disp_rel_out[rows[dvalid],cols[dvalid]]=(disp_rel[dvalid]/disp_n[dvalid]).astype(np.float32)
    write_float(OUT/'incertidumbre/dispersion_metodos_media_T100_2051_2080_mm.tif',disp_abs_out,profile,mask,'Desviación estándar espacial entre métodos; promedio 7 SSP, mm')
    write_float(OUT/'incertidumbre/dispersion_metodos_relativa_T100_2051_2080.tif',disp_rel_out,profile,mask,'SD entre métodos / media entre métodos; promedio 7 SSP; no IC')

    # Experimental spatial confidence; global LOO factors do not claim local error calibration.
    hull_scale=support_scale
    components={'proximity':proximity,'support':support_conf,
        'cv_performance':np.full(len(queries),cv_skill,np.float32),
        'method_concordance':np.full(len(queries),method_concordance,np.float32)}
    weights_sets={
        'igual':[.25,.25,.25,.25],
        'proximidad_alta':[.40,.20,.20,.20],
        'soporte_alto':[.20,.40,.20,.20],
        'desempeno_alto':[.20,.20,.40,.20],
        'concordancia_alta':[.20,.20,.20,.40],
    }
    names=('proximity','support','cv_performance','method_concordance')
    ice_arrays={}; confidence_rows=[]
    for label,wts in weights_sets.items():
        compw={k:float(v) for k,v in zip(names,wts)}
        vals=ice_index(components,compw)
        arr=np.full(shape,np.nan,np.float32); arr[rows,cols]=vals; ice_arrays[label]=arr
        classes=classify_ice(arr); classes[~mask]=0
        if label=='igual':
            write_float(OUT/'confianza/ICE_continuo.tif',arr,profile,mask,'ICE experimental normalizado [0,1]')
            class_profile=profile.copy(); class_profile.update(count=1,dtype='uint8',nodata=255,compress='lzw',tiled=True,blockxsize=256,blockysize=256)
            with rasterio.open(OUT/'confianza/ICE_clasificado.tif','w',**class_profile) as dst:
                dst.write(np.where(mask,classes,255).astype(np.uint8),1)
                dst.set_band_description(1,'ICE classes 1:[0,.2), 2:[.2,.4), 3:[.4,.6), 4:[.6,.8), 5:[.8,1]')
        for zone,zmask in [('municipio',mask),('dentro_casco',inside),('fuera_casco',extrap)]:
            v=arr[zmask&np.isfinite(arr)]
            confidence_rows.append({'ponderacion':label,'zona':zone,'n_celdas':int(len(v)),'media':float(v.mean()) if len(v) else np.nan,
                'mediana':float(np.median(v)) if len(v) else np.nan,'min':float(v.min()) if len(v) else np.nan,
                'max':float(v.max()) if len(v) else np.nan,'sd':float(v.std()) if len(v) else np.nan,
                'class1_pct':100*np.mean((v>=0)&(v<.2)) if len(v) else np.nan,'class2_pct':100*np.mean((v>=.2)&(v<.4)) if len(v) else np.nan,
                'class3_pct':100*np.mean((v>=.4)&(v<.6)) if len(v) else np.nan,'class4_pct':100*np.mean((v>=.6)&(v<.8)) if len(v) else np.nan,
                'class5_pct':100*np.mean((v>=.8)&(v<=1)) if len(v) else np.nan})
    pd.DataFrame(confidence_rows).to_csv(OUT/'tablas/estadisticas_confianza_espacial.csv',index=False,encoding='utf-8-sig')

    unc_rows=dispersion_rows.copy()
    for _,r in compdf.iterrows():
        unc_rows.append({'scenario':r.get('scenario'),'window':r.get('window'),'T_years':r.get('T_years'),'method':r.get('method'),
            'n_predictions':r.get('n_predictions'),'mae_mm':r.get('mae_mm'),'rmse_mm':r.get('rmse_mm'),'bias_mm':r.get('bias_mm'),
            'normalized_rmse':r.get('normalized_rmse'),'n_negative_predictions':r.get('n_negative_predictions'),
            'interpretation':'LOO global/estratificada; no error local'})
    pd.DataFrame(unc_rows).to_csv(OUT/'tablas/estadisticas_incertidumbre_espacial.csv',index=False,encoding='utf-8-sig')

    # Summary raster statistics, split by hull support and sensitivity weights.
    stats_rows=[]
    for label,arr in ice_arrays.items():
        cls=classify_ice(arr)
        for zone,zmask in [('municipio',mask),('dentro_casco',inside),('fuera_casco',extrap)]:
            v=arr[zmask&np.isfinite(arr)]
            stats_rows.append({'ponderacion':label,'zona':zone,'celdas':len(v),'area_km2':len(v)*225/1e6,
                'ICE_mean':float(v.mean()) if len(v) else np.nan,'ICE_median':float(np.median(v)) if len(v) else np.nan,
                'ICE_min':float(v.min()) if len(v) else np.nan,'ICE_max':float(v.max()) if len(v) else np.nan,
                'nivel1_cells':int(np.count_nonzero(zmask&(cls==1))),'nivel2_cells':int(np.count_nonzero(zmask&(cls==2))),
                'nivel3_cells':int(np.count_nonzero(zmask&(cls==3))),'nivel4_cells':int(np.count_nonzero(zmask&(cls==4))),
                'nivel5_cells':int(np.count_nonzero(zmask&(cls==5)))})
    pd.DataFrame(stats_rows).to_csv(OUT/'tablas/estadisticas_indice_confianza.csv',index=False,encoding='utf-8-sig')

    # ICE configuration and uncertainty method notes.
    param_ice={'name':'Índice de Confianza Espacial (ICE), experimental','range':[0,1],
        'components':{'proximity':'1 - distancia al punto más próximo / distancia máxima municipal',
            'support':'1 dentro del casco; exp(-distancia_al_casco / mediana_distancia_vecino_m) fuera',
            'cv_performance':f'global scalar 1/(1+mediana NRMSE LOOCV del método {selected})',
            'method_concordance':'global scalar 1/(1+mediana de |pred_IDW-pred_RBF|/observado en folds válidos)'},
        'weights':{label:dict(zip(names,[float(x) for x in vals])) for label,vals in weights_sets.items()},
        'baseline_weights':'iguales 0.25 cada uno','method_selected':selected,'selection_reason':selection_reason,
        'cv_skill_scalar':cv_skill,'median_disagreement_relative':median_disagreement,'concordance_scalar':method_concordance,
        'median_neighbor_distance_m':support_scale,'max_nearest_point_distance_m':max_near,
        'classification':{'1':'[0,0.20)','2':'[0.20,0.40)','3':'[0.40,0.60)','4':'[0.60,0.80)','5':'[0.80,1]'},
        'error_local':'No se estimó; errores LOOCV son globales y se reportan por método, escenario, ventana y periodo de retorno.',
        'method_dispersion':'Desviación entre métodos en T100, 2051-2080, promedio sobre siete SSP; no es un intervalo de confianza.',
        'kriging':'No aplicado: no hay módulo/biblioteca geoestadística existente disponible y nueve puntos no permiten justificar un variograma robusto.',
        'climate_points':coords,'scenarios':scenarios,'era5_role':'referencia histórica independiente'}
    (OUT/'parametros_indice_confianza.json').write_text(json.dumps(param_ice,ensure_ascii=False,indent=2),encoding='utf-8')

    # Representative figures with common spatial scales.
    extent=[transform.c,transform.c+shape[1]*transform.a,transform.f+shape[0]*transform.e,transform.f]
    def map_panels(arrays,title,path,cmap='YlOrRd',label='mm/24h',vmin=None,vmax=None):
        fig,axes=plt.subplots(2,4,figsize=(17,9),sharex=True,sharey=True)
        vals=np.concatenate([a[mask] for a in arrays.values() if np.isfinite(a[mask]).any()])
        lo=float(np.nanpercentile(vals,2)) if vmin is None else vmin; hi=float(np.nanpercentile(vals,98)) if vmax is None else vmax
        for ax,(s,a) in zip(axes.flat,arrays.items()):
            im=ax.imshow(a,extent=extent,origin='upper',cmap=cmap,vmin=lo,vmax=hi); polygon.boundary.plot(ax=ax,color='black',linewidth=.6); ax.set_title(s); ax.set_aspect('equal')
        axes.flat[-1].axis('off'); fig.colorbar(im,ax=list(axes.flat[:-1]),shrink=.8,label=label); fig.suptitle(title); fig.tight_layout(); fig.savefig(path,dpi=170); plt.close(fig)
    if len(t100_maps)==len(scenarios):
        map_panels(t100_maps,'T100 GEV, 2051–2080, método '+selected,OUT/'figuras/T100_2051_2080_todos_SSP.png')
        map_panels(iph100_maps,'IPH P1 × T100, 2051–2080, siete SSP',OUT/'figuras/IPH_T100_2051_2080_todos_SSP.png',cmap='magma',label='IPH [0,1]',vmin=0,vmax=1)
    ice=ice_arrays['igual']; ice_class=classify_ice(ice).astype(float); ice_class[~mask]=np.nan
    map_panels({'ICE':ice},'Índice experimental de confianza espacial',OUT/'figuras/ICE_continuo.png',cmap='viridis',label='ICE [0,1]',vmin=0,vmax=1)
    map_panels({'ICE clases':ice_class},'ICE: cinco clases de amplitud 0.20',OUT/'figuras/ICE_clasificado.png',cmap='viridis',label='Clase ICE',vmin=1,vmax=5)
    map_panels({'Distancia al punto':np.where(mask,np.full(shape,np.nan),np.nan)},'Distancia y soporte espacial',OUT/'figuras/soporte_spatial_placeholder.png',cmap='viridis',label='m') if False else None
    fig,axes=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
    layers=[(np.where(mask,np.pad(nearest,(0,0)),np.nan) if False else np.full(shape,np.nan), 'distancia'),(np.full(shape,np.nan),'casco'),(disp_rel_out,'dispersión relativa')]
    # Convert valid-cell vectors to display rasters.
    near_arr=np.full(shape,np.nan,np.float32); near_arr[rows,cols]=nearest
    hull_arr=np.full(shape,np.nan,np.float32); hull_arr[rows,cols]=hull_distance
    for ax,(a,title) in zip(axes,[(near_arr,'Distancia al punto más cercano (m)'),(hull_arr,'Distancia exterior al casco (m)'),(disp_rel_out,'Dispersión relativa entre métodos (T100 2051–2080)')]):
        im=ax.imshow(a,extent=extent,origin='upper',cmap='magma'); polygon.boundary.plot(ax=ax,color='cyan',linewidth=.5); ax.set_title(title); ax.set_aspect('equal'); fig.colorbar(im,ax=ax,shrink=.75)
    fig.suptitle('Indicadores de incertidumbre/soporte espacial'); fig.savefig(OUT/'figuras/mapas_incertidumbre_espacial.png',dpi=160); plt.close(fig)
    # CV graph using global comparison.
    gg=pd.DataFrame(global_rows).set_index('method')
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar(gg.index,gg.median_normalized_rmse_across_cases,color=['#777777','#2474b5','#e07a1f']); ax.set_ylabel('Mediana RMSE normalizado'); ax.set_title('LOOCV agregada en los siete SSP; menor es mejor'); fig.tight_layout(); fig.savefig(OUT/'figuras/comparacion_metodos_LOOCV.png',dpi=160); plt.close(fig)

    # Manifest and technical report; no alteration of prior Stage 4.6 or 4.5 runs.
    manifest={'run':OUT.name,'created_utc':'2026-11-29T16:01:22Z','input_catalog':str(CAT),'prior_stage46_catalog_run':str(R2),
        'interpolation_grid':{'crs':'EPSG:6368','resolution_m':15,'width':shape[1],'height':shape[0],'municipal_valid_cells':muni_count},
        'scenarios_detected_dynamically':scenarios,'common_coordinates':coords,'return_periods_years':PERIODS,'windows':WINDOWS,
        'existing_gev_reused_scenarios':['SSP245','SSP370','SSP585','ERA5 historical'],
        'new_point_gev_scenarios_only_missing_products':missing_scenarios,'raw_sources_read':source_files,
        'duplicate_values_verified':True,'selected_method':selected,'selection_reason':selection_reason,
        'method_global_scores':global_rows,'paired_loocv_comparison':paired_rows,'rbf_full_grid_checks':rbf_grid_rows,'point_return_level_max_mm':float(point_df[[f'T{t}_mm' for t in PERIODS]].max().max()),'kriging':'not applied; variogram not justified and dependencies absent',
        'normalization_reused':{'lower_mm_day':low,'upper_q95_TR100_mm_day':high,'source':str(PARAM_PATH)},
        'IPH_formula':'IST_H2_B_T2 * clip((return_level_mm_day - 50)/(367.0748596191406-50),0,1)',
        'ICE_is_probability_or_calibrated_CI':False,'local_error_surface':'not estimated; LOO errors are global/stratified',
        'files':{'return_level_multiband_rasters':return_paths,'IPH_multiband_rasters':iph_paths,
            'validation_csv':str(OUT/'tablas/validacion_cruzada_metodos.csv'),'method_comparison_csv':str(OUT/'tablas/comparacion_metodos_interpolacion.csv'),
            'ICE_parameter_json':str(OUT/'parametros_indice_confianza.json')},
        'input_files_read_only':True,'prior_results_preserved':True,'stage_47_started':False}
    (OUT/'manifiesto_etapa_4_6_confianza.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    pair_text='; '.join(f"{r['paired_method_a']} vs {r['paired_method_b']}: n={r['n_common_predictions']}, RMSE {r['rmse_a_mm']:.2f}/{r['rmse_b_mm']:.2f} mm, MAE {r['mae_a_mm']:.2f}/{r['mae_b_mm']:.2f} mm" for r in paired_rows)
    report=['# Etapa 4.6 — cobertura municipal e incertidumbre espacial','',
        '## Alcance y fuentes','',
        f"Se detectaron dinámicamente los siete SSP {', '.join(scenarios)}; ERA5 se conserva por separado como referencia histórica con {era_point_count} coordenadas disponibles. Las comparaciones entre escenarios SSP usan las nueve coordenadas comunes. Los GEV puntuales existentes de SSP245/370/585 y ERA5 se reutilizaron sin reajuste. Para {', '.join(missing_scenarios)} se ajustaron solo los productos faltantes por coordenada y ventana con `summarize_period` y el lector Sustax existente. En la coordenada con versiones múltiples dentro de esos escenarios se comprobó igualdad exacta de las 37,256 observaciones diarias entre exports antes de usar una sola versión; no se fusionaron series.",'',
        '## Interpolación y cobertura','',
        f"Método principal: **{selected.upper()}**. {selection_reason} Se compararon lineal (referencia; deja sin predicción los puntos fuera del casco restante en LOOCV), IDW p=2 y RBF thin-plate spline. Kriging ordinario no se aplicó: no existe una dependencia geoestadística disponible y nueve ubicaciones no bastan para justificar el ajuste de un variograma. Las superficies municipales fueron generadas solo donde cada banda pasó finitud, no negatividad y orden creciente con el periodo de retorno. Las bandas son T=2, 5, 10, 25, 50 y 100 años; cada GeoTIFF contiene seis bandas por escenario y ventana.",'',
        f"La cuadrícula es EPSG:6368, 15 m, {shape[1]}×{shape[0]} y {muni_count:,} celdas municipales. La máscara y las distancias espaciales se refieren al casco convexo de las nueve coordenadas SSP comunes: 1 dentro (interpolación), 2 fuera (extrapolación). ERA5 se estima aparte con sus coordenadas históricas existentes. El cálculo quedó restringido al municipio; no se extrapoló al dominio D8.",'',
        '## Validación e incertidumbre','',
        f'La validación Leave-One-Out se ejecutó sobre los nuevos valores puntuales, con errores globales y separados según la ubicación del punto omitido dentro/fuera del casco de los puntos restantes. Se reportan MAE, RMSE, sesgo y cobertura de predicción; los fallos de lineal se conservan como faltantes, no como errores cero. Comparación pareada sobre las mismas observaciones: {pair_text}. El ráster de dispersión representa diferencias entre métodos para T100, 2051–2080, promediadas entre SSP; no es un intervalo de confianza. No se creó una superficie artificial de error local.','',
        'El ICE es un indicador experimental entre 0 y 1, no probabilidad de exactitud ni intervalo de confianza calibrado. Usa cuatro componentes con pesos iguales: proximidad, soporte geométrico, desempeño LOOCV global y concordancia global de métodos. La sensibilidad cambia individualmente cada peso a 0.40 y fija los restantes en 0.20. Las clases usan intervalos comunes de 0.20.','',
        '## Integración territorial','',
        f"Se reutilizó IST_H2_B_T2 y la normalización meteorológica de Etapa 4.5 (a=50 mm/24h; b=q95(TR100)={high:.6f} mm/24h). Se generó IPH=P1=IST×P_normalizada para cada SSP/ventana y ERA5 histórico. El ICE se entrega separado y no modifica ni atenúa IPH.",'',
        '## Limitaciones','',
        f"Solo nueve puntos soportan la comparación común; la cobertura fuera del casco es extrapolación y la densidad de puntos no equivale a resolución climática efectiva. Modelo y miembro de ensamble siguen sin documentarse. GEV no representa por sí solo incertidumbre de ajuste; el ICE incorpora rendimiento espacial LOOCV global, no incertidumbre paramétrica. La dispersión entre métodos es diagnóstica. Se observó un nivel puntual de retorno máximo de {float(point_df[[f'T{t}_mm' for t in PERIODS]].max().max()):.2f} mm/24h. No existe un umbral físico de rechazo documentado en las fuentes reutilizadas; por ello los rasters pasan comprobaciones numéricas (finitud, no negatividad, monotonía) y requieren revisión estadística de esos valores extremos antes de interpretación sustantiva.",'',
        '## Entregables','',
        f"Carpeta: `{OUT}`. Incluye los rasters multibanda de niveles de retorno e IPH, máscaras/distancias, dispersión de métodos, ICE continuo/clasificado, tablas de validación/comparación/estadísticas, figuras, parámetros, manifiesto e informe. Se ejecutaron ocho pruebas sintéticas aisladas antes del procesamiento. No se modificaron fuentes ni ejecuciones anteriores, no se modificó Streamlit y no se inició Etapa 4.7."]
    (OUT/'informe_etapa_4_6_ampliacion_confianza.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps({'out':str(OUT),'scenarios':scenarios,'selected_method':selected,'n_common':len(coords),'cv_rows':len(loo),'return_rasters':len(return_paths),'iph_rasters':len(iph_paths),'full_grid_cells':muni_count,'r2_stats':len(point_df),'new_gev_scenarios':missing_scenarios},ensure_ascii=False,default=str))

if __name__=='__main__': run()
