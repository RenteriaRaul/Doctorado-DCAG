"""Experimental GIS multicriteria susceptibility indices for an aligned grid."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.plot import plotting_extent
from scipy.stats import rankdata

WIDTH, HEIGHT, EPSG, RES, CELLS = 2674, 1552, 6368, 15.0, 1277051
NODATA_FLOAT, NODATA_CLASS, NODATA_CONSENSUS = -9999.0, 0, 255
FACTORS = ["pendiente", "distancia_cauces", "acumulacion_flujo", "hand", "textura_superficial", "uso_suelo_vegetacion"]
FACTOR_COMPONENT = {
    "pendiente": "topografia", "distancia_cauces": "hidrologia", "acumulacion_flujo": "hidrologia",
    "hand": "hidrologia", "textura_superficial": "edafologia", "uso_suelo_vegetacion": "cobertura_terrestre",
}
COMPONENTS = ["topografia", "hidrologia", "edafologia", "cobertura_terrestre"]
CLASS_LABELS = ["Muy baja", "Baja", "Media", "Alta", "Muy alta"]
CLASS_COLORS = ["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"]


def equal_factor_weights():
    return {f: 1.0 / len(FACTORS) for f in FACTORS}


def equal_component_weights():
    out = {}
    for f in FACTORS:
        out[f] = .25 / 3 if FACTOR_COMPONENT[f] == "hidrologia" else .25
    return out


def ahp_weights(matrix):
    """Principal right eigenvector and consistency diagnostics for AHP matrix."""
    a = np.asarray(matrix, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 2:
        raise ValueError("La matriz AHP debe ser cuadrada y de orden >= 2.")
    n = a.shape[0]
    if not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("La matriz AHP requiere valores positivos y finitos.")
    if not np.allclose(np.diag(a), 1.0, rtol=0, atol=1e-12):
        raise ValueError("La diagonal AHP debe ser unitaria.")
    if not np.allclose(a * a.T, 1.0, rtol=1e-9, atol=1e-9):
        raise ValueError("La matriz AHP debe ser recíproca.")
    vals, vecs = np.linalg.eig(a)
    idx = int(np.argmax(vals.real))
    lam = float(vals[idx].real)
    v = np.abs(vecs[:, idx].real)
    if not np.isfinite(v).all() or v.sum() <= 0:
        raise ValueError("No se pudo calcular vector propio AHP válido.")
    w = v / v.sum()
    ci = max(0.0, (lam - n) / (n - 1))
    ri = {3: .58, 4: .90}.get(n)
    cr = 0.0 if n == 2 else (ci / ri if ri else float("nan"))
    return {"weights": w, "lambda_max": lam, "ci": ci, "cr": cr, "n": n, "ri": ri}


def critic_weights(values, names=None, tolerance=1e-12):
    """CRITIC weights for rows=cells, columns=factors; constant factors are excluded."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("CRITIC requiere una matriz finita de celdas × factores.")
    nfactor = x.shape[1]
    names = list(names or [f"factor_{i+1}" for i in range(nfactor)])
    if len(names) != nfactor:
        raise ValueError("Nombres CRITIC incompatibles con número de columnas.")
    sigma = x.std(axis=0, ddof=0)
    active = sigma > tolerance
    if not active.any():
        raise ValueError("Todos los factores son constantes; CRITIC carece de información discriminante.")
    corr = np.full((nfactor, nfactor), np.nan, dtype=np.float64)
    idx = np.flatnonzero(active)
    z = x[:, idx]
    c = np.corrcoef(z, rowvar=False)
    c = np.atleast_2d(c)
    c = np.clip(c, -1.0, 1.0)
    c = (c + c.T) / 2
    np.fill_diagonal(c, 1.0)
    corr[np.ix_(idx, idx)] = c
    conflict = np.zeros(nfactor, dtype=np.float64)
    for j in idx:
        peers = idx[idx != j]
        conflict[j] = float(np.sum(1.0 - corr[j, peers])) if len(peers) else 0.0
    info = sigma * conflict
    info[~active] = 0.0
    if not np.isfinite(info).all() or np.any(info < -tolerance) or info.sum() <= tolerance:
        raise ValueError("CRITIC no produjo información positiva y finita.")
    weights = np.maximum(info, 0) / np.maximum(info, 0).sum()
    return {"weights": weights, "sigma": sigma, "conflict": conflict, "information": info,
            "correlation": corr, "active": active, "names": names}


def hybrid_weights(ahp, critic, alpha):
    if not math.isfinite(float(alpha)) or not 0 <= alpha <= 1:
        raise ValueError("alpha debe pertenecer a [0,1].")
    a, c = np.asarray(ahp, float), np.asarray(critic, float)
    if a.shape != c.shape or not np.isfinite(a).all() or not np.isfinite(c).all() or np.any(a < 0) or np.any(c < 0):
        raise ValueError("Vectores de pesos incompatibles o inválidos.")
    w = alpha*a + (1-alpha)*c
    if not np.isclose(w.sum(), 1.0, atol=1e-10):
        raise ValueError("Los pesos híbridos no suman uno.")
    return w


def weighted_index(factors, weights, order=None):
    order = list(order or weights)
    if set(order) != set(weights) or not order:
        raise ValueError("El orden de factores debe coincidir con los pesos.")
    w = np.asarray([weights[k] for k in order], dtype=np.float64)
    if not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1.0, atol=1e-10):
        raise ValueError("Los pesos deben ser no negativos y sumar uno.")
    arrays = [np.asarray(factors[k], dtype=np.float32) for k in order]
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ValueError("Factores con dimensiones distintas.")
    valid = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    if not valid.any():
        raise ValueError("No hay celdas válidas comunes.")
    out = np.full(shape, np.nan, dtype=np.float32)
    accum = np.zeros(int(valid.sum()), dtype=np.float64)
    for wi, a in zip(w, arrays):
        if np.any((a[valid] < -1e-6) | (a[valid] > 1+1e-6)):
            raise ValueError("Factor de entrada fuera de [0,1].")
        accum += wi * a[valid]
    if np.any(accum < -1e-10) or np.any(accum > 1+1e-10):
        raise ValueError("Índice ponderado fuera de [0,1].")
    out[valid] = np.clip(accum, 0, 1).astype(np.float32)
    return out


def classify_index(index):
    a = np.asarray(index, dtype=np.float32)
    valid = np.isfinite(a)
    if np.any((a[valid] < 0) | (a[valid] > 1)):
        raise ValueError("El índice debe pertenecer a [0,1].")
    out = np.zeros(a.shape, dtype=np.uint8)
    out[valid] = np.digitize(a[valid], [.2, .4, .6, .8], right=False).astype(np.uint8) + 1
    return out


def index_statistics(index):
    a = np.asarray(index, dtype=np.float64)
    x = a[np.isfinite(a)]
    if not x.size:
        raise ValueError("Índice sin datos válidos.")
    q = np.percentile(x, [5,25,50,75,90,95])
    return {"n_validas":int(x.size),"minimo":float(x.min()),"maximo":float(x.max()),"media":float(x.mean()),
            "mediana":float(q[2]),"desviacion_estandar":float(x.std(ddof=0)),"p05":float(q[0]),"p25":float(q[1]),
            "p50":float(q[2]),"p75":float(q[3]),"p90":float(q[4]),"p95":float(q[5]),
            "superficie_valida_km2":float(x.size*RES*RES/1e6)}


def class_areas(classes, valid=None):
    a = np.asarray(classes)
    m = (a >= 1) & (a <= 5) if valid is None else np.asarray(valid, bool) & (a >= 1) & (a <= 5)
    n = int(m.sum())
    rows=[]
    for code,label in enumerate(CLASS_LABELS,1):
        count=int(np.count_nonzero(m & (a==code)))
        rows.append({"codigo_clase":code,"clase":label,"celdas":count,"superficie_km2":count*RES*RES/1e6,
                     "porcentaje_municipal":count*100/CELLS,"ausente":count==0})
    high=int(np.count_nonzero(m & (a>=4)))
    return rows,{"celdas_alta_muy_alta":high,"superficie_alta_muy_alta_km2":high*RES*RES/1e6,"porcentaje_alta_muy_alta":high*100/CELLS,"n_validas":n}


def compare_indices(a, b, classes_a=None, classes_b=None, threshold=.10, valid=None, ranks=None):
    a,b=np.asarray(a,float),np.asarray(b,float)
    m=np.isfinite(a)&np.isfinite(b)
    if valid is not None: m &= np.asarray(valid,bool)
    x,y=a[m],b[m]
    if not len(x): raise ValueError("No hay celdas comunes para comparar índices.")
    d=np.abs(x-y); rmse=float(np.sqrt(np.mean((x-y)**2)))
    if np.std(x)==0 or np.std(y)==0:
        pear=float("nan"); spear=float("nan")
    else:
        pear=float(np.corrcoef(x,y)[0,1])
        if ranks is None:
            rx,ry=rankdata(x,method="average"),rankdata(y,method="average")
        else:
            rx,ry=ranks
        spear=float(np.corrcoef(rx,ry)[0,1])
    result={"n_comparadas":int(len(x)),"diferencia_absoluta_media":float(d.mean()),"rmse":rmse,
            "correlacion_pearson":pear,"correlacion_spearman":spear,"diferencia_mayor_0_10_pct":float(np.mean(d>threshold)*100)}
    if classes_a is not None and classes_b is not None:
        ca,cb=np.asarray(classes_a),np.asarray(classes_b)
        result["coincidencia_clase_pct"]=float(np.mean(ca[m]==cb[m])*100)
        result["cambios_clase_celdas"]=int(np.count_nonzero(ca[m]!=cb[m]))
    return result


def transition_table(classes_a, classes_b, valid=None, model_a="A", model_b="B"):
    a,b=np.asarray(classes_a),np.asarray(classes_b)
    m=(a>=1)&(a<=5)&(b>=1)&(b<=5)
    if valid is not None: m &= np.asarray(valid,bool)
    counts=np.zeros((5,5),dtype=np.int64)
    np.add.at(counts,(a[m].astype(int)-1,b[m].astype(int)-1),1)
    return [{"modelo_1":model_a,"modelo_2":model_b,"clase_1":CLASS_LABELS[i],"clase_2":CLASS_LABELS[j],"celdas":int(counts[i,j]),"superficie_km2":float(counts[i,j]*RES*RES/1e6)} for i in range(5) for j in range(5)]


def jaccard_high(a, b):
    x=np.asarray(a)>=4; y=np.asarray(b)>=4
    union=int(np.count_nonzero(x|y)); inter=int(np.count_nonzero(x&y))
    return {"interseccion_celdas":inter,"union_celdas":union,"jaccard":float(inter/union) if union else float("nan"),"estado":"ok" if union else "no_evaluable_superficies_vacias"}


def read_index_inputs(manifest_path):
    manifest_path=Path(manifest_path)
    m=json.loads(manifest_path.read_text(encoding="utf-8"))
    products=m.get("products",{})
    def locate(name):
        p=Path(products[name])
        if not p.exists(): raise FileNotFoundError(f"No existe insumo del manifiesto: {p}")
        return p
    paths={}
    for f in FACTORS[:4]:
        for cfg in "ABC": paths[f"{f}_{cfg}"]=locate(f"{f}_{cfg}.tif")
    for cfg in ("T1","T2","T3"): paths[f"textura_{cfg}"]=locate(f"textura_{cfg}.tif")
    paths["uso_suelo"]=locate("uso_suelo_reclasificado.tif")
    paths["incertidumbre"]=locate("mascara_incertidumbre_edafologica.tif")
    return m,paths


def load_factor_stack(paths, reference_key="uso_suelo"):
    with rasterio.open(paths[reference_key]) as ref:
        meta=ref.profile.copy(); ref_transform,ref_crs=ref.transform,ref.crs
        arrays={}; masks={}
        for f in FACTORS:
            key=f+"_B" if f in FACTORS[:4] else "textura_T2" if f=="textura_superficial" else "uso_suelo"
            p=paths[key]
            with rasterio.open(p) as ds:
                if (ds.width,ds.height,ds.crs,ds.transform,ds.res)!=(ref.width,ref.height,ref.crs,ref.transform,ref.res):
                    raise ValueError(f"Cuadrícula incompatible: {p}")
                x=ds.read(1).astype(np.float32)
                valid=(ds.read_masks(1)>0)&np.isfinite(x)
                if ds.nodata is not None: valid &= x!=ds.nodata
                x[~valid]=np.nan
                arrays[f]=x; masks[f]=valid
        common=np.logical_and.reduce(list(masks.values()))
        if common.sum()!=CELLS: raise ValueError(f"Máscara común con {int(common.sum())}; se esperaban {CELLS} celdas.")
        for f in FACTORS:
            if not np.array_equal(masks[f],common): raise ValueError(f"Máscara no común en {f}.")
        for f in FACTORS:
            if np.any((arrays[f][common]<-1e-6)|(arrays[f][common]>1+1e-6)):
                raise ValueError(f"Valores fuera de [0,1] para {f}.")
        return arrays,common,meta,ref_transform,ref_crs


def write_float(path, arr, meta, valid):
    path=Path(path)
    if path.exists(): raise FileExistsError(f"No se sobrescribe: {path}")
    a=np.asarray(arr,dtype=np.float32)
    if a.shape!=(meta["height"],meta["width"]) or int(np.isfinite(a).sum())!=CELLS or not np.array_equal(np.isfinite(a),valid):
        raise ValueError("Máscara/dimensiones del índice incompatibles.")
    profile={"driver":"GTiff","width":meta["width"],"height":meta["height"],"count":1,"dtype":"float32",
             "crs":meta["crs"],"transform":meta["transform"],"nodata":NODATA_FLOAT,"compress":"lzw"}
    path.parent.mkdir(parents=True,exist_ok=True)
    data=np.where(valid,a,NODATA_FLOAT).astype(np.float32)
    with rasterio.open(path,"w",**profile) as ds:
        ds.write(data,1); ds.update_tags(model=path.stem,scale="experimental relative susceptibility 0-1",integrated_probability="false")


def write_classes(path, classes, meta, valid):
    path=Path(path)
    if path.exists(): raise FileExistsError(f"No se sobrescribe: {path}")
    a=np.asarray(classes,dtype=np.uint8)
    if a.shape!=(meta["height"],meta["width"]) or not np.array_equal((a>0),valid): raise ValueError("Máscara categórica incompatible.")
    profile={"driver":"GTiff","width":meta["width"],"height":meta["height"],"count":1,"dtype":"uint8","crs":meta["crs"],"transform":meta["transform"],"nodata":NODATA_CLASS,"compress":"lzw"}
    path.parent.mkdir(parents=True,exist_ok=True)
    with rasterio.open(path,"w",**profile) as ds: ds.write(a,1); ds.update_tags(classes=json.dumps(dict(enumerate(CLASS_LABELS,1)),ensure_ascii=False),intervals="[0,.2), [.2,.4), [.4,.6), [.6,.8), [.8,1]")


def _map_panel(arrays, ref_transform, titles, path, continuous=True, cmap=None, vmin=0, vmax=1):
    n=len(arrays); cols=min(4,n); rows=int(math.ceil(n/cols))
    fig,axes=plt.subplots(rows,cols,figsize=(4.5*cols,3.8*rows),constrained_layout=True,squeeze=False)
    extent=(ref_transform.c,ref_transform.c+WIDTH*RES,ref_transform.f-HEIGHT*RES,ref_transform.f)
    im=None
    for ax,(name,arr) in zip(axes.flat,arrays.items()):
        a=np.asarray(arr)
        shown=np.ma.masked_invalid(a.astype(float))
        im=ax.imshow(shown,extent=extent,origin="upper",vmin=vmin,vmax=vmax,cmap=cmap or ("RdYlGn_r" if continuous else None))
        ax.set_title(titles.get(name,name),fontsize=9); ax.set_aspect("equal"); ax.tick_params(labelsize=6)
        ax.set_xlabel("EPSG:6368 E (m)",fontsize=7); ax.set_ylabel("N (m)",fontsize=7)
        # Common 5 km scale bar.
        x0=extent[0]+(extent[1]-extent[0])*.05; y0=extent[2]+(extent[3]-extent[2])*.06
        ax.plot([x0,x0+5000],[y0,y0],color="black",lw=2); ax.text(x0+2500,y0+(extent[3]-extent[2])*.02,"5 km",ha="center",va="bottom",fontsize=7,color="black")
    for ax in axes.flat[n:]: ax.axis("off")
    if im is not None: fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label="Índice experimental (0–1)" if continuous else "Consenso de modelos (0–7)")
    fig.savefig(path,dpi=150); plt.close(fig)


def _write_weight_figures(weights, components, out):
    names=list(weights); fig,ax=plt.subplots(figsize=(12,5))
    x=np.arange(len(FACTORS)); width=.105
    for i,n in enumerate(names): ax.bar(x+(i-(len(names)-1)/2)*width,[weights[n][f] for f in FACTORS],width,label=n)
    ax.set_xticks(x,FACTORS,rotation=25,ha="right"); ax.set_ylabel("Peso global"); ax.set_ylim(0,max(max(w.values()) for w in weights.values())*1.25); ax.legend(ncol=4); fig.tight_layout(); fig.savefig(out,dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(len(COMPONENTS)); width=.1
    for i,n in enumerate(names): ax.bar(x+(i-(len(names)-1)/2)*width,[components[n][c] for c in COMPONENTS],width,label=n)
    ax.set_xticks(x,COMPONENTS,rotation=15); ax.set_ylabel("Peso agregado"); ax.set_ylim(0,1); ax.legend(ncol=4); fig.tight_layout(); fig.savefig(out.with_name("ponderaciones_componentes.png"),dpi=150); plt.close(fig)


def run(manifest_path, output_root, params_path, run_id=None):
    run_id=run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    root=Path(output_root); out=root/run_id
    params=json.loads(Path(params_path).read_text(encoding="utf-8")); source_manifest,paths=read_index_inputs(manifest_path)
    arrays,valid,meta,transform,crs=load_factor_stack(paths)
    # Load A/C and T1/T3 for sensitivity using the same validated grid.
    extras={}
    with rasterio.open(paths["uso_suelo"]) as ref:
        for f in FACTORS[:4]:
            for cfg in ("A","C"):
                key=f+"_"+cfg
                with rasterio.open(paths[key]) as ds:
                    if (ds.width,ds.height,ds.crs,ds.transform)!=(ref.width,ref.height,ref.crs,ref.transform): raise ValueError(f"Cuadrícula incompatible: {paths[key]}")
                    x=ds.read(1).astype(np.float32); m=(ds.read_masks(1)>0)&(x!=ds.nodata)&np.isfinite(x)
                    if not np.array_equal(m,valid): raise ValueError(f"Máscara incompatible: {key}")
                    x[~m]=np.nan
                    extras[key]=x
        for cfg in ("T1","T3"):
            with rasterio.open(paths[f"textura_{cfg}"]) as ds:
                x=ds.read(1).astype(np.float32); m=(ds.read_masks(1)>0)&(x!=ds.nodata)&np.isfinite(x)
                if not np.array_equal(m,valid): raise ValueError(f"Máscara incompatible textura {cfg}")
                x[~m]=np.nan
                extras[f"textura_{cfg}"]=x
        with rasterio.open(paths["incertidumbre"]) as ds:
            u=ds.read(1); uv=(ds.read_masks(1)>0)&(u!=ds.nodata)&np.isfinite(u)
            if not np.array_equal(uv,valid): raise ValueError("Máscara de incertidumbre incompatible.")
            uncertainty=(u==1)&valid
    matrices=params["matrices_ahp"]
    comp_ahp=ahp_weights(matrices["componentes"]); hydro_ahp=ahp_weights(matrices["hidrologia"])
    if comp_ahp["cr"]>=.10 or hydro_ahp["cr"]>=.10: raise ValueError("Matriz AHP con CR >= 0.10; no se construyen índices AHP dependientes.")
    ahp={"pendiente":float(comp_ahp["weights"][0]),"distancia_cauces":float(comp_ahp["weights"][1]*hydro_ahp["weights"][0]),
         "acumulacion_flujo":float(comp_ahp["weights"][1]*hydro_ahp["weights"][1]),"hand":float(comp_ahp["weights"][1]*hydro_ahp["weights"][2]),
         "textura_superficial":float(comp_ahp["weights"][2]),"uso_suelo_vegetacion":float(comp_ahp["weights"][3])}
    x=np.column_stack([arrays[f][valid] for f in FACTORS])
    critic=critic_weights(x,FACTORS)
    weights={"M1a":equal_factor_weights(),"M1b":equal_component_weights(),"M2":ahp,"M3":dict(zip(FACTORS,critic["weights"].tolist()))}
    for name,alpha in params["hibridos"].items(): weights[name]=dict(zip(FACTORS,hybrid_weights(np.array([ahp[f] for f in FACTORS]),critic["weights"],alpha).tolist()))
    components={name:{c:sum(w[f] for f in FACTORS if FACTOR_COMPONENT[f]==c) for c in COMPONENTS} for name,w in weights.items()}
    for name,w in weights.items():
        if not np.isclose(sum(w.values()),1,atol=1e-10) or min(w.values())<0: raise ValueError(f"Pesos inválidos: {name}")
    # Create 7 weighting models, then reference index, 2 normalization variants, 2 texture variants.
    indices={}; index_classes={}; index_weights={}
    for model in ("M1a","M1b","M2","M3","H1","H2","H3"):
        arr=weighted_index(arrays,weights[model],FACTORS); key=f"IST_{model}_B_T2"; indices[key]=arr; index_weights[key]=weights[model]
    # Explicit required filename alias for reference AHP/CRITIC names.
    indices["IST_AHP_B_T2"]=indices.pop("IST_M2_B_T2"); index_weights["IST_AHP_B_T2"]=index_weights.pop("IST_M2_B_T2")
    indices["IST_CRITIC_B_T2"]=indices.pop("IST_M3_B_T2"); index_weights["IST_CRITIC_B_T2"]=index_weights.pop("IST_M3_B_T2")
    # Base H2 is already in the weight block.
    # Block II: replace the four continuous inputs together; all other factors stay fixed.
    for cfg in ("A","C"):
        cfg_arrays=dict(arrays)
        for factor in FACTORS[:4]: cfg_arrays[factor]=extras[factor+"_"+cfg]
        indices[f"IST_H2_{cfg}_T2"]=weighted_index(cfg_arrays,weights["H2"],FACTORS)
    # Remove temporary per-factor calculations and retain only the two required normalization indices.
    indices={k:v for k,v in indices.items() if not (".tif" in k)}
    for cfg in ("T1","T3"):
        tex_arrays=dict(arrays); tex_arrays["textura_superficial"]=extras[f"textura_{cfg}"]
        indices[f"IST_H2_B_{cfg}"]=weighted_index(tex_arrays,weights["H2"],FACTORS)
    expected={"IST_M1a_B_T2","IST_M1b_B_T2","IST_AHP_B_T2","IST_CRITIC_B_T2","IST_H1_B_T2","IST_H2_B_T2","IST_H3_B_T2","IST_H2_A_T2","IST_H2_C_T2","IST_H2_B_T1","IST_H2_B_T3"}
    if set(indices)!=expected: raise AssertionError(f"Conjunto de índices inesperado: {set(indices)^expected}")
    # Check texture perturbations occur only in uncertainty cells and respect theoretical maximum.
    texdiff=np.abs(indices["IST_H2_B_T1"]-indices["IST_H2_B_T3"])
    outside=valid&~uncertainty
    if np.any(texdiff[outside]>1e-6): raise ValueError("La sensibilidad T1–T3 produjo cambios fuera de incertidumbre.")
    theoretical=.5*weights["H2"]["textura_superficial"]
    if float(np.nanmax(texdiff[valid]))>theoretical+2e-6: raise ValueError("La diferencia T1–T3 supera 0.5 × peso de textura.")
    root.mkdir(parents=True,exist_ok=True); out.mkdir(exist_ok=False)
    for sub in ("ponderaciones","indices_continuos","indices_clasificados","sensibilidad","figuras","evaluacion"): (out/sub).mkdir()
    # Save outputs once.
    classes={}; stats_rows=[]; area_rows=[]; area_summary={}
    for name,arr in indices.items():
        if name in ("IST_H2_A_T2","IST_H2_C_T2","IST_H2_B_T1","IST_H2_B_T3"): folder="sensibilidad"
        else: folder="indices_continuos"
        p=out/folder/(name+".tif"); write_float(p,arr,meta,valid)
        cat=classify_index(arr); classes[name]=cat
        cp=out/"indices_clasificados"/(name+"_clases.tif"); write_classes(cp,cat,meta,valid)
        s=index_statistics(arr); crows,summary=class_areas(cat,valid); stats_rows.append({"indice":name,**s,**summary})
        for row in crows: area_rows.append({"indice":name,**row})
        area_summary[name]=summary
    # Tables: weights and AHP/CRITIC diagnostics.
    weight_rows=[{"modelo":m,"factor":f,"componente":FACTOR_COMPONENT[f],"peso":w[f]} for m,w in weights.items() for f in FACTORS]
    pd.DataFrame(weight_rows).to_csv(out/"ponderaciones"/"ponderaciones_modelos.csv",index=False,encoding="utf-8-sig")
    comp_rows=[{"modelo":m,"componente":c,"peso_agregado":components[m][c]} for m in weights for c in COMPONENTS]
    pd.DataFrame(comp_rows).to_csv(out/"ponderaciones"/"ponderaciones_componentes.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"matriz":"componentes","orden":"topografia;hidrologia;edafologia;cobertura_terrestre","n":comp_ahp["n"],"lambda_max":comp_ahp["lambda_max"],"CI":comp_ahp["ci"],"RI":comp_ahp["ri"],"CR":comp_ahp["cr"]},{"matriz":"hidrologia","orden":"distancia_cauces;acumulacion_flujo;hand","n":hydro_ahp["n"],"lambda_max":hydro_ahp["lambda_max"],"CI":hydro_ahp["ci"],"RI":hydro_ahp["ri"],"CR":hydro_ahp["cr"]}]).to_csv(out/"ponderaciones"/"consistencia_ahp.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(critic["correlation"],index=FACTORS,columns=FACTORS).to_csv(out/"ponderaciones"/"correlacion_critic.csv",encoding="utf-8-sig")
    pd.DataFrame([{"factor":f,"desviacion_estandar":critic["sigma"][i],"suma_conflictos":critic["conflict"][i],"informacion_critic":critic["information"][i],"peso_critic":critic["weights"][i],"activo":bool(critic["active"][i])} for i,f in enumerate(FACTORS)]).to_csv(out/"ponderaciones"/"informacion_critic.csv",index=False,encoding="utf-8-sig")
    (out/"matrices_ahp.json").write_text(json.dumps({"matrices":matrices,"pesos_componentes":comp_ahp["weights"].tolist(),"pesos_hidrologia":hydro_ahp["weights"].tolist(),"metricas":{"componentes":{k:v for k,v in comp_ahp.items() if k!="weights"},"hidrologia":{k:v for k,v in hydro_ahp.items() if k!="weights"}}},ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame(stats_rows).to_csv(out/"evaluacion"/"estadisticas_indices.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(area_rows).to_csv(out/"evaluacion"/"superficie_clases_susceptibilidad.csv",index=False,encoding="utf-8-sig")
    # Compare Block I (7 weight models) and spatial sensitivity.
    base_names=["IST_M1a_B_T2","IST_M1b_B_T2","IST_AHP_B_T2","IST_CRITIC_B_T2","IST_H1_B_T2","IST_H2_B_T2","IST_H3_B_T2"]
    municipal_ranks={name:rankdata(indices[name][valid],method="average") for name in set(base_names+["IST_H2_A_T2","IST_H2_C_T2","IST_H2_B_T1","IST_H2_B_T3"])}
    compare_rows=[]; jaccard_rows=[]; transitions=[]
    for i,a in enumerate(base_names):
        for b in base_names[i+1:]:
            r=compare_indices(indices[a],indices[b],classes[a],classes[b],valid=valid,ranks=(municipal_ranks[a],municipal_ranks[b])); compare_rows.append({"bloque":"ponderaciones","modelo_1":a,"modelo_2":b,**r})
            jaccard_rows.append({"modelo_1":a,"modelo_2":b,**jaccard_high(classes[a],classes[b])})
    reference="IST_H2_B_T2"
    for name in ("IST_H2_A_T2","IST_H2_C_T2"):
        r=compare_indices(indices[name],indices[reference],classes[name],classes[reference],valid=valid,ranks=(municipal_ranks[name],municipal_ranks[reference])); compare_rows.append({"bloque":"normalizacion","modelo_1":name,"modelo_2":reference,**r})
        transitions.extend(transition_table(classes[name],classes[reference],valid,name,reference))
    sens_edaph=[]
    for name in ("IST_H2_B_T1","IST_H2_B_T3"):
        a,b=indices[name],indices[reference]
        for domain,mask in (("municipio",valid),("incertidumbre_edafologica",valid&uncertainty)):
            rank_pair=(municipal_ranks[name],municipal_ranks[reference]) if domain=="municipio" else None
            r=compare_indices(a,b,classes[name],classes[reference],valid=mask,ranks=rank_pair)
            outside_changed=int(np.count_nonzero((np.abs(a-b)>1e-6)&valid&~uncertainty))
            diff=np.abs(a-b); changed=int(np.count_nonzero(mask&(diff>1e-8)))
            sens_edaph.append({"modelo":name,"referencia":reference,"dominio":domain,"diferencia_maxima_absoluta":float(np.max(diff[mask])),"celdas_modificadas":changed,"superficie_afectada_km2":float(changed*RES*RES/1e6),"porcentaje_celdas_modificadas_en_dominio":changed*100/max(1,int(mask.sum())),"porcentaje_fuera_mascara_modificado":outside_changed*100/max(1,int((valid&~uncertainty).sum())),**r})
            if domain=="municipio": transitions.extend(transition_table(classes[name],classes[reference],valid,name,reference))
    pd.DataFrame(compare_rows).to_csv(out/"evaluacion"/"comparacion_modelos.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(sens_edaph).to_csv(out/"evaluacion"/"sensibilidad_edafologica.csv",index=False,encoding="utf-8-sig")
    # Normalization comparison table is represented as pair metrics and class transitions.
    norm_rows=[]
    for name in ("IST_H2_A_T2","IST_H2_C_T2"):
        norm_rows.append({"modelo":name,"referencia":reference,**compare_indices(indices[name],indices[reference],classes[name],classes[reference],valid=valid,ranks=(municipal_ranks[name],municipal_ranks[reference]))})
    pd.DataFrame(norm_rows).to_csv(out/"evaluacion"/"sensibilidad_normalizacion.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(transitions).to_csv(out/"evaluacion"/"transiciones_clases.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(jaccard_rows).to_csv(out/"evaluacion"/"coincidencia_jaccard.csv",index=False,encoding="utf-8-sig")
    # Consensus count among seven weighting models.
    consensus=np.zeros(valid.shape,dtype=np.uint8)
    for name in base_names: consensus += ((classes[name]>=4)&valid).astype(np.uint8)
    consensus_out=np.full(valid.shape,NODATA_CONSENSUS,dtype=np.uint8); consensus_out[valid]=consensus[valid]
    conpath=out/"evaluacion"/"consenso_modelos_ponderacion.tif"
    if conpath.exists(): raise FileExistsError(conpath)
    cprof={"driver":"GTiff","width":meta["width"],"height":meta["height"],"count":1,"dtype":"uint8","crs":meta["crs"],"transform":meta["transform"],"nodata":NODATA_CONSENSUS,"compress":"lzw"}
    with rasterio.open(conpath,"w",**cprof) as ds: ds.write(consensus_out,1); ds.update_tags(meaning="count of 7 models classifying high/very high; not probability or validation")
    conrows=[]
    for n in range(8):
        count=int(np.count_nonzero(valid&(consensus==n))); conrows.append({"modelos_concordantes":n,"celdas":count,"superficie_km2":count*RES*RES/1e6,"porcentaje_municipal":count*100/CELLS})
    pd.DataFrame(conrows).to_csv(out/"evaluacion"/"estadisticas_consenso.csv",index=False,encoding="utf-8-sig")
    # Eight consolidated figures.
    _write_weight_figures(weights,components,out/"figuras"/"ponderaciones_globales.png")
    _map_panel({k:indices[k] for k in base_names},transform,{k:k for k in base_names},out/"figuras"/"indices_bloque_I.png")
    norm_arrays={"H2 A":indices["IST_H2_A_T2"],"H2 B (referencia)":indices[reference],"H2 C":indices["IST_H2_C_T2"]}
    _map_panel(norm_arrays,transform,{k:k for k in norm_arrays},out/"figuras"/"sensibilidad_normalizacion.png")
    tex_arrays={"H2 T1":indices["IST_H2_B_T1"],"H2 T2 (referencia)":indices[reference],"H2 T3":indices["IST_H2_B_T3"]}
    _map_panel(tex_arrays,transform,{k:k for k in tex_arrays},out/"figuras"/"sensibilidad_textura.png")
    # 11 distributions, class surfaces, and consensus maps.
    fig,axes=plt.subplots(3,4,figsize=(14,9),constrained_layout=True)
    for ax,(name,a) in zip(axes.flat,indices.items()): ax.hist(a[valid],bins=35,range=(0,1),density=True,color="#287c8e"); ax.set_title(name,fontsize=8)
    for ax in axes.flat[len(indices):]: ax.axis("off")
    fig.savefig(out/"figuras"/"distribuciones_indices.png",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,6)); names=list(indices); bottoms=np.zeros(len(names))
    for code,label,color in zip(range(1,6),CLASS_LABELS,CLASS_COLORS):
        vals=[area_summary[n][f"porcentaje_alta_muy_alta"]*0 for n in names]
        vals=[next(r["porcentaje_municipal"] for r in area_rows if r["indice"]==n and r["codigo_clase"]==code) for n in names]
        ax.bar(names,vals,bottom=bottoms,label=label,color=color); bottoms+=vals
    ax.set_ylabel("Porcentaje municipal"); ax.set_ylim(0,100); ax.tick_params(axis="x",rotation=35); ax.legend(ncol=5); fig.tight_layout(); fig.savefig(out/"figuras"/"superficies_por_clase.png",dpi=150); plt.close(fig)
    consensus_plot=np.full(consensus.shape,np.nan,dtype=np.float32); consensus_plot[valid]=consensus[valid]
    _map_panel({"consenso":consensus_plot},transform,{"consenso":"Consenso de 7 modelos: número que clasifica alta/muy alta"},out/"figuras"/"consenso_zonas_altas.png",continuous=False,cmap="viridis",vmin=0,vmax=7)
    # One portable report without optional tabulate dependency.
    ahp_table=pd.DataFrame(weight_rows); critic_table=pd.DataFrame([{"factor":f,"peso":critic["weights"][i],"sigma":critic["sigma"][i],"conflicto":critic["conflict"][i],"informacion":critic["information"][i]} for i,f in enumerate(FACTORS)])
    class_table = pd.DataFrame(area_rows)[["indice","clase","celdas","superficie_km2","porcentaje_municipal","ausente"]]
    report=[
        "# Etapa 4.4 — Índice experimental de susceptibilidad territorial", "",
        f"Ejecución: `{run_id}`. Municipio: Villa de Álvarez, Colima.", "",
        "## Método y control", "",
        "Se generaron 11 índices continuos, 11 clases, un consenso y ocho figuras. Se usaron exclusivamente las pertenencias normalizadas de 4.3 y la máscara común, sin remuestreo. Los productos conservan EPSG:6368, resolución 15 m, dimensiones 2674 × 1552, máscara de 1,277,051 celdas y área nominal de 287.336475 km².", "",
        "La combinación lineal ponderada es compensatoria. La pendiente decreciente expresa condiciones locales favorables a acumulación, no generación de escurrimiento en laderas. Factores generadores de escurrimiento no son equivalentes a receptores potenciales.", "",
        "## Consistencia AHP", "",
        pd.DataFrame([{"matriz":"componentes",**{k:v for k,v in comp_ahp.items() if k!="weights"}},{"matriz":"hidrologia",**{k:v for k,v in hydro_ahp.items() if k!="weights"}}]).to_string(index=False), "",
        "Las matrices son juicios conceptuales experimentales aprobados metodológicamente, no resultados de consulta formal a expertos.", "",
        "## Ponderaciones de los siete modelos", "",
        pd.DataFrame(weight_rows).pivot(index="factor",columns="modelo",values="peso").reindex(FACTORS).to_string(), "",
        "Pesos agregados por componente:", "",
        pd.DataFrame(comp_rows).pivot(index="componente",columns="modelo",values="peso_agregado").reindex(COMPONENTS).to_string(), "",
        "## Pesos CRITIC", "", critic_table.to_string(index=False), "",
        "CRITIC usa desviación estándar poblacional y correlaciones Pearson calculadas en factores normalizados B–T2. Su variabilidad/conflicto estadístico no equivale necesariamente a importancia física ni capacidad predictiva. No se calcularon pruebas de significancia bajo independencia espacial.", "",
        "## Estadísticas de los 11 índices", "", pd.DataFrame(stats_rows).to_string(index=False), "",
        "## Superficie municipal por clase", "", class_table.to_string(index=False), "",
        "## Comparación de modelos y coincidencia espacial", "", pd.DataFrame(compare_rows).to_string(index=False), "",
        pd.DataFrame(jaccard_rows).to_string(index=False), "",
        "## Sensibilidad a la normalización", "", pd.DataFrame(norm_rows).to_string(index=False), "",
        "Las variantes A/C modifican simultáneamente los cuatro factores continuos y conservan H2–T2, sin recalcular pesos.", "",
        "## Incertidumbre edafológica", "",
        f"Área según máscara: {int(uncertainty.sum()):,} celdas ({uncertainty.sum()*100/CELLS:.3f} %, aproximadamente {uncertainty.sum()*225/1e6:.3f} km²). Sensibilidad T1/T2/T3 con pesos H2 fijos:", "",
        pd.DataFrame(sens_edaph).to_string(index=False), "",
        f"Se verificó que los cambios fuera de la máscara son cero. El máximo T1–T3 observado fue {float(np.nanmax(texdiff[valid])):.8f}; el límite teórico 0.50 × peso H2 de textura es {theoretical:.8f}.", "",
        "## Interpretación, límites y recomendación", "",
        "Los índices representan susceptibilidad territorial relativa experimental con énfasis conceptual fluvial. No representan probabilidad, peligro hidrometeorológico, profundidad, periodo de retorno ni riesgo; no incluyen exposición, vulnerabilidad ni precipitación. Los pesos AHP y modelos híbridos no están calibrados; CRITIC depende de distribución y correlación. La fuente temática INEGI a 1:250,000 no adquiere precisión de 15 m por rasterización. Comparar modelos es sensibilidad, no validación predictiva. El consenso es el conteo de siete modelos que clasifican alto/muy alto, no probabilidad ni validación independiente.", "",
        "No se seleccionó un modelo ganador. Antes de cualquier uso predictivo se recomienda contrastar con evidencia independiente de inundaciones observadas y justificar umbrales, factores y pesos.", "",
        "Referencias metodológicas: Saaty (1980), *The Analytic Hierarchy Process*; Diakoulaki, Mavrotas y Papayannakis (1995), CRITIC, DOI 10.1016/0305-0548(94)00059-H; Malczewski (1999), *GIS and Multicriteria Decision Analysis*.", "",
        "## Archivos", "", f"Productos bajo `{out}`; las tablas completas, mapas, parámetros y rutas están en las subcarpetas y el manifiesto."
    ]
    (out/"informe_etapa_4_4.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    params_out={"configuracion":params,"pesos_completos":weights,"pesos_por_componente":components,"orden_factores":FACTORS,"fuente_manifest":str(manifest_path)}
    (out/"parametros_modelo.json").write_text(json.dumps(params_out,ensure_ascii=False,indent=2),encoding="utf-8")
    products=[str(p) for p in out.rglob("*") if p.is_file()]
    manifest_out={"run_id":run_id,"created_utc":datetime.now(timezone.utc).isoformat(),"source_manifest":str(manifest_path),"input_rasters":{k:str(v) for k,v in paths.items()},"grid":{"crs":"EPSG:6368","width":WIDTH,"height":HEIGHT,"resolution_m":RES,"municipal_cells":CELLS,"nominal_area_km2":CELLS*RES*RES/1e6},"weights":weights,"components":components,"ahp_consistency":{"components":{"lambda_max":comp_ahp["lambda_max"],"CI":comp_ahp["ci"],"CR":comp_ahp["cr"]},"hydrology":{"lambda_max":hydro_ahp["lambda_max"],"CI":hydro_ahp["ci"],"CR":hydro_ahp["cr"]}},"critic":{"sigma":critic["sigma"].tolist(),"conflict":critic["conflict"].tolist(),"information":critic["information"].tolist()},"n_indices":len(indices),"uncertainty_cells":int(uncertainty.sum()),"products":products,"limitations":["Experimental, not calibrated or predictive probability.","INEGI thematic scale remains 1:250000 despite 15 m raster grid.","No exposure, vulnerability, precipitation, return periods or validation data included."]}
    (out/"manifiesto_susceptibilidad.json").write_text(json.dumps(manifest_out,ensure_ascii=False,indent=2),encoding="utf-8")
    return out

