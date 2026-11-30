"""Reusable spatial operations for prioritised urban infrastructure reporting."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

import numpy as np
from rasterio.features import shapes
from scipy.ndimage import label
from shapely.geometry import shape
from shapely.ops import unary_union


def unique_line_groups(records: Iterable[Mapping], id_field: str):
    """Dissolve duplicate/overlapping line features by official identifier."""
    grouped=defaultdict(list)
    for row in records:
        key=row.get(id_field)
        if key is None or str(key).strip()=="":
            raise ValueError(f"Missing official line identifier {id_field}")
        geom=row.get("geometry")
        if geom is not None and not geom.is_empty: grouped[str(key)].append(dict(row))
    result=[]
    for key,rows in grouped.items():
        geom=unary_union([r["geometry"] for r in rows])
        base=dict(rows[0]); base[id_field]=key; base["geometry"]=geom
        base["source_feature_count"]=len(rows)
        result.append(base)
    return result


def line_length_summary(line, domain, priority):
    """Length once per dissolved line identifier, clipped to domain/priority unions."""
    in_domain=line.intersection(domain)
    in_priority=in_domain.intersection(priority)
    total=float(in_domain.length)
    coincident=float(in_priority.length)
    return {"length_domain_m":total,"length_priority_m":coincident,
            "priority_percent":100*coincident/total if total else 0.0,
            "priority_geometry":in_priority}


def polygon_raster_summary(values, valid, domain, priority, *, cell_area_m2):
    """Pixel-count area summary; valid nonpriority cells and NoData remain distinct."""
    values=np.asarray(values)
    domain=np.asarray(domain,dtype=bool)
    valid=np.asarray(valid,dtype=bool)&domain
    priority=np.asarray(priority,dtype=bool)&domain
    if not (values.shape==valid.shape==domain.shape==priority.shape):
        raise ValueError("Raster summary arrays must have the same shape")
    valid_cells=int(valid.sum()); nodata=int((domain&~valid).sum())
    priority_cells=int((priority&valid).sum())
    sample=np.asarray(values,dtype=float)[valid]
    return {"domain_cells":int(domain.sum()),"valid_cells":valid_cells,"nodata_cells":nodata,
            "no_priority_cells":int((valid&~priority).sum()),"priority_cells":priority_cells,
            "domain_area_km2":int(domain.sum())*cell_area_m2/1e6,
            "valid_area_km2":valid_cells*cell_area_m2/1e6,
            "nodata_area_km2":nodata*cell_area_m2/1e6,
            "priority_area_km2":priority_cells*cell_area_m2/1e6,
            "priority_percent_valid":100*priority_cells/valid_cells if valid_cells else None,
            "mean":float(sample.mean()) if sample.size else None,
            "minimum":float(sample.min()) if sample.size else None,
            "maximum":float(sample.max()) if sample.size else None}


def priority_components(mask, *, connectivity=8):
    """Label raster cells in reproducible descending-size order (S001...)."""
    mask=np.asarray(mask,dtype=bool)
    if mask.ndim!=2: raise ValueError("Priority mask must be 2D")
    if connectivity not in (4,8): raise ValueError("Connectivity must be 4 or 8")
    structure=np.array([[0,1,0],[1,1,1],[0,1,0]],dtype=np.uint8)
    if connectivity==8: structure[:]=1
    raw,n=label(mask,structure=structure)
    parts=[]
    for raw_id in range(1,n+1):
        rr,cc=np.where(raw==raw_id)
        parts.append((raw_id,len(rr),int(rr.min()),int(cc.min()),float(rr.mean()),float(cc.mean())))
    parts.sort(key=lambda x:(-x[1],x[2],x[3]))
    out=np.zeros(mask.shape,dtype=np.uint16); catalog=[]
    for rank,(raw_id,cells,rmin,cmin,rmean,cmean) in enumerate(parts,1):
        out[raw==raw_id]=rank
        catalog.append({"sector_id":f"S{rank:03d}","label":rank,"cells":cells,
                        "row_min":rmin,"col_min":cmin,"row_mean":rmean,"col_mean":cmean})
    return out,catalog


def polygonize_components(labels, transform):
    """Convert a labelled grid to one dissolved geometry per positive label."""
    labels=np.asarray(labels)
    result=defaultdict(list)
    for geom,value in shapes(labels.astype(np.int32),mask=labels>0,transform=transform,connectivity=8):
        result[int(value)].append(shape(geom))
    return {key:unary_union(geoms) for key,geoms in result.items()}


def representative_inside(geometry):
    """Return a deterministic point guaranteed to lie inside a nonempty geometry."""
    if geometry is None or geometry.is_empty: raise ValueError("Cannot represent an empty geometry")
    return geometry.representative_point()


def deduplicate_candidates(candidates, *, tolerance_m=15.0):
    """Merge nearby candidate points while retaining every criterion and source ID."""
    groups=[]
    for source in candidates:
        row=dict(source); geom=row.get("geometry")
        if geom is None or geom.is_empty: continue
        match=next((g for g in groups if g["geometry"].distance(geom)<=tolerance_m),None)
        if match is None:
            row["criteria_set"]={str(row.get("criterion","candidate"))}
            row["road_id_set"]={str(row["road_id"])} if row.get("road_id") else set()
            row["stream_id_set"]={str(row["stream_id"])} if row.get("stream_id") else set()
            row["sector_id_set"]={str(row["sector_id"])} if row.get("sector_id") else set()
            distances=[float(row[k]) for k in ("distance_to_stream_m","distance_stream_m") if row.get(k) is not None]
            row["distance_to_stream_m"]=min(distances) if distances else None
            groups.append(row)
        else:
            match["criteria_set"].add(str(row.get("criterion","candidate")))
            for fld,key in (("road_id","road_id_set"),("stream_id","stream_id_set"),("sector_id","sector_id_set")):
                if row.get(fld): match[key].add(str(row[fld]))
            distances=[float(row[k]) for k in ("distance_to_stream_m","distance_stream_m") if row.get(k) is not None]
            if distances:
                prior=match.get("distance_to_stream_m")
                match["distance_to_stream_m"]=min(([float(prior)] if prior is not None else [])+distances)
            # The first deterministic candidate coordinate is retained; sources are merged.
    for row in groups:
        for key in ("criteria_set","road_id_set","stream_id_set","sector_id_set"):
            row[key]=";".join(sorted(row[key]))
    return groups


def normalize_road_name(name, official_id):
    """Preserve an absent official name explicitly; never infer one."""
    text="" if name is None else str(name).strip()
    if text.lower() in ("", "nan", "none", "ninguno", "sin nombre"):
        return f"Sin nombre (CVEVIAL {official_id})"
    return text
