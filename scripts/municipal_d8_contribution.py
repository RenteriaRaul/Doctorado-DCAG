"""Delinea celdas cuyo flujo D8 alcanza el drenaje potencial municipal.

Usa exclusivamente productos hidrológicos existentes: D8, red potencial,
cuadrícula de referencia y límite municipal. No recalcula hidrología regional.
"""
from __future__ import annotations

import json
import math
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, transform as window_transform

from scripts.hydrological_validation import D8_OFFSETS, DEFAULT_SUBBASINS


def trace_upstream_seeds(direction, seeds, width, height, batch_size=250_000,
                         catchment=None, queue=None):
    """Return all valid cells whose D8 path reaches any seed cell.

    `direction` is a flat array in Whitebox native pointer encoding and uses
    255 for NoData. Optional output arrays may be memory maps for large grids.
    """
    n = int(width) * int(height)
    if width < 1 or height < 1 or len(direction) != n:
        raise ValueError("Dimensiones incompatibles con la dirección D8.")
    if batch_size < 1:
        raise ValueError("batch_size debe ser positivo.")
    if catchment is None:
        catchment = np.zeros(n, dtype=np.uint8)
    if queue is None:
        queue = np.empty(n, dtype=np.uint32)
    if len(catchment) != n or len(queue) != n:
        raise ValueError("Los arreglos de salida deben cubrir toda la cuadrícula.")
    seed_ids = np.unique(np.asarray(seeds, dtype=np.int64))
    if seed_ids.size == 0:
        raise ValueError("No hay celdas de salida válidas.")
    if seed_ids[0] < 0 or seed_ids[-1] >= n:
        raise ValueError("Índice de salida fuera de la cuadrícula.")
    if np.any(np.asarray(direction)[seed_ids] == 255):
        raise ValueError("Una celda de salida coincide con NoData D8.")
    catchment[:] = 0
    catchment[seed_ids] = 1
    queue[:seed_ids.size] = seed_ids.astype(np.uint32)
    read, write = 0, int(seed_ids.size)
    while read < write:
        stop = min(read + batch_size, write)
        targets = np.asarray(queue[read:stop], dtype=np.int64)
        target_rows, target_cols = targets // width, targets % width
        for code, (dr, dc) in D8_OFFSETS.items():
            src_rows, src_cols = target_rows - dr, target_cols - dc
            inside = ((src_rows >= 0) & (src_rows < height) &
                      (src_cols >= 0) & (src_cols < width))
            if not inside.any():
                continue
            source_ids = src_rows[inside] * width + src_cols[inside]
            eligible = ((np.asarray(direction)[source_ids] == code) &
                        (np.asarray(catchment)[source_ids] == 0))
            if eligible.any():
                sources = source_ids[eligible]
                if write + sources.size > n:
                    raise RuntimeError("La cola excede la cantidad de celdas de la cuadrícula.")
                catchment[sources] = 1
                queue[write:write + sources.size] = sources.astype(np.uint32)
                write += int(sources.size)
        read = stop
    if hasattr(catchment, "flush"):
        catchment.flush()
    if hasattr(queue, "flush"):
        queue.flush()
    return catchment, write


def _aligned(reference, candidate, label):
    if (candidate.crs != reference.crs or candidate.transform != reference.transform or
            candidate.width != reference.width or candidate.height != reference.height or
            candidate.count != 1):
        raise ValueError(f"{label} no coincide exactamente con la cuadrícula de referencia.")


def delineate_municipal_contributors(reference_path, d8_path, potential_drainage_path,
                                     hydrography_gpkg, output_dir, municipality_layer="limite_municipal",
                                     subbasins_layer="subcuencas_regionales", block_rows=128,
                                     batch_size=250_000, run_id=None):
    """Write a D8 contributing-area raster to potential drainage in a municipality."""
    reference_path, d8_path = Path(reference_path), Path(d8_path)
    potential_drainage_path, hydrography_gpkg = Path(potential_drainage_path), Path(hydrography_gpkg)
    output_dir = Path(output_dir)
    run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    tif_path = output_dir / "area_contribuyente_d8_villa_de_alvarez.tif"
    png_path = output_dir / "area_contribuyente_d8_villa_de_alvarez.png"
    csv_path = output_dir / "superficie_contribuyente_por_subcuenca.csv"
    manifest_path = output_dir / "manifiesto_area_contribuyente_d8.json"
    if any(p.exists() for p in (tif_path, png_path, csv_path, manifest_path)):
        raise FileExistsError("La carpeta ya contiene productos de delimitación; no se sobrescribe.")
    if block_rows < 1:
        raise ValueError("block_rows debe ser positivo.")
    for p in (reference_path, d8_path, potential_drainage_path, hydrography_gpkg):
        if not p.exists():
            raise FileNotFoundError(p)

    municipality = gpd.read_file(hydrography_gpkg, layer=municipality_layer)
    subbasins = gpd.read_file(hydrography_gpkg, layer=subbasins_layer)
    if municipality.crs is None or subbasins.crs is None:
        raise ValueError("Las capas territoriales deben declarar CRS.")
    with rasterio.open(reference_path) as ref, rasterio.open(d8_path) as d8, \
            rasterio.open(potential_drainage_path) as drainage:
        if ref.crs is None or not ref.crs.is_projected:
            raise ValueError("La cuadrícula de referencia requiere CRS proyectado.")
        unit = (ref.crs.linear_units or "").lower()
        if unit not in {"meter", "metre", "meters", "metres"}:
            raise ValueError("La cuadrícula de referencia no declara unidades métricas.")
        _aligned(ref, d8, "D8")
        _aligned(ref, drainage, "Red de drenaje potencial")
        municipality = municipality.to_crs(ref.crs)
        subbasins = subbasins.to_crs(ref.crs)
        if municipality.empty or any(g is None or g.is_empty or not g.is_valid for g in municipality.geometry):
            raise ValueError("La capa municipal está vacía o contiene geometría inválida.")
        if "_dcag_subbasin" not in subbasins.columns:
            raise ValueError("Falta el identificador de subcuenca _dcag_subbasin.")
        subbasins = subbasins[subbasins._dcag_subbasin.astype(str).isin(DEFAULT_SUBBASINS)].copy()
        if set(subbasins._dcag_subbasin.astype(str)) != set(DEFAULT_SUBBASINS):
            raise ValueError("No están presentes las cinco subcuencas regionales configuradas.")

        width, height = ref.width, ref.height
        n = width * height
        profile = ref.profile.copy()
        transform, crs = ref.transform, ref.crs
        municipality_shapes = [(g, 1) for g in municipality.geometry]
        basin_shapes = [(row.geometry, idx + 1) for idx, row in enumerate(
            subbasins.set_index("_dcag_subbasin").loc[list(DEFAULT_SUBBASINS)].reset_index().itertuples())]
        basin_names = list(DEFAULT_SUBBASINS)
        output_dir.mkdir(parents=True, exist_ok=True)
        scratch = output_dir / f".scratch_{uuid.uuid4().hex}"
        scratch.mkdir()
        try:
            direction = np.memmap(scratch / "d8.bin", mode="w+", dtype=np.uint8, shape=(n,))
            seeds = []
            valid_d8_total = 0
            for row0 in range(0, height, block_rows):
                h = min(block_rows, height - row0)
                win = Window(0, row0, width, h)
                d8_block = d8.read(1, window=win)
                d8_valid = d8.read_masks(1, window=win) > 0
                if np.any(d8_valid & (ref.read_masks(1, window=win) == 0)):
                    raise ValueError("El D8 declara celdas válidas fuera de la cobertura del MDE de referencia.")
                valid_d8_total += int(d8_valid.sum())
                allowed = np.isin(d8_block, (0, *D8_OFFSETS.keys()))
                if np.any(d8_valid & ~allowed):
                    bad = np.unique(d8_block[d8_valid & ~allowed])[:10].tolist()
                    raise ValueError(f"Códigos D8 no reconocidos: {bad}")
                direction[row0 * width:(row0 + h) * width] = np.where(d8_valid, d8_block, 255).astype(np.uint8).ravel()
                net = drainage.read(1, window=win)
                net_valid = drainage.read_masks(1, window=win) > 0
                if np.any(net_valid & ~np.isin(net, (0, 1))):
                    raise ValueError("La red potencial debe codificarse 0/1 en sus celdas válidas.")
                muni = rasterize(municipality_shapes, out_shape=(h, width),
                                 transform=window_transform(win, transform), fill=0,
                                 all_touched=False, dtype="uint8") > 0
                seed_local = muni & net_valid & (net > 0) & d8_valid
                local_ids = np.flatnonzero(seed_local.ravel()).astype(np.int64) + row0 * width
                if local_ids.size:
                    seeds.extend(local_ids.tolist())
            direction.flush()
            if not seeds:
                raise ValueError("La red potencial no intersecta celdas D8 válidas dentro del municipio.")

            catchment = np.memmap(scratch / "catchment.bin", mode="w+", dtype=np.uint8, shape=(n,))
            queue = np.memmap(scratch / "queue.bin", mode="w+", dtype=np.uint32, shape=(n,))
            catchment, contributing_cells = trace_upstream_seeds(
                direction, seeds, width, height, batch_size, catchment, queue)

            counts = {name: 0 for name in basin_names}
            counts["exterior_a_subcuencas_configuradas"] = 0
            municipality_cells = 0
            contributing_municipal_cells = 0
            contributing_exterior_cells = 0
            profile.update(driver="GTiff", count=1, dtype="uint8", nodata=255, compress="lzw",
                           tiled=True, blockxsize=256, blockysize=256)
            with rasterio.open(tif_path, "w", **profile) as dst:
                for row0 in range(0, height, block_rows):
                    h = min(block_rows, height - row0)
                    win = Window(0, row0, width, h)
                    valid = d8.read_masks(1, window=win) > 0
                    direction_valid = np.asarray(direction[row0 * width:(row0 + h) * width]).reshape(h, width) != 255
                    valid &= direction_valid
                    area = np.asarray(catchment[row0 * width:(row0 + h) * width]).reshape(h, width) > 0
                    dst.write(np.where(valid, area.astype(np.uint8), 255).astype(np.uint8), 1, window=win)
                    muni = rasterize(municipality_shapes, out_shape=(h, width),
                                     transform=window_transform(win, transform), fill=0,
                                     all_touched=False, dtype="uint8") > 0
                    municipality_cells += int(np.count_nonzero(muni & valid))
                    contributing_municipal_cells += int(np.count_nonzero(area & valid & muni))
                    contributing_exterior_cells += int(np.count_nonzero(area & valid & ~muni))
                    labels = rasterize(basin_shapes, out_shape=(h, width),
                                       transform=window_transform(win, transform), fill=0,
                                       all_touched=False, dtype="uint8")
                    for idx, name in enumerate(basin_names, 1):
                        counts[name] += int(np.count_nonzero(area & valid & (labels == idx)))
                    counts["exterior_a_subcuencas_configuradas"] += int(np.count_nonzero(area & valid & (labels == 0)))

            pixel_area = abs(transform.a * transform.e - transform.b * transform.d)
            rows = [{"subcuenca": key, "celdas_contribuyentes": value,
                     "superficie_km2": value * pixel_area / 1e6} for key, value in counts.items()]
            import pandas as pd
            pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")

            with rasterio.open(tif_path) as ds:
                scale = min(1.0, 1800 / max(width, height))
                small = ds.read(1, out_shape=(max(1, round(height * scale)), max(1, round(width * scale))),
                                resampling=rasterio.enums.Resampling.nearest, masked=True)
                bounds = ds.bounds
            fig, ax = plt.subplots(figsize=(10, 8), constrained_layout=True)
            ax.imshow(small, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
                      origin="upper", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            municipality.boundary.plot(ax=ax, color="#c51b7d", linewidth=1.4, label="Villa de Álvarez")
            ax.set_title("Aporte D8 a la red potencial dentro de Villa de Álvarez")
            ax.set_xlabel(f"Este ({crs.linear_units})")
            ax.set_ylabel(f"Norte ({crs.linear_units})")
            ax.legend(loc="lower right")
            fig.savefig(png_path, dpi=180)
            plt.close(fig)

            valid_pixels = valid_d8_total
            summary = {
                "run_id": run_id, "generado_utc": datetime.now(timezone.utc).isoformat(),
                "metodo": "Propagación inversa global sobre D8 desde celdas de red potencial dentro del polígono municipal; unión de contribuyentes a cualquiera de esas celdas.",
                "semantica": "No es una simulación hidrodinámica ni un mapa de inundación; es conectividad topográfica D8.",
                "entradas": {"reference_dem": str(reference_path), "d8": str(d8_path),
                             "potential_drainage": str(potential_drainage_path), "hydrography_gpkg": str(hydrography_gpkg)},
                "cuadricula": {"crs": crs.to_string(), "width": width, "height": height,
                               "transform": list(transform)[:6], "resolucion": list(ref.res),
                               "nodata_d8": d8.nodata},
                "seleccion_puntos_salida": "Red potencial 95 rasterizada 0/1, intersección con límite municipal por centro de celda; solo celdas D8 válidas.",
                "conteos": {"celdas_D8_validas": valid_pixels, "celdas_salida_municipales": len(np.unique(seeds)),
                            "celdas_municipales_validas": municipality_cells,
                            "celdas_contribuyentes_dentro_municipio": contributing_municipal_cells,
                            "celdas_contribuyentes_union": contributing_cells,
                            "superficie_contribuyente_km2": contributing_cells * pixel_area / 1e6,
                            "celdas_contribuyentes_exteriores_al_municipio": contributing_exterior_cells,
                            "superficie_contribuyente_exterior_km2": contributing_exterior_cells * pixel_area / 1e6},
                "superficie_por_subcuenca": rows,
                "restricciones": ["La red 95 es drenaje potencial, no una observación de cauces; las salidas dependen de su rasterización/intersección con el municipio.",
                                  "El resultado depende del D8 y del acondicionamiento regional ya ejecutado; no se recalcularon.",
                                  "La extensión del producto se limita al MDE regional; rutas que salen del dominio no se recuperan.",
                                  "El área combinada es la unión de celdas que alcanzan cualquier píxel de drenaje potencial municipal; no separa hidrogramas ni estima caudales."],
                "productos": {"raster": str(tif_path), "mapa": str(png_path), "tabla_subcuencas": str(csv_path)}
            }
            manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            return summary
        finally:
            for name in ("direction", "catchment", "queue"):
                obj = locals().get(name)
                if obj is not None and hasattr(obj, "_mmap"):
                    obj._mmap.close()
            import shutil
            shutil.rmtree(scratch, ignore_errors=True)
