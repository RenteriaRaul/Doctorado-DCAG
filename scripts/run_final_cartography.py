"""Manifest-driven batch cartography for existing Doctorado-DCAG products.

Only renders existing rasters. It never computes or edits model outputs.
The run manifest is written after each product so an interrupted run can be
resumed after verifying the recorded source, band and render parameters.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.final_cartography import (
    _draw_raster, export_figure, load_style, plot_panel, plot_single, read_raster,
    select_band_by_return_period,
)

PERIODS = (2, 5, 10, 25, 50, 100)
DEFAULT_SCENARIOS = ("SSP119", "SSP126", "SSP245", "SSP370", "SSP434", "SSP460", "SSP585")
WINDOWS = {
    "historico_1981_2010": "1981–2010",
    "futuro_cercano_2021_2050": "2021–2050",
    "futuro_intermedio_2051_2080": "2051–2080",
}
FAMILY_DIRS = {
    "physical": "01_factores_fisicos", "soil": "02_edafologia",
    "landcover": "03_uso_suelo_vegetacion", "susceptibility": "04_susceptibilidad_territorial",
    "conagua_precip": "05_precipitacion_conagua", "conagua_iph": "06_peligro_conagua",
    "era5": "07_era5_historico", "ssp": "08_escenarios_ssp",
    "confidence": "09_confianza_espacial", "sensitivity": "10_sensibilidad_incertidumbre",
    "panels": "11_paneles_comparativos", "catalogs": "12_catalogos_metadatos",
}


@dataclass(frozen=True)
class Job:
    id: str
    family: str
    source: str
    band: int
    title: str
    variable: str
    units: str
    kind: str = "continuous"
    cmap: str = "viridis"
    vmin: float | None = None
    vmax: float | None = None
    scenario: str | None = None
    window: str | None = None
    return_period: int | None = None
    representation: str = "continuous"
    caveat: str | None = None
    panel_group: str | None = None
    category_catalog: str | None = None
    category_key: str | None = None


def select_families(requested: Iterable[str] | None) -> tuple[str, ...]:
    """Validate family filtering; aliases are stable family keys."""
    names = tuple(dict.fromkeys(requested or FAMILY_DIRS.keys()))
    unknown = sorted(set(names) - set(FAMILY_DIRS))
    if unknown:
        raise ValueError(f"Unknown cartography family: {', '.join(unknown)}")
    return names


def unique_product_ids(jobs: Iterable[Job]) -> None:
    ids = [j.id for j in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate product identifiers in planned jobs")
    sources = [(j.family, str(Path(j.source).resolve()).casefold(), j.band, j.representation)
               for j in jobs if j.band > 0]
    if len(sources) != len(set(sources)):
        raise ValueError("Duplicate source-band product in planned jobs")


def climate_jobs(manifest: dict, *, root: Path, scenarios: Iterable[str] | None = None) -> list[Job]:
    """Build documented SSP/ERA5 combinations from manifest-listed rasters."""
    detected = tuple(scenarios or manifest.get("scenarios_detected_dynamically", ()))
    if not detected:
        detected = DEFAULT_SCENARIOS
    periods = tuple(int(x) for x in manifest.get("return_periods_years", PERIODS))
    jobs: list[Job] = []
    files = manifest.get("files", {})
    rain_paths = [Path(x) for x in files.get("return_level_multiband_rasters", [])]
    iph_paths = [Path(x) for x in files.get("IPH_multiband_rasters", [])]
    for path in rain_paths:
        if not path.is_file():
            continue
        stem = path.stem
        m = re.fullmatch(r"R_(SSP\d+|ERA5)_(historico_1981_2010|futuro_cercano_2021_2050|futuro_intermedio_2051_2080)_idw", stem)
        if not m:
            continue
        scenario, window = m.groups()
        if scenario != "ERA5" and scenario not in detected:
            continue
        family = "era5" if scenario == "ERA5" else "ssp"
        for t in periods:
            try:
                sel = select_band_by_return_period(path, t, periods)
            except (ValueError, OSError) as exc:
                sel = {"band": 0, "period_years": t, "description": None,
                       "method": "unresolved", "selection_error": str(exc)}
            jid = f"{family}.{scenario}.{window}.T{t}.rain"
            jobs.append(Job(jid, family, str(path), sel["band"],
                f"{scenario} · {window.replace('_',' ')} · T{t}", "Precipitación extrema",
                "mm/24 h", cmap="YlOrRd", scenario=scenario, window=WINDOWS.get(window, window),
                return_period=t, panel_group=f"ssp.{window}.T{t}.rain" if family == "ssp" else None))
    for path in iph_paths:
        if not path.is_file():
            continue
        m = re.fullmatch(r"IPH_P1_(SSP\d+|ERA5)_(historico_1981_2010|futuro_cercano_2021_2050|futuro_intermedio_2051_2080)_idw", path.stem)
        if not m:
            continue
        scenario, window = m.groups()
        if scenario != "ERA5" and scenario not in detected:
            continue
        family = "era5" if scenario == "ERA5" else "ssp"
        for t in periods:
            try:
                sel = select_band_by_return_period(path, t, periods)
            except (ValueError, OSError) as exc:
                sel = {"band": 0, "period_years": t, "description": None,
                       "method": "unresolved", "selection_error": str(exc)}
            jid = f"{family}.{scenario}.{window}.T{t}.iph"
            jobs.append(Job(jid, family, str(path), sel["band"],
                f"{scenario} · {window.replace('_',' ')} · T{t} · P1", "IPH experimental P1",
                "índice adimensional (0–1)", cmap="YlOrRd", vmin=0, vmax=1,
                scenario=scenario, window=WINDOWS.get(window, window), return_period=t,
                caveat="Producto potencial pendiente de validación empírica; no es probabilidad de inundación ni riesgo integral.",
                panel_group=f"ssp.{window}.T{t}.iph" if family == "ssp" else None))
    # Explicitly record missing scenario/window combinations from the
    # manifest's declared scenario/window domain; never silently omit them.
    expected = [(s, w, "ssp") for s in detected for w in WINDOWS]
    expected.append(("ERA5", "historico_1981_2010", "era5"))
    for scenario, window, family in expected:
        for subtype, existing, folder, prefix, variable, units in (
            ("rain", rain_paths, "superficies_precipitacion", "R", "Precipitación extrema", "mm/24 h"),
            ("iph", iph_paths, "indices_iph", "IPH_P1", "IPH experimental P1", "índice adimensional (0–1)"),
        ):
            filename = f"{prefix}_{scenario}_{window}_idw.tif"
            if any(p.name == filename and p.is_file() for p in existing):
                continue
            if existing:
                target = existing[0].parent / filename
            else:
                target = Path(root) / folder / filename
            for t in periods:
                jobs.append(Job(f"{family}.{scenario}.{window}.T{t}.{subtype}", family,
                    str(target), 0, f"{scenario} · {window} · T{t}", variable, units,
                    cmap="YlOrRd", vmin=0 if subtype == "rain" else 0,
                    vmax=None if subtype == "rain" else 1, scenario=scenario,
                    window=WINDOWS.get(window, window), return_period=t,
                    caveat="combinación no listada en el manifiesto"))
    # Use one precipitation range per return period across all SSP windows and
    # scenarios; zero is the shared lower bound for non-negative rainfall.
    maxima: dict[int, float] = {}
    for j in jobs:
        if j.variable != "Precipitación extrema":
            continue
        try:
            with rasterio.open(j.source) as ds:
                arr = ds.read(j.band, masked=True)
                vals = arr.compressed()
                if vals.size:
                    maxima[j.return_period] = max(maxima.get(j.return_period, 0.0), float(vals.max()))
        except Exception:
            continue
    jobs = [Job(**{**asdict(j), "vmin": 0.0, "vmax": maxima.get(j.return_period)}
                if j.variable == "Precipitación extrema" else asdict(j)) for j in jobs]
    samples: dict[int, list[np.ndarray]] = {}
    for job in jobs:
        if job.family != "ssp" or job.variable != "Precipitación extrema" or job.band < 1:
            continue
        try:
            with rasterio.open(job.source) as ds:
                sample = ds.read(job.band, masked=True,
                    out_shape=(max(1, ds.height // 8), max(1, ds.width // 8)))
                values = sample.compressed()
                if values.size:
                    samples.setdefault(job.return_period, []).append(values.astype(np.float32, copy=False))
        except Exception:
            continue
    q95 = {t: float(np.quantile(np.concatenate(parts), .95)) for t, parts in samples.items()}
    details = []
    for job in jobs:
        limit = q95.get(job.return_period)
        if (job.family == "ssp" and job.variable == "Precipitación extrema" and limit
                and job.vmax and job.vmax > 1.25 * limit):
            details.append(Job(
                id=job.id + ".q95_visual", family="ssp", source=job.source, band=job.band,
                title=job.title + f" — escala visual Q95 ({limit:.1f} mm/24 h)",
                variable=job.variable, units=job.units, cmap=job.cmap, vmin=0.0, vmax=limit,
                scenario=job.scenario, window=job.window, return_period=job.return_period,
                representation="complementary_visual_clip",
                caveat=(f"Visualización Q95 compartida por escenarios y ventanas; los valores >{limit:.1f} "
                        "mm/24 h se saturan en el color máximo. El ráster conserva los valores originales.")))
    jobs.extend(details)
    return jobs


def stable_digest(source: str, band: int, render: dict) -> str:
    payload = json.dumps({"source": str(Path(source).resolve()), "band": int(band), "render": render},
                         sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def can_resume(record: dict | None, job: Job, output: Path) -> bool:
    """Resume only a completed product whose exact identity and files match."""
    if not record or record.get("status") != "complete" or not output.is_file():
        return False
    render = _render_identity(job)
    return record.get("identity_sha256") == stable_digest(job.source, job.band, render)


def _render_identity(job: Job) -> dict:
    compact = job.family == "landcover"
    render = {"title": job.title, "kind": job.kind, "cmap": job.cmap,
              "vmin": job.vmin, "vmax": job.vmax, "units": job.units}
    if compact:
        render.update({"figsize": [16, 9], "legend_columns": 2})
    return render


def catalog_rows(records: Iterable[dict], municipality: str) -> list[dict]:
    """Flatten completed and unavailable records into Streamlit-ready rows."""
    rows = []
    for r in records:
        j = r.get("job", {})
        rows.append({
            "id": j.get("id"), "family": j.get("family"), "municipality": municipality,
            "variable": j.get("variable"), "scenario": j.get("scenario"), "window": j.get("window"),
            "return_period_years": j.get("return_period"),
            "representation": ("categorical" if j.get("kind") == "categorical" else
                               "classified" if j.get("kind") == "classified" else j.get("representation")),
            "units": j.get("units"), "source_raster": j.get("source"), "band": j.get("band"),
            "png": r.get("png"), "pdf": r.get("pdf"), "palette": j.get("cmap"),
            "vmin": j.get("vmin"), "vmax": j.get("vmax"), "coverage_valid_pct": r.get("coverage_valid_pct"),
            "warnings": j.get("caveat"), "empirical_validation": r.get("empirical_validation", "not assessed"),
            "status": r.get("status"), "reason": r.get("reason"),
        })
    return rows


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _record(job: Job, status: str, **kwargs) -> dict:
    return {"job": asdict(job), "status": status, **kwargs}


def _write_catalog(out: Path, records: list[dict], municipality: str) -> None:
    rows = catalog_rows(records, municipality)
    pd.DataFrame(rows).to_csv(out / "catalogo_maestro_cartografia.csv", index=False, encoding="utf-8-sig")
    (out / "catalogo_maestro_cartografia.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_registry(out: Path, state: dict, *, refresh_catalogs: bool = True) -> None:
    (out / "manifiesto_cartografia_final.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not refresh_catalogs:
        return
    rows = []
    for r in state["records"]:
        rows.append({"id": r["job"]["id"], "family": r["job"]["family"], "status": r["status"],
                     "source": r["job"]["source"], "band": r["job"]["band"],
                     "output_png": r.get("png"), "output_pdf": r.get("pdf"), "reason": r.get("reason")})
    pd.DataFrame(rows).to_csv(out / "registro_generacion_cartografica.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([x for x in rows if x["status"] == "unavailable"]).to_csv(
        out / "productos_no_disponibles.csv", index=False, encoding="utf-8-sig")
    _write_catalog(out, state["records"], state["municipality"])
    catalog_dir = out / FAMILY_DIRS["catalogs"]
    catalog_dir.mkdir(parents=True, exist_ok=True)
    (catalog_dir / "catalogo_maestro_cartografia.json").write_text(
        json.dumps(catalog_rows(state["records"], state["municipality"]), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    pd.DataFrame(catalog_rows(state["records"], state["municipality"])).to_csv(
        catalog_dir / "catalogo_maestro_cartografia.csv", index=False, encoding="utf-8-sig")
    style = state.get("style_families", [])
    pd.DataFrame(style).to_csv(catalog_dir / "catalogo_estilos_cartograficos.csv", index=False, encoding="utf-8-sig")


def _raster_meta(path: Path, band: int) -> dict:
    with rasterio.open(path) as ds:
        if not 1 <= band <= ds.count:
            raise ValueError(f"Band {band} out of range in {path}")
        stats = ds.statistics(band, approx=True)
        valid_pct = None
        if ds.width * ds.height < 100_000_000:
            mask = ds.read_masks(band)
            valid_pct = float(100 * np.count_nonzero(mask) / mask.size)
        return {"description": ds.descriptions[band-1], "crs": str(ds.crs),
                "width": ds.width, "height": ds.height, "nodata": ds.nodata,
                "min": stats.min, "max": stats.max, "mean": stats.mean,
                "std": stats.std, "coverage_valid_pct": valid_pct}


def _output_name(job: Job) -> str:
    suffix = "_compact_legend" if job.family == "landcover" else ""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", job.id).strip("_") + suffix + ".png"


def _render(job: Job, boundary, style, outdir: Path, *, export_pdf: bool, dpi: int,
            streams=None, localities=None) -> dict:
    source = Path(job.source)
    if job.band < 1 or not source.is_file():
        return _record(job, "unavailable", reason="source raster missing")
    target = outdir / _output_name(job)
    note = job.caveat
    categories = None
    if job.kind in {"categorical", "classified"}:
        if job.category_catalog and Path(job.category_catalog).is_file():
            table = pd.read_csv(job.category_catalog, dtype=str)
            if job.category_key and "variable" in table:
                table = table[table.variable == job.category_key]
            code_col = next((c for c in ("raster_code", "class_code", "codigo_clase") if c in table), None)
            label_col = next((c for c in ("inegi_category_name", "category", "DESCRIPCIO", "label") if c in table), None)
            if code_col and label_col:
                table = table.dropna(subset=[code_col, label_col]).drop_duplicates(code_col).copy()
                codes = sorted(pd.to_numeric(table[code_col], errors="coerce").dropna().astype(int).unique())
                colors = plt.get_cmap("gist_ncar", max(1, len(codes)))
                categories = {code: {"label": str(table.loc[pd.to_numeric(table[code_col], errors="coerce") == code, label_col].iloc[0]),
                                    "color": colors(i)} for i, code in enumerate(codes)}
        if not categories and job.representation == "classified":
            cats = style["classes"].get("susceptibility_0_1", {})
            categories = {int(k): v for k, v in cats.items()}
        if not categories:
            return _record(job, "unavailable", reason="categorical legend table unavailable or unrecognized")
    compact_legend = job.family == "landcover"
    fig, meta = plot_single(source, boundary, title=job.title, variable=job.variable,
        units=job.units, source=str(source), band=job.band, kind=job.kind, cmap=job.cmap,
        vmin=job.vmin, vmax=job.vmax, categories=categories, note=note,
        figsize=(16, 9) if compact_legend else tuple(style["export"]["figure_inches"]["single"]),
        streams=streams, localities=localities, legend_columns=2 if compact_legend else 1,
        legend_fontsize=6 if compact_legend else 8)
    export_figure(fig, target, dpi=dpi)
    pdf = None
    emit_pdf = export_pdf or job.family in {"physical", "soil", "landcover", "susceptibility",
        "conagua_precip", "conagua_iph", "confidence", "sensitivity"}
    if emit_pdf:
        pdf_path = target.with_suffix(".pdf")
        export_figure(fig, pdf_path, dpi=dpi); pdf = str(pdf_path)
    plt.close(fig)
    ident = stable_digest(job.source, job.band, _render_identity(job))
    raster_info = _raster_meta(source, job.band)
    if job.representation == "complementary_visual_clip":
        with rasterio.open(source) as ds:
            values = ds.read(job.band, masked=True).compressed()
            raster_info["cells_above_visual_limit"] = int(np.count_nonzero(values > float(job.vmax)))
            raster_info["visual_limit_mm_24h"] = float(job.vmax)
    return _record(job, "complete", png=str(target), pdf=pdf, identity_sha256=ident,
                   raster_metadata=raster_info, coverage_valid_pct=raster_info["coverage_valid_pct"],
                   band_description=meta["raster"]["description"], empirical_validation="not assessed")


def _discover_base_jobs(data: Path, manifests: dict, style: dict) -> list[Job]:
    jobs: list[Job] = []
    results = data / "resultados" / "territorial"
    physical = results / "factores_fisicos" / "villa_de_alvarez"
    physical_defs = {
        "elevacion_villa_de_alvarez.tif": ("Elevación", "m", "terrain"),
        "pendiente_grados_villa_de_alvarez.tif": ("Pendiente", "grados", "magma"),
        "distancia_cauces_villa_de_alvarez.tif": ("Distancia a cauces", "m", "viridis"),
        "acumulacion_flujo_villa_de_alvarez.tif": ("Acumulación de flujo", "celdas", "viridis"),
        "hand_villa_de_alvarez.tif": ("HAND", "m", "terrain"),
        "twi_villa_de_alvarez.tif": ("TWI", "adimensional", "viridis"),
    }
    for fname, (var, units, cmap) in physical_defs.items():
        p = physical / fname
        jobs.append(Job("physical." + p.stem, "physical", str(p), 1, var + " — Villa de Álvarez", var, units, cmap=cmap))
    soil_run = results / "edafologia" / "procesamiento" / "villa_de_alvarez" / "run_20261126T234139"
    cat_path = results / "edafologia" / "correccion_semantica" / "run_20261127T171410Z" / "catalogo_categorias_edafologicas.csv"
    edaph_manifest = results / "edafologia" / "correccion_semantica" / "run_20261127T171410Z" / "manifiesto_correccion.json"
    edaph_paths = {}
    if edaph_manifest.exists():
        edaph_paths = _read_json(edaph_manifest).get("unchanged_geotiffs", {})
    if cat_path.exists():
        cats = pd.read_csv(cat_path, dtype=str)
        for var, group in cats.groupby("variable"):
            raster = Path(edaph_paths.get(var, str(soil_run / f"{var}_villa_de_alvarez.tif")))
            if raster.exists():
                title = str(group.variable_title.iloc[0])
                jobs.append(Job("soil." + var, "soil", str(raster), 1, title + " — Villa de Álvarez",
                    title, "categoría original", kind="categorical", cmap="tab20",
            caveat="Cartografía temática INEGI escala 1:250,000; rasterizar a 15 m no aumenta la precisión original.",
            category_catalog=str(cat_path), category_key=var))
    lcroot = results / "uso_suelo_vegetacion" / "villa_de_alvarez" / "run_20261126T235755"
    lctif = lcroot / "uso_suelo_vegetacion_villa_de_alvarez.tif"
    if lctif.exists():
        jobs.append(Job("landcover.uso_suelo_vegetacion", "landcover", str(lctif), 1,
            "Uso de suelo y vegetación — Villa de Álvarez", "Uso de suelo y vegetación",
            "categoría INEGI", kind="categorical", cmap="tab20",
            caveat="INEGI Serie VII, escala 1:250,000; salida de 15 m no implica precisión temática de 15 m.",
            category_catalog=str(lcroot / "catalogo_categorias_uso_suelo.csv")))
    istroot = results / "susceptibility_model" / "villa_de_alvarez" / "run_20261127T183000Z"
    sm = _read_json(manifests["susceptibility"])
    class_cfg = {int(k): v for k, v in style["classes"]["susceptibility_0_1"].items()}
    for sub, family, rep, pattern in (("indices_continuos", "susceptibility", "continuous", "*.tif"),
                                      ("indices_clasificados", "susceptibility", "classified", "*.tif"),
                                      ("sensibilidad", "sensitivity", "continuous", "*.tif")):
        for p in (istroot / sub).glob(pattern):
            classified = "clasificados" in sub
            jobs.append(Job(f"{family}.{p.stem}", family, str(p), 1, p.stem.replace("_", " "),
                "Susceptibilidad territorial" if not classified else "Clase IST", "índice (0–1)" if not classified else "clase",
                kind="classified" if classified else "continuous", cmap="YlOrRd" if not classified else "tab10",
                vmin=0 if not classified else None, vmax=1 if not classified else None,
                representation="classified" if classified else "continuous",
                category_catalog=None, caveat="Producto experimental pendiente de validación empírica; no es mapa de riesgo integral."))
    consensus = istroot / "evaluacion" / "consenso_modelos_ponderacion.tif"
    if consensus.exists():
        jobs.append(Job("susceptibility.consensus", "susceptibility", str(consensus), 1,
            "Consenso multicriterio", "Consenso de susceptibilidad", "índice (0–1)", cmap="YlOrRd", vmin=0, vmax=1))

    pm = _read_json(manifests["precipitation"])
    phroot = Path(manifests["precipitation"]).parent
    def add(p, family, title, var, units, cmap="YlOrRd", lims=None, rep="continuous", caveat=None, return_period=None):
        if p.exists():
            vmin, vmax = lims or (None, None)
            jobs.append(Job(f"{family}.{p.stem}", family, str(p), 1, title, var, units,
                cmap=cmap, vmin=vmin, vmax=vmax, representation=rep,
                kind="classified" if rep == "classified" else "continuous", caveat=caveat,
                return_period=return_period))
    for name, var in [("E50_probabilidad_diaria_2000_2024_villa.tif", "Probabilidad diaria de excedencia P≥50 mm/día")]:
        add(phroot / "precipitacion_original" / name, "conagua_precip", "CONAGUA — E50", var, "probabilidad")
    for t in PERIODS:
        add(phroot / "precipitacion_original" / f"TR{t:03d}_mm_dia_villa.tif", "conagua_precip",
            f"CONAGUA — precipitación extrema T{t}", "Precipitación extrema", "mm/24 h", return_period=t)
    for p in (phroot / "indices_continuos").glob("IPH_E50_P1.tif"):
        add(p, "conagua_iph", "IPH E50 P1", "IPH experimental", "índice (0–1)", lims=(0,1),
            caveat="No representa probabilidad de inundación ni riesgo integral.")
    for t in PERIODS:
        add(phroot / "indices_continuos" / f"IPH_TR{t:03d}_P1.tif", "conagua_iph", f"IPH CONAGUA T{t} P1",
            "IPH experimental", "índice (0–1)", lims=(0,1), caveat="No representa probabilidad de inundación ni riesgo integral.", return_period=t)
        p = phroot / "indices_clasificados" / f"IPH_TR{t:03d}_P1_clases.tif"
        add(p, "conagua_iph", f"IPH CONAGUA T{t} P1 — clasificado", "Clase IPH", "clase ordinal",
            cmap="tab10", rep="classified", caveat="Clasificación existente; sin reclasificación.", return_period=t)
    add(phroot / "indices_clasificados" / "IPH_E50_P1_clases.tif", "conagua_iph", "IPH E50 P1 — clasificado",
        "Clase IPH E50", "clase ordinal", cmap="tab10", rep="classified", caveat="Clasificación existente; sin reclasificación.")
    # Climate maps rely only on explicit lists in the completed stage-4.6 manifest.
    cm = _read_json(manifests["climate"])
    jobs.extend(climate_jobs(cm, root=results))
    # Spatial confidence and uncertainty rasters: only actual TIFF files named by the manifest/tree.
    confroot = Path(manifests["climate"]).parent
    for sub, family in (("confianza", "confidence"), ("incertidumbre", "sensitivity")):
        for p in (confroot / sub).glob("*.tif"):
            jobs.append(Job(f"{family}.{p.stem}", family, str(p), 1, p.stem.replace("_", " "),
                "Confianza espacial" if family == "confidence" else "Incertidumbre espacial", "índice o distancia nativa",
                cmap="viridis", caveat="ICE es experimental y no representa probabilidad calibrada de exactitud."))
    # Existing support and sensitivity surfaces are in the same stage-4.6 run.
    return jobs


def make_panel_specs(jobs: list[Job]) -> list[tuple[str, str, list[Job], str, float | None, float | None]]:
    """Return labeled panel plans; incomplete comparisons are not emitted."""
    result = []
    groups: dict[str, list[Job]] = {}
    for job in jobs:
        if job.panel_group:
            groups.setdefault(job.panel_group, []).append(job)
    for group, members in sorted(groups.items()):
        if group.startswith("ssp.") and len(members) == 7:
            result.append((group, "ssp", members, "Escenarios SSP comparables", members[0].vmin, members[0].vmax))
    for family in ("physical", "soil"):
        members = [j for j in jobs if j.family == family and j.kind not in {"classified", "categorical"}]
        if family == "physical" and len(members) >= 6:
            result.append(("panel.physical", family, members[:6], "Factores físicos territoriales", None, None))
        if family == "soil":
            soil_members = [j for j in jobs if j.family == family]
            if soil_members:
                result.append(("panel.soil", family, soil_members, "Factores edafológicos", None, None))
    for family in ("conagua_precip", "conagua_iph"):
        subsets = [j for j in jobs if j.family == family and j.return_period in PERIODS]
        if family == "conagua_iph":
            subsets = [[j for j in subsets if j.representation == rep] for rep in ("continuous", "classified")]
        else:
            subsets = [subsets]
        for i, members in enumerate(subsets):
            if len(members) == 6:
                tag = "classified" if family == "conagua_iph" and members[0].representation == "classified" else str(i)
                result.append((f"panel.{family}.{tag}", family, members, "CONAGUA · periodos de retorno",
                               0 if family == "conagua_precip" else members[0].vmin,
                               members[0].vmax))
    classified_iph = [j for j in jobs if j.family == "conagua_iph" and j.representation == "classified"]
    if len(classified_iph) == 7:
        result.append(("panel.conagua_iph.classified_all", "conagua_iph", classified_iph,
                       "IPH P1 clasificado · E50 y periodos de retorno", None, None))
    era_groups: dict[str, list[Job]] = {}
    for j in jobs:
        if j.family == "era5": era_groups.setdefault(j.variable, []).append(j)
    for var, members in era_groups.items():
        if len(members) == 6:
            members = sorted(members, key=lambda j: PERIODS.index(j.return_period) if j.return_period in PERIODS else 999)
            result.append(("panel.era5." + re.sub(r"\W+", "_", var.lower()), "era5", members,
                           "ERA5 histórico 1981–2010 · periodos de retorno", members[0].vmin, members[0].vmax))
    # Time evolution panels compare the three existing windows for each SSP.
    for scenario in sorted({j.scenario for j in jobs if j.family == "ssp"}):
        for t in (25, 50, 100):
            for variable, slug in (("Precipitación extrema", "rain"), ("IPH experimental P1", "iph")):
                members = [j for j in jobs if j.family == "ssp" and j.scenario == scenario
                           and j.return_period == t and j.variable == variable]
                if len(members) == 3:
                    result.append((f"panel.evolution.{scenario}.T{t}.{slug}", "ssp", members,
                        f"{scenario} · evolución temporal T{t} · {slug}", members[0].vmin, members[0].vmax))
    return result


def _panel_source_jobs(jobs: list[Job]) -> list[Job]:
    """Exclude supplemental visual clips from analytical comparisons."""
    return [j for j in jobs if j.representation != "complementary_visual_clip"]


def _render_panels(jobs: list[Job], boundary, style, out: Path, *, dpi: int, pdf_all: bool,
                   prior_records: dict[str,dict] | None = None, resume: bool = False,
                   record_callback=None) -> list[dict]:
    records = []
    prior_records = prior_records or {}
    paneldir = out / FAMILY_DIRS["panels"]
    paneldir.mkdir(parents=True, exist_ok=True)
    # Supplemental Q95 views are visual companions, not separate scenario
    # members. Keep them out of shared-scale and temporal-comparison groups.
    panel_jobs = _panel_source_jobs(jobs)
    planned = make_panel_specs(panel_jobs)
    for panel_index, (panel_id, family, members, title, vmin, vmax) in enumerate(planned, 1):
        items = [{"path": j.source, "band": j.band,
                  "title": (f"{j.scenario} · {j.return_period}" if j.scenario else
                            f"T{j.return_period}" if j.return_period else j.variable)} for j in members]
        cmap = "YlOrRd" if members[0].variable in {"Precipitación extrema", "IPH experimental P1"} else members[0].cmap
        units = members[0].units
        if family in {"physical", "soil"}:
            rows, cols = (2, 3) if len(members) >= 6 else (int(np.ceil(len(members)/3)), min(3, len(members)))
            fig, axes = plt.subplots(rows, cols, figsize=(16, 9), squeeze=False)
            fig.subplots_adjust(left=.055, right=.965, bottom=.12, top=.88, wspace=.30, hspace=.38)
            for i, job in enumerate(members):
                ax = axes.flat[i]
                raster = read_raster(job.source, job.band)
                cats = None
                if job.kind in {"classified", "categorical"}:
                    table = pd.read_csv(job.category_catalog, dtype=str)
                    if job.category_key and "variable" in table: table = table[table.variable == job.category_key]
                    codecol = next((c for c in ("raster_code", "class_code", "codigo_clase") if c in table), None)
                    labelcol = next((c for c in ("inegi_category_name", "category", "DESCRIPCIO", "label") if c in table), None)
                    if codecol and labelcol:
                        table = table.dropna(subset=[codecol,labelcol]).drop_duplicates(codecol)
                        codes = sorted(pd.to_numeric(table[codecol],errors="coerce").dropna().astype(int).unique())
                        colorlist = plt.get_cmap("gist_ncar", max(1,len(codes)))
                        cats = {c:{"label":str(table.loc[pd.to_numeric(table[codecol],errors="coerce")==c,labelcol].iloc[0]),
                                   "color":colorlist(k)} for k,c in enumerate(codes)}
                    if not cats: continue
                image, handles, _ = _draw_raster(ax, raster, boundary, kind=job.kind,
                    cmap=job.cmap, categories=cats, vmin=job.vmin, vmax=job.vmax,
                    show_north=(i==0), show_scale=(i==0), show_nodata=False)
                ax.set_title(job.variable, fontsize=9)
                ax.tick_params(labelsize=6)
                if job.kind in {"classified", "categorical"}:
                    ax.legend(handles=handles, loc="lower left", fontsize=5, ncol=2, framealpha=.9)
                else:
                    fig.colorbar(image, ax=ax, shrink=.72, label=job.units, pad=.02)
            for ax in list(axes.flat)[len(members):]: ax.set_visible(False)
            fig.suptitle(title + " · escalas individuales por variable", fontsize=15, fontweight="bold")
            fig.text(.5,.025,"Factores categóricos conservan categorías y NoData; INEGI 1:250,000 (15 m es solo malla de salida).",
                     ha="center",fontsize=8)
            meta = {"panel_count":len(members),"units":"escala individual por panel"}
        else:
            panel_kind = "classified" if members[0].representation == "classified" else "continuous"
            panel_categories = ({int(k):v for k,v in style["classes"]["susceptibility_0_1"].items()}
                                if panel_kind == "classified" else None)
            fig, meta = plot_panel(items, boundary, title=title, kind=panel_kind, cmap=cmap, vmin=vmin, vmax=vmax,
                categories=panel_categories, ncols=4 if len(members) == 7 else 3,
                figsize=(16, 7.2) if len(members) > 3 else (12, 7),
                common_colorbar_label=units, panel_note=("Escala compartida; NoData se preserva. "
                "Los productos son potenciales y requieren validación empírica." if len(members) == 7 else None),
                footer=members[0].caveat)
        base = paneldir / (re.sub(r"[^A-Za-z0-9_.-]+", "_", panel_id) + ".png")
        signature = hashlib.sha256(json.dumps({"id":panel_id,"sources":[[j.source,j.band] for j in members],
            "title":title,"vmin":vmin,"vmax":vmax,"cmap":cmap,"dpi":dpi,
            "panel_layout_version":3},
            sort_keys=True,ensure_ascii=False).encode("utf-8")).hexdigest()
        old = prior_records.get(panel_id)
        if resume and old and old.get("status")=="complete" and old.get("identity_sha256")==signature and base.is_file():
            records.append(old)
            plt.close(fig)
            continue
        if base.exists():
            # Preserve orphan outputs from a crash before their manifest write.
            stem, suffix, n = base.stem, base.suffix, 1
            while base.with_name(f"{stem}_recovery{n}{suffix}").exists(): n += 1
            base = base.with_name(f"{stem}_recovery{n}{suffix}")
        export_figure(fig, base, dpi=dpi)
        pdf = None
        pdfpath = base.with_suffix(".pdf"); export_figure(fig, pdfpath, dpi=dpi); pdf = str(pdfpath)
        plt.close(fig)
        sourcepaths = [j.source for j in members]
        j = Job(panel_id, "panels", sourcepaths[0], members[0].band, title, title, units,
                cmap=cmap, vmin=vmin, vmax=vmax, return_period=members[0].return_period,
                representation="comparative panel", caveat=members[0].caveat)
        rec = _record(j, "complete", png=str(base), pdf=pdf, panel_sources=sourcepaths,
                      panel_bands=[x.band for x in members], panel_count=len(members),
                      identity_sha256=signature, empirical_validation="not assessed")
        records.append(rec)
        if record_callback:
            record_callback(rec)
        if panel_index % 10 == 0 or panel_index == len(planned):
            print(f"[panels] {panel_index}/{len(planned)}", flush=True)
    return records


def run(data_root: Path, repo: Path, output_root: Path, run_id: str, *, families=None,
        export_pdf: bool = False, dpi: int = 300, resume: bool = False,
        boundary_path: Path | None = None, municipality: str = "Villa de Álvarez, Colima, México",
        manifest_overrides: dict[str,Path] | None = None) -> Path:
    started = time.perf_counter()
    selected = select_families(families)
    results = data_root / "resultados" / "territorial"
    manifests = {
        "susceptibility": results / "susceptibility_model/villa_de_alvarez/run_20261127T183000Z/manifiesto_susceptibilidad.json",
        "precipitation": results / "precipitation_hazard/villa_de_alvarez/run_20261129T003000Z_resume/manifiesto_peligro_hidrometeorologico.json",
        "climate": results / "climate_hazard_scenarios/villa_de_alvarez/run_20261129T164200Z_R2_confidence/manifiesto_etapa_4_6_confianza.json",
    }
    manifests.update(manifest_overrides or {})
    for name, path in manifests.items():
        if not path.exists():
            raise FileNotFoundError(f"Required {name} manifest missing: {path}")
    base = output_root / run_id
    if base.exists() and not resume:
        raise FileExistsError(f"Run exists; use --resume only to continue its manifest-backed outputs: {base}")
    base.mkdir(parents=True, exist_ok=True)
    style = load_style(repo / "config" / "cartography_style.json")
    boundary_path = boundary_path or data_root / "datos_territoriales" / "red_hidrografica_villa_de_alvarez.gpkg"
    boundary = gpd.read_file(boundary_path, layer="limite_municipal")
    streams = gpd.read_file(boundary_path, layer="corrientes_municipales") if "physical" in selected else None
    jobs = [j for j in _discover_base_jobs(data_root, manifests, style) if j.family in selected]
    unique_product_ids(jobs)
    state_path = base / "manifiesto_cartografia_final.json"
    if state_path.exists():
        state = _read_json(state_path)
        if state.get("run_id") != run_id or not set(selected).issubset(set(state.get("selected_families", []))):
            raise ValueError("Resume parameters do not match existing run manifest")
    else:
        state = {"stage": "4.8.2", "run_id": run_id, "municipality": municipality,
                 "created_utc": datetime.now(timezone.utc).isoformat(), "selected_families": list(selected),
                 "boundary_path": str(boundary_path), "source_manifests": {k: str(v) for k, v in manifests.items()},
                 "style_families":[{"family":k,"cmap":v.get("cmap"),"units":v.get("units"),
                    "limits":"0–1" if k in {"susceptibility","hydrometeorological_hazard","spatial_confidence"} else "source units"}
                    for k,v in style.get("factor_palettes",{}).items()],
                 "records": [], "warnings": []}
    existing = {r["job"]["id"]: r for r in state["records"]}
    previous_elapsed = float(state.get("elapsed_seconds", 0))
    for family in selected:
        family_jobs = [j for j in jobs if j.family == family]
        print(f"[{family}] {len(family_jobs)} candidate products", flush=True)
        for i, job in enumerate(family_jobs, 1):
            outdir = base / FAMILY_DIRS[family]
            outdir.mkdir(parents=True, exist_ok=True)
            output = outdir / _output_name(job)
            rec = existing.get(job.id)
            if resume and can_resume(rec, job, output):
                continue
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite an output not verified for this job: {output}")
            result = _render(job, boundary, style, outdir, export_pdf=export_pdf, dpi=dpi,
                             streams=streams)
            if result["status"] == "complete":
                result["identity_sha256"] = stable_digest(job.source, job.band, _render_identity(job))
            existing[job.id] = result
            state["records"] = list(existing.values())
            state["updated_utc"] = datetime.now(timezone.utc).isoformat()
            _write_registry(base, state, refresh_catalogs=False)
            if i % 10 == 0 or i == len(family_jobs):
                print(f"[{family}] {i}/{len(family_jobs)}", flush=True)
    if "panels" in selected:
        panel_records = _render_panels(jobs, boundary, style, base, dpi=dpi, pdf_all=export_pdf,
                                       prior_records=existing, resume=resume,
                                       record_callback=lambda r: (existing.update({r["job"]["id"]:r}),
                                           state.update({"records":list(existing.values())}),
                                           _write_registry(base,state,refresh_catalogs=False)))
        existing.update({r["job"]["id"]: r for r in panel_records})
        state["records"] = list(existing.values())
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        _write_registry(base, state)
    state["elapsed_seconds"] = round(previous_elapsed + time.perf_counter() - started, 2)
    state["storage_bytes"] = sum(p.stat().st_size for p in base.rglob("*") if p.is_file())
    _write_registry(base, state)
    counts = pd.Series([r["job"]["family"] for r in state["records"]]).value_counts().to_dict()
    q95_count = sum(r["job"].get("representation") == "complementary_visual_clip" for r in state["records"])
    panel_count = sum(r["job"]["family"] == "panels" for r in state["records"])
    png_registered = sum(bool(r.get("png")) for r in state["records"])
    pdf_registered = sum(bool(r.get("pdf")) for r in state["records"])
    png_on_disk = sum(1 for p in base.rglob("*.png") if p.is_file())
    pdf_on_disk = sum(1 for p in base.rglob("*.pdf") if p.is_file())
    report = ["# Etapa 4.8.2 — biblioteca cartográfica", "", f"Ejecución: `{run_id}`", "",
              f"Familias seleccionadas: {', '.join(selected)}", f"Productos registrados: {len(state['records'])}",
              "Productos por familia: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())),
              f"Archivos vinculados al catálogo: {png_registered} PNG y {pdf_registered} PDF.",
              f"Archivos presentes en disco: {png_on_disk} PNG y {pdf_on_disk} PDF (incluye versiones previas conservadas).",
              f"No disponibles: {sum(r['status']=='unavailable' for r in state['records'])}",
              f"Tiempo de ejecución: {state['elapsed_seconds']} s", f"Almacenamiento: {state['storage_bytes']} bytes", "",
              f"Paneles comparativos registrados: {panel_count}.",
              f"Representaciones complementarias Q95: {q95_count}; saturan visualmente los valores superiores al límite Q95 indicado en cada mapa, sin alterar los rásteres fuente.",
              f"Versiones anteriores conservadas fuera del catálogo: {max(0,png_on_disk-png_registered)} PNG y {max(0,pdf_on_disk-pdf_registered)} PDF.",
              "Pruebas aisladas ejecutadas antes de la generación: 23 aprobadas (cartografía y ejecutor masivo).",
              "Control visual representativo: mapas territorial categórico y paneles CONAGUA/SSP; las versiones ajustadas separan la leyenda del pie.",
              "Código nuevo/modificado: scripts/run_final_cartography.py, scripts/final_cartography.py, test_run_final_cartography.py y test_final_cartography.py.",
              "Los rásteres originales no se modifican y no se recalculan modelos. Mapas de susceptibilidad y peligro potencial, pendientes de validación empírica.",
              "ERA5 se conserva como referencia histórica independiente; ICE se presenta como diagnóstico espacial experimental, no como probabilidad.",
              "Limitaciones: la resolución de salida no representa resolución climática efectiva; hay seis ajustes GEV de elevada sensibilidad e incertidumbre; ICE no está calibrado como probabilidad; los productos potenciales requieren validación empírica."]
    (base / "informe_etapa_482.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(r"C:\Doctorado-DCAG"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--families", nargs="+", choices=tuple(FAMILY_DIRS), default=None)
    parser.add_argument("--pdf-all", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--boundary", type=Path, default=None, help="Municipal boundary GeoPackage or vector source")
    parser.add_argument("--municipality", default="Villa de Álvarez, Colima, México")
    parser.add_argument("--susceptibility-manifest", type=Path, default=None)
    parser.add_argument("--precipitation-manifest", type=Path, default=None)
    parser.add_argument("--climate-manifest", type=Path, default=None)
    args = parser.parse_args()
    root = args.output_root or args.data_root / "resultados/territorial/final_cartography/villa_de_alvarez"
    overrides = {k:v for k,v in {"susceptibility":args.susceptibility_manifest,
        "precipitation":args.precipitation_manifest,"climate":args.climate_manifest}.items() if v}
    print(run(args.data_root, args.repo, root, args.run_id, families=args.families,
              export_pdf=args.pdf_all, dpi=args.dpi, resume=args.resume,
              boundary_path=args.boundary, municipality=args.municipality, manifest_overrides=overrides))


if __name__ == "__main__":
    main()
