"""Reusable cartographic layouts for scientific territorial raster products."""
from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from typing import Mapping, Sequence

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import geometry_mask
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
from rasterio.plot import plotting_extent
from pyproj import CRS as PyprojCRS


def load_style(path: str | Path) -> dict:
    """Load JSON style configuration, independent of any study area."""
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def read_raster(path: str | Path, band: int = 1) -> dict:
    """Read a raster band as a masked array while preserving its native grid."""
    with rasterio.open(path) as src:
        if band < 1 or band > src.count:
            raise ValueError(f"Band {band} is outside 1..{src.count}")
        data = src.read(band, masked=True)
        return {"data": data, "extent": plotting_extent(src), "crs": src.crs,
                "transform": src.transform, "resolution": src.res, "width": src.width,
                "height": src.height, "nodata": src.nodata, "bounds": src.bounds,
                "band": band, "dtype": src.dtypes[band - 1],
                "description": src.descriptions[band - 1]}


def select_band_by_return_period(path: str | Path, period_years: int,
                                 documented_periods: Sequence[int] | None = None) -> dict:
    """Select a 1-based raster band from explicit descriptions or documented order."""
    import re
    token = re.compile(rf"(?:^|[^A-Z0-9])T\s*0*{int(period_years)}(?:$|[^0-9])", re.I)
    with rasterio.open(path) as src:
        descriptions = list(src.descriptions)
        matches = [i + 1 for i, desc in enumerate(descriptions)
                   if desc and token.search(str(desc))]
        if len(matches) == 1:
            band = matches[0]
            method = "descripción de banda"
        elif len(matches) > 1:
            raise ValueError(f"Period T{period_years} appears in multiple descriptions: {matches}")
        elif documented_periods and len(documented_periods) == src.count and period_years in documented_periods:
            band = list(documented_periods).index(period_years) + 1
            method = "orden documentado en manifiesto"
        else:
            raise ValueError(f"Cannot identify T{period_years} unambiguously in {path}; descriptions={descriptions}")
        desc = descriptions[band - 1]
        if documented_periods and len(documented_periods) == src.count:
            documented = list(documented_periods)[band - 1]
            if documented != period_years:
                raise ValueError(f"Band {band} description/documented order mismatch: T{period_years} vs T{documented}")
        return {"path": str(path), "band": band, "period_years": int(period_years),
                "description": desc, "method": method, "band_count": src.count}


def _as_gdf(layer, crs=None) -> gpd.GeoDataFrame:
    if isinstance(layer, (str, Path)):
        layer = gpd.read_file(layer)
    if not isinstance(layer, gpd.GeoDataFrame):
        raise TypeError("Territorial layers must be GeoDataFrames or readable paths")
    if layer.crs is None:
        if crs is None:
            raise ValueError("Vector layer has no CRS")
        layer = layer.set_crs(crs)
    return layer


def _palette(cmap: str, nodata_color: str):
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad(nodata_color, alpha=1)
    return palette


def _crs_units(crs):
    if crs is None:
        return "unidades CRS"
    try:
        info = PyprojCRS.from_user_input(crs).axis_info
        return info[0].unit_name if info else "unidades CRS"
    except Exception:
        return "unidades CRS"


def _extent(data: dict, boundary: gpd.GeoDataFrame, extent=None):
    if extent is not None:
        return tuple(float(v) for v in extent)
    b = boundary.to_crs(data["crs"]).total_bounds
    x0, x1, y0, y1 = data["extent"]
    return (max(x0, b[0]), min(x1, b[2]), max(y0, b[1]), min(y1, b[3]))


def spatial_masks(raster: dict, boundary) -> tuple[np.ndarray, np.ndarray]:
    """Return (inside municipality, valid data inside); preserves source NoData."""
    boundary = _as_gdf(boundary).to_crs(raster["crs"])
    arr = np.ma.asarray(raster["data"])
    geoms = [g.__geo_interface__ for g in boundary.geometry if g is not None and not g.is_empty]
    inside = geometry_mask(geoms, out_shape=arr.shape, transform=raster["transform"], invert=True)
    values = np.asarray(arr.data, dtype=float)
    valid = inside & ~np.ma.getmaskarray(arr) & np.isfinite(values)
    return inside, valid


def add_north_arrow(ax, color="#222222"):
    ax.annotate("N", xy=(0.95, 0.94), xytext=(0.95, 0.86), xycoords="axes fraction",
                ha="center", va="center", fontsize=8, fontweight="bold", color=color,
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": .85})


def add_scale_bar(ax, length_m: float | None = None, location=(0.06, 0.88),
                  color="#222222", label: str | None = None):
    """Draw a metric scale bar; projected axes must use metres."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    if length_m is None:
        span = (x1 - x0) * 0.2
        power = 10 ** math.floor(math.log10(max(span, 1)))
        length_m = max(power, round(span / power) * power)
    if length_m <= 0 or length_m >= x1 - x0:
        raise ValueError("Scale bar length must be positive and shorter than map width")
    x = x0 + (x1 - x0) * location[0]
    y = y0 + (y1 - y0) * location[1]
    ax.plot([x, x + length_m], [y, y], lw=3, color=color, solid_capstyle="butt", zorder=8)
    ax.plot([x, x], [y - (y1-y0)*0.004, y + (y1-y0)*0.004], lw=1, color=color, zorder=8)
    ax.plot([x + length_m, x + length_m], [y - (y1-y0)*0.004, y + (y1-y0)*0.004], lw=1, color=color, zorder=8)
    label = label or (f"{length_m/1000:g} km" if length_m >= 1000 else f"{length_m:g} m")
    ax.text(x + length_m/2, y + (y1-y0)*0.012, label, ha="center", va="bottom", fontsize=8,
            color=color, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 1})
    return length_m


def _base_map(ax, raster: dict, boundary, *, extent=None, outside_color="#f4f4f4",
              streams=None, localities=None, urban_areas=None, show_north=True, show_scale=True):
    boundary = _as_gdf(boundary).to_crs(raster["crs"])
    view = _extent(raster, boundary, extent)
    ax.set_facecolor(outside_color)
    boundary.boundary.plot(ax=ax, color="#252525", linewidth=1.05, zorder=5)
    if streams is not None:
        _as_gdf(streams).to_crs(raster["crs"]).plot(ax=ax, color="#1976a2", linewidth=.42,
                                                     alpha=.8, zorder=4)
    if localities is not None:
        loc = _as_gdf(localities).to_crs(raster["crs"])
        if loc.geom_type.isin(["Polygon", "MultiPolygon"]).any():
            loc.plot(ax=ax, facecolor="none", edgecolor="#5b6573", linewidth=.45, zorder=4.5)
        else:
            loc.plot(ax=ax, color="#202020", markersize=10, edgecolor="white", linewidth=.4, zorder=6)
        name_col = "NOMBRE" if "NOMBRE" in loc else "NOMGEO" if "NOMGEO" in loc else None
        if name_col:
            for _, row in loc.iterrows():
                if row.geometry is not None and not row.geometry.is_empty:
                    if "AMBITO" in loc and str(row["AMBITO"]).strip().lower() != "urbana":
                        continue
                    point = row.geometry.representative_point() if row.geometry.geom_type in {"Polygon", "MultiPolygon"} else row.geometry
                    ax.annotate(str(row[name_col]), (point.x, point.y), xytext=(3, 3),
                                textcoords="offset points", fontsize=5.5, zorder=7)
    if urban_areas is not None:
        _as_gdf(urban_areas).to_crs(raster["crs"]).boundary.plot(ax=ax, color="#d62728", linewidth=1.0, zorder=7)
    ax.set_xlim(view[0], view[1]); ax.set_ylim(view[2], view[3]); ax.set_aspect("equal", adjustable="box")
    formatter = FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", "."))
    ax.xaxis.set_major_formatter(formatter); ax.yaxis.set_major_formatter(formatter)
    ax.tick_params(labelsize=7)
    units = _crs_units(raster["crs"])
    unit_label = "m" if units.lower() in {"metre", "meter", "metres", "meters"} else units
    ax.set_xlabel(f"Este ({unit_label})", fontsize=8)
    ax.set_ylabel(f"Norte ({unit_label})", fontsize=8)
    if show_north: add_north_arrow(ax)
    if show_scale:
        try:
            if raster["crs"] and raster["crs"].is_projected and "metre" in units.lower():
                add_scale_bar(ax)
        except (IndexError, ValueError):
            pass
    return view, boundary


def _draw_raster(ax, raster: dict, boundary, *, kind="continuous", cmap="viridis",
                 vmin=None, vmax=None, categories=None, nodata_color="#d9d9d9",
                 show_nodata=True, outside_color="#f4f4f4", extent=None, streams=None, localities=None, urban_areas=None,
                 visual_log=False, zero_color="#f7f7f7", show_north=True, show_scale=True):
    view, boundary = _base_map(ax, raster, boundary, extent=extent,
                               outside_color=outside_color, streams=streams, localities=localities,
                               urban_areas=urban_areas, show_north=show_north, show_scale=show_scale)
    arr = np.ma.asarray(raster["data"])
    inside, valid = spatial_masks(raster, boundary)
    source_mask = np.ma.getmaskarray(arr) | ~np.isfinite(np.asarray(arr.data, dtype=float))
    inside_nodata = inside & source_mask

    def draw_missing():
        if inside_nodata.any():
            overlay = np.ma.array(np.ones(arr.shape, dtype=np.uint8), mask=~inside_nodata)
            ax.imshow(overlay, extent=raster["extent"], origin="upper",
                      cmap=ListedColormap([nodata_color]), vmin=0, vmax=1,
                      interpolation="nearest", aspect="equal", zorder=2)

    nodata_handles = [Patch(facecolor=nodata_color, edgecolor="#888", label="Sin datos (interior)")]
    outside_handle = Patch(facecolor=outside_color, edgecolor="#aaa", label="Exterior municipal")
    # The municipality outline is already shown; external grid cells are deliberately masked.
    if kind == "continuous":
        finite = arr.compressed()
        if finite.size == 0:
            raise ValueError("Raster has no valid data")
        vmin = float(finite.min()) if vmin is None else vmin
        vmax = float(finite.max()) if vmax is None else vmax
        if vmin >= vmax:
            raise ValueError("Continuous scale requires vmin < vmax")
        palette = _palette(cmap, outside_color)
        render = np.ma.array(np.asarray(arr.data, dtype=float), mask=source_mask | ~inside)
        if visual_log:
            positive = finite[finite > 0]
            if positive.size == 0:
                raise ValueError("Visual logarithmic scale requires positive raster values")
            low = float(positive.min()) if vmin is None or vmin <= 0 else float(vmin)
            high = float(positive.max()) if vmax is None else float(vmax)
            if low >= high:
                high = low * (1 + 1e-9)
            palette.set_under(zero_color)
            render = np.ma.array(np.asarray(arr.data, dtype=float), mask=source_mask | ~inside)
            img = ax.imshow(render, extent=raster["extent"], origin="upper", cmap=palette,
                            interpolation="nearest", aspect="equal", zorder=1)
            img.set_norm(LogNorm(low, high, clip=False))
            handles = [Patch(facecolor=zero_color, edgecolor="#888", label="Cero (escala logarítmica)")]
            if inside_nodata.any(): handles.append(nodata_handles[0])
            if (~inside).any(): handles.append(outside_handle)
        else:
            img = ax.imshow(render, extent=raster["extent"], origin="upper", cmap=palette,
                            interpolation="nearest", aspect="equal", zorder=1)
            img.set_norm(Normalize(vmin, vmax))
            handles = [nodata_handles[0], outside_handle]
        draw_missing()
        if show_nodata and (inside_nodata.any() or (~inside).any()):
            ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=.95)
        return img, None, view
    if kind in {"classified", "categorical"}:
        if not categories:
            raise ValueError("Categorical maps require an explicit category mapping")
        codes = list(categories)
        colors = [categories[c]["color"] for c in codes]
        labels = [categories[c]["label"] for c in codes]
        # Keep original category codes; mask NoData through the source mask and
        # use integer-centered bounds rather than remapping 1–5 to legend slots.
        bounds = np.asarray(codes, dtype=float)
        if not np.allclose(np.diff(bounds), 1):
            raise ValueError("Classified raster codes must be consecutive for a single shared colorbar")
        edges = np.r_[bounds[0] - .5, bounds + .5]
        discrete = ListedColormap(colors); discrete.set_bad(outside_color)
        render = np.ma.array(np.asarray(arr.data, dtype=float), mask=source_mask | ~inside)
        img = ax.imshow(render, extent=raster["extent"], origin="upper", cmap=discrete,
                        norm=BoundaryNorm(edges, discrete.N), interpolation="nearest", aspect="equal", zorder=1)
        draw_missing()
        handles = [Patch(facecolor=colors[i], edgecolor="#555", label=labels[i]) for i in range(len(codes))]
        if show_nodata:
            if inside_nodata.any(): handles.append(nodata_handles[0])
            if (~inside).any(): handles.append(outside_handle)
        return img, handles, view
    raise ValueError("kind must be continuous, classified, or categorical")


def add_raster_legend(fig, ax, image, *, label="Valor", categorical_handles=None,
                      orientation="vertical", fraction=.045, pad=.04,
                      legend_columns=1, legend_fontsize=8):
    if categorical_handles is not None:
        ax.legend(handles=categorical_handles, loc="lower left", bbox_to_anchor=(1.01, 0),
                  borderaxespad=0, frameon=True, fontsize=legend_fontsize, title=label,
                  title_fontsize=9, ncol=legend_columns, columnspacing=.8, handletextpad=.35)
        return None
    return fig.colorbar(image, ax=ax, orientation=orientation, fraction=fraction, pad=pad, label=label)


def export_figure(fig, path: str | Path, *, dpi=300, bbox_inches="tight") -> Path:
    """Export PNG, PDF or SVG. SVG containing rasters is a container, not vector data."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix not in {".png", ".pdf", ".svg"}:
        raise ValueError("Output extension must be PNG, PDF, or SVG")
    fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, facecolor="white")
    return path


def plot_single(raster_path, boundary, *, title, variable, units, source,
                effective_resolution=None, kind="continuous", cmap="viridis", vmin=None,
                vmax=None, categories=None, note=None, figsize=(9, 8), band=1,
                nodata_color="#d9d9d9", outside_color="#f4f4f4", streams=None,
                localities=None, urban_areas=None, visual_log=False,
                legend_columns=1, legend_fontsize=8):
    raster = read_raster(raster_path, band)
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    image, handles, _ = _draw_raster(ax, raster, boundary, kind=kind, cmap=cmap, vmin=vmin,
                                     vmax=vmax, categories=categories, nodata_color=nodata_color,
                                     outside_color=outside_color, streams=streams, localities=localities,
                                     urban_areas=urban_areas, visual_log=visual_log)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.text(.5, 1.01, f"{variable} | Unidad: {units}", transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
    add_raster_legend(fig, ax, image, label=units, categorical_handles=handles,
                      legend_columns=legend_columns, legend_fontsize=legend_fontsize)
    map_units = _crs_units(raster['crs'])
    map_units = "m" if map_units.lower() in {"metre", "meter", "metres", "meters"} else map_units
    foot = f"Fuente: {source}  |  CRS: {raster['crs']}  |  Resolución territorial: {abs(raster['resolution'][0]):g} × {abs(raster['resolution'][1]):g} {map_units}"
    if effective_resolution: foot += f"  |  Resolución efectiva de fuente: {effective_resolution}"
    if note: foot += f"\n{note}"
    fig.text(.5, .005, foot, ha="center", va="bottom", fontsize=7.2, wrap=True)
    return fig, {"raster": raster, "band": band, "kind": kind, "limits": [vmin, vmax]}


def plot_panel(items: Sequence[Mapping], boundary, *, title, kind="continuous", cmap="viridis",
               vmin=None, vmax=None, categories=None, ncols=None, figsize=None,
               shared_extent=True, nodata_color="#d9d9d9", common_colorbar_label="Valor",
               letters=True, uncertainty_labels: Mapping[str, str] | None = None,
               visual_log=False, footer=None, panel_note=None, outside_color="#f4f4f4"):
    if not items: raise ValueError("Panel requires at least one map")
    rasters = [read_raster(item["path"], item.get("band", 1)) for item in items]
    if kind == "continuous":
        vals = np.concatenate([r["data"].compressed() for r in rasters if r["data"].count()])
        if vals.size == 0: raise ValueError("Panel rasters have no valid data")
        vmin = float(vals.min()) if vmin is None else vmin; vmax = float(vals.max()) if vmax is None else vmax
    ncols = min(len(items), ncols or int(math.ceil(math.sqrt(len(items)))))
    nrows = int(math.ceil(len(items) / ncols))
    figsize = figsize or (5.3*ncols, 4.7*nrows+0.4)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, constrained_layout=False)
    # Reserve separate vertical bands for map labels, shared legend and footer.
    fig.subplots_adjust(left=.045, right=.91, bottom=.15, top=.87, wspace=.14, hspace=.32)
    ext = _extent(rasters[0], _as_gdf(boundary).to_crs(rasters[0]["crs"])) if shared_extent else None
    last_image = None; first_handles = None
    for i, (item, raster) in enumerate(zip(items, rasters)):
        ax=axes.flat[i]
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        ax.tick_params(labelsize=6)
        row, col = divmod(i, ncols)
        if col > 0: ax.tick_params(labelleft=False)
        if row < nrows - 1: ax.tick_params(labelbottom=False)
        ax.set_ylabel("")
        ax.set_xlabel("")
        image, handles, _ = _draw_raster(ax, raster, boundary, kind=kind, cmap=item.get("cmap",cmap),
                                         vmin=item.get("vmin",vmin), vmax=item.get("vmax",vmax),
                                         categories=item.get("categories",categories),
                                         nodata_color=nodata_color, outside_color=outside_color,
                                         extent=ext, visual_log=visual_log, show_nodata=False,
                                         show_north=(i == 0), show_scale=(i == 0))
        last_image=image; first_handles=handles if first_handles is None else first_handles
        panel_title=item.get("title", Path(item["path"]).stem)
        scenario_key = panel_title.split(" · ", 1)[0]
        if uncertainty_labels and scenario_key in uncertainty_labels: panel_title += f"\n{uncertainty_labels[scenario_key]}"
        ax.set_title(panel_title, fontsize=10, pad=10)
        if letters: ax.text(.02,.98,f"({chr(97+i)})",transform=ax.transAxes,va="top",ha="left",fontweight="bold",fontsize=10,
                            bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":1})
    extra_ax = None
    for ax in list(axes.flat)[len(items):]:
        if panel_note and extra_ax is None:
            extra_ax = ax
            ax.set_facecolor("#fafafa")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_color("#dddddd")
            wrapped = "\n".join(textwrap.fill(line, width=38) if line else "" for line in panel_note.splitlines())
            ax.text(.04, .96, wrapped, transform=ax.transAxes, ha="left", va="top",
                    fontsize=8, linespacing=1.35, wrap=True)
        else:
            ax.set_visible(False)
    fig.suptitle(title, fontsize=15, fontweight="bold", y=.96)
    fig.supxlabel("Este (m)", y=.09, fontsize=8)
    fig.supylabel("Norte (m)", x=.012, fontsize=8)
    if footer:
        fig.text(.5, .004, footer, ha="center", va="bottom", fontsize=6.6, wrap=True)
    if kind == "continuous":
        cax = fig.add_axes([.935, .20, .018, .62])
        fig.colorbar(last_image, cax=cax, orientation="vertical", label=common_colorbar_label)
        fig.legend(handles=[Patch(facecolor=nodata_color,edgecolor="#888",label="Sin datos (interior)"),
                            Patch(facecolor=outside_color,edgecolor="#aaa",label="Exterior municipal")],
                   loc="lower center", ncol=2, bbox_to_anchor=(.50,.045), frameon=True, fontsize=7)
    elif first_handles is not None:
        fig.legend(handles=first_handles, loc="lower center", ncol=min(5,len(first_handles)),
                   bbox_to_anchor=(.5,.045), frameon=True, fontsize=8)
    return fig, {"rasters":rasters,"limits":[vmin,vmax],"rows":nrows,"columns":ncols,
                 "panel_count":len(items), "bands":[{"path": str(item["path"]),
                     "band": raster["band"], "description": raster["description"],
                     "title": item.get("title")} for item, raster in zip(items, rasters)]}


def plot_integrated(raster_path, boundary, *, title, variable, units, source,
                    zoom_bounds, streams=None, localities=None, vmin=None, vmax=None,
                    cmap="YlOrRd", figsize=(12, 7), note=None, urban_areas=None,
                    state_boundary=None, neighbor_boundaries=None, municipal_label="Villa de Álvarez, Colima, México"):
    """Municipal overview plus parameterized zoom; all context layers are optional."""
    raster=read_raster(raster_path)
    fig,(ax_main,ax_zoom)=plt.subplots(1,2,figsize=figsize,constrained_layout=True,
                                      gridspec_kw={"width_ratios":[1.05,1]})
    ims=[]
    for idx,(ax,extent) in enumerate(((ax_main,None),(ax_zoom,zoom_bounds))):
        loc_layer = localities
        if idx == 1 and localities is not None and "AMBITO" in localities:
            loc_layer = localities[localities["AMBITO"].astype(str).str.lower() == "urbana"]
        im,_,_=_draw_raster(ax,raster,boundary,kind="continuous",cmap=cmap,vmin=vmin,vmax=vmax,
                            streams=streams,localities=loc_layer,urban_areas=urban_areas,extent=extent)
        ims.append(im)
    bx=_as_gdf(boundary).to_crs(raster["crs"]).total_bounds
    ax_main.add_patch(Rectangle((zoom_bounds[0],zoom_bounds[2]),zoom_bounds[1]-zoom_bounds[0],
                                zoom_bounds[3]-zoom_bounds[2],fill=False,edgecolor="#b2182b",lw=1.5,zorder=9))
    ax_main.set_title("Vista municipal",fontsize=11); ax_zoom.set_title("Acercamiento urbano",fontsize=11)
    fig.suptitle(title,fontsize=15,fontweight="bold")
    fig.colorbar(ims[-1],ax=[ax_main,ax_zoom],fraction=.035,pad=.025,label=units)
    context_handles = [Line2D([0],[0],color="#252525",lw=1.2,label="Límite municipal"),
                       Patch(facecolor="#f4f4f4",edgecolor="#aaa",label="Exterior municipal"),
                       Patch(facecolor="#d9d9d9",edgecolor="#888",label="Sin datos (interior)")]
    if streams is not None:
        context_handles.append(Line2D([0],[0],color="#1976a2",lw=1.2,label="Corrientes municipales"))
    if localities is not None and len(localities):
        context_handles.append(Line2D([0],[0],color="#5b6573",lw=.8,label="Localidades INEGI"))
    if urban_areas is not None and len(urban_areas):
        context_handles.append(Line2D([0],[0],color="#d62728",lw=1.0,label="Localidad urbana/cabecera"))
    if neighbor_boundaries is not None:
        neighbor_boundaries.to_crs(raster["crs"]).boundary.plot(ax=ax_main,color="#8c929a",linewidth=.55,zorder=4)
        context_handles.append(Line2D([0],[0],color="#8c929a",lw=.7,label="Municipios colindantes"))
    ax_main.legend(handles=context_handles,loc="lower left",fontsize=7,framealpha=.95)
    if state_boundary is not None:
        locator = ax_main.inset_axes([.025,.70,.23,.25])
        state = _as_gdf(state_boundary).to_crs(raster["crs"])
        state.plot(ax=locator,facecolor="#f2f2f2",edgecolor="#777",linewidth=.4)
        if neighbor_boundaries is not None:
            near = neighbor_boundaries.to_crs(raster["crs"])
            near.boundary.plot(ax=locator,color="#999",linewidth=.35)
        _as_gdf(boundary).to_crs(raster["crs"]).plot(ax=locator,facecolor="#fdae61",edgecolor="#7f0000",linewidth=.65)
        locator.set_xticks([]); locator.set_yticks([]); locator.set_title("Villa de Álvarez en Colima",fontsize=6,pad=1)
        for sp in locator.spines.values(): sp.set_linewidth(.6); sp.set_color("#555")
    footer = textwrap.fill(f"{municipal_label} | {variable} | Fuente: {source} | CRS: {raster['crs']} | {note or ''}", width=180)
    fig.text(.5,.012,footer,ha="center",va="bottom",fontsize=6.4)
    return fig,{"raster":raster,"zoom_bounds":list(zoom_bounds),"municipal_bounds":bx.tolist(),"limits":[vmin,vmax]}

