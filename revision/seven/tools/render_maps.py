"""Render Figure 1 and Figure S1 from the seven-site point export.

Run from the repository root. For Figure S1 only:
    python revision/seven/tools/render_maps.py --points results/seven_site_map_points.csv --out maps

For both maps, first run the following optional download once, or supply the
original seven TIFFs and cb_2018_us_state_20m.zip in a single local directory:
    python revision/seven/tools/imagery.py fetch --directory imagery --include-boundaries
    python revision/seven/tools/render_maps.py --points results/seven_site_map_points.csv --out maps --imagery imagery

Rendering is entirely offline. Source GeoTIFFs are never written to the output directory.
"""

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import shapely as sh

if __package__:
    from . import imagery as assets
    from .map_points import PANELS
else:
    import imagery as assets
    from map_points import PANELS


BOUNDARY = assets.BOUNDARY
PLACES = {
    "b": "Contra Costa County, CA", "c": "San Marcos, CA",
    "d": "Benton County, AR", "e": "Clark County, NV",
    "f": "Fulton County, GA", "g": "Salt Lake County, UT",
    "h": "Ascension Parish, LA",
}
INK, MUTED, TEAL = "#142931", "#344d58", "#00616a"
CYAN, RETAINED, EDITED = "#45f4fc", "#839ba6", "#c4351a"
W, H, SIZE, GAP = 559, 352, 132, 7
mpl.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.linewidth": 0.4, "text.color": INK, "savefig.facecolor": "white"})


def project(src, dst):
    return Transformer.from_crs(src, dst, always_xy=True).transform


def states(path):
    import pyogrio
    raw = assets.boundary_bytes(path)
    meta, _, wkb, fields = pyogrio.raw.read(raw, columns=["STUSPS"])
    selected = ~np.isin(fields[0], ["HI", "AK", "PR"])
    if selected.sum() != 49:
        raise ValueError("Expected 48 contiguous states and Washington, DC")
    transform = project(meta["crs"], 5070)
    return sh.transform(sh.from_wkb(wkb[selected]), lambda p: np.column_stack(transform(*p.T)))


def read_mosaic(folder, manifest, group):
    """Use the source GeoTIFF pixel scale and upper-left tie point in EPSG:3857."""
    site = group.site_slug.iloc[0]
    row = manifest.loc[site]
    if not group.scene.eq(row.scene).all() or not group.reference_month.eq(row.reference_month).all():
        raise ValueError(f"{site}: unexpected mosaic")
    path = folder / row.filename
    assets.verify(path.read_bytes(), row)
    with Image.open(path) as image:
        if image.size != (row.width, row.height) or image.mode != "RGBA":
            raise ValueError(f"{site}: unexpected image size or bands")
        tags = image.tag_v2
        keys = np.array(tags[34735][4:]).reshape(-1, 4)
        if not np.any((keys[:, 0] == 3072) & (keys[:, 3] == 3857)):
            raise ValueError(f"{site}: unexpected coordinate system")
        sx, sy, _ = tags[33550]
        i, j, _, west, north, _ = tags[33922]
        west, north = west - i*sx, north + j*sy
        pixels = np.asarray(image)
    x, y = project(4326, 3857)(group.longitude.to_numpy(), group.latitude.to_numpy())
    col, line = (x - west)/sx, (north - y)/sy
    if not np.all((col >= 0) & (line >= 0) & (col < row.width) & (line < row.height)):
        raise ValueError(f"{site}: point outside image")
    if "pixel_col" in group:
        np.testing.assert_array_equal(col.astype(int), group.pixel_col)
        np.testing.assert_array_equal(line.astype(int), group.pixel_row)
    if not pixels[line.astype(int), col.astype(int), 3].all():
        raise ValueError(f"{site}: point in transparent pixel")
    center = project(3857, 5070)(west + row.width*sx/2, north - row.height*sy/2)
    return pixels, col, line, center


def text(fig, x, y, message, size=8, color=INK, bold=False, align="left"):
    return fig.text(x/W, 1-y/H, message, fontsize=size, ha=align, va="center",
                    color=color, fontweight="bold" if bold else "normal")


def panel(fig, index):
    x, top = 5 + (index % 4)*(SIZE+GAP), 3 + (index // 4)*175
    ax = fig.add_axes((x/W, 1-(top+18+SIZE)/H, SIZE/W, SIZE/H))
    ax.set_axis_off()
    return x, top, ax


def locator(fig, polygons, centers):
    x, top, ax = panel(fig, 0)
    text(fig, x, top+7, "(a) Study areas", 8.2, bold=True)
    for polygon in sh.get_parts(polygons):
        ax.fill(*polygon.exterior.xy, color="#e3edec", ec="#8da7a8", lw=0.36)
        for hole in polygon.interiors:
            ax.fill(*hole.xy, color="white", ec="#8da7a8", lw=0.25)
    ax.set_aspect("equal")
    ax.set_xlim(-2810000, 2480000)
    ax.set_ylim(-400000, 3600000)
    offsets = {"b": (-10, 8), "c": (-6, -12), "d": (-7, 12),
               "e": (8, -8), "f": (11, 6), "g": (5, 13), "h": (5, -12)}
    for label, xy in centers.items():
        ax.scatter(*xy, s=14, color=TEAL, ec="white", lw=0.55, zorder=4)
        ax.annotate(label, xy, xytext=offsets[label], textcoords="offset points",
                    ha="center", va="center", fontweight="bold", fontsize=8.6, color=TEAL,
                    arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.6, shrinkA=0, shrinkB=1.6))
    for y, label, color in [(top+138, "Study site", TEAL), (top+160, "Matched building", CYAN)]:
        fig.add_artist(plt.Line2D([x/W + 0.011], [1-y/H], transform=fig.transFigure,
                                  marker="o", ms=5.4, mec=TEAL, mew=0.65, mfc=color))
        text(fig, x+14, y, label, 8, MUTED)


def legend(fig, points):
    x, top, ax = panel(fig, 7)
    counts = points.modified.value_counts()
    text(fig, x+3, top+20, "All seven sites", 9, bold=True)
    text(fig, x+3, top+35, f"{len(points):,} matched buildings", 8.4)
    for y, label, color, n in [(top+61, "Original outline retained", RETAINED, counts[False]),
                                (top+93, "Outline edited by USBF", EDITED, counts[True])]:
        fig.add_artist(plt.Line2D([(x+7)/W], [1-y/H], transform=fig.transFigure,
                                  marker="o", ms=5.5, mec=color, mfc=color))
        text(fig, x+15, y, label, 7.8)
        text(fig, x+15, y+12, f"{n:,}", 8.4, color, True)
    text(fig, x+3, top+135, "Original GBA centroids", 7.8, MUTED)
    text(fig, x+3, top+148, "UTM grid north up", 7.8, MUTED)


def point_panel(fig, index, label, group, counts):
    x, top, ax = panel(fig, index)
    text(fig, x, top+7, PLACES[label], 8, bold=True)
    text(fig, x, top+19, counts, 7.8, MUTED)
    ax.set_position([x/W, 1-(top+28+SIZE-6)/H, (SIZE-6)/W, (SIZE-6)/H])
    ax.set_aspect("equal")
    ex, ny = group.utm_easting_m, group.utm_northing_m
    width = 4400
    left, bottom = (ex.min()+ex.max()-width)/2, (ny.min()+ny.max()-width)/2
    if max(ex.max()-ex.min(), ny.max()-ny.min()) > width-80:
        raise ValueError("Unexpected UTM bounds")
    ax.set_xlim(left, left+width)
    ax.set_ylim(bottom, bottom+width)
    for changed, size, color in [(False, 0.79, RETAINED), (True, 3.5, EDITED)]:
        mask = group.modified == changed
        ax.scatter(ex[mask], ny[mask], s=size, c=color, edgecolors="white" if changed else "none",
                   linewidths=0.22 if changed else 0, zorder=3 if changed else 2)
    y = bottom-245
    ax.plot([left+50, left+1050], [y, y], color=INK, lw=1.1,
            solid_capstyle="butt", clip_on=False)
    ax.text(left+1180, y, "1 km", va="center", fontsize=7.5, clip_on=False)
    zone = int(group.utm_epsg.iloc[0])-32600
    ax.text(left+width, y, f"UTM {zone}N", color=MUTED, ha="right", va="center",
            fontsize=7.1, clip_on=False)


def save(fig, name, out, preview):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in fig.texts:
        bounds = t.get_window_extent(renderer)
        if bounds.width > SIZE*fig.dpi/72 or not fig.bbox.contains(*bounds.get_points()[1]):
            raise ValueError(f"Check label length: {t.get_text()}")
    fig.savefig(out / f"{name}.png", dpi=600)
    fig.savefig(out / f"{name}.pdf", dpi=600, metadata={"CreationDate": None, "ModDate": None})
    if preview:
        fig.savefig(out / f"{name}_preview.png", dpi=190)
    plt.close(fig)


def run(points, out, imagery=None, boundaries=None, preview=False):
    """Render S1 from points alone. Supply a local imagery directory to add Figure 1."""
    points = pd.read_csv(points, float_precision="round_trip")
    if (len(points) != 18904 or points.modified.sum() != 611
            or not points.usbf_id.is_unique or not points.reference_id.is_unique
            or not points.site_slug.map(PANELS).eq(points.figure1_panel).all()
            or set(points.figure1_panel) != set(PLACES)):
        raise ValueError("Expected 18,904 distinct seven-site pairs including 611 edits")
    if boundaries is not None and imagery is None:
        raise ValueError("Supply the imagery directory to render Figure 1")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    supplement = plt.figure(figsize=(W/72, H/72), dpi=144)
    for index, (letter, name) in enumerate(PLACES.items()):
        group = points[points.figure1_panel == letter]
        counts = f"{len(group):,} matched · {group.modified.sum():,} edited"
        print(letter, name, counts)
        point_panel(supplement, index, letter, group, counts)
    legend(supplement, points)
    save(supplement, "Figure_S1", out, preview)
    if imagery is None:
        print("Figure S1 complete. Supply local imagery to render Figure 1.")
        return
    folder = Path(imagery)
    manifest = pd.DataFrame(assets.read_manifest()).set_index("site_slug", verify_integrity=True)
    manifest[["width", "height"]] = manifest[["width", "height"]].astype(int)
    polygons = states(Path(boundaries) if boundaries is not None else folder / BOUNDARY)
    overview = plt.figure(figsize=(W/72, H/72), dpi=144)
    centers = {}
    for index, (letter, name) in enumerate(PLACES.items(), start=1):
        group = points[points.figure1_panel == letter]
        pixels, col, line, centers[letter] = read_mosaic(folder, manifest, group)
        counts = f"{len(group):,} matched · {group.modified.sum():,} edited"
        x, top, ax = panel(overview, index)
        text(overview, x, top+7, f"({letter}) {name}", 7.9, bold=True)
        h, w = pixels.shape[:2]
        ax.imshow(pixels, extent=(0, w, h, 0), interpolation="none", origin="upper")
        ax.scatter(col, line, s=0.77, c=CYAN, edgecolors="#003e47", linewidths=0.11)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        text(overview, x, top+160, counts, 7.8, MUTED)
    locator(overview, polygons, centers)
    save(overview, "Figure_1", out, preview)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--points", type=Path, required=True)
    p.add_argument("--imagery", type=Path, help="Optional local directory for Figure 1 GeoTIFFs")
    p.add_argument("--boundaries", type=Path, help=f"Defaults to {BOUNDARY} inside --imagery")
    p.add_argument("--preview", action="store_true", help="Also write 190 dpi PNG previews")
    p.add_argument("--out", type=Path, required=True)
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
