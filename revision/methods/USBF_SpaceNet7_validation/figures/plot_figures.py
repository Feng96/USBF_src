"""Render Figures 3–5 from the extracted source windows and computed scores."""
import argparse
import csv
from pyproj import Transformer
from shapely import from_wkb
from shapely.geometry import box, shape
from shapely.ops import transform
from pathlib import Path
import json
from textwrap import fill
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import patheffects as pe
from matplotlib.transforms import Bbox
from matplotlib.path import Path as RingPath
from matplotlib.patches import Patch, PathPatch
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
STYLES={
    'SpaceNet 7':dict(color='#20252a',lw=1.45,ls='-'),
    'GBA':dict(color='#ff9c29',lw=1.5,ls=(0,(5,2.6))),
    'USBF':dict(color='#21d9df',lw=1.6,ls=(0,(1,1.65)),dash_capstyle='round')}
LABELS={'SpaceNet 7':'SpaceNet 7','GBA':'Original GBA','USBF':'Revised USBF'}
def outline(ax,geometry,name):
    parts=geometry['coordinates'] if geometry['type']=='MultiPolygon' else [geometry['coordinates']]
    sty=STYLES[name]
    for part in parts:
        for ring in part:
            ax.plot(*np.asarray(ring).T,**sty,path_effects=[pe.withStroke(linewidth=sty['lw']+.85,foreground='white' if name=='SpaceNet 7' else '#263038')])
FILLS={'Added area':'#22d4ed','Removed area':'#f7a539'}
def area_overlay(ax, areas):
    for label, polygons in areas.items():
        for rings in polygons:
            paths=[RingPath(np.asarray(ring),closed=True) for ring in rings]
            ax.add_patch(PathPatch(RingPath.make_compound_path(*paths),facecolor=FILLS[label],edgecolor='none',alpha=.9))
def draw(number,rows,caption):
    width,height=(5.65,8.35) if number==3 else (6.15,5.55)
    fig=plt.figure(figsize=(width,height),facecolor='white')
    cols=(.014,.345,.676);pw=.310;ph=pw*width/height
    titles=['NAIP imagery','Before centroid alignment','After centroid alignment']
    if number==3:titles=['NAIP imagery','Footprint outlines','Area changed']
    if number==3:
        cols=(.030,.361,.692);pw=.278;ph=pw*width/height
    for x,title in zip(cols,titles):
        fig.text(x+pw/2,.993,title,ha='center',va='top',size=9,weight='bold')
    row_step=(height-.25-.26)/len(rows)
    for i,row in enumerate(rows):
        top=height-.25-i*row_step
        fig.text(.015,top/height,row['header'],size=8.9,weight='bold',va='top')
        fig.text(.015,(top-.16)/height,row['detail'],size=7.6,color='#253746',va='top')
        y=(top-.34)/height-ph
        image=Image.open(ROOT/'inputs'/row['image']);west,south,east,north=row['bounds']
        for j,(x,polys) in enumerate(zip(cols,row['panels'])):
            ax=fig.add_axes([x,y,pw,ph]);ax.imshow(image,extent=(west,east,south,north),interpolation='nearest' if number==3 else 'bilinear')
            if number==3 and j==2:
                from matplotlib.patches import Rectangle
                ax.add_patch(Rectangle((west,south),east-west,north-south,color='white',alpha=.32,lw=0));area_overlay(ax,row['areas'])
            for name,geom in polys.items():outline(ax,geom,name)
            ax.set(xlim=(west,east),ylim=(south,north),xticks=[],yticks=[],aspect='equal')
            for spine in ax.spines.values():spine.set_visible(False)
            ax.text(.02,.97,'('+chr(97+3*i+j)+')',transform=ax.transAxes,ha='left',va='top',weight='bold',size=10,bbox=dict(fc='white',ec='none',pad=1.3))
            if j==0:
                length=10 if east-west<70 else 20
                if number==3:length=max(v for v in (1,2,5,10,20,50,100) if v<.3*(east-west))
                xx=west+.055*(east-west);yy=south+.065*(north-south)
                ax.plot([xx,xx+length],[yy,yy],color='white',lw=1.7,path_effects=[pe.withStroke(linewidth=3,foreground='#20252a')])
                ax.text(xx,yy+.02*(north-south),f'{length} m',size=7,color='white',weight='bold',path_effects=[pe.withStroke(linewidth=1.5,foreground='#20252a')])
            if 'scores' in row and j:
                a,b=row['scores'][2*(j-1):2*j];ax.set_xlabel(f'IoU   GBA {a:.3f}   USBF {b:.3f}',fontsize=8.2,labelpad=2)
    names=list(STYLES) if number==5 else ['GBA','USBF']
    handles=[Line2D([],[],**STYLES[k]) for k in names];labels=[LABELS[k] for k in names]
    if number==3:
        handles.extend(Patch(facecolor=c) for c in FILLS.values());labels.extend(FILLS)
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.002),ncol=len(handles),frameon=False,fontsize=8.6,handlelength=2.6)
    fig.savefig(ROOT/f'Figure_{number}.png',dpi=600)
    wrapped=fill(caption,width=96,break_long_words=False,break_on_hyphens=False)
    extra=.145*(wrapped.count('\n')+1)+.15
    fig.text(.016,-.01,wrapped,ha='left',va='top',fontsize=8.1)
    fig.savefig(ROOT/f'Figure_{number}.pdf',dpi=600,bbox_inches=Bbox.from_extents(0,-extra,width,height),metadata={"CreationDate": None})
    plt.close(fig)


# Dimensions in points match the 3690 x 3330 manuscript image at 600 dpi.
W, H = 442.8, 399.6
SIDE = 137.268
COLUMNS = (6.1992, 152.766, 299.3328)
TOP = (42.48, 223.92)
PEN = {"GBA": dict(color="#ff9c29", lw=1.5, dashes=(5, 2.6), dash_capstyle="butt"),
       "USBF": dict(color="#21d9df", lw=1.6, dashes=(1, 1.65), dash_capstyle="round")}


def county_outline(ax, geom, role):
    for poly in ([geom] if geom.geom_type == "Polygon" else geom.geoms):
        for ring in [poly.exterior, *poly.interiors]:
            stroke, = ax.plot(*ring.xy, **PEN[role], dash_joinstyle="round")
            stroke.set_path_effects([pe.withStroke(linewidth=stroke.get_linewidth()+.85,
                                                     foreground="#263038")])


def draw_county(rows):
    title = "Delivered USBF"
    legend_title = "USBF (23 November 2026)"
    subjects = ("Excess removal", "Boundary overextension")
    stem = ROOT / "Figure_4"
    fig = plt.figure(figsize=(6.15, 5.55), dpi=600, facecolor="white")
    def text(x, top, s, size, bold=False, center=False, color="black"):
        fig.text(x/W, 1-top/H, s, ha="center" if center else "left", va="baseline",
                 fontsize=size, weight="bold" if bold else "normal", color=color)
    for x, title_text in zip(COLUMNS, ("NAIP imagery", "Original GBA", title)):
        text(x+SIDE/2, 9.64, title_text, 9, True, True)
    badges = dict(facecolor="white", edgecolor="none", pad=1.25)
    for i, row in enumerate(rows):
        west, south, east, north = row["bounds"]
        usbf, record = row["delivered"], row
        top = TOP[i]
        text(6.642, top-17.73, subjects[i]+"  ·  Salt Lake County, Utah", 8.9, True)
        text(6.642, top-7.194, row["detail"], 7.6, color="#253746")
        for j, x in enumerate(COLUMNS):
            ax = fig.add_axes([x/W, 1-(top+SIDE)/H, SIDE/W, SIDE/H], frameon=False)
            # The raster is the archived 30-by-30 source, top row north.
            # 'none' embeds these pixels at original resolution in the PDF
            # and renders nearest-neighbour cells on an Agg canvas.
            ax.imshow(row["image"], origin="upper", extent=(west, east, south, north),
                      interpolation="none", aspect="equal", resample=False)
            ax.set(xlim=(west, east), ylim=(south, north), xticks=[], yticks=[])
            ax.set_axis_off()
            tag = "(" + chr(97 + 3*i + j) + ")"
            ax.text(.02, .972, tag, transform=ax.transAxes, fontsize=10, weight="bold",
                    va="top", ha="left", bbox=badges)
            if j == 0:
                xx, yy = west+.055*(east-west), south+.065*(north-south)
                ax.plot([xx, xx+10], [yy, yy], color="white", lw=1.7, solid_capstyle="butt",
                        path_effects=[pe.withStroke(linewidth=3, foreground="#20252a")])
                ax.text(xx, yy+.69, "10 m", color="white", fontsize=7, weight="bold",
                        path_effects=[pe.withStroke(linewidth=1.5, foreground="#20252a")])
            else:
                geom, role, score = ((row["original"], "GBA", record["gba_vs_county_iou"]) if j == 1
                                     else (usbf, "USBF", record["usbf_vs_county_iou"]))
                county_outline(ax, geom, role)
                ax.text(.971, .968, f"IoU {score:.3f}", transform=ax.transAxes,
                        va="top", ha="right", fontsize=9.3, weight="bold",
                        color="#122433", bbox=dict(facecolor="white", edgecolor="none", pad=1.55))

    handles = [Line2D([], [], **PEN[k]) for k in ("GBA", "USBF")]
    fig.legend(handles, ["Original GBA", legend_title], loc="center",
               bbox_to_anchor=(.5, 25.0/H), fontsize=8.6, ncol=2, frameon=False,
               handlelength=2.65, handletextpad=.78, columnspacing=2.15, borderaxespad=0)
    text(W/2, H-5.95, "IoU at mapped positions relative to Salt Lake County Assessor footprints",
         7.85, center=True, color="#253746")
    # Both outputs are drawn by Matplotlib from the live plot objects.
    # Neither is generated by rescaling an existing plate.
    fig.savefig(stem.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), dpi=600, facecolor="white", metadata={
        "Title": "Figure 4. Salt Lake County, Utah. USBF delivered on 23 November 2026",
        "Subject": "Original-position IoU against Salt Lake County Assessor footprints",
        "Creator": "USBF validation", "CreationDate": None})
    plt.close(fig)
    with Image.open(stem.with_suffix(".png")) as img:
        check(img.size == (3690, 3330) and all(abs(n-600) < .01 for n in img.info["dpi"]),
              "Unexpected figure size or DPI")
    print(stem.name, "3690 x 3330 pixels, 600 dpi")


def records(path, key):
    """Read a table with unique keys, rejecting duplicate source rows."""
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            value = row[key]
            if value in result:
                raise ValueError(f"Duplicate {key} in {path.name}")
            result[value] = row
    return result


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_source(source, case, owner):
    check(source["naip_item_id"] == case["tile"] == owner["naip_item_id"],
          f"Image mismatch for {case['source_id']}")
    for key in ("usbf_id", "naip_date"):
        if source[key]:
            check(source[key] == owner[key], f"Incorrect {key} for {case['source_id']}")


def operations(rows, sources, results):
    """Verify the four operation panels and their recomputed Table S11 data."""
    values = records(results / "table_s11.csv", "upstream_id")
    check(len(rows) == len(values) == 4, "Expected four operation rows")
    for panels, case in zip(("a-c", "d-f", "g-i", "j-l"), rows):
        source = sources["3", panels]
        row = values[case["source_id"]]
        check_source(source, case, row)
        check(source["id"] == case["source_id"] and source["source"] == row["source"]
              and source["display_crs"] == row["display_crs"]
              and row["panels"].replace("–", "-") == panels, "Figure 3 identity mismatch")
        for key in ("added_area_m2", "removed_area_m2"):
            check(abs(float(source[key]) - float(row[key])) < 1e-5, f"Figure 3 {key} mismatch")
        if panels == "j-l":
            check(row["county_case_id"] == "LA11" and row["county_role"] == "illustration_only_excluded",
                  "LA11 is an illustration excluded from the county assessment")


def county_examples(rows, sources, results):
    """Recover both November product outlines from WKB and use audited IoUs."""
    folder = ROOT.parents[1] / "Salt_Lake_Assessor"
    cases = records(folder / "cases.csv", "upstream_id")
    scores = records(results / "figure4_assessor.csv", "upstream_id")
    display = Transformer.from_crs(4326, 32612, always_xy=True).transform
    geographic = Transformer.from_crs(32612, 4326, always_xy=True).transform
    check(len(rows) == len(cases) == len(scores) == 2, "Expected two county cases")
    prepared = []
    for panels, case in zip(("a-c", "d-f"), rows):
        source = sources["4", panels]
        key = case["source_id"]
        record, score = cases[key], scores[key]
        check_source(source, case, record)
        check(source["source"] + ":" + source["id"] == key
              and record["panels"] == panels and source["display_crs"] == "EPSG:32612"
              and record["product_date"] == "2026-11-23" and record["naip_date"] == "2021-11-05",
              "Figure 4 identity mismatch")
        for name in ("panels", "usbf_id", "county_reference_id", "product_date",
                     "naip_item_id", "naip_date"):
            check(score[name] == record[name], f"Figure 4 {name} mismatch")
        check(score["county_check"] in ("area arithmetic", "geometry"), "Unknown county check")
        if source["reference_id"]:
            check(source["reference_id"] == score["county_reference_id"], "Incorrect county reference")
        for field, measured in (("added_area_m2", "added_to_gba_m2"),
                                ("removed_area_m2", "removed_from_gba_m2")):
            if source[field]:
                check(abs(float(source[field]) - float(score[measured])) < 1e-5,
                      f"Figure 4 {field} mismatch")
        geometry = []
        for col, role in ((1, "GBA"), (2, "USBF")):
            raw = from_wkb(bytes.fromhex(record[role.lower() + "_wkb_4326"]))
            outline = transform(display, raw)
            plotted = shape(case["panels"][col][role])
            check(outline.is_valid and box(*case["bounds"]).contains(outline)
                  and outline.hausdorff_distance(plotted) < 1e-6,
                  f"Unexpected {role} outline for {key}")
            geometry.append(outline)
        x0, y0, x1, y1 = case["bounds"]
        lon, lat = geographic((x0 + x1) / 2, (y0 + y1) / 2)
        detail = f"Location: {lat:.4f}° N, {-lon:.4f}° W   ·   OSM ID {source['id']}   ·   NAIP: 5 Nov 2021"
        with Image.open(ROOT / "inputs" / case["image"]) as image:
            crop = np.asarray(image)
        check(crop.shape == (30, 30, 3) and x1-x0 == y1-y0 == 30, "Incorrect county NAIP window")
        prepared.append(dict(image=crop, detail=detail, bounds=case["bounds"],
                             original=geometry[0], delivered=geometry[1],
                             gba_vs_county_iou=float(score["gba_vs_county_iou"]),
                             usbf_vs_county_iou=float(score["usbf_vs_county_iou"])))
        print(f"Figure 4 {key} against {record['county_reference_id']}: {score['county_check']}")
    return prepared


def matched_examples(rows, sources, results):
    """Check Figure 5 against the complete pair IDs and independently score its outlines."""
    check(len(rows) == 2, "Expected two SpaceNet cases")
    required = {r["source_id"] for r in rows}
    with (results / "per_building_scores.csv").open(encoding="utf-8-sig", newline="") as stream:
        found = [row for row in csv.DictReader(stream) if row["reference_id"] in required]
    check(len(found) == len(required) == 2, "Unexpected Figure 5 pair count")
    lookup = {row["reference_id"]: row for row in found}
    for panels, case in zip(("a-c", "d-f"), rows):
        source = sources["5", panels]
        pair = lookup[case["source_id"]]
        check(source["naip_item_id"] == case["tile"] and source["display_crs"] == "EPSG:5070"
              and source["id"] == pair["upstream_id"] and source["source"] == pair["source"]
              and all(source[field] == pair[field] for field in ("usbf_id", "reference_id", "reference_month")),
              "Figure 5 identity mismatch")
        values = []
        for mode, panel in zip(("native", "centered"), case["panels"][1:]):
            ref = shape(panel["SpaceNet 7"])
            for role in ("GBA", "USBF"):
                geom = shape(panel[role])
                measured = geom.intersection(ref).area / geom.union(ref).area
                value = float(pair[f"{mode}_{role.lower()}_iou"])
                check(abs(value - measured) < 1e-7, f"Figure 5 {mode} IoU mismatch")
                values.append(value)
        np.testing.assert_allclose(case["scores"], values, atol=1e-7, rtol=0)
        case["scores"] = values


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", required=True, type=Path,
                        help="Directory containing the independently computed result CSVs")
    args = parser.parse_args()
    cases = json.loads((ROOT / "inputs/cases.json").read_bytes())
    caps = json.loads((ROOT / "inputs/captions.json").read_bytes())
    ops = json.loads((ROOT / "inputs/operation_cases.json").read_bytes())
    with (ROOT / "image_and_footprint_sources.csv").open(encoding="utf-8-sig", newline="") as stream:
        entries = list(csv.DictReader(stream))
    sources = {(r["figure"], r["panels"].replace("–", "-")): r for r in entries}
    check(len(entries) == len(sources) == 8, "Expected eight distinct source records")
    operations(ops, sources, args.results)
    county = county_examples(cases[:2], sources, args.results)
    matched_examples(cases[2:], sources, args.results)
    draw(3, ops, caps["3"])
    draw_county(county)
    draw(5, cases[2:], caps["5"])


if __name__ == "__main__":
    main()
