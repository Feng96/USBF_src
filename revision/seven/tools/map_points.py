"""Export the original GBA centroids used for the seven-site point maps.

Each point is the centroid of the complete source footprint in its local
WGS 84 UTM zone. Longitude and latitude are in degrees. The modified flag
identifies the edited subset. Panel letters refer to Figure 1.

When metadata/imagery.csv is available, pixel_row and pixel_col identify
the containing pixel in the original monthly GeoTIFF. They are zero-based
from the upper left. We project the full scene bounds to EPSG:3857 and use
each mosaic's actual dimensions. No imagery or network access is required.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
import shapely as sh


PANELS = dict(zip(("contra_costa", "san_marcos", "benton", "clark", "fulton",
                   "salt_lake", "ascension"), "bcdefgh"))
MANIFEST = Path(__file__).resolve().parents[1] / "metadata" / "imagery.csv"
IDENTITY = ["site_slug", "scene", "reference_month", "source", "upstream_id",
            "usbf_id", "reference_id", "reference_row", "reference_feature_id"]


def coordinates(source, target):
    return Transformer.from_crs(source, target, always_xy=True).transform


def pixels(group, scene, image):
    if image.scene != scene.scene or image.reference_month != scene.reference_month:
        raise ValueError(f"{scene.name}: imagery and label months or scenes differ")
    project = coordinates(4326, 3857)
    west, south = project(scene.west, scene.south)
    east, north = project(scene.east, scene.north)
    x, y = project(group.longitude.to_numpy(), group.latitude.to_numpy())
    col = np.floor(image.width * (x - west) / (east - west))
    row = np.floor(image.height * (north - y) / (north - south))
    if not np.all((row >= 0) & (row < image.height) & (col >= 0) & (col < image.width)):
        raise ValueError(f"{scene.name}: centroid outside mosaic bounds")
    group["pixel_row"] = row.astype(int)
    group["pixel_col"] = col.astype(int)


def run(data, triples, scores, out):
    """Write one row per fixed match in seven_site_map_points.csv."""
    scenes = pd.read_csv(data / "study_sites" / "scenes.csv", float_precision="round_trip")
    sites = scenes[scenes.cohort == "seven"].set_index("site_slug", verify_integrity=True)
    if set(sites.index) != set(PANELS):
        raise ValueError("The seven study sites do not match the panel list")
    images = None
    if MANIFEST.is_file():
        images = pd.read_csv(MANIFEST).set_index("site_slug", verify_integrity=True)
        if set(images.index) != set(sites.index):
            raise ValueError("The imagery manifest must cover exactly the seven sites")

    source = triples.loc[triples.site_slug.isin(sites.index), IDENTITY + ["gba_wkb", "usbf_wkb"]]
    values = scores.loc[scores.site_slug.isin(sites.index), IDENTITY + ["modified"]]
    matches = source.merge(values, on=IDENTITY, validate="one_to_one")
    if (len(matches) != len(source) or len(matches) != len(values)
            or not matches.usbf_id.is_unique or not matches.reference_id.is_unique):
        raise ValueError("Geometry and score identities do not form a one-to-one match")
    frames = []
    for slug, panel in PANELS.items():
        site = sites.loc[slug]
        group = matches[matches.site_slug == slug].copy()
        if (group.empty or not group.scene.eq(site.scene).all()
                or not group.reference_month.eq(site.reference_month).all()):
            raise ValueError(f"{slug}: missing matches or inconsistent reference scene")
        gba = sh.from_wkb(group.pop("gba_wkb").to_numpy())
        usbf = sh.from_wkb(group.pop("usbf_wkb").to_numpy())
        if not np.array_equal(~sh.equals(gba, usbf), group.modified.to_numpy()):
            raise ValueError(f"{slug}: edited flags differ from footprint geometry")
        zone = int(((site.west + site.east) / 2 + 180) // 6) + 1
        epsg = 32600 + zone
        project = coordinates(4326, epsg)
        local = sh.transform(gba, lambda xy: np.column_stack(project(*xy.T)))
        centers = sh.centroid(local)
        x, y = sh.get_x(centers), sh.get_y(centers)
        lon, lat = coordinates(epsg, 4326)(x, y)
        if not np.all((lon >= site.west) & (lon <= site.east)
                      & (lat >= site.south) & (lat <= site.north)):
            raise ValueError(f"{slug}: invalid or out-of-scene centroid")
        group.insert(0, "figure1_panel", panel)
        group["longitude"], group["latitude"] = lon, lat
        group["utm_epsg"] = epsg
        group["utm_easting_m"], group["utm_northing_m"] = x, y
        if images is not None:
            pixels(group, site, images.loc[slug])
        frames.append(group.sort_values("reference_row"))
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(out / "seven_site_map_points.csv", index=False)
