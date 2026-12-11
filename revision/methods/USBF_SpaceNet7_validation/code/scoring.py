"""Score footprint triples using the SpaceNet 7 study's common 0.5 m grid."""
import math

import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import binary_erosion, distance_transform_edt
from shapely.affinity import translate

ALBERS = Transformer.from_crs(4326, 5070, always_xy=True)
PIXEL = 0.5
AREA_THRESHOLD = 0.01
METRICS = ('iou', 'bf1_1m', 'bf1_2m')


def project(wkb):
    return shapely.transform(shapely.from_wkb(wkb), ALBERS.transform, interleaved=False)


def classify_edits(gba, usbf):
    """Measure changes to outlines at their published positions in EPSG:5070."""
    added = usbf.difference(gba)
    removed = gba.difference(usbf)

    def holes(geometry):
        rings = [shapely.Polygon(r) for polygon in shapely.get_parts(geometry)
                 for r in polygon.interiors]
        return shapely.union_all(rings)

    changed = not gba.equals(usbf)
    if not changed:
        operation = 'unchanged'
    elif holes(usbf).difference(holes(gba)).area > AREA_THRESHOLD:
        operation = 'courtyard_opening'
    elif added.area > AREA_THRESHOLD and removed.area > AREA_THRESHOLD:
        operation = 'addition_and_removal'
    elif added.area > AREA_THRESHOLD:
        operation = 'addition'
    elif removed.area > AREA_THRESHOLD:
        operation = 'removal'
    else:
        raise ValueError('Changed outlines have no edit exceeding the area threshold')
    return operation, added, removed


def boundary_f1(n_pred, n_ref, hits_pred, hits_ref):
    if n_pred == n_ref == 0:
        return 1.0
    precision = hits_pred / n_pred if n_pred else 0.0
    recall = hits_ref / n_ref if n_ref else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score_frame(gba, usbf, reference):
    """Compute vector IoU and raster boundary F1 on projected, placed polygons."""
    west, south, east, north = shapely.total_bounds([gba, usbf, reference])
    roi = shapely.box(math.floor(2 * west) / 2 - 1, math.floor(2 * south) / 2 - 1,
                      math.ceil(2 * east) / 2 + 1, math.ceil(2 * north) / 2 + 1)
    xmin, ymin, xmax, ymax = roi.buffer(3).bounds
    dimensions = (math.ceil((ymax - ymin) / PIXEL), math.ceil((xmax - xmin) / PIXEL))
    transform = from_origin(xmin, ymax, PIXEL, PIXEL)

    def burn(geom):
        return rasterize([(geom, 1)], out_shape=dimensions, transform=transform,
                         dtype='uint8').astype(bool)

    allowed = burn(roi)

    def boundary(geom):
        mask = burn(geom)
        return (mask ^ binary_erosion(mask)) & allowed

    ref_edge = boundary(reference)
    n_ref = int(ref_edge.sum())
    ref_dist = distance_transform_edt(~ref_edge, sampling=PIXEL) if n_ref else None

    def score(geom):
        result = {'iou': geom.intersection(reference).area / geom.union(reference).area}
        edge = boundary(geom)
        n_pred = int(edge.sum())
        pred_dist = distance_transform_edt(~edge, sampling=PIXEL) if n_pred else None
        for tolerance in (1, 2):
            hits_pred = int((ref_dist[edge] <= tolerance).sum()) if n_ref else 0
            hits_ref = int((pred_dist[ref_edge] <= tolerance).sum()) if n_pred else 0
            result[f'bf1_{tolerance}m'] = boundary_f1(n_pred, n_ref, hits_pred, hits_ref)
        return result

    source_scores = score(gba)
    product_scores = source_scores if usbf is gba else score(usbf)
    return {f'{name}_{metric}': values[metric]
            for name, values in [('gba', source_scores), ('usbf', product_scores)]
            for metric in METRICS}


def score_triple(wkb_triple):
    gba_bytes, usbf_bytes, ref_bytes = wkb_triple
    gba = project(gba_bytes)
    usbf = gba if usbf_bytes == gba_bytes else project(usbf_bytes)
    ref = project(ref_bytes)
    if not all(g.is_valid and g.area > 0 for g in (gba, usbf, ref)):
        raise ValueError('Invalid or empty geometry in a matched triple')

    operation, added, removed = classify_edits(gba, usbf)
    values = dict(modified=operation != 'unchanged', modification_type=operation,
                  added_area_m2=added.area, removed_area_m2=removed.area,
                  added_inside_reference_m2=added.intersection(ref).area,
                  removed_outside_reference_m2=removed.difference(ref).area,
                  gba_area_m2=gba.area, usbf_area_m2=usbf.area, reference_area_m2=ref.area)
    target = ref.centroid

    def align(geom):
        dx, dy = target.x - geom.centroid.x, target.y - geom.centroid.y
        return translate(geom, dx, dy), math.hypot(dx, dy)

    centered_gba, values['gba_centroid_m'] = align(gba)
    if gba is usbf:
        centered_usbf, values['usbf_centroid_m'] = centered_gba, values['gba_centroid_m']
    else:
        centered_usbf, values['usbf_centroid_m'] = align(usbf)
    for frame, source, product in [('native', gba, usbf),
                                   ('centered', centered_gba, centered_usbf)]:
        scores = score_frame(source, product, ref)
        values.update((f'{frame}_{key}', value) for key, value in scores.items())
    return values
