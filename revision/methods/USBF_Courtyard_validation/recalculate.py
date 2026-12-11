"""Recompute the two courtyard comparisons from the archived polygons at their mapped coordinates."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median
import shapely
import pyarrow.parquet as pq
from pyproj import Transformer
from shapely.geometry import Polygon
from shapely.ops import transform, unary_union

HERE=Path(__file__).resolve().parent
to_area=Transformer.from_crs(4326,5070,always_xy=True).transform

def components(geom):
    if geom is None or geom.is_empty: return []
    if geom.geom_type=='Polygon': return [geom]
    return [p for x in getattr(geom,'geoms',[]) for p in components(x)]

def rings(geom):
    return [Polygon(r) for p in components(geom) for r in p.interiors]

def projected(blob):
    return transform(to_area,shapely.from_wkb(blob)) if blob else None

def iou(a,b):
    return a.intersection(b).area/a.union(b).area

def write(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def sn7(p):
    counts=Counter()
    for batch in pq.ParquetFile(p).iter_batches(columns=['reference_wkb','gba_wkb','usbf_wkb']):
        for r in batch.to_pylist():
            have=[bool(rings(shapely.from_wkb(r[c]))) for c in ('reference_wkb','gba_wkb','usbf_wkb')]
            counts[tuple(have)]+=1
    return dict(fixed_matches=sum(counts.values()),reference_ring_buildings=sum(n for g,n in counts.items() if g[0]),reference_ring_both_products=counts[True,True,True],reference_ring_missing_both=counts[True,False,False])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--five-site',type=Path,default=HERE.parent/'USBF_SpaceNet7_validation/data/geometry_triples.parquet')
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    rows=[]
    for r in pq.read_table(HERE/'la_comparison.parquet').to_pylist():
        g,u,c,local=[projected(r[k]) for k in ('gba','usbf','county_building','county_local_courtyard')]
        cut=unary_union(rings(u)).intersection(g)
        pieces=components(cut);largest=max(pieces,key=lambda x:x.area) if pieces else None
        area=largest.area if largest is not None else 0.
        material=bool(area>=20 and float(r['inscribed_radius_m'])>=2)
        usable=r['building_match_status']=='unique'
        local_score=max((iou(largest,h) for h in components(local)),default=0.) if material else None
        rows.append(dict(case_id=r['case_id'],whole_building_matched=usable,material=material,
                  largest_cut_m2=area,local_county_courtyard_iou=local_score,
                  gba_iou=iou(g,c) if usable else None,courtyard_only_iou=iou(g.difference(cut),c) if usable and material else None,
                  usbf_iou=iou(u,c) if usable else None))
    matched=[r for r in rows if r['whole_building_matched']]
    material=[r for r in rows if r['material']]
    unique=[r for r in material if r['whole_building_matched']]
    supported=[r['local_county_courtyard_iou'] for r in material if r['local_county_courtyard_iou']>=.50]
    sm=sn7(args.five_site)
    out=dict(spacenet7=sm,county_tagged=len(rows),county_unique=len(matched),county_material=len(material),county_supported=len(supported),
        opening_iou_median=median(supported),opening_iou_range=[min(supported),max(supported)],
        all_unique_gba_iou=mean(r['gba_iou'] for r in matched),all_unique_usbf_iou=mean(r['usbf_iou'] for r in matched),
        material_unique=len(unique),table_6={k:mean(r[k] for r in unique) for k in ['gba_iou','courtyard_only_iou','usbf_iou']},
        material_unique_courtyard_only_improvements=sum(r['courtyard_only_iou']>r['gba_iou'] for r in unique),
        material_unique_courtyard_only_declines=sum(r['courtyard_only_iou']<r['gba_iou'] for r in unique))
    write(args.output/'case_scores.csv',rows)
    (args.output/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
