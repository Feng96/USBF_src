import rasterio
from shapely.geometry import box
from shapely.ops import unary_union
from . import context as S, baseline as E, detail_rules as D
G, R, N = E.G, E.R, E.N
CTX = COHORT = None

def process(row):
    original = row.geometry
    rec = dict(key=row.key, status='unprocessed', geometry=original,
               possible_small_FP=False, decision='keep_original')
    if row.geometry_conflict or not original.is_valid or original.geom_type!='Polygon':rec['status']='abstain_original_geometry';return rec,{}
    w,why=CTX.window(original,row.anchor)
    if w is None:rec['status']='abstain_context:'+why;return rec,{}
    g=w['g'];t=rasterio.Affine(w['gx'],0,0,0,w['gy'],0);inside=R.burn(g,w['signed'].shape,t)
    if g.area<4 or g.area>20000 or max(w['signed'].shape)>1000:rec['status']='abstain_scale';return rec,{}
    if not inside.any() or w['rgb_valid'][inside].mean()<.98:rec['status']='abstain_incomplete_object_context';return rec,{}
    bounds=S.to_world(box(0,0,w['signed'].shape[1]*w['gx'],w['signed'].shape[0]*w['gy']),w)
    near=COHORT.iloc[COHORT.sindex.query(bounds,predicate='intersects')]
    neighbors=unary_union([CTX.local(r.geometry,w) for r in near.itertuples() if r.key!=row.key and r.geometry.is_valid])
    owner=G.ownership(inside,R.burn(neighbors,w['signed'].shape,t),w['gx'],w['gy'])
    def raw(th):return E.largest(R.geom(R.component((w['prob'][1]>=th)&owner&w['rgb_valid'],inside),t).difference(neighbors))
    model=raw(.5);alts=[raw(.35),raw(.65)]
    if model.is_empty:rec['status']='abstain_model_component';return rec,{}
    measured,_=R.measure(w,G.parts(neighbors))
    if any(a.is_empty for a in alts):
        candidate = g
    else:
        seed, _ = E.baseline(g, model, alts, neighbors, w, t, measured)
        candidate, _ = N.refine(g, seed, model, alts, neighbors, w, t, measured)

    max_overlap = g.intersection(neighbors).area + .001
    if not candidate.is_valid or candidate.geom_type != 'Polygon' or candidate.intersection(neighbors).area > max_overlap:
        candidate = g
    final, audit = D.retain_details(g, candidate, model, alts, neighbors, w, t)
    if not final.is_valid or final.geom_type != 'Polygon' or final.intersection(neighbors).area > max_overlap:
        final = g
    if final.symmetric_difference(g).area > .001:
        world = S.to_world(final, w)
        if world.is_valid and not world.is_empty:
            rec['geometry'] = world
    rec.update(status='processed', decision=audit['decision'],
               possible_small_FP=bool(g.area<20 and any(m['family']=='small_fp' and 'S' in m['levels'] for m in measured)))
    return rec, dict(key=row.key, boundary=audit)
