import numpy as np
from scipy.ndimage import map_coordinates
from shapely.geometry import Polygon, Point
from shapely import set_precision
from . import guided as G, raster_rules as R

RULES=dict(V7_base='exact_original_GBA',V7_small_change_min_m2=6,V7_min_pixels=4,
    V7_addition_B0=.65,V7_addition_B1=.70,V7_removal_max_dual=.25,
    V7_RGB_gain=.035,V7_probability_gain=.04,missing_height_is_not_absence=True,
    original_holes_protected=True,small_FP_flag_only=True,GT_access=False)

def sample(array,xy,w):
    xy=np.asarray(xy);return map_coordinates(np.nan_to_num(array,nan=0.),[xy[:,1]/w['gy']-.5,xy[:,0]/w['gx']-.5],order=1,mode='constant',cval=0.)

def boundary(q,w,roi=None):
    pts=[];normals=[]
    for part in G.parts(q):
        for ring in [part.exterior,*part.interiors]:
            xy=np.asarray(ring.coords)
            for a,b in zip(xy[:-1],xy[1:]):
                d=b-a;l=np.linalg.norm(d)
                if l<.05:continue
                count=max(1,min(256,int(np.ceil(l/max(w['gx'],w['gy'])))))
                v=a+(np.arange(count)+.5)[:,None]/count*d;n=np.array([-d[1],d[0]])/l
                if not part.contains(Point(v[0]+.2*n)):n=-n
                if roi is not None:v=np.array([p for p in v if roi.covers(Point(p))]).reshape(-1,2)
                pts.extend(v);normals.extend([n]*len(v))
    if not pts:return dict(rgb=0.,prob=0.,samples=0)
    pts=np.asarray(pts);normal=np.asarray(normals);d=max(w['gx'],w['gy'])
    inside=pts+d*normal;outside=pts-d*normal
    valid=(sample(w['rgb_valid'].astype(float),inside,w)>.99)&(sample(w['rgb_valid'].astype(float),outside,w)>.99)
    if not valid.any():return dict(rgb=0.,prob=0.,samples=0)
    rg=abs(sample(w['rgb'].mean(0),inside,w)-sample(w['rgb'].mean(0),outside,w))
    pd=sample(w['prob'][1],inside,w)-sample(w['prob'][1],outside,w)
    return dict(rgb=float(np.minimum(rg,.20)[valid].mean()),prob=float(pd[valid].mean()),samples=int(valid.sum()))

def local_change_allowed(g,trial,region,kind,raw,alts,w,t):
    roi=region.buffer(2*max(w['gx'],w['gy']));before=boundary(g,w,roi);after=boundary(trial,w,roi)
    mask=R.burn(region,w['signed'].shape,t);core=R.burn(region.buffer(-max(w['gx'],w['gy'])),w['signed'].shape,t)
    if core.sum()<4:core=mask
    available=core&w['rgb_valid']&np.isfinite(w['prob']).all(0)
    if not core.any() or available.sum()<.95*core.sum():
        return False,dict(kind=kind,area_m2=region.area,reasons=['incomplete_local_sensor_context'])
    core=available
    m0=float(np.nanmean(w['prob'][0][core])) if core.any() else 0.;m1=float(np.nanmean(w['prob'][1][core])) if core.any() else 0.
    hv=w['height_valid']&core;fraction=float(hv.sum()/max(core.sum(),1));height=float(np.nanpercentile(w['signed'][hv],25 if kind=='add' else 75)) if hv.any() else None
    color=w['rgb'];green=(color[1]>1.10*color[0])&(color[1]>1.05*color[2]);green_fraction=float(green[core].mean()) if core.any() else 1.
    stable=min((region.intersection(a).area/region.area if kind=='add' else 1-region.intersection(a).area/region.area for a in [raw,*alts]),default=0.)
    reasons=[]
    if region.area<max(6,4*w['gx']*w['gy']):reasons.append('subresolution_change_keep_original_detail')
    if min(before['samples'],after['samples'])<4:reasons.append('insufficient_boundary_observations')
    if after['rgb']<before['rgb']+.035 or after['prob']<before['prob']+.04:reasons.append('no_joint_local_boundary_gain')
    if stable<.75:reasons.append('threshold_unstable_local_change')
    if kind=='add':
        if m0<.65 or m1<.70:reasons.append('weak_dual_model_addition')
        if green_fraction>.35:reasons.append('vegetation_ambiguous')
        if fraction>=.8 and height is not None and height<1.5:reasons.append('observed_low_height')
        elif fraction<.8 and (m0<.85 or m1<.85 or after['rgb']<before['rgb']+.06):reasons.append('missing_height_requires_stronger_image_evidence')
    else:
        # A missed mask is not proof a GBA projection should be deleted.
        if max(m0,m1)>.25:reasons.append('possible_real_GBA_detail')
        if fraction<.9 or height is None or height>1.5:reasons.append('no_reliable_absence_height')
    return not reasons,dict(kind=kind,area_m2=region.area,before=before,after=after,B0=m0,B1=m1,height_valid=fraction,height_quantile=height,
        green_fraction=green_fraction,stability=stable,reasons=reasons)

def retain_details(g,v6,raw,alts,neighbors,w,t):
    final=g;edits=[]
    # Only accepted V6 courtyard holes are carried over; never introduce holes
    # merely because raster prediction has a void.
    holes=G.holes_of(v6).difference(G.holes_of(g))
    for hole in G.parts(holes):
        trial=final.difference(hole)
        if trial.is_valid and trial.geom_type=='Polygon':final=trial;edits.append(dict(kind='preserve_qualified_hollow',area_m2=hole.area))
    for kind,regions in [('add',G.parts(v6.difference(g))),('remove',G.parts(g.difference(v6).difference(holes)))]:
        for region in sorted(regions,key=lambda p:-p.area):
            trial=final.union(region) if kind=='add' else final.difference(region)
            if not trial.is_valid or trial.geom_type!='Polygon':edits.append(dict(kind=kind,accepted=False,reasons=['topology']));continue
            ok,rec=local_change_allowed(final,trial,region,kind,raw,alts,w,t)
            if trial.intersection(neighbors).area>g.intersection(neighbors).area+.001:ok=False;rec['reasons'].append('neighbor_instance_overlap')
            if G.holes_of(g).difference(G.holes_of(trial)).area>.001:ok=False;rec['reasons'].append('original_hole_protection')
            rec['accepted']=ok;edits.append(rec)
            if ok:final=trial
    # No simplify/buffer-based whole-GBA cleaning. Collapse only numerical slits.
    if not final.equals_exact(g,0):
        snapped=set_precision(final,1e-6)
        if snapped.geom_type=='Polygon' and snapped.is_valid and snapped.symmetric_difference(final).area<.001:final=snapped
    return final,dict(decision='local_edits' if final.symmetric_difference(g).area>.001 else 'keep_original_details',edits=edits)
