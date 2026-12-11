"""Synthetic controls only: these tests are not reference-validation samples."""
import numpy as np
import pytest
from shapely.geometry import Polygon,box
from usbf.data.sensors import load_sensor
from usbf.io.common import sha,safe_path

def test_zero_height_is_valid_measurement(tmp_path):
    p=tmp_path/'sensor.npz';np.savez(p,rgb=np.zeros((3,8,8),'float32'),signed=np.zeros((8,8),'float32'),valid=np.ones((8,8)),rgb_valid=np.ones((8,8),bool))
    r=dict(path=str(p),sha256=sha(p),crs='EPSG:32611',transform=[1,0,0,0,-1,8])
    a=load_sensor(r,True);assert a['height_valid'].all();assert np.array_equal(a['signed'],np.zeros((8,8)))

def test_regression_distinguishes_nanometre_roundoff_from_real_displacement():
    from shapely.affinity import translate
    from usbf.evaluation.regression import geometry_check
    a=box(500000,4000000,500020,4000020)
    assert geometry_check(a,translate(a,xoff=5e-9))['numerically_equivalent']
    assert not geometry_check(a,translate(a,xoff=.001))['numerically_equivalent']

def test_regression_rejects_changed_ring_structure_even_for_tiny_holes():
    from shapely.geometry import Polygon
    from usbf.evaluation.regression import geometry_check
    a=box(500000,4000000,500020,4000020)
    b=Polygon(a.exterior,[box(500010,4000010,500010.000001,4000010.000001).exterior])
    assert not geometry_check(a,b)['numerically_equivalent']

def test_regression_refuses_incomplete_fixed_sample(tmp_path):
    import geopandas as gpd
    from usbf.evaluation.regression import compare
    a=gpd.GeoDataFrame(dict(key=['a','b']),geometry=[box(0,0,1,1),box(2,2,3,3)],crs=4326).set_index('key')
    folder=tmp_path/'example/regression';folder.mkdir(parents=True)
    a.to_parquet(folder/'expected_final.parquet')
    a.iloc[:1].reset_index().to_parquet(tmp_path/'product.parquet')
    with pytest.raises(ValueError,match='complete fixed example'):
        compare(tmp_path,tmp_path/'product.parquet',tmp_path/'report.json')

def test_metric_roundoff_preserves_exact_boundary_counts_and_rejects_real_changes():
    import pandas as pd
    from usbf.evaluation.numerical import compare_metric_columns
    expected=pd.DataFrame({'x_intersection_m2':[10.], 'x_union_m2':[25.],
        'x_iou':[.4], 'x_pred_n':[100], 'x_bf1_1m':[.5]})
    actual=expected.copy();actual['x_intersection_m2']+=5e-8
    actual['x_iou']=actual.x_intersection_m2/actual.x_union_m2
    assert compare_metric_columns(actual,expected)['status']=='passed'
    changed=actual.copy();changed['x_pred_n']+=1
    assert compare_metric_columns(changed,expected)['failing_columns']=={'x_pred_n':1}
    changed=actual.copy();changed['x_intersection_m2']+=.001
    assert 'x_intersection_m2' in compare_metric_columns(changed,expected)['failing_columns']
    changed=actual.copy();changed['x_iou']+=.001
    assert 'x_iou' in compare_metric_columns(changed,expected)['failing_columns']

def test_corrupt_input_refused(tmp_path):
    p=tmp_path/'bad.npz';p.write_bytes(b'broken')
    with pytest.raises(ValueError,match='checksum'):load_sensor(dict(path=p,sha256='0'*64),True)

@pytest.mark.parametrize(('target','expected'),[
    (box(0,0,10,10), 'unchanged'),
    (box(0,0,10.0005,10), 'unchanged'),
    (box(0,0,12,10), 'addition'),
    (box(0,0,8,10), 'removal'),
    (box(2,0,12,10), 'addition_and_removal'),
    (Polygon(box(0,0,12,10).exterior,[box(2,2,6,6).exterior]), 'courtyard_opening'),
])
def test_reported_operation_uses_geometric_differences(target, expected):
    from usbf.refinement.pipeline import modification_type
    original=box(0,0,10,10)
    assert modification_type(original,target,target.difference(original).area,original.difference(target).area)==expected

def test_growing_existing_hole_is_a_courtyard_opening():
    from usbf.refinement.pipeline import modification_type
    shell=box(0,0,10,10).exterior
    before=Polygon(shell,[box(3,3,5,5).exterior])
    after=Polygon(shell,[box(2,2,6,6).exterior])
    assert modification_type(before,after,0,before.difference(after).area)=='courtyard_opening'

def test_asset_path_escape_refused(tmp_path):
    with pytest.raises(ValueError):safe_path(tmp_path,'../outside')

def test_missing_weight_fails_clearly(tmp_path):
    from usbf.models.inference import load_models
    with pytest.raises(FileNotFoundError,match='frozen'):load_models(tmp_path,'cpu')

def test_import_has_no_scheduler_dependency():
    import sys
    assert not any(n.startswith(('pyslurm','scripts.hpc')) for n in sys.modules)

def test_no_matches_has_no_fabricated_zero_scores():
    import pandas as pd,geopandas as gpd
    from usbf.evaluation.replay import score_geometries
    g=gpd.GeoDataFrame(geometry=[],crs=32611)
    result=score_geometries(g,{},g,pd.DataFrame())
    assert result.empty and len(result.columns)==0

def test_hollow_requires_real_low_height_not_mask_dropout():
    from usbf.refinement.raster_rules import measure
    g=box(10,10,90,90);p=np.zeros((100,100),'float32');p[10:90,10:90]=.95;p[40:60,40:60]=.05
    h=np.zeros_like(p);h[10:90,10:90]=8;h[40:60,40:60]=0
    w=dict(g=g,rgb=np.full((3,100,100),.5,'float32'),signed=h,prob=np.stack([p,p]),
           rgb_valid=np.ones_like(p,bool),height_valid=np.ones_like(p,bool),gx=1.,gy=1.)
    a,_=measure(w);assert any(r['family']=='hollow' and 'S' in r['levels'] for r in a)
    w['height_valid'][40:60,40:60]=False
    b,_=measure(w);assert not any(r['family']=='hollow' and 'S' in r['levels'] for r in b)

def test_joint_guard_restores_source_for_new_overlap():
    import geopandas as gpd
    from usbf.refinement.pipeline import joint_guard
    original=np.array([box(-115,36,-114.999,36.001),box(-114.9989,36,-114.998,36.001)])
    neighbor=gpd.GeoDataFrame({'key':['one','two']},geometry=original,crs=4326)
    candidates=original.copy(); candidates[0]=box(-115,36,-114.9985,36.001)
    final,guards=joint_guard(original,candidates,neighbor,neighbor.key.to_numpy())
    assert final[0].wkb==original[0].wkb and guards==[{'key':'one','reason':'joint_or_original_neighbor_overlap'}]

def test_hole_and_original_geometry_survive_geoparquet_readback(tmp_path):
    import geopandas as gpd,shapely
    from shapely.geometry import Polygon
    a=box(0,0,20,20);b=Polygon(a.exterior,[box(5,5,10,10).exterior])
    f=gpd.GeoDataFrame(dict(key=['osm:123'],gba_geometry=gpd.GeoSeries([a],crs=32611)),geometry=[b],crs=32611)
    p=tmp_path/'with-hole.parquet';f.to_parquet(p,index=False);r=gpd.read_parquet(p)
    assert len(r.geometry.iloc[0].interiors)==1 and r.geometry.iloc[0].wkb==b.wkb
    assert r.gba_geometry.iloc[0].wkb==a.wkb

def test_offline_full_inputs_are_actually_verified(tmp_path):
    from usbf.data.download import fetch
    from usbf.io.common import save
    save(tmp_path/'FILES.json',{})
    with pytest.raises(FileNotFoundError):fetch(tmp_path,offline=True,full_inputs=True)
    save(tmp_path/'full/FULL_FILES.json',{})
    assert fetch(tmp_path,offline=True,full_inputs=True)['full']['status']=='passed'

def test_download_extract_verify_and_offline_cache(tmp_path):
    """Local file transport control, not evidence of public download availability."""
    import tarfile
    from usbf.data.download import fetch
    from usbf.io.common import save
    source=tmp_path/'source';source.mkdir();(source/'real-name.txt').write_text('transport fixture')
    spec={'sha256':sha(source/'real-name.txt'),'bytes':(source/'real-name.txt').stat().st_size}
    save(source/'FILES.json',{'real-name.txt':spec})
    archive=tmp_path/'fixture.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for p in sorted(source.iterdir()):t.add(p,arcname=p.name)
    registry=tmp_path/'registry.json'
    save(registry,dict(assets=[dict(name=archive.name,url=archive.as_uri(),destination='downloads/'+archive.name,
        sha256=sha(archive),bytes=archive.stat().st_size,archive='tar.gz')]))
    target=tmp_path/'cache';assert fetch(target,registry)['verification']['files']==1
    assert fetch(target,offline=True)['files']==1
    (target/'real-name.txt').write_text('corrupted')
    with pytest.raises(ValueError,match='checksum'):fetch(target,offline=True)

def test_archive_traversal_is_rejected(tmp_path):
    import tarfile,io
    from usbf.data.download import fetch
    from usbf.io.common import save
    archive=tmp_path/'bad.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        member=tarfile.TarInfo('../escaped');member.size=1;t.addfile(member,io.BytesIO(b'x'))
    registry=tmp_path/'registry.json'
    save(registry,dict(assets=[dict(name=archive.name,url=archive.as_uri(),destination='downloads/bad.tar.gz',
        sha256=sha(archive),bytes=archive.stat().st_size,archive='tar.gz')]))
    with pytest.raises(ValueError,match='escapes'):fetch(tmp_path/'cache',registry)
    assert not (tmp_path/'escaped').exists()

def test_metrics_use_the_active_geometry_column():
    """The scorer uses the selected geometry column of each product."""
    import geopandas as gpd,pandas as pd
    from usbf.evaluation.replay import score_geometries
    source=gpd.GeoDataFrame(dict(key=['k']),geometry=[box(500000,4000000,500002,4000002)],crs=32611).set_index('key')
    reference=source.copy();reference.index=['r']
    product=source.copy();product['original_geometry']=source.geometry.copy()
    product['geometry']=[box(500000,4000000,500008,4000008)]
    old=product.set_geometry('original_geometry')
    left,bottom,right,top=product.to_crs(5070).total_bounds
    pairs=pd.DataFrame([dict(key='k',reference_id='r',shift_east_m=0.,shift_north_m=0.,
        roi_xmin=left-5,roi_ymin=bottom-5,roi_xmax=right+5,roi_ymax=top+5)])
    result=score_geometries(source,{'before':old,'after':product},reference,pairs)
    assert result.loc['k','raw_reference_before_iou']==1.
    assert result.loc['k','raw_reference_after_iou']<.1


def test_archived_results_are_explicitly_requested(tmp_path):
    from usbf.evaluation.replay import replay
    with pytest.raises(ValueError, match='archived'):
        replay(tmp_path, tmp_path/'output')
    assert not (tmp_path/'output').exists()
