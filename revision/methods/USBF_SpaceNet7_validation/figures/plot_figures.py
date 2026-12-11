"""Render manuscript Figures 3–5. Run with matplotlib, NumPy and Pillow."""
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
    titles=['NAIP imagery','Original GBA','Revised USBF'] if number==4 else ['NAIP imagery','Before centroid alignment','After centroid alignment']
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
            ax=fig.add_axes([x,y,pw,ph]);ax.imshow(image,extent=(west,east,south,north),interpolation='nearest' if number in (3,4) else 'bilinear')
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
    fig.savefig(ROOT/f'Figure_{number}.png',dpi=300)
    wrapped=fill(caption,width=96,break_long_words=False,break_on_hyphens=False)
    extra=.145*(wrapped.count('\n')+1)+.15
    fig.text(.016,-.01,wrapped,ha='left',va='top',fontsize=8.1)
    fig.savefig(ROOT/f'Figure_{number}.pdf',dpi=300,bbox_inches=Bbox.from_extents(0,-extra,width,height))
    plt.close(fig)
if __name__=='__main__':
    cases=json.loads((ROOT/'inputs/cases.json').read_text());caps=json.loads((ROOT/'inputs/captions.json').read_text())
    ops=json.loads((ROOT/'inputs/operation_cases.json').read_text())
    for n,rows in [(3,ops),(4,cases[:2]),(5,cases[2:])]:draw(n,rows,caps[str(n)])
