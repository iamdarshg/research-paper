from pathlib import Path
import hashlib,json
from geometry_frames import to_training_frame
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
source=Path('baseline-cpu/graft_ablation.py').read_text()
exec(source.split('results=[]')[0])
root=Path('baseline-cpu/graft_extension')
original=json.loads((root/'receipt_aligned.json').read_text())
case_names=['61']+[Path(r['local']).stem.split('-')[-1] for r in sample]
cases = {'Emmi case 61':tensors([hold]),**{f'AeroVerse {name}':tensors([occ]) for name,occ in zip(case_names[1:],avs)}}
cases.update({f'AeroVerse {name} aligned':tensors([to_training_frame(occ,source_frame='aeroverse_g99_y_up')]) for name,occ in zip(case_names[1:],avs)})
joint={ "native":tensors(avs), "aligned":tensors([to_training_frame(o,source_frame='aeroverse_g99_y_up') for o in avs]) }
joint_results=[]
pred={}
for row in original['rows']:
    seed,step=row['seed'],row['step']
    if step not in (28,112): continue
    p=root/row['checkpoint'];assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
    mdl=Pilot();mdl.load_state_dict(torch.load(p,weights_only=True)['model']);mdl.eval()
    with torch.no_grad():
        for frame,(x,y,m) in joint.items():
            joint_results.append(dict(seed=seed,step=step,frame=frame,loss=float(loss(mdl(x),y,m))))
        for case,(x,y,m) in cases.items():
            pred[case,seed,step]=mdl(x)[0,0]
metrics=[]
for case,(x,y,m) in cases.items():
    y=y[0,0].bool();m=m[0,0].bool()
    for seed in (12,23,37):
        for step in (28,112):
            l=pred[case,seed,step]
            for thresh in (.3,.5,.7):
                p=l.sigmoid()>=thresh
                hits=int((p&y&m).sum());extra=int((p&~y&m).sum());miss=int((~p&y&m).sum())
                bce=torch.nn.functional.binary_cross_entropy_with_logits(l,y.float(),reduction='none')
                metrics.append(dict(case=case,seed=seed,step=step,threshold=thresh,hits=hits,extra=extra,miss=miss,positive_bce=float(bce[y&m].mean()),negative_bce=float(bce[~y&m].mean()),iou=hits/max(hits+extra+miss,1)))
(root/'visual_receipt.json').write_text(json.dumps(dict(mask_metrics=metrics,joint=joint_results),indent=2))
for frame in joint:
    print(frame,[float(np.mean([r['loss'] for r in joint_results if r['frame']==frame and r['step']==step])) for step in (28,112)],flush=True)
SEED=23
bg='#101827';fg='#f1f5fc';muted='#adbbcf'
obs_c='#91a0b9';hit_c='#51d9c8';miss_c='#ffc466';extra_c='#ec7192'
def draw(ax,groups,view,lim):
    ax.set_facecolor(bg);ax.set_axis_off()
    ax.set_xlim3d(lim[0]);ax.set_ylim3d(lim[1]);ax.set_zlim3d(lim[2])
    ax.set_box_aspect([b-a for a,b in lim],zoom=1.25)
    ax.view_init(elev=view[0],azim=view[1]);ax.set_proj_type('ortho')
    for mask,c,s,alpha in groups:
        v=np.argwhere(mask)
        if len(v): ax.scatter(*v.T,c=c,s=s,alpha=alpha,linewidths=0,depthshade=False)
def render(filename,name,title,other):
    x,y,m=cases[name]
    y=y[0,0].numpy().astype(bool);m=m[0,0].numpy().astype(bool)
    ob=y&~m; target=y&m
    p={i:(pred[name,SEED,i][...].sigmoid().numpy()>=.5)&m for i in (28,112)}
    v=np.argwhere(y|p[28]|p[112]);lim=list(zip(v.min(0)-2,v.max(0)+2))
    fig=plt.figure(figsize=(9,6.3),dpi=190,facecolor=bg)
    fig.text(.055,.944,title,color=fg,size=22,weight='bold')
    fig.text(.055,.897,f'{name}  •  32³ surface grid  •  Seed 23  •  Threshold 0.50',color=muted,size=11)
    # Views of actual XYZ voxels, not new geometry.
    fig.subplots_adjust(left=.04,right=.98,top=.84,bottom=.19,wspace=.025,hspace=.41)
    for row,view in enumerate(((26,-53),(90,-90))):
      for col,i in enumerate((0,28,112)):
        ax=fig.add_subplot(2,3,row*3+col+1,projection='3d')
        groups=[(ob,obs_c,7,.55)]
        if not i:
            groups.append((target,hit_c,9,.95)); subtitle='Hidden reference'
        else:
            groups.extend([(target&~p[i],miss_c,9,.9),(p[i]&~target,extra_c,10,.78),(p[i]&target,hit_c,9,.95)])
            entry=next(v for v in metrics if v['case']==name and v['seed']==SEED and v['step']==i and v['threshold']==.5)
            subtitle=f'Step {i} · IoU {entry["iou"]:.2f}'
        draw(ax,groups,view,lim)
        if not row: ax.set_title(subtitle,y=1.02,color=fg,weight='semibold',fontsize=12)
    fig.text(.055,.127,'Top row: 3D view   /   Bottom row: overhead   /   Same camera and scale within each row',color=muted,size=9)
    handles=[Line2D([],[],marker='o',linestyle='',color=c,label=l,markersize=6) for c,l in [(obs_c,'Visible input'),(hit_c,'Reference / match'),(miss_c,'Missed'),(extra_c,'Extra')]]
    fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.044,.062),ncol=4,frameon=False,labelcolor=fg,fontsize=9)
    fig.text(.055,.043,other,color=muted,size=8.5)
    fig.savefig(root/filename,facecolor=bg);plt.close(fig)
render('emmi-checkpoint-comparison.png','Emmi case 61','Emmi-Wing | What changed after training','Synthetic body and tail remain part of the reference. Geometry only.')
render('aeroverse-checkpoint-comparison.png',f'AeroVerse {case_names[1]}','AeroVerse | What changed after training','One civilian transport example shown. Geometry only; no aerodynamic result.')
render('aeroverse-axis-corrected.png',f'AeroVerse {case_names[1]} aligned','AeroVerse | After correcting the axes','Native Y-up geometry mapped to the Emmi Z-up grid before inference; same untouched weights.')
for case in cases:
    for th in (.3,.5,.7):
        print(case,th,[{k:round(np.mean([r[k] for r in metrics if r['case']==case and r['step']==i and r['threshold']==th]),4) for k in ('hits','miss','extra','iou','positive_bce','negative_bce')} for i in (28,112)])
