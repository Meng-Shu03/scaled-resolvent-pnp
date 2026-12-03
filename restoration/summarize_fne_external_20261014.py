"""Image-clustered external evaluation, preserving all seeds and failures."""
import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_certified_fne_locked import dump

ROOT=Path('formal_results/fne_external_20261014')

def write_csv(path,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k,v in r.items() if isinstance(v,(str,int,float,bool)) or v is None))
 with path.open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)

def ci(v):
 v=np.asarray(v,dtype=float);rng=np.random.default_rng(20261014)
 means=v[rng.integers(0,len(v),(4000,len(v)))].mean(axis=1)
 return dict(mean=float(v.mean()),image_std=float(v.std(ddof=1)) if len(v)>1 else 0.,
             ci95_low=float(np.quantile(means,.025)),ci95_high=float(np.quantile(means,.975)))

def main():
 d=json.loads((ROOT/'COMPLETE.json').read_text());rows=d['runs'];out=ROOT/'analysis';out.mkdir(exist_ok=True)
 index={(r['regime'],r['task'],r['source_id'],r['seed'],r['label']):r for r in rows}
 errors=[]
 for r in rows:
  ref=index.get((r['regime'],r['task'],r['source_id'],r['seed'],'reference'))
  if ref is None:errors.append('missing reference '+str(r));continue
  with np.load(r['final_state_path']) as f:x=f['x']
  with np.load(ref['final_state_path']) as f:xr=f['x']
  r['reference_residual_rms']=ref['native_rms']
  r['x_rms_to_reference']=float(np.linalg.norm(x-xr)/np.sqrt(x.size))
  r['x_relative_to_reference']=float(np.linalg.norm(x-xr)/max(np.linalg.norm(xr),1e-30))
  with np.load(Path(r['final_state_path']).parent/'curves.npz') as f:v=f['values']
  if not np.isfinite(v).all() or not np.isfinite(x).all():errors.append('nonfinite '+r['final_state_path'])
  budget=r['C']/v[:,0]**r['inner_p']
  if np.any(v[:,10]>budget*(1+1e-12)):errors.append('inner bound failure '+r['final_state_path'])
  r['all_recorded_inner_bounds_met']=bool(np.all(v[:,10]<=budget*(1+1e-12)))
 write_csv(out/'per_image_seed.csv',rows)
 fields=['final_psnr','final_ssim','native_rms','target_rms','x_rms_to_reference','restoration_calls','wall_seconds','iterations']
 group=defaultdict(list)
 for r in rows:group[r['regime'],r['task'],r['label']].append(r)
 groups=[];image_rows=[]
 for (regime,task,label),sub in sorted(group.items()):
  imgs=defaultdict(list)
  for r in sub:imgs[r['source_id']].append(r)
  means=[]
  for id,rr in sorted(imgs.items()):
   m=dict(regime=regime,task=task,label=label,source_id=id,n_seeds=len(rr),all_targets_met=all(r['met_target'] for r in rr))
   for f in fields:m[f]=float(np.mean([r[f] for r in rr]))
   means.append(m);image_rows.append(m)
  g=dict(regime=regime,task=task,label=label,n_images=len(imgs),n_runs=len(sub),
         all_targets_met=all(r['met_target'] for r in sub),three_seeds_each=all(len(rr)==3 for rr in imgs.values()))
  for f in fields:
   for k,value in ci([m[f] for m in means]).items():g[f+'_'+k]=value
  groups.append(g)
 comparisons=[]
 for regime in ['external','restricted']:
  tag='0667' if regime=='external' else '0400'
  for task in ['deblur','inpaint']:
   pairs=defaultdict(list)
   for r in rows:
    if (r['regime'],r['task'],r['label'])!=(regime,task,'cold_tau'+tag):continue
    w=index[regime,task,r['source_id'],r['seed'],'warm_tau'+tag]
    pairs[r['source_id']].append(dict(calls_ratio=w['restoration_calls']/r['restoration_calls'],
      seconds_ratio=w['wall_seconds']/r['wall_seconds'],psnr_delta=w['final_psnr']-r['final_psnr']))
   c=dict(regime=regime,task=task,n_images=len(pairs))
   for f in ['calls_ratio','seconds_ratio','psnr_delta']:
    for k,value in ci([np.mean([r[f] for r in rr]) for rr in pairs.values()]).items():c[f+'_'+k]=value
   comparisons.append(c)
 write_csv(out/'image_seed_means.csv',image_rows);write_csv(out/'group_statistics.csv',groups);write_csv(out/'paired_efficiency.csv',comparisons)
 result=dict(completed=len(rows),expected=1140,all_targets_met=d['all_targets_met'],failures=d['failures'],
  validation_errors=errors,groups=groups,efficiency=comparisons,
  ci_scope='Image-level bootstrap after averaging three seeds; not independent-pixel or independent-seed CI.')
 dump(out/'summary.json',result)
 lines=['# External and step-restricted experiments','',f"Completed: {len(rows)}/1140; all targets met: {d['all_targets_met']}",
  '', 'Thirty independent source images; three observations per image. Restricted case uses the preselected first ten.',
  'Confidence intervals resample source images after averaging seeds. No claim of universal performance superiority.', '',
  '|Regime|Task|Method|Images|PSNR mean|SSIM mean|Output RMS to reference|Calls|Seconds|',
  '|---|---|---|---:|---:|---:|---:|---:|---:|']
 for g in groups:lines.append('|'+ '|'.join(str(g[k]) if k in ['regime','task','label','n_images'] else f'{g[k]:.6g}' for k in ['regime','task','label','n_images','final_psnr_mean','final_ssim_mean','x_rms_to_reference_mean','restoration_calls_mean','wall_seconds_mean'])+'|')
 (out/'RESULTS.md').write_text('\n'.join(lines))
 fig,axes=plt.subplots(2,2,figsize=(12,8))
 for i,regime in enumerate(['external','restricted']):
  for j,task in enumerate(['deblur','inpaint']):
   chosen=[g for g in groups if g['regime']==regime and g['task']==task and g['label']!='reference']
   labels=[g['label'] for g in chosen];values=[g['x_rms_to_reference_mean'] for g in chosen]
   axes[i,j].bar(labels,values);axes[i,j].set_yscale('log');axes[i,j].tick_params(axis='x',labelrotation=22)
   axes[i,j].set(title=f'{regime}: {task}',ylabel='Mean output RMS to numerical reference')
 fig.tight_layout();fig.savefig(out/'model_distance.pdf');fig.savefig(out/'model_distance.png',dpi=160);plt.close(fig)
 # A preselected source/seed, never the best-looking recovery.
 manifest=json.loads(Path('formal_inputs/fne_external_20261014/manifest.json').read_text());entry=manifest['images'][0]
 gt=np.load(entry['ground_truth']['path']).transpose(1,2,0)[:,:,::-1]
 fig,axes=plt.subplots(2,4,figsize=(12,6))
 for j,task in enumerate(['deblur','inpaint']):
  panels=[('Ground truth',gt),('Observation',np.load(entry[task]['0.01']['observation']['path']).transpose(1,2,0)[:,:,::-1])]
  for label in ['direct_tau0400','warm_tau0400']:
   r=index['restricted',task,entry['source_id'],entry['seed'],label]
   with np.load(r['final_state_path']) as f:x=f['x'][0].transpose(1,2,0)[:,:,::-1]
   panels.append((label,x))
  for k,(title,x) in enumerate(panels):axes[j,k].imshow(np.clip(x,0,1));axes[j,k].set_title(task+' '+title,fontsize=9);axes[j,k].axis('off')
 fig.tight_layout();fig.savefig(out/'preselected_recovery.pdf');fig.savefig(out/'preselected_recovery.png',dpi=160);plt.close(fig)
 if len(rows)!=1140 or errors:raise SystemExit(3)
 print('ANALYSIS_COMPLETE',len(rows),'ALL_TARGETS',d['all_targets_met'],flush=True)

if __name__=='__main__':main()
