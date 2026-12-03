import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_certified_fne_locked import dump


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True)
    args=ap.parse_args(); root=Path(args.input); out=root/'analysis'; out.mkdir(exist_ok=True)
    data=json.loads((root/'COMPLETE.json').read_text()); rows=data['runs']
    protocol=json.loads((root/'protocol.json').read_text())
    index={(r['task'],r['image'],r['label']):r for r in rows}
    array_cache={}
    def xarray(row):
        key=row['final_state_path']
        if key not in array_cache:
            with np.load(key) as f: array_cache[key]=f['x'].copy()
        return array_cache[key]
    for r in rows:
        tag={.5:'05',1.:'1',2.:'2'}[r['lam']]
        ref=index[r['task'],r['image'],'reference_lam'+tag]
        x=xarray(r); xr=xarray(ref)
        r['x_rms_to_reference']=float(np.linalg.norm(x-xr)/np.sqrt(x.size))
        r['x_relative_to_reference']=float(np.linalg.norm(x-xr)/max(np.linalg.norm(xr),1e-30))
        r['reference_residual_rms']=ref['native_rms']
        r['reference_label']=ref['label']
    scalar_keys=[k for k,v in rows[0].items() if isinstance(v,(str,int,float,bool))]
    with (out/'per_image.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=scalar_keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    mean_fields=['iterations','final_psnr','final_ssim','native_rms','target_rms',
                 'x_rms_to_reference','x_relative_to_reference','data_rms','box_rms',
                 'restoration_calls','wall_seconds','postrun_fixed_P','postrun_fixed_P_upper']
    means=[]
    for task in sorted({r['task'] for r in rows}):
        for cfg in protocol['configs']:
            sub=[r for r in rows if r['task']==task and r['label']==cfg['label']]
            item=dict(task=task,label=cfg['label'],tau=cfg['tau'],lam=cfg['lam'],
                      method=cfg['method'],warm=cfg['warm'],C=cfg['C'],n_images=len(sub),
                      all_targets_met=all(r['met_target'] for r in sub))
            for key in mean_fields:
                vals=np.array([r[key] for r in sub]);item[key]=float(vals.mean())
                item[key+'_std']=float(vals.std(ddof=1)) if len(vals)>1 else 0.
                item[key+'_max']=float(vals.max())
            means.append(item)
    with (out/'group_means.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(means[0]));w.writeheader();w.writerows(means)
    # First time/call budget hitting common native residual goals, from saved
    # traces. Only same-lambda Scaled runs enter this efficiency comparison.
    eff=[]
    labels=['scaled_tau0333','warm_tau0333','tight_tau0333','scaled_tau1000']
    for r in rows:
        if r['label'] not in labels:continue
        with np.load(Path(r['final_state_path']).parent/'curves.npz') as f: values=f['values']; cols=list(f['columns'])
        for target in (1e-4,1e-5,1e-6,1e-7):
            ids=np.flatnonzero(values[:,cols.index('native_inclusion_rms')]<=target)
            j=int(ids[0]) if len(ids) else None
            eff.append(dict(task=r['task'],image=r['image'],label=r['label'],target=target,
                attained=j is not None,iteration=float(values[j,0]) if j is not None else None,
                calls=float(values[j,cols.index('calls')]) if j is not None else None,
                seconds=float(values[j,cols.index('seconds')]) if j is not None else None))
    with (out/'efficiency_targets.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(eff[0]));w.writeheader();w.writerows(eff)
    comparisons=[]
    for task in sorted({r['task'] for r in rows}):
        cold=[r for r in rows if r['task']==task and r['label']=='scaled_tau0333']
        warm=[index[task,r['image'],'warm_tau0333'] for r in cold]
        call_ratio=np.array([w['restoration_calls']/c['restoration_calls'] for c,w in zip(cold,warm)])
        time_ratio=np.array([w['wall_seconds']/c['wall_seconds'] for c,w in zip(cold,warm)])
        comparisons.append(dict(task=task,n_images=len(cold),
          warm_over_cold_calls_mean=float(call_ratio.mean()),warm_over_cold_seconds_mean=float(time_ratio.mean()),
          all_both_met=all(r['met_target'] for r in cold+warm)))
    summary=dict(completed=len(rows),all_targets_met=data['all_targets_met'],group_means=means,
                 efficiency_comparisons=comparisons,protocol=protocol)
    dump(out/'summary.json',summary)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for j,task in enumerate(sorted({r['task'] for r in rows})):
        for method in ('scaled','direct'):
            chosen=[r for r in means if r['task']==task and r['label'] in [method+'_tau0333',method+'_tau0667',method+'_tau1200']]
            if method=='scaled':chosen += [r for r in means if r['task']==task and r['label']=='scaled_tau1000']
            chosen.sort(key=lambda r:r['tau'])
            axes[0,j].semilogy([r['tau'] for r in chosen],[max(r['x_rms_to_reference'],1e-15) for r in chosen],'o-',label=method)
        axes[0,j].set(xlabel='Primal step size',ylabel='RMS distance to fixed-model reference',title=task)
        axes[0,j].legend(); axes[0,j].grid(alpha=.25)
        image=sorted(r['image'] for r in rows if r['task']==task)[0]
        for label in labels:
            row=index[task,image,label]
            with np.load(Path(row['final_state_path']).parent/'curves.npz') as f:v=f['values']
            axes[1,j].loglog(v[:,6],v[:,1],label=label)
        axes[1,j].set(xlabel='Denoiser calls',ylabel='Native inclusion residual / sqrt(K)',title='First image: '+task)
        axes[1,j].legend(fontsize=7);axes[1,j].grid(alpha=.25)
    fig.tight_layout();fig.savefig(out/'fixed_model_and_efficiency.pdf');fig.savefig(out/'fixed_model_and_efficiency.png',dpi=170);plt.close(fig)
    print(json.dumps(dict(completed=len(rows),all_targets_met=data['all_targets_met'],efficiency=comparisons),indent=2))


if __name__=='__main__':main()
