"""Recompute manuscript scalar summaries and final image-level paired CIs."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import statistics
import numpy as np

REPO=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def aggregate(rows,keys,fields):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k] for k in keys)].append(r)
    result=[]
    for key,group in groups.items():
        row=dict(zip(keys,key));row['n']=len(group)
        for field in fields:
            if all(field in r and r[field] not in ('',None) for r in group):row[field]=statistics.mean(float(r[field]) for r in group)
        result.append(row)
    return result
def boot(values):
    v=np.asarray(values,dtype=float);rng=np.random.default_rng(20261015)
    samples=v[rng.integers(0,len(v),(10000,len(v)))].mean(axis=1)
    lo,hi=np.quantile(samples,[.025,.975])
    return float(v.mean()),float(lo),float(hi)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=REPO/'reproduced/tables')
    a=ap.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    root=REPO/'results/formal_results'
    manifest=read(REPO/'restoration/formal_inputs/fne_external_20261014/manifest.json')
    ext=read(root/'fne_external_20261014/COMPLETE.json')['runs']
    assert len(ext)==1140
    index={(r['regime'],r['task'],r['source_id'],r['seed'],r['label']):r for r in ext}
    assert len(index)==len(ext)
    common=['final_psnr','final_ssim','native_rms','target_rms','restoration_calls','wall_seconds','iterations','x_rms_to_reference','x_relative_to_reference']
    # Reference distances are recorded in the postprocessing CSV. The source
    # image states are not redistributed; these fields are not recomputed here.
    enriched=csvrows(root/'fne_external_20261014/analysis/per_image_seed.csv')
    for regime,table in [('restricted','Table3'),('external','Table6')]:
        selected=[r for r in enriched if r['regime']==regime]
        assert len(selected)==(240 if regime=='restricted' else 900)
        save(out/(table+'.csv'),aggregate(selected,['task','label','tau','lam','method'],common))
    locked=read(REPO/'restoration/formal_inputs/fne_locked_20261013/manifest.json')
    save(out/'Table2.csv',[{'sigma':s,'alpha_deblur':locked['alpha_n_deblur'][str(s)],'alpha_inpaint':locked['alpha_n_inpaint'][str(s)],'inpaint_radius_extra_factor':.8} for s in locked['sigmas']])
    fixed=csvrows(root/'fne_soft_model_full_20261014/analysis/per_image.csv')
    assert len(fixed)==196
    save(out/'Table4.csv',aggregate(fixed,['task','label','tau','lam','method'],common))
    fields=['final_psnr','final_ssim','final_state_step_P','postrun_fixed_point_residual_P','final_native_inclusion_residual','restoration_denoiser_calls','mean_inner_calls','wall_seconds','tolerance_failures']
    certified=read(root/'certified_fne_locked_full_20261014/COMPLETE.json')['runs']
    assert len(certified)==140
    save(out/'Table5.csv',aggregate(certified,['task','sigma','method'],fields))
    paired=[]
    expected={('external','deblur'):(45.15,42.74,47.80,30.63,27.59,33.93),
              ('external','inpaint'):(36.92,35.03,39.12,28.42,26.31,30.87),
              ('restricted','deblur'):(61.31,58.86,64.06,54.90,52.11,57.99),
              ('restricted','inpaint'):(50.41,49.48,51.35,47.30,46.35,48.30)}
    for regime in ('external','restricted'):
        tag='0667' if regime=='external' else '0400'
        ids=manifest['ids'][:30 if regime=='external' else 10]
        for task in ('deblur','inpaint'):
            values=defaultdict(list)
            for sid in ids:
                within=defaultdict(list)
                for seed in manifest['seeds']:
                    warm=index[regime,task,sid,seed,'warm_tau'+tag]
                    cold=index[regime,task,sid,seed,'cold_tau'+tag]
                    direct=index[regime,task,sid,seed,'direct_tau'+tag]
                    within['call_reduction_percent'].append(100*(1-warm['restoration_calls']/cold['restoration_calls']))
                    within['time_reduction_percent'].append(100*(1-warm['wall_seconds']/cold['wall_seconds']))
                    within['scaled_minus_direct_psnr'].append(warm['final_psnr']-direct['final_psnr'])
                for k,v in within.items():values[k].append(float(np.mean(v)))
            row={'regime':regime,'task':task,'n_images':len(ids)}
            for k,v in values.items():
                mean,lo,hi=boot(v);row.update({k:mean,k+'_ci_low':lo,k+'_ci_high':hi})
            check=tuple(round(row[k],2) for k in ('call_reduction_percent','call_reduction_percent_ci_low','call_reduction_percent_ci_high','time_reduction_percent','time_reduction_percent_ci_low','time_reduction_percent_ci_high'))
            assert check==expected[regime,task],(regime,task,check)
            paired.append(row)
    save(out/'Table7.csv',paired)
    for table,source in [('Table8','inner_C_ablation.csv'),('TableA3','tau_ablation.csv')]:
        # Recalculate from each COMPLETE.json, selecting the same settings.
        configs=([('certified_fne_innerC1_sig010_20261014',1),('certified_fne_locked_full_20261014',.1),('certified_fne_innerC001_sig010_20261014',.01)] if table=='Table8' else
                 [('certified_fne_tau025_sig010_20261014',.25),('certified_fne_tau040_sig010_20261014',.4),('certified_fne_locked_full_20261014',.5)])
        combined=[]
        for folder,param in configs:
            rows=[r for r in read(root/folder/'COMPLETE.json')['runs'] if r['method']=='scaled' and r['sigma']==.01]
            for r in aggregate(rows,['task'],fields):r['C' if table=='Table8' else 'tau']=param;combined.append(r)
        save(out/(table+'.csv'),combined)
    official=read(root/'official_fne_locked_deblur_20261013/COMPLETE.json')['runs']
    save(out/'TableA1.csv',aggregate(official,['task','sigma','method'],fields))
    direct=[]
    for p in (root/'official_fne_locked_inpaint_20261013').rglob('summary.json'):
        r=read(p)
        if r.get('method')=='direct':direct.append(r)
    assert len(direct)==35
    save(out/'TableA2.csv',aggregate(direct,['task','sigma','method'],fields))
    save(out/'Table9.csv',csvrows(REPO/'results/certificate_validation/network_summary.csv'))
    (out/'reanalysis_status.json').write_text(json.dumps({'bootstrap_replicates':10000,'bootstrap_seed':20261015,
      'cluster_unit':'source image; average three seed-level paired quantities first','Table7_matches_manuscript_rounded_values':True,
      'reference_distances':'averaged from archived postprocessing records; not recomputed from image arrays',
      'Table9':'copied summary; independently recomputed by verify_results.py'},indent=2),encoding='utf-8')
    print('Recreated Tables 2-9 and A1-A3. Final Table 7 rounded values match. Output:',out.name)
if __name__=='__main__':main()
