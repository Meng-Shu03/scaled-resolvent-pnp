"""External frozen BSDS300 study and a step-restricted fixed-model study.

This is not a performance-tuned reconstruction benchmark. No test PSNR selection.
The t=1 check concerns the stated sufficient condition, not all solvers.
"""
import argparse,json,math,time
from pathlib import Path
import numpy as np
import torch
from run_certified_fne_locked import CertifiedDenoiser,dump,image_metrics,make_operator,norm,save_png,sha256
from run_fne_soft_model_20261014 import step,solve,selftest


def external_operator(root,entry,task,device,shape):
 if task=='deblur':return make_operator(root,task,device,shape)
 meta=entry['mask'];assert sha256(root/meta['path'])==meta['sha256']
 mask=torch.tensor(np.load(root/meta['path']),device=device,dtype=torch.float64)[None]
 assert tuple(mask.shape[1:])==tuple(shape) and bool(((mask==0)|(mask==1)).all())
 return (lambda x:mask*x),(lambda x:mask*x),dict(exact_self_adjoint_projection=True,operator_norm=1.,mask_sha256=meta['sha256'])


def cfg(label,tau,nu=1.,warm=False,reference=False,method='scaled',regime='external'):
 c=dict(label=label,tau=tau,sigma_p=.25,lam=1.,nu=nu,method=method,C=1e-5 if reference else .1,
        warm=warm,target=1e-9 if reference else 1e-7,max_outer=10000,inner_p=1.1,inner_cap=400,regime=regime)
 c['step_margin']=1/tau-.25-.5/nu
 assert c['step_margin']>0
 return c


def suite(regime):
 if regime=='external':
  return [cfg('reference',1.,reference=True),cfg('cold_tau0667',2/3),
          cfg('warm_tau0667',2/3,warm=True),cfg('warm_tau1200',1.2,warm=True),
          cfg('direct_tau0667',2/3,method='direct')]
 return [cfg('reference',.4,nu=.25,warm=True,reference=True,regime=regime),
         cfg('cold_tau0400',.4,nu=.25,regime=regime),
         cfg('warm_tau0400',.4,nu=.25,warm=True,regime=regime),
         cfg('direct_tau0400',.4,nu=.25,method='direct',regime=regime)]


@torch.no_grad()
def restricted_selftest():
 rows=[]
 for nu in (1.,.25):
  for tau in ((2/3,1.2) if nu==1. else (.2,.4)):
   for a in (.1,3.):
    for method in ['scaled','direct']:
     c=cfg('test',tau,nu=nu,method=method,reference=True)
     b=torch.tensor([-.3,.2,1.,2.7],dtype=torch.float64,device='cuda')
     x=b.clone();y=torch.zeros_like(b);u=None
     for n in range(1,10001):
      x,y,u,info,m=step(lambda z:z/(1+a),lambda z:z,lambda z:z,b,x,y,c,n,u)
      if m['native_rms']<=c['target']:break
     eff=1. if method=='scaled' else 1/tau
     err=norm(x-(b/(1+nu*eff*a)).clamp(0,1))
     assert err<2e-7 and m['native_rms']<=c['target'],(c,err,m)
     rows.append(dict(nu=nu,tau=tau,a=a,method=method,error=err,iterations=n))
 return rows


@torch.no_grad()
def run_one(root,out,D,entry,task,cfg):
    stem=entry['file'].removesuffix('.png')
    folder=out/task/stem/cfg['label']; folder.mkdir(parents=True,exist_ok=True)
    frozen_cfg=dict(cfg,image=entry['file'],task=task,noise_sigma=.01,source_id=entry['source_id'],seed=entry['seed'],regime=cfg['regime'])
    cfg_path=folder/'config.json'
    if cfg_path.exists() and json.loads(cfg_path.read_text())!=frozen_cfg:
        raise RuntimeError(f'Configuration mismatch in {folder}')
    dump(cfg_path,frozen_cfg)
    if (folder/'summary.json').exists():
        return json.loads((folder/'summary.json').read_text())
    gt_meta=entry['ground_truth']; b_meta=entry[task]['0.01']['observation']
    for meta in (gt_meta,b_meta):
        if 'sha256' in meta:
            assert sha256(root/meta['path'])==meta['sha256']
    gt_np=np.load(root/gt_meta['path']); b_np=np.load(root/b_meta['path'])
    gt=torch.tensor(gt_np,device='cuda',dtype=torch.float64)[None]
    b=torch.tensor(b_np,device='cuda',dtype=torch.float64)[None]
    phi,adj,opcheck=external_operator(root,entry,task,'cuda',gt_np.shape)
    x=b.clone(); y=torch.zeros_like(x); u=None
    curve=[]; calls0=D.calls; cumulative=0
    torch.cuda.synchronize(); started=time.perf_counter()
    for n in range(1,cfg['max_outer']+1):
        x,y,u,info,m=step(D,phi,adj,b,x,y,cfg,n,u)
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise RuntimeError('Nonfinite outer state')
        cumulative+=info['calls']
        torch.cuda.synchronize(); elapsed=time.perf_counter()-started
        curve.append([n,m['native_rms'],m['target_rms'],m['state_step_P'],
                      m['box_rms'],m['data_rms'],cumulative,elapsed,
                      info['calls'],info['residual'],info['bound'],info['ratio']])
        if n%500==0:
            print(json.dumps(dict(task=task,image=stem,run=cfg['label'],n=n,
                                  residual=m['native_rms'],calls=cumulative,seconds=elapsed)),flush=True)
        if m['native_rms']<=cfg['target']:
            break
    torch.cuda.synchronize(); wall=time.perf_counter()-started
    met=m['native_rms']<=cfg['target']
    # A postrun mapping evaluation with strict absolute inner tolerance. Store
    # the bound on the true P-fixed-point residual, not just a truncated update.
    diag_cfg=dict(cfg,C=1e-10,warm=False)
    xp,yp,_,diag,dm=step(D,phi,adj,b,x,y,diag_cfg,1,None)
    tau,sp=cfg['tau'],cfg['sigma_p']
    M=(1/tau+1/sp+math.sqrt((1/tau-1/sp)**2+4))/2
    fixed_error=math.sqrt(M*(1+4*sp*sp))*diag['bound']
    diagnostic_calls=D.calls-calls0-cumulative
    columns=['iteration','native_inclusion_rms','target_inclusion_rms','state_step_P',
             'box_violation_rms','data_residual_rms','calls','seconds',
             'inner_calls','inner_residual','inner_output_bound','inner_ratio']
    np.savez_compressed(folder/'curves.npz',values=np.asarray(curve),columns=np.asarray(columns))
    np.savez_compressed(folder/'final_state.npz',x=x.cpu().numpy(),y=y.cpu().numpy(),
                        u=u.cpu().numpy())
    psnr,ssim=image_metrics(gt,x)
    save_png(folder/'restored.png',x)
    summary=dict(**frozen_cfg,iterations=n,met_target=met,**m,final_psnr=psnr,
                 final_ssim=ssim,restoration_calls=cumulative,wall_seconds=wall,
                 diagnostic_calls=diagnostic_calls,postrun_fixed_P=dm['state_step_P'],
                 postrun_fixed_P_error_bound=fixed_error,
                 postrun_fixed_P_upper=dm['state_step_P']+fixed_error,
                 inner_max_calls=int(max(r[8] for r in curve)),tolerance_failures=0,
                 operator_equivalence=opcheck,curve_columns=columns,
                 final_state_path=str(folder/'final_state.npz'))
    dump(folder/'summary.json',summary)
    print('FINISHED',json.dumps({k:summary[k] for k in ('task','image','label','iterations',
          'met_target','native_rms','target_rms','final_psnr','restoration_calls','wall_seconds')}),flush=True)
    return summary




def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--selftest-only',action='store_true');a=ap.parse_args()
 root=Path.cwd();out=root/'formal_results/fne_external_20261014';out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 assert torch.cuda.is_available()
 tests=restricted_selftest();dump(out/'analytic_checks.json',dict(cases=len(tests),rows=tests))
 print('SELFTEST_PASS',len(tests),flush=True)
 if a.selftest_only:return
 mp=root/'formal_inputs/fne_external_20261014/manifest.json';manifest=json.loads(mp.read_text())
 ck=Path('/root/autodl-tmp/PnP-MMO-imaging/certified_results/cert_a08_clean_fullmodel.pth')
 assert sha256(ck)=='aa34c52880c1a11091cfc9c36128c400ae3ded3db575f34c43a1c298afd0f0c0'
 protocol=dict(manifest_sha256=sha256(mp),checkpoint_sha256=sha256(ck),source_sha256=sha256(Path(__file__)),
  base_source_sha256=sha256(root/'run_fne_soft_model_20261014.py'),
  configs={r:suite(r) for r in ['external','restricted']},external_images=30,restricted_images=10,
  seeds=manifest['seeds'],expected=1140,noise_sigma=.01,selection='fixed before any test inference',
  restriction=dict(nu=.25,lambda_=1.,beta=4.,sigma_p=.25,tau_max=4/9,
   single_call_tau=1.,single_call_margin=-1.25,
   even_sigma_to_zero_tau_upper=.5,
   scope='Fails this sufficient condition; not a proof of divergence or necessity for every splitting.'),
  reference_scope='numerical, target1e-9; not exact solution',normalization='Euclidean product norm / sqrt(K)',
  stats='cluster by source image; average three seeds within each image before confidence intervals')
 if (out/'protocol.json').exists():assert json.loads((out/'protocol.json').read_text())==protocol
 dump(out/'protocol.json',protocol)
 D=CertifiedDenoiser(ck,out,'cuda');rows=[];failures=[]
 entries=manifest['images']
 if a.pilot:entries=entries[:1]
 for regime in ['restricted','external']:
  for e in entries:
   if regime=='restricted' and e['rank']>=10:continue
   for task in ['deblur','inpaint']:
    for c in suite(regime):
     try:r=run_one(root,out/regime,D,e,task,c)
     except Exception as ex:
      failures.append(dict(regime=regime,image=e['file'],task=task,config=c,error=repr(ex)))
      dump(out/'failures.json',failures);print('FAILED',failures[-1],flush=True);continue
     rows.append(r)
     dump(out/('pilot_progress.json' if a.pilot else 'progress.json'),dict(completed=len(rows),expected=18 if a.pilot else 1140,failures=failures))
 result=dict(runs=rows,failures=failures,all_targets_met=not failures and all(r['met_target'] for r in rows))
 dump(out/('PILOT_COMPLETE.json' if a.pilot else 'COMPLETE.json'),result)
 print('COMPLETE',len(rows),'ALL_TARGETS',result['all_targets_met'],flush=True)
 if not result['all_targets_met']:raise SystemExit(2)

if __name__=='__main__':main()
