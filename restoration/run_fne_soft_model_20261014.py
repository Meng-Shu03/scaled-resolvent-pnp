"""Mechanism study: fixed FNE prior, quadratic fidelity and a box constraint.

Not a Table V replication. All selection is independent of test-image PSNR.
Inclusion norms are reported per sqrt(number of primal coordinates), shared
across step sizes. High-accuracy references are numerical, not exact solutions.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from run_certified_fne_locked import (CertifiedDenoiser, dump, image_metrics,
                                     make_operator, norm, save_png, sha256)


def solve(D, s, t, delta, initial=None, cap=400):
    if abs(t - 1.) < 1e-14:
        return D(s), s.clone(), dict(calls=1, residual=0., bound=0., ratio=0.)
    u = s.clone() if initial is None else initial.clone()
    threshold = min(1., t) * delta
    previous, max_ratio = None, 0.
    for call in range(1, cap + 1):
        p = D(u)
        e = t * u + (1 - t) * p - s
        rn = norm(e)
        if not math.isfinite(rn):
            raise RuntimeError('Nonfinite inner residual')
        if previous is not None and previous > 1e-10:
            max_ratio = max(max_ratio, rn / previous)
        if rn <= threshold:
            return p, u, dict(calls=call, residual=rn,
                             bound=rn / min(1., t), ratio=max_ratio)
        if call < cap:
            u = u - 2 / (1 + t) * e
        previous = rn
    raise RuntimeError(f'Inner cap failure: t={t}, residual={rn}, threshold={threshold}')


def step(D, phi, adj, b, x, y, cfg, n, previous_u):
    tau, sp, lam, nu = [cfg[k] for k in ('tau', 'sigma_p', 'lam', 'nu')]
    s = x - tau * (adj(phi(x) - b) / nu + y)
    if cfg['method'] == 'direct':
        p, u = D(s), s
        info = dict(calls=1, residual=0., bound=0., ratio=0.)
        native_lam = 1 / tau
    else:
        initial = previous_u if cfg['warm'] else None
        p, u, info = solve(D, s, tau * lam, cfg['C'] / n**1.1, initial)
        native_lam = lam
    temp = y + sp * (2 * p - x)
    q = temp - sp * (temp / sp).clamp(0, 1)
    a = u - p  # exact graph member of A in exact arithmetic
    grad = adj(phi(p) - b) / nu
    rx = native_lam * a + grad + q
    ry = (y - q) / sp + p - x
    target_rx = lam * a + grad + q
    scale = math.sqrt(p.numel())
    native = math.hypot(norm(rx), norm(ry)) / scale
    target = math.hypot(norm(target_rx), norm(ry)) / scale
    dx, dy = p-x, q-y
    psq = float((dx.square().sum()/tau + dy.square().sum()/sp - 2*(dx*dy).sum()))
    if psq < -1e-12:
        raise RuntimeError('P is not positive definite numerically')
    return p, q, u, info, dict(
        native_rms=native, target_rms=target,
        state_step_P=math.sqrt(max(psq, 0.)),
        box_rms=norm(p-p.clamp(0,1))/scale,
        data_rms=norm(phi(p)-b)/scale,
        native_lam=native_lam)


def config(label, tau, lam=1., method='scaled', C=.1, warm=False, target=1e-7):
    cfg = dict(label=label, tau=tau, sigma_p=.25, lam=lam, nu=1.,
               method=method, C=C, warm=warm, target=target, max_outer=6000,
               inner_p=1.1, inner_cap=400)
    cfg['step_margin'] = 1/tau-cfg['sigma_p']-.5/cfg['nu']
    assert cfg['step_margin'] > 0
    return cfg


def suite():
    # beta<=1, L=I, sigma_p=.25: tau_max=4/3.
    # Three fractions {.25,.5,.9} of that bound, plus t=1 anchor.
    runs = [config('reference_lam1', 1., target=1e-10)]
    for tau, tag in [(1/3,'0333'), (2/3,'0667'), (1.2,'1200')]:
        runs += [config('scaled_tau'+tag,tau),
                 config('direct_tau'+tag,tau,method='direct')]
    runs += [config('scaled_tau1000',1.)]
    # lambda changes use fixed tau=2/3; lambda0=1 is a mechanism-study choice,
    # not tuned on the evaluation images or claimed to optimize restoration.
    for lam, tag in [(.5,'05'), (2.,'2')]:
        runs += [config('scaled_lam'+tag,2/3,lam=lam),
                 config('reference_lam'+tag,2/3,lam=lam,C=1e-5,target=1e-10)]
    runs += [config('warm_tau0333',1/3,warm=True),
             config('tight_tau0333',1/3,C=1e-5)]
    return runs


@torch.no_grad()
def selftest():
    rows=[]
    for a in (0.1,3.):
        D=lambda x: x/(1+a)
        b=torch.tensor([-.3,.2,1.,2.7],dtype=torch.float64,device='cuda')
        identity=lambda x:x
        for tau in (1/3,2/3,1.,1.2):
            for method in ('scaled','direct'):
                for lam in (.5,1.,2.):
                    cfg=config('analytic',tau,lam,method,C=1e-7,target=1e-10)
                    x=b.clone(); y=torch.zeros_like(b); u=None
                    for n in range(1,6001):
                        x,y,u,info,m=step(D,identity,identity,b,x,y,cfg,n,u)
                        if m['native_rms']<=cfg['target']:
                            break
                    eff=lam if method=='scaled' else 1/tau
                    expected=(b/(1+eff*a)).clamp(0,1)
                    error=norm(x-expected)
                    assert error<2e-8 and m['native_rms']<=cfg['target'],(cfg,error,m)
                    rows.append(dict(a=a,tau=tau,lam=lam,method=method,n=n,error=error))
    # Check returned u,p consistency and error certificate for both scale regimes.
    for t in (.1,.5,1.,2.,5.):
        D=lambda x:x/4
        s=torch.tensor([1.,-3.],dtype=torch.float64,device='cuda')
        for initial in (None,100*s):
            p,u,info=solve(D,s,t,1e-9,initial)
            assert norm(p-D(u))<1e-14
            assert norm(p-s/(1+3*t))<=info['bound']+1e-14
    return dict(cases=len(rows),max_error=max(r['error'] for r in rows),runs=rows)


@torch.no_grad()
def run_one(root,out,D,entry,task,cfg):
    stem=entry['file'].removesuffix('.png')
    folder=out/task/stem/cfg['label']; folder.mkdir(parents=True,exist_ok=True)
    frozen_cfg=dict(cfg,image=entry['file'],task=task,noise_sigma=.01)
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
    phi,adj,opcheck=make_operator(root,task,'cuda',gt_np.shape)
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
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    parser.add_argument('--images',type=int,default=1)
    parser.add_argument('--tasks',nargs='+',default=['deblur','inpaint'])
    parser.add_argument('--selftest-only',action='store_true')
    args=parser.parse_args()
    root=Path.cwd(); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4); torch.manual_seed(20261014)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
    tests=selftest(); dump(out/'analytic_checks.json',tests)
    print('SELFTEST_PASS',tests['cases'],tests['max_error'],flush=True)
    if args.selftest_only:return
    mp=root/'formal_inputs/fne_locked_20261013/manifest.json'
    ck=Path('/root/autodl-tmp/PnP-MMO-imaging/certified_results/cert_a08_clean_fullmodel.pth')
    assert sha256(mp)=='454f0278b41f9d5fa5a69c3478829a7c89030907834fd732697aa929dd5fe141'
    assert sha256(ck)=='aa34c52880c1a11091cfc9c36128c400ae3ded3db575f34c43a1c298afd0f0c0'
    source_hash=sha256(Path(__file__))
    suite_info=dict(configs=suite(),manifest_sha256=sha256(mp),checkpoint_sha256=sha256(ck),
                    source_sha256=source_hash,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                    beta_bound=1.,L_squared=1.,normalization='Euclidean product norm / sqrt(K)',
                    purpose='mechanism study; nu=lambda0=1 fixed without PSNR selection',
                    no_constraint_radius=True,reference_scope='numerical high-accuracy; not exact')
    if (out/'protocol.json').exists():
        assert json.loads((out/'protocol.json').read_text())==suite_info,'Protocol changed'
    dump(out/'protocol.json',suite_info)
    D=CertifiedDenoiser(ck,out,'cuda'); manifest=json.loads(mp.read_text())
    rows=[]
    for task in args.tasks:
        for entry in manifest['images'][:args.images]:
            for cfg in suite():
                try:
                    row=run_one(root,out,D,entry,task,cfg)
                except Exception as exc:
                    dump(out/'FAILURE.json',dict(task=task,image=entry['file'],config=cfg,error=str(exc)))
                    raise
                rows.append(row)
                dump(out/'progress.json',dict(completed=len(rows),expected=len(args.tasks)*args.images*len(suite()),runs=rows))
    dump(out/'COMPLETE.json',dict(runs=rows,all_targets_met=all(r['met_target'] for r in rows)))
    print('COMPLETE',len(rows),'ALL_TARGETS',all(r['met_target'] for r in rows),flush=True)


if __name__=='__main__': main()
