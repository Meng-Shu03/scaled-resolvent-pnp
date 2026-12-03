"""Certified averaged-but-not-FNE denoiser; Direct versus Scaled PDS.

Run from the restoration repository root.  The learned component and its exact
coefficient certificate are provided by run_certified_theory_audit.py.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from skimage.metrics import structural_similarity

from run_certified_theory_audit import (
    FrozenCertified, dump, norm, pnorm, projection_ball, setup_task,
)


class AveragedNotFNE:
    """R=C R0 C + QP, D=.2I+.8R, F=.5(I+R).

    P projects onto the spatially constant components of channels 0 and 1;
    C=I-P. Q is an exact rational, nontrivial rotation on ran(P).
    """
    def __init__(self, base, out):
        self.base = base
        self.t = Fraction(1, 100)
        self.cos = (1-self.t*self.t)/(1+self.t*self.t)  # 9999/10001
        self.sin = 2*self.t/(1+self.t*self.t)           # 200/10001
        c, s = float(self.cos), float(self.sin)
        self.rotation = torch.tensor([[c, -s], [s, c]], dtype=torch.float64,
                                     device=base.weights[0].device)
        # For S=2D-I=-3/5 I+8/5 Q on ran(P).
        self.reflection_norm_sq = Fraction(73,25)-Fraction(48,25)*self.cos
        self.fne_gap = Fraction(12,25)*(1-self.cos)  # ||Dh||^2-<Dh,h>, ||h||=1
        assert self.reflection_norm_sq > 1 and self.fne_gap > 0
        self.certificate = {
            'construction': 'R=C R0 C+QP; D=(1-alpha)I+alpha R; F=(I+R)/2',
            'alpha_D': .8, 'theta': .625,
            'P': 'orthogonal projection onto spatial DC components of channels 0 and 1',
            'C': 'I-P', 'rotation_t': str(self.t),
            'rotation_cos': str(self.cos), 'rotation_sin': str(self.sin),
            'base_R_lipschitz_upper': base.k,
            'global_R_lipschitz_upper': 1.0,
            'averagedness_proof': (
                'ran(C) is orthogonal to ran(P); hence ||R(x)-R(y)||^2 '
                '<=k0^2||C(x-y)||^2+||P(x-y)||^2<=||x-y||^2.'),
            'not_FNE_proof': (
                'For nonzero h in ran(P), R(x+h)-R(x)=Qh. Thus '
                '||(2D-I)h||^2/||h||^2=(73-48 cos)/25>1, equivalently '
                '||Dh||^2-<Dh,h>=(12/25)(1-cos)||h||^2>0.'),
            'twoD_minus_I_norm_squared_on_P_rational': str(self.reflection_norm_sq),
            'twoD_minus_I_norm_on_P': math.sqrt(float(self.reflection_norm_sq)),
            'normalized_FNE_inequality_violation_rational': str(self.fne_gap),
            'normalized_FNE_inequality_violation': float(self.fne_gap),
            'scope': ('Global exact-real proof for the map defined by the saved binary64 '
                      'base coefficients and exact rational rotation; GPU rounding is not interval-certified.'),
            'base_certificate': base.certificate,
        }
        dump(out/'averaged_not_fne_certificate.json', self.certificate)

    @staticmethod
    def P(x):
        p = torch.zeros_like(x)
        p[:, :2] = x[:, :2].mean(dim=(-2,-1), keepdim=True)
        return p

    def Q(self, p):
        q = torch.zeros_like(p)
        means = p[:, :2, 0, 0]
        rotated = means @ self.rotation.T
        q[:, :2] = rotated[:, :, None, None]
        return q

    def R(self, x):
        px = self.P(x)
        cx = x-px
        learned = self.base.R(cx)
        return learned-self.P(learned)+self.Q(px)

    def D(self, x):
        return .2*x+.8*self.R(x)

    def F(self, x):
        return .5*(x+self.R(x))


def solve_u(net, s, tau, delta):
    u = s.clone()
    for calls in range(1, 301):
        p = net.F(u)
        e = tau*u+(1-tau)*p-s
        rn = norm(e)
        if rn <= min(1.,tau)*delta:
            return p, u, {'calls':calls, 'residual':rn,
                          'output_bound':rn/min(1.,tau)}
        u = u-(2/(1+tau))*e
    raise RuntimeError(f'inner failure tau={tau} delta={delta} residual={rn}')


def dual_update(x, p, y, v, phi, obs, radius):
    w=2*p-x
    yy=y+.99*phi(w); vv=v+.99*w
    yy=yy-.99*projection_ball(yy/.99,obs,radius)
    vv=vv-.99*(vv/.99).clamp(0,1)
    return yy,vv


def combined_norm(*xs):
    return math.sqrt(sum(norm(x)**2 for x in xs))


def run_one(net, root, out, task, path, method, device, smoke):
    true,obs,phi,adj,protocol=setup_task(root,task,path,device)
    niter=smoke or protocol['outer_iterations']; radius=protocol['radius']; tau=.5; sigma=.99
    folder=out/task/method/path.stem; folder.mkdir(parents=True,exist_ok=True)
    x,y,v=obs.clone(),torch.zeros_like(obs),torch.zeros_like(obs)
    keys=['psnr','ssim','relative_update','actual_update_P','exact_fixed_point_residual_P',
          'inclusion_residual_A','inclusion_residual_A_over_tau','inner_residual','delta',
          'inner_output_bound','reference_output_bound','inner_calls','reference_calls','output_error_to_reference',
          'data_violation','box_violation']
    curves={k:[] for k in keys}; start=time.perf_counter()
    for n in range(1,niter+1):
        x0,y0,v0=x,y,v; s=x0-tau*(adj(y0)+v0); delta=.1/n**1.1
        if method=='scaled':
            p,u,info=solve_u(net,s,tau,delta)
            pref,uref,rinfo=solve_u(net,s,tau,1e-10)
            output_error=norm(p-pref)
            assert output_error <= info['output_bound']+rinfo['output_bound']+1e-10
            reference_calls=rinfo['calls'];reference_output_bound=rinfo['output_bound']
        else:
            u=s; p=net.F(s); pref=p
            info={'calls':1,'residual':0.,'output_bound':0.}
            output_error=0.;reference_calls=0;reference_output_bound=0.
        yy,vv=dual_update(x0,p,y0,v0,phi,obs,radius)
        yref,vref=dual_update(x0,pref,y0,v0,phi,obs,radius)
        fixed=pnorm(pref-x0,yref-y0,vref-v0,phi)
        actual=pnorm(p-x0,yy-y0,vv-v0,phi)
        # For any p=F(u), a=u-p is exactly in A p.
        a=u-p
        ry=(y0-yy)/sigma+phi(p-x0)
        rv=(v0-vv)/sigma+(p-x0)
        rx_A=a+adj(yy)+vv
        rx_A_tau=a/tau+adj(yy)+vv
        inc_A=combined_norm(rx_A,ry,rv)
        inc_A_tau=combined_norm(rx_A_tau,ry,rv)
        pa=p[0].cpu().numpy(); ta=true[0].cpu().numpy()
        vals=[float(-10*np.log10(np.mean((pa-ta)**2))),
              float(structural_similarity(ta,pa,data_range=1.,channel_axis=0)),
              norm(p-x0)/max(norm(x0),1e-30),actual,fixed,inc_A,inc_A_tau,
              info['residual'],delta,info['output_bound'],reference_output_bound,info['calls'],reference_calls,
              output_error,max(0.,norm(phi(p)-obs)-radius),norm(p-p.clamp(0,1))]
        for k,z in zip(keys,vals):curves[k].append(z)
        x,y,v=p,yy,vv
        if n%100==0 or n==niter:
            print(json.dumps({'task':task,'method':method,'image':path.name,'n':n,'N':niter,
                              'psnr':vals[0],'fixed':fixed,'inc_native':inc_A if method=='scaled' else inc_A_tau,
                              'elapsed_s':time.perf_counter()-start}),flush=True)
    torch.cuda.synchronize();wall=time.perf_counter()-start
    for k,z in curves.items():assert np.isfinite(z).all(),k
    np.savez_compressed(folder/'curves.npz',**curves)
    np.savez_compressed(folder/'final_state.npz',x=x[0].cpu().numpy(),y=y[0].cpu().numpy(),
                        v=v[0].cpu().numpy(),observation=obs[0].cpu().numpy(),ground_truth=true[0].cpu().numpy())
    for name,tensor in [('restored',x),('ground_truth',true),('observation',obs)]:
        arr=np.moveaxis(tensor[0].cpu().numpy(),0,-1)
        if task=='inpaint':arr=arr[...,::-1]
        Image.fromarray(np.rint(np.clip(arr,0,1)*255).astype(np.uint8)).save(folder/(name+'.png'))
    native='inclusion_residual_A' if method=='scaled' else 'inclusion_residual_A_over_tau'
    cross='inclusion_residual_A_over_tau' if method=='scaled' else 'inclusion_residual_A'
    summary={'task':task,'method':method,'image':path.name,'iterations':niter,'protocol':protocol,
             'native_model':'A' if method=='scaled' else 'A/tau',
             'final_psnr':curves['psnr'][-1],'final_ssim':curves['ssim'][-1],
             'final_exact_fixed_point_residual_P':curves['exact_fixed_point_residual_P'][-1],
             'final_native_inclusion_residual':curves[native][-1],
             'final_cross_model_inclusion_residual':curves[cross][-1],
             'final_actual_update_P':curves['actual_update_P'][-1],
             'restoration_calls':sum(curves['inner_calls']),
             'diagnostic_reference_calls':sum(curves['reference_calls']),
             'max_inner_calls':max(curves['inner_calls']),
             'max_output_bound_over_delta':max(b/d for b,d in zip(curves['inner_output_bound'],curves['delta'])),
             'max_reference_output_bound':max(curves['reference_output_bound']),
             'max_output_error_to_reference':max(curves['output_error_to_reference']),
             'tolerance_failures':sum(b>d for b,d in zip(curves['inner_output_bound'],curves['delta'])),
             'wall_seconds':wall,'all_finite':True}
    dump(folder/'summary.json',summary);return summary


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--smoke',type=int,default=0);ap.add_argument('--max-images',type=int,default=7);args=ap.parse_args()
    root=Path.cwd();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    device='cuda';checkpoint=Path('/root/autodl-tmp/PnP-MMO-imaging/certified_results/cert_a08_clean_fullmodel.pth')
    base=FrozenCertified(checkpoint,out,device);net=AveragedNotFNE(base,out)
    print('NONFNE_CERTIFICATE',json.dumps(net.certificate),flush=True)
    rows=[];files=sorted((root/'datasets/imagenet').glob('*.png'))[:args.max_images]
    for task in ['deblur','inpaint']:
        for method in ['direct','scaled']:
            for path in files:
                p=out/task/method/path.stem/'summary.json'
                row=json.loads(p.read_text()) if p.exists() else run_one(net,root,out,task,path,method,device,args.smoke)
                rows.append(row);dump(out/'progress.json',{'completed':len(rows),'rows':rows})
    report={'certificate':net.certificate,'runs':rows,'averages':{},'paired_scaled_minus_direct':{}}
    fields=['final_psnr','final_ssim','final_exact_fixed_point_residual_P','final_native_inclusion_residual',
            'final_cross_model_inclusion_residual','final_actual_update_P','restoration_calls',
            'diagnostic_reference_calls','wall_seconds']
    for task in ['deblur','inpaint']:
        report['averages'][task]={}
        for method in ['direct','scaled']:
            ss=[r for r in rows if r['task']==task and r['method']==method]
            report['averages'][task][method]={k:float(np.mean([r[k] for r in ss])) for k in fields}
            report['averages'][task][method]['n_images']=len(ss)
        ds={r['image']:r for r in rows if r['task']==task and r['method']=='direct'}
        ss={r['image']:r for r in rows if r['task']==task and r['method']=='scaled'}
        report['paired_scaled_minus_direct'][task]={k:float(np.mean([ss[i][k]-ds[i][k] for i in ds])) for k in ['final_psnr','final_ssim']}
    dump(out/'COMPLETE.json',report);print('COMPLETE',json.dumps(report['averages']),flush=True)


if __name__=='__main__':main()
