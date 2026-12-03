import csv, json
from pathlib import Path
import numpy as np
from pnppds.iteration_proposed import scaled_resolvent

class AffineFirmDenoiser:
    def __init__(self, q, b):
        self.q=float(q); self.b=np.asarray(b)
    def denoise(self, x):
        return self.q*x+self.b

def exact_resolvent(z,q,b,tau):
    m=tau+(1.0-tau)*q
    u=(z-(1.0-tau)*b)/m
    return q*u+b

rng=np.random.default_rng(20261003)
z=rng.normal(size=(3,16,16))
b=rng.normal(scale=0.05,size=z.shape)
q=0.7
denoiser=AffineFirmDenoiser(q,b)
rows=[]
for tau in (0.25,0.5,0.75,1.0):
    ystar=exact_resolvent(z,q,b,tau)
    for tol in (1e-1,1e-2,1e-3,1e-4,1e-5,1e-6):
        y,k,res=scaled_resolvent(z,denoiser,theta=1.0,tau=tau,inner_tol=tol,inner_max_iter=1000)
        rel=float(np.linalg.norm((y-ystar).ravel())/max(1.0,np.linalg.norm(ystar.ravel())))
        threshold=min(1.0,tau)*tol
        rows.append({'tau':tau,'inner_tol':tol,'iterations':k,'residual':float(res),'threshold':threshold,'met_tolerance':bool(res<=threshold),'relative_solution_error':rel})
out=Path('formal_results/scaled_resolvent_linear_validation')
out.mkdir(parents=True,exist_ok=True)
with open(out/'results.json','w') as f: json.dump({'operator':{'F':'qI+b','q':q,'firmly_nonexpansive':True,'seed':20261003},'results':rows},f,indent=2)
with open(out/'results.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
assert all(r['met_tolerance'] for r in rows)
for tau in (0.25,0.5,0.75,1.0):
    e=[r['relative_solution_error'] for r in rows if r['tau']==tau]
    assert all(e[i+1] <= e[i]+1e-14 for i in range(len(e)-1))
print('PASS: all residual criteria met and solution errors decrease monotonically with tolerance.')
