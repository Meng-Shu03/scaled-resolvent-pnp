"""Independent CPU diagnostics: exact rational weight bounds and analytic solver.

The synthetic inputs here use NumPy RNG and are NOT the archived CUDA-generated
inputs. Use verify_results.py for exact checks of the paper's archived records.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[1]
def positive_definite(a):
    a=[row[:] for row in a];previous=1
    for k in range(len(a)):
        pivot=a[k][k]
        if pivot<=0:return False
        for i in range(k+1,len(a)):
            for j in range(k+1,len(a)):
                value,remainder=divmod(a[i][j]*pivot-a[i][k]*a[k][j],previous)
                if remainder:raise ArithmeticError('Inexact Bareiss division')
                a[i][j]=value
        previous=pivot
    return True
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=REPO/'reproduced/cpu_certificate.json')
    ap.add_argument('--weights',type=Path,help='Optional private certified_effective_weights.npz; not distributed')
    a=ap.parse_args()
    cert=json.loads((REPO/'results/certificate_validation/certificate.json').read_text())
    weights=a.weights
    if weights:assert hashlib.sha256(weights.read_bytes()).hexdigest()==cert['effective_weights_sha256']
    blocks=0
    if weights:
      with np.load(weights,allow_pickle=False) as z:
        for layer in cert['layers']:
            w=z['weight_'+str(layer['layer'])]
            for iy in range(w.shape[2]):
                for ix in range(w.shape[3]):
                    mat=w[:,:,iy,ix]
                    if mat.shape[0]<mat.shape[1]:mat=mat.T
                    ratios=[[float(x).as_integer_ratio() for x in row] for row in mat]
                    den=max(d for row in ratios for _,d in row)
                    ints=[[n*(den//d) for n,d in row] for row in ratios]
                    bound=Fraction(layer['offset_upper_bounds'][iy*w.shape[3]+ix]);n=mat.shape[1]
                    gram=[[sum(row[i]*row[j] for row in ints) for j in range(n)] for i in range(n)]
                    check=[[(bound.numerator**2*den**2 if i==j else 0)-bound.denominator**2*gram[i][j] for j in range(n)] for i in range(n)]
                    assert positive_definite(check);blocks+=1
    product=math.prod(Fraction(layer['sum_upper_bound_rational']) for layer in cert['layers'])
    assert product==Fraction(cert['R_bound_rational']) and product<1
    rng=np.random.default_rng(20261112);s=rng.standard_normal(4096);rows=[]
    for label,diag in [('identity',np.zeros_like(s)),('diagonal',np.resize([0,.01,.1,1,10,100],s.shape))]:
        for t in [.2,.4,.8,1.5,2,5]:
            exact=s/(1+t*diag);u=np.zeros_like(s);worst=0.
            for k in range(1,501):
                p=u/(1+diag);e=t*u+(1-t)*p-s
                residual=float(np.linalg.norm(e)/math.sqrt(s.size));error=float(np.linalg.norm(p-exact)/math.sqrt(s.size))
                assert error<=residual*(1+2e-10)+2e-14
                if residual>=1e-10:worst=max(worst,error/residual)
                if residual<=1e-12:break
                u=u-2/(1+t)*e
            else:raise AssertionError('Inner cap')
            rows.append({'case':label,'t':t,'calls':k,'max_ratio_above_roundoff':worst,'final_residual_rms':residual})
    report={'passed':True,'exact_rational_blocks':blocks,'weight_bound_check':'verified' if weights else 'not run; private weights not supplied','R_bound_rational':str(product),'synthetic_cases':rows,
            'scope':'Independent CPU diagnostic; new NumPy inputs, not a rerun of archived GPU traces'}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('PASS:',blocks,'exact rational blocks and',len(rows),'analytic cases')
if __name__=='__main__':main()
