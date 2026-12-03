import csv, hashlib, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from models.denoiser import Denoiser
from pnppds.iteration_proposed import scaled_resolvent
from pnppds.operators import get_observation_operators

ROOT=Path(__file__).resolve().parent
MODEL=Path('/root/autodl-tmp/PnP-MMO-imaging/checkpoints_clean_ljr1e4_stage2/DnCNN_nobn/dncnn_nobn_nch_3alphaavg_0.8_epsilon_0.05_nch_3_ljr_0.0001_0.01_best.pth')
THETA=0.625; TAU=0.5; SIGMA=0.01
TOLS=[1e-1,1e-2,1e-3,1e-4,1e-5]
REF_TOL=1e-9
files=sorted((ROOT/'datasets/imagenet').glob('*.png'))
phi,_=get_observation_operators('blur',str(ROOT/'blur_models/blur_1.mat'),1)
denoiser=Denoiser(str(MODEL),ch=3)
rows=[]
for path in files:
    im=np.asarray(Image.open(path).convert('RGB'),dtype='float32')/255.0
    im=np.moveaxis(im[:128,:128],-1,0)
    rng=np.random.RandomState(0)
    z=np.clip(phi(im)+SIGMA*rng.randn(*im.shape).astype('float32'),0,1)
    t=time.perf_counter(); ref,kref,rref=scaled_resolvent(z,denoiser,THETA,TAU,inner_tol=REF_TOL,inner_max_iter=1000); tref=time.perf_counter()-t
    for tol in TOLS:
        t=time.perf_counter(); y,k,res=scaled_resolvent(z,denoiser,THETA,TAU,inner_tol=tol,inner_max_iter=1000); wall=time.perf_counter()-t
        rel=float(np.linalg.norm((y-ref).ravel())/max(1.0,np.linalg.norm(ref.ravel())))
        rows.append({'file':path.name,'inner_tol':tol,'iterations':k,'residual':float(res),'threshold':min(1.0,TAU)*tol,'met_tolerance':bool(res<=min(1.0,TAU)*tol),'relative_error_to_reference':rel,'wall_seconds':wall,'reference_iterations':kref,'reference_residual':float(rref),'reference_wall_seconds':tref})
        print(path.name,tol,k,res,rel,flush=True)
summary=[]
for tol in TOLS:
    r=[x for x in rows if x['inner_tol']==tol]
    summary.append({'inner_tol':tol,'mean_iterations':float(np.mean([x['iterations'] for x in r])),'max_iterations':int(max(x['iterations'] for x in r)),'mean_residual':float(np.mean([x['residual'] for x in r])),'mean_relative_error':float(np.mean([x['relative_error_to_reference'] for x in r])),'max_relative_error':float(max(x['relative_error_to_reference'] for x in r)),'mean_wall_seconds':float(np.mean([x['wall_seconds'] for x in r])),'all_met_tolerance':bool(all(x['met_tolerance'] for x in r))})
out=ROOT/'formal_results/scaled_resolvent_network_reference'; out.mkdir(parents=True,exist_ok=True)
obj={'protocol':{'images':len(files),'input':'paper Gaussian deblurring observations','noise_sigma':SIGMA,'theta':THETA,'tau':TAU,'reference_tolerance':REF_TOL,'model':str(MODEL),'model_sha256':hashlib.sha256(MODEL.read_bytes()).hexdigest()},'summary':summary,'per_image':rows}
json.dump(obj,open(out/'results.json','w'),indent=2)
with open(out/'results.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(json.dumps(summary,indent=2))
