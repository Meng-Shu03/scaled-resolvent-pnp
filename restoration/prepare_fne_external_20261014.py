"""Freeze external BSDS300 test images and seeded observations before inference."""
import hashlib,json,tarfile
from pathlib import Path
import numpy as np
from PIL import Image
from run_certified_fne_locked import dump,sha256
from pnppds.operators import get_observation_operators

ROOT=Path.cwd()
OUT=ROOT/'formal_inputs/fne_external_20261014'
ARCHIVE=Path('/root/autodl-tmp/external_datasets/BSDS300-images.tgz')
SEEDS=[31415,27182,16180]

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'manifest.json').exists():
  print('EXISTING_MANIFEST',sha256(OUT/'manifest.json'));return
 dest=ARCHIVE.parent
 with tarfile.open(ARCHIVE) as tar:
  for m in tar.getmembers():
   resolved=(dest/m.name).resolve()
   assert resolved.is_relative_to(dest.resolve()) and not m.issym() and not m.islnk()
  tar.extractall(dest)
 files=sorted((dest/'BSDS300/images/test').glob('*.jpg'))
 assert len(files)==100,len(files)
 selected=sorted(files,key=lambda p:hashlib.sha256(('fne-external-20261014:'+p.name).encode()).hexdigest())[:30]
 train_dir=Path('/root/autodl-tmp/imagenet_val_clean5000')
 # Exact byte duplicates only; does not certify absence of semantic duplicates.
 target_hash={sha256(f):f.name for f in selected}
 overlaps=[]; scanned=0
 if train_dir.exists():
  for f in train_dir.iterdir():
   if f.is_file() and f.suffix.lower() in ['.jpeg','.jpg','.png']:
    scanned+=1
    h=sha256(f)
    if h in target_hash:overlaps.append([str(f),target_hash[h]])
 assert not overlaps,overlaps
 blur,_=get_observation_operators('blur',str(ROOT/'blur_models/blur_1.mat'),1.)
 entries=[]
 def save(path,arr):
  np.save(path,arr)
  return dict(path=str(path.relative_to(ROOT)),sha256=sha256(path))
 for rank,f in enumerate(selected):
  rgb=np.asarray(Image.open(f).convert('RGB'))
  h,w=rgb.shape[:2]; assert min(h,w)>=128
  crop=rgb[(h-128)//2:(h-128)//2+128,(w-128)//2:(w-128)//2+128]
  gt=np.ascontiguousarray(crop[:,:,::-1].transpose(2,0,1),dtype=np.float64)/255
  folder=OUT/f.stem;folder.mkdir(exist_ok=True)
  gtmeta=save(folder/'gt.npy',gt)
  for seed in SEEDS:
   sub=folder/str(seed);sub.mkdir(exist_ok=True)
   rng=np.random.default_rng(np.random.SeedSequence([seed,int(f.stem),0]))
   mask=(rng.random((1,128,128))<.8).astype(np.float64)
   mask=np.repeat(mask,3,axis=0)
   mr=save(sub/'mask.npy',mask)
   noises={task:np.random.default_rng(np.random.SeedSequence([seed,int(f.stem),i+1])).normal(0,.01,gt.shape) for i,task in enumerate(['deblur','inpaint'])}
   e=dict(file=f'BSDS_{f.stem}_seed{seed}.png',source_id=f.stem,seed=seed,rank=rank,
          source_sha256=sha256(f),ground_truth=gtmeta,mask=mr,
          observed_fraction=float(mask.mean()))
   for task in ['deblur','inpaint']:
    # Observed noise only for masking: unobserved entries remain zero.
    b=blur(gt)+noises[task] if task=='deblur' else mask*(gt+noises[task])
    e[task]={'0.01':{'observation':save(sub/(task+'.npy'),b)}}
   entries.append(e)
 manifest=dict(dataset='BSDS300 official test split, deterministic 30-image subset',
  source_url='https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300-images.tgz',
  archive_sha256=sha256(ARCHIVE),selection='first30 SHA256(fne-external-20261014:filename) order',
  ids=[f.stem for f in selected],seeds=SEEDS,crop='center128, BGR, float64 /255',
  mask='Bernoulli 0.8, shared across RGB, independent per image and seed',
  noise='sigma=.01; independent tasks; observed only for inpainting; no clipping',
  overlap_check=dict(directory=str(train_dir),files_scanned=scanned,exact_byte_matches=overlaps,
  limitation='Byte comparison does not rule out differently encoded or semantic duplicates; training lineage audited separately.'),
  images=entries)
 dump(OUT/'manifest.json',manifest)
 print('FROZEN',len(selected),'images',len(entries),'image-seed pairs',sha256(OUT/'manifest.json'),flush=True)

if __name__=='__main__':main()
