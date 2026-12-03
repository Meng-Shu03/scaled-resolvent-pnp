"""Prepare isolated, portable runs of the archived manuscript implementations.

Standard-library only until a child experiment is started. A dry run never
copies assets, creates a run directory, or imports PyTorch.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
AUTHOR_HASH = 'aa34c52880c1a11091cfc9c36128c400ae3ded3db575f34c43a1c298afd0f0c0'
OFFICIAL_HASH = 'c626f5ad955801ee03a6cc14b60b98309b9d8865e3c1ccaebf3cde35de9585f9'
KERNEL_HASH = '69a4e92738f89ab98dfa539178d99b29cb7fdee36bcce715bfaefb8b2702c3af'

def commands(name):
    cert='run_certified_fne_locked.py'
    off='run_official_fne_locked.py'
    if name=='external': return [['run_fne_external_20261014.py']]
    if name=='pilot': return [['run_fne_external_20261014.py','--pilot']]
    if name=='fixed-model':return [['run_fne_soft_model_20261014.py','--out','formal_results/fne_soft_model_full_20261014','--images','7']]
    if name=='certificate':return [['run_scaled_certificate_validation_20261112.py','--phase','all']]
    if name=='certified':return [[cert,'--out','formal_results/certified_fne_locked_full_20261014','--task','both']]
    if name=='official':return [
        [off,'--out','formal_results/official_fne_locked_deblur_20261013','--task','deblur'],
        [off,'--out','formal_results/official_fne_locked_inpaint_direct','--task','inpaint','--methods','direct']]
    if name=='ablations':
        base=[cert,'--task','both','--methods','scaled','--sigmas','0.01','--sigma-p','0.99']
        specs=[('tau025','--tau','0.25'),('tau040','--tau','0.4'),
               ('innerC1','--inner-c','1'),('innerC001','--inner-c','0.01'),
               ('innerM10','--inner-max','10'),('innerM11','--inner-max','11')]
        return [base+['--out','formal_results/certified_fne_'+tag+'_sig010_20261014',flag,val] for tag,flag,val in specs]
    raise ValueError(name)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def referenced_files(value):
    """Find frozen input files without treating provenance source paths as inputs."""
    if isinstance(value,dict):
        p=value.get('path')
        if isinstance(p,str) and p.startswith('formal_inputs/'):
            yield p,value.get('file_sha256',value.get('sha256'))
        for v in value.values():yield from referenced_files(v)
    elif isinstance(value,list):
        for v in value:yield from referenced_files(v)

def asset_errors(assets, name):
    errors=[]
    official=name=='official'
    model=(assets/'restoration/nn/DnCNN_nobn_nch_3_nlev_0.01.pth' if official else
           assets/'training/certified_results/cert_a08_clean_fullmodel.pth')
    checks=[(model,OFFICIAL_HASH if official else AUTHOR_HASH),
            (assets/'restoration/blur_models/blur_1.mat',KERNEL_HASH)]
    kind='fne_external_20261014' if name in ('external','pilot','certificate') else 'fne_locked_20261013'
    manifest=REPO/'restoration/formal_inputs'/kind/'manifest.json'
    checks.extend((assets/'restoration'/p,h) for p,h in referenced_files(json.loads(manifest.read_text(encoding='utf-8'))))
    for p,h in dict(checks).items():
        label=str(p.relative_to(assets)) if p.is_relative_to(assets) else str(p.relative_to(REPO))
        if not p.is_file():errors.append('Missing: '+label)
        elif h and sha(p)!=h:errors.append('Hash mismatch: '+label)
    # Both manifests are shipped with the source. The locked runner checks its
    # exact manifest bytes. Do not replace them with regenerated JSON formatting.
    return errors

def port_checkpoint_paths(path):
    original=path.read_bytes()
    text=original.decode('utf-8-sig')
    lines=text.splitlines(keepends=True)
    offsets=[0]
    for line in lines: offsets.append(offsets[-1]+len(line.encode('utf-8')))
    raw=text.encode('utf-8'); replacements=[]
    for node in ast.walk(ast.parse(text)):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='Path' and node.args:
            arg=node.args[0]
            if isinstance(arg,ast.Constant) and isinstance(arg.value,str) and arg.value.endswith('/certified_results/cert_a08_clean_fullmodel.pth'):
                replacements.append((offsets[node.lineno-1]+node.col_offset,
                                     offsets[node.end_lineno-1]+node.end_col_offset,
                                     b"(Path.cwd() / 'checkpoints/cert_a08_clean_fullmodel.pth')"))
    for start,end,new in sorted(replacements,reverse=True):raw=raw[:start]+new+raw[end:]
    if replacements:
        ast.parse(raw.decode('utf-8'))
        path.write_bytes(raw)
        return {'file':path.name,'original_sha256':hashlib.sha256(original).hexdigest(),
                'portable_sha256':sha(path),'checkpoint_path_replacements':len(replacements)}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',required=True,choices=['pilot','external','fixed-model','certified','official','certificate','ablations'])
    ap.add_argument('--workdir',type=Path,required=True,help='New or empty destination; never the repository itself')
    ap.add_argument('--assets',type=Path,help='Separate restored assets root with restoration/ and training/ subdirectories')
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--prepare-only',action='store_true')
    a=ap.parse_args(); work=a.workdir.resolve(); cmds=commands(a.experiment)
    plan={'experiment':a.experiment,'workdir':str(work),'commands':[[sys.executable,*c] for c in cmds],
          'gpu_required':True,'fresh_directory_required':True}
    print(json.dumps(plan,indent=2))
    if a.dry_run:return
    if not a.assets:ap.error('--assets is required unless --dry-run is used')
    if work==REPO or REPO.is_relative_to(work):ap.error('Workdir must not contain the repository')
    if work.exists() and any(work.iterdir()):ap.error('Workdir must be empty; archived outputs will not be resumed')
    errors=asset_errors(a.assets.resolve(),a.experiment)
    if errors:
        print('\n'.join(errors[:20]),file=sys.stderr)
        raise SystemExit(f'Asset preflight failed: {len(errors)} problems. See docs/ASSETS.md.')
    shutil.copytree(REPO/'restoration',work,dirs_exist_ok=True)
    # Only known execution assets, not asset-side source or protocols, are copied.
    for folder in ('formal_inputs','blur_models','nn'):
        src=a.assets.resolve()/'restoration'/folder
        if src.exists():shutil.copytree(src,work/folder,dirs_exist_ok=True)
    # Restore byte-exact source manifests after merging arrays.
    for p in (REPO/'restoration/formal_inputs').rglob('*.json'):
        target=work/p.relative_to(REPO/'restoration');target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    if a.experiment!='official':
        (work/'checkpoints').mkdir(exist_ok=True)
        shutil.copy2(a.assets/'training/certified_results/cert_a08_clean_fullmodel.pth',work/'checkpoints/cert_a08_clean_fullmodel.pth')
        shutil.copy2(REPO/'training/models/certified_averaged.py',work/'models/certified_averaged.py')
    adapted=[r for p in work.glob('*.py') if (r:=port_checkpoint_paths(p))]
    plan['adaptations']=adapted
    (work/'PORTABLE_RUN.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    if a.prepare_only:
        print('Prepared; no experiment started. Execute commands above from workdir.');return
    probe=subprocess.run([sys.executable,'-c','import torch, scipy, cv2, skimage, PIL, numpy; assert torch.cuda.is_available(), "CUDA GPU required"'],cwd=work)
    if probe.returncode:raise SystemExit('Dependencies or CUDA missing. Prepared workdir retained.')
    for cmd in cmds:
        result=subprocess.run([sys.executable,*cmd],cwd=work)
        if result.returncode:raise SystemExit(result.returncode)

if __name__=='__main__':main()
