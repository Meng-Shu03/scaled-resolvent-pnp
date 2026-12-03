"""Generate frozen observations from separately obtained original image data.

Requires experiment dependencies but no CUDA GPU. Run each dataset into a new
destination. This script never downloads data or modifies a source dataset.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from run_experiment import REPO, KERNEL_HASH, sha, referenced_files

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',choices=['external','locked'],required=True)
    ap.add_argument('--destination',type=Path,required=True)
    ap.add_argument('--kernel',type=Path,required=True)
    ap.add_argument('--bsds-archive',type=Path)
    ap.add_argument('--seven-images-dir',type=Path)
    a=ap.parse_args();dest=a.destination.resolve()
    if dest.exists() and any(dest.iterdir()):ap.error('Destination must be new or empty')
    if sha(a.kernel)!=KERNEL_HASH:ap.error('Blur kernel hash does not match the manuscript')
    kind='fne_external_20261014' if a.dataset=='external' else 'fne_locked_20261013'
    expected_path=REPO/'restoration/formal_inputs'/kind/'manifest.json'
    expected=json.loads(expected_path.read_text(encoding='utf-8'))
    if a.dataset=='external':
        if not a.bsds_archive or sha(a.bsds_archive)!=expected['archive_sha256']:ap.error('Supply the BSDS300 archive with the recorded SHA256')
    else:
        if not a.seven_images_dir:ap.error('--seven-images-dir required for locked inputs')
        for r in expected['images']:
            p=a.seven_images_dir/r['file']
            if not p.is_file() or sha(p)!=r['source_sha256']:ap.error('Missing or changed seven-image source: '+r['file'])
    # A fresh code working copy lets original preprocessing run unchanged.
    work=dest/'restoration';shutil.copytree(REPO/'restoration',work)
    new_manifest=work/'formal_inputs'/kind/'manifest.json'
    new_manifest.unlink()  # only the copy just created above
    (work/'blur_models').mkdir(exist_ok=True);shutil.copy2(a.kernel,work/'blur_models/blur_1.mat')
    if a.dataset=='locked':
        target=work/'datasets/imagenet';target.mkdir(parents=True,exist_ok=True)
        for r in expected['images']:shutil.copy2(a.seven_images_dir/r['file'],target/r['file'])
    else:
        target=work/'external_datasets';target.mkdir()
        shutil.copy2(a.bsds_archive,target/'BSDS300-images.tgz')
    sys.path.insert(0,str(work))
    name='prepare_fne_external_20261014' if a.dataset=='external' else 'prepare_locked_observations'
    spec=importlib.util.spec_from_file_location(name,work/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.ROOT=work;module.OUT=work/'formal_inputs'/kind
    if a.dataset=='external':module.ARCHIVE=target/'BSDS300-images.tgz'
    module.main()
    errors=[]
    for rel,h in referenced_files(expected):
        p=work/rel
        if not p.is_file() or (h and sha(p)!=h):errors.append(rel)
    (dest/'input_validation.json').write_text(json.dumps({'dataset':a.dataset,'matches_archived_file_hashes':not errors,'mismatches':errors},indent=2),encoding='utf-8')
    if errors:raise SystemExit(f'{len(errors)} input hash mismatches. Do not use these inputs as an exact reproduction.')
    shutil.copy2(new_manifest,new_manifest.with_name('regenerated_manifest.json'))
    shutil.copy2(expected_path,new_manifest)
    print('All generated arrays match archived hashes. Assets root:',dest)

if __name__=='__main__':main()
