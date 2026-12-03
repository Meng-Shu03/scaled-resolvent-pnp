"""Generate immutable observations for all formal Gaussian experiments.

Run from the restoration repository root. This script performs no model
inference and requires no GPU.
"""
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from pnppds.operators import get_observation_operators

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'formal_inputs' / 'fne_locked_20261013'
SIGMAS = [0.0025, 0.005, 0.01, 0.02, 0.04]
ALPHA_DEBLUR = {0.0025: 0.82, 0.005: 0.86, 0.01: 0.92, 0.02: 0.96, 0.04: 1.0}
ALPHA_INPAINT = {0.0025: 0.90, 0.005: 0.82, 0.01: 0.82, 0.02: 1.0, 0.04: 1.0}
SEED = 1234


def sha_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_array(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(tuple(a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def save_array(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array, allow_pickle=False)
    return {
        'path': str(path.relative_to(ROOT)),
        'file_sha256': sha_file(path),
        'array_sha256': sha_array(array),
        'shape': list(array.shape),
        'dtype': str(array.dtype),
        'min': float(np.min(array)),
        'max': float(np.max(array)),
        'norm': float(np.linalg.norm(array)),
    }


def main():
    paths = sorted((ROOT / 'datasets' / 'imagenet').glob('*.png'))
    if len(paths) != 7:
        raise RuntimeError(f'Expected exactly 7 paper images, found {len(paths)}')
    kernel = ROOT / 'blur_models' / 'blur_1.mat'
    phi_blur, _ = get_observation_operators('blur', str(kernel), 1.0)
    phi_mask, _ = get_observation_operators('random_sampling', str(kernel), 0.8)
    mask = phi_mask(np.ones((3, 128, 128), dtype=np.float32))
    manifest = {
        'version': 'fne_locked_20261013',
        'color_order': 'BGR via cv2.imread',
        'crop': 'top-left 128x128',
        'noise_seed_reset_per_image_and_sigma': SEED,
        'observation_clipped': False,
        'sigmas': SIGMAS,
        'alpha_n_deblur': {str(k): v for k, v in ALPHA_DEBLUR.items()},
        'alpha_n_inpaint': {str(k): v for k, v in ALPHA_INPAINT.items()},
        'kernel_path': str(kernel.relative_to(ROOT)),
        'kernel_sha256': sha_file(kernel),
        'mask': save_array(OUT / 'inpaint_mask.npy', mask),
        'images': [],
    }
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f'Cannot read {path}')
        image = np.asarray(image[:128, :128], dtype=np.float32) / 255.0
        image = np.moveaxis(image, -1, 0)
        if image.shape != (3, 128, 128):
            raise RuntimeError((path, image.shape))
        stem = path.stem
        record = {
            'file': path.name,
            'source_sha256': sha_file(path),
            'ground_truth': save_array(OUT / 'ground_truth' / f'{stem}.npy', image),
            'deblur': {},
            'inpaint': {},
        }
        clean_blur = phi_blur(image)
        clean_masked = phi_mask(image)
        for sigma in SIGMAS:
            tag = f'{sigma:.4f}'.replace('.', 'p')
            rng = np.random.RandomState(SEED)
            noise = sigma * rng.randn(*image.shape)
            obs_blur = clean_blur + noise
            obs_inpaint = clean_masked + phi_mask(noise)
            record['deblur'][str(sigma)] = {
                'alpha_n': ALPHA_DEBLUR[sigma],
                'radius': ALPHA_DEBLUR[sigma] * sigma * math.sqrt(image.size),
                'noise_norm': float(np.linalg.norm(noise)),
                'observation': save_array(OUT / 'deblur' / tag / f'{stem}.npy', obs_blur),
            }
            record['inpaint'][str(sigma)] = {
                'alpha_n': ALPHA_INPAINT[sigma],
                'radius_repository_formula': ALPHA_INPAINT[sigma] * 0.8 * sigma * math.sqrt(image.size),
                'observed_noise_norm': float(np.linalg.norm(phi_mask(noise))),
                'observation': save_array(OUT / 'inpaint' / tag / f'{stem}.npy', obs_inpaint),
            }
        manifest['images'].append(record)
    manifest_path = OUT / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'output': str(OUT),
        'images': len(manifest['images']),
        'deblur_observations': sum(len(x['deblur']) for x in manifest['images']),
        'inpaint_observations': sum(len(x['inpaint']) for x in manifest['images']),
        'manifest_sha256': sha_file(manifest_path),
        'all_finite': all(np.isfinite(np.load(ROOT / y['observation']['path'])).all()
                          for x in manifest['images'] for task in ['deblur', 'inpaint']
                          for y in x[task].values()),
    }, indent=2))


if __name__ == '__main__':
    main()
