"""Reproducible, float64, theory-oriented experiment; run in restoration root.

The certificate covers the exact real map defined by saved float64 coefficients.
It does NOT certify rounding error of GPU inference. No model training occurs.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as tf
from skimage.metrics import structural_similarity
from pnppds.operators import get_observation_operators

# Permit loading the public training checkpoint dictionary when this script is
# run from the restoration directory.
TRAINING_ROOT = Path(__file__).resolve().parents[1] / 'training'
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))


def dump(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive_definite_bareiss(a):
    """Exact integer Sylvester criterion using fraction-free elimination."""
    a = [list(row) for row in a]
    previous = 1
    for k in range(len(a)):
        pivot = a[k][k]
        if pivot <= 0:
            return False
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                numerator = a[i][j] * pivot - a[i][k] * a[k][j]
                q, remainder = divmod(numerator, previous)
                if remainder:
                    raise ArithmeticError('Bareiss exact division failed')
                a[i][j] = q
        previous = pivot
    return True


def exact_spectral_bound(matrix):
    # SVD proposes an upper bound; exact integer arithmetic verifies it.
    # Use the smaller of W^T W and W W^T.
    w = np.asarray(matrix, dtype=np.float64)
    if w.shape[0] < w.shape[1]:
        w = w.T
    ratios = [[float(v).as_integer_ratio() for v in row] for row in w]
    den = max(d for row in ratios for _, d in row)
    ints = [[n * (den // d) for n, d in row] for row in ratios]
    m = w.shape[1]
    gram = [[sum(row[i] * row[j] for row in ints) for j in range(m)] for i in range(m)]
    scale = 10**9
    numerator = math.ceil(float(np.linalg.norm(w, 2)) * scale) + 10
    for trial in range(8):
        test = [[(numerator**2 * den**2 if i == j else 0) - scale**2 * gram[i][j]
                 for j in range(m)] for i in range(m)]
        if positive_definite_bareiss(test):
            return Fraction(numerator, scale)
        numerator += 10**(trial + 2)
    raise ValueError('Unable to certify layer block')


class FrozenCertified:
    def __init__(self, modelpath, out, device):
        payload = torch.load(modelpath, map_location='cpu', weights_only=False)
        if isinstance(payload, dict) and 'state_dict' in payload:
            from models.certified_averaged import CertifiedAveragedCNN
            config = payload.get('config', {})
            required = ['width', 'depth', 'alpha_avg', 'layer_norm']
            missing = [key for key in required if key not in config]
            if missing:
                raise ValueError('Checkpoint config is missing: {}'.format(', '.join(missing)))
            model = CertifiedAveragedCNN(
                channels=3, width=config['width'], depth=config['depth'],
                alpha=config['alpha_avg'], layer_norm=config['layer_norm'],
                identity_init=not config.get('random_init', False))
            model.load_state_dict(payload['state_dict'])
        else:
            model = payload
        model = (model.module if hasattr(model, 'module') else model).double().eval()
        assert abs(model.alpha - .8) < 1e-12
        self.weights, self.biases, arrays, layers = [], [], {}, []
        for i, layer in enumerate(model.layers):
            weight, _ = layer.normalized_weight_and_bound()
            weight = weight.detach().cpu().numpy().copy()
            bias = layer.bias.detach().cpu().numpy().copy()
            bounds = [exact_spectral_bound(weight[:, :, y, x])
                      for y in range(weight.shape[2]) for x in range(weight.shape[3])]
            bound = sum(bounds, Fraction(0))
            assert bound < 1
            layers.append({'layer': i, 'offset_upper_bounds': [str(b) for b in bounds],
                           'sum_upper_bound_rational': str(bound), 'sum_upper_bound': float(bound)})
            self.weights.append(torch.tensor(weight, device=device))
            self.biases.append(torch.tensor(bias, device=device))
            arrays[f'weight_{i}'], arrays[f'bias_{i}'] = weight, bias
        np.savez(out / 'certified_effective_weights.npz', **arrays)
        product = math.prod(Fraction(x['sum_upper_bound_rational']) for x in layers)
        assert product < 1
        self.k = float(product)
        torch.manual_seed(30)
        probe = torch.randn(1, 3, 16, 16, dtype=torch.float64)
        with torch.no_grad():
            source = model(probe)
            frozen = .2 * probe.to(device) + .8 * self.R(probe.to(device))
            error = float((source - frozen.cpu()).abs().max())
        assert error < 1e-10
        self.certificate = {
            'source_checkpoint': str(modelpath), 'source_sha256': digest(modelpath),
            'effective_weights_sha256': digest(out / 'certified_effective_weights.npz'),
            'proof': 'For every offset W, b^2 I-W^T W is verified positive definite by exact integer Bareiss/Sylvester arithmetic; triangle inequality for circular shifts and composition with ReLU.',
            'layers': layers, 'R_bound_rational': str(product), 'R_bound': float(product),
            'alpha_D': .8, 'theta': .625, 'F_identity': 'F=(I+R)/2',
            'F_contraction_upper': (1 + self.k) / 2,
            'F_strong_monotonicity_lower': (1 - self.k) / 2,
            'A_strong_monotonicity_lower': (1 - self.k) / (1 + self.k),
            'scope': 'Global real-arithmetic map with saved binary64 weights; GPU evaluation roundoff is not interval-certified.',
            'source_double_vs_frozen_max_abs': error,
        }
        dump(out / 'certificate.json', self.certificate)

    def R(self, x):
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = tf.conv2d(tf.pad(x, (1, 1, 1, 1), mode='circular'), w, b)
            if i != len(self.weights) - 1:
                x = torch.relu(x)
        return x

    def F(self, x):
        return .5 * (x + self.R(x))


def norm(x):
    return float(torch.linalg.vector_norm(x))


def solve(net, s, tau, delta, trace=False):
    u, previous, ratios, residuals = s.clone(), None, [], []
    for calls in range(1, 201):
        p = net.F(u)
        e = tau * u + (1 - tau) * p - s
        rn = norm(e)
        residuals.append(rn)
        if previous is not None and previous > 1e-8:
            ratios.append(rn / previous)
        if rn <= min(1., tau) * delta:
            return p, {'calls': calls, 'residual': rn, 'output_bound': rn / min(1., tau),
                       'residuals': residuals if trace else [], 'ratios': ratios if trace else []}
        previous = rn
        u = u - (2 / (1 + tau)) * e
    raise RuntimeError(f'Inner tolerance failed: tau={tau}, delta={delta}, residual={rn}')


def setup_task(root, task, path, device):
    """Preserve each existing Certified suite's actual input protocol."""
    if task == 'deblur':
        true = np.moveaxis(np.asarray(Image.open(path).convert('RGB'), dtype=np.float32)[:128, :128] / 255, -1, 0)
        phi, adj = get_observation_operators('blur', str(root / 'blur_models/blur_1.mat'), 1.)
        obs = np.clip(phi(true) + .01 * np.random.RandomState(0).randn(*true.shape).astype(np.float32), 0, 1)
        radius = .92 * .01 * math.sqrt(true.size)
        impulse = np.zeros_like(true, dtype=np.float64); impulse[:, 0, 0] = 1
        spectrum = torch.fft.fft2(torch.tensor(phi(impulse), device=device))[None]
        apply = lambda x: torch.fft.ifft2(torch.fft.fft2(x) * spectrum).real
        adjoint = lambda x: torch.fft.ifft2(torch.fft.fft2(x) * spectrum.conj()).real
        protocol = {'color': 'RGB; preserved from prior Certified deblurring runner', 'noise_seed': 0, 'observation_clipped': True, 'alpha_n': .92, 'r': 1., 'outer_iterations': 1200}
    else:
        true = np.moveaxis(cv2.imread(str(path)).astype(np.float32) / 255, -1, 0)
        phi, adj = get_observation_operators('random_sampling', str(root / 'blur_models/blur_1.mat'), .8)
        obs = phi(true) + phi(.01 * np.random.RandomState(1234).randn(*true.shape))
        radius = .82 * .8 * .01 * math.sqrt(true.size)
        mask = torch.tensor(phi(np.ones_like(true)), dtype=torch.float64, device=device)[None]
        apply = adjoint = lambda x: x * mask
        protocol = {'color': 'BGR; official inpainting runner', 'noise_seed': 1234, 'mask_seed': 1234, 'observation_clipped': False, 'alpha_n': .82, 'r': .8, 'outer_iterations': 3000}
    probe = np.random.RandomState(91).randn(*true.shape)
    probe_t = torch.tensor(probe, device=device)[None]
    apply_error = float(np.max(np.abs(apply(probe_t)[0].cpu().numpy() - phi(probe))))
    adj_error = float(np.max(np.abs(adjoint(probe_t)[0].cpu().numpy() - adj(probe))))
    assert max(apply_error, adj_error) < 1e-10
    protocol.update({'task': task, 'noise_sigma': .01, 'shape': list(true.shape), 'radius': radius,
                     'tau': .5, 'sigma_p': .99, 'rho': 1., 'delta_C': .1, 'delta_exponent': 1.1,
                     'dtype': 'float64', 'inner_limit_is_failure_guard': 200,
                     'forward_equivalence_max_abs': apply_error, 'adjoint_equivalence_max_abs': adj_error})
    return torch.tensor(true, dtype=torch.float64, device=device)[None], torch.tensor(obs, device=device)[None], apply, adjoint, protocol


def projection_ball(x, obs, radius):
    e = x - obs
    return obs + e * torch.clamp(radius / torch.linalg.vector_norm(e), max=1.)


def pnorm(dx, dy, dv, phi):
    value = (dx.square().sum() / .5 + (dy.square().sum() + dv.square().sum()) / .99
             - 2 * (phi(dx) * dy).sum() - 2 * (dx * dv).sum())
    assert float(value) >= -1e-10
    return math.sqrt(max(0., float(value)))


def run_image(net, root, out, task, path, device, smoke):
    true, obs, phi, adj, protocol = setup_task(root, task, path, device)
    niter = smoke or protocol['outer_iterations']
    radius = protocol['radius']
    # A strict interior feasibility witness for existence/constraint qualification.
    witness = obs.clamp(1e-6, 1 - 1e-6)
    for steps in range(10001):
        distance = norm(phi(witness) - obs)
        if distance < radius * .999:
            break
        witness = (witness - adj(phi(witness) - obs)).clamp(1e-6, 1 - 1e-6)
    if not distance < radius:
        raise RuntimeError('No strict feasible witness located; do not assert solution existence')
    witness_info = {'steps': steps, 'data_distance': distance, 'radius': radius,
                    'strict_data_margin': radius - distance, 'box_min': float(witness.min()),
                    'box_max': float(witness.max()), 'numerically_strict_feasible': True}
    folder = out / task / path.stem; folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / 'feasible_witness.npy', witness[0].cpu().numpy())
    x, y, v = obs.clone(), torch.zeros_like(obs), torch.zeros_like(obs)
    curves = {k: [] for k in ['psnr', 'ssim', 'relative_update', 'state_step_P', 'inner_residual',
                              'delta', 'inner_error_bound', 'inner_calls', 'data_violation', 'box_violation']}
    checks, tau_checks = [], []
    checkpoints = {1, 10, 50, 100, 300, 600, 1200, 2000, 3000, niter}
    start = time.perf_counter()
    for n in range(1, niter + 1):
        s = x - .5 * (adj(y) + v)
        delta = .1 / n**1.1
        p, info = solve(net, s, .5, delta)
        w = 2 * p - x
        yy = y + .99 * phi(w)
        vv = v + .99 * w
        yy = yy - .99 * projection_ball(yy / .99, obs, radius)
        vv = vv - .99 * (vv / .99).clamp(0, 1)
        dx, dy, dv = p - x, yy - y, vv - v
        step = pnorm(dx, dy, dv, phi)
        if n in checkpoints:
            ref, ri = solve(net, s, .5, 1e-10, trace=True)
            error = norm(p - ref)
            assert error <= info['output_bound'] + ri['output_bound'] + 1e-10
            rw = 2 * ref - x
            ry, rv = y + .99 * phi(rw), v + .99 * rw
            ry = ry - .99 * projection_ball(ry / .99, obs, radius)
            rv = rv - .99 * (rv / .99).clamp(0, 1)
            checks.append({'outer_n': n, 'output_error_to_reference': error,
                           'output_error_bound': info['output_bound'], 'delta': delta,
                           'reference_output_bound': ri['output_bound'], 'reference_calls': ri['calls'],
                           'reference_fixed_point_residual_P': pnorm(ref-x, ry-y, rv-v, phi),
                           'actual_state_step_P': step, 'max_inner_residual_ratio_above_floor': max(ri['ratios'], default=0.)})
            if path.name == sorted((root / 'datasets/imagenet').glob('*.png'))[0].name and n in {1, 100, niter}:
                for t in [.25, .5, 1., 2.]:
                    r, ir = solve(net, s, t, 1e-10, trace=True)
                    q = abs(1-t)/(1+t)
                    assert max(ir['ratios'], default=0.) <= q + 1e-4
                    tau_checks.append({'outer_n': n, 'tau_inner_only': t, 'q_theory': q, **ir})
        pa, ta = p[0].cpu().numpy(), true[0].cpu().numpy()
        values = [float(-10 * np.log10(np.mean((pa-ta)**2))),
                  float(structural_similarity(ta, pa, data_range=1., channel_axis=0)),
                  norm(dx)/max(norm(x), 1e-30), step, info['residual'], delta,
                  info['output_bound'], info['calls'], max(0., norm(phi(p)-obs)-radius), norm(p-p.clamp(0,1))]
        for key, value in zip(curves, values):
            curves[key].append(value)
        x, y, v = p, yy, vv
        if n % 100 == 0 or n == niter:
            print(json.dumps({'task': task, 'image': path.name, 'n': n, 'N': niter,
                              'PSNR': values[0], 'elapsed_s': time.perf_counter()-start}), flush=True)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    for key, array in curves.items():
        assert np.isfinite(array).all(), key
    np.savez_compressed(folder / 'curves.npz', **curves)
    np.savez_compressed(folder / 'final_state.npz', x=x[0].cpu().numpy(), y=y[0].cpu().numpy(), v=v[0].cpu().numpy(), observation=obs[0].cpu().numpy(), ground_truth=true[0].cpu().numpy())
    for name, tensor in [('restored', x), ('ground_truth', true), ('observation', obs)]:
        arr = np.moveaxis(tensor[0].cpu().numpy(), 0, -1)
        if task == 'inpaint': arr = arr[..., ::-1]
        Image.fromarray(np.rint(np.clip(arr,0,1)*255).astype(np.uint8)).save(folder / (name+'.png'))
    summary = {'task': task, 'image': path.name, 'iterations': niter, 'protocol': protocol,
               'feasibility_witness': witness_info, 'final_psnr': curves['psnr'][-1], 'final_ssim': curves['ssim'][-1],
               'final_relative_update': curves['relative_update'][-1], 'final_state_step_P': curves['state_step_P'][-1],
               'final_data_violation': curves['data_violation'][-1], 'final_box_violation': curves['box_violation'][-1],
               'restoration_calls': sum(curves['inner_calls']), 'max_inner_calls': max(curves['inner_calls']),
               'tolerance_failures': sum(b>d for b,d in zip(curves['inner_error_bound'],curves['delta'])),
               'max_error_bound_over_delta': max(b/d for b,d in zip(curves['inner_error_bound'],curves['delta'])),
               'sum_output_bounds': sum(curves['inner_error_bound']),
               'wall_seconds_including_diagnostics': wall, 'reference_checks': checks, 'inner_tau_checks': tau_checks,
               'all_finite': True}
    dump(folder / 'summary.json', summary)
    return summary


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--max-images', type=int, default=7)
    args = ap.parse_args()
    root, out = Path.cwd(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = 'cuda'
    checkpoint = Path('/root/autodl-tmp/PnP-MMO-imaging/certified_results/cert_a08_clean_fullmodel.pth')
    net = FrozenCertified(checkpoint, out, device)
    print('CERTIFICATE',json.dumps(net.certificate),flush=True)
    rows = []
    for task in ['deblur', 'inpaint']:
        for path in sorted((root/'datasets/imagenet').glob('*.png'))[:args.max_images]:
            summary_path = out/task/path.stem/'summary.json'
            if summary_path.exists():
                row = json.loads(summary_path.read_text())
            else:
                row = run_image(net, root, out, task, path, device, args.smoke)
            rows.append(row)
            dump(out/'progress.json', {'completed_images':len(rows),'rows':rows})
    report = {'certificate':net.certificate,'runs':rows,'task_averages':{}}
    for task in ['deblur','inpaint']:
        subset = [r for r in rows if r['task']==task]
        report['task_averages'][task] = {key: float(np.mean([r[key] for r in subset])) for key in
            ['final_psnr','final_ssim','final_relative_update','final_state_step_P','restoration_calls','wall_seconds_including_diagnostics','final_data_violation','final_box_violation']}
        report['task_averages'][task]['n_images'] = len(subset)
    dump(out/'COMPLETE.json',report)
    print('COMPLETE',json.dumps(report['task_averages']),flush=True)


if __name__ == '__main__':
    main()
