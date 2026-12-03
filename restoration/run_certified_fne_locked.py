"""Certified-FNE checkpoint: Direct versus scaled-resolvent PnP-PDS.

All observations are loaded from the immutable fne_locked_20261013 dataset.
The runner is resumable: an existing summary.json is reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity
import torch

from pnppds.operators import get_observation_operators


SIGMA_TAG = {
    0.0025: "0p0025",
    0.005: "0p0050",
    0.01: "0p0100",
    0.02: "0p0200",
    0.04: "0p0400",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temp.replace(path)


def norm(x: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(x))


def pnorm(dx, dy, dv, phi, tau=0.5, sigma_p=0.99) -> float:
    value = (
        dx.square().sum() / tau
        + (dy.square().sum() + dv.square().sum()) / sigma_p
        - 2 * (phi(dx) * dy).sum()
        - 2 * (dx * dv).sum()
    )
    scalar = float(value)
    if scalar < -1e-3:
        raise RuntimeError(f"negative P-norm square: {scalar}")
    return math.sqrt(max(0.0, scalar))


def projection_ball(x, observation, radius):
    error = x - observation
    return observation + error * torch.clamp(
        torch.as_tensor(radius, device=x.device, dtype=x.dtype)
        / torch.linalg.vector_norm(error),
        max=1.0,
    )


class CertifiedDenoiser:
    """Evaluate the globally certified map F=(I+R)/2 in binary64."""

    def __init__(self, checkpoint: Path, out: Path, device: str):
        from run_certified_theory_audit import FrozenCertified

        self.model = FrozenCertified(checkpoint, out, device)
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return self.model.F(x)


def solve_scaled(D, s, tau, delta, max_iter=200, trace=False):
    """Return p approximately equal to J_(tau A)(s), where D=J_A."""
    u = s.clone()
    eta = 2.0 / (1.0 + tau)
    threshold = min(1.0, tau) * delta
    residuals = []
    previous = None
    max_ratio = 0.0
    for calls in range(1, max_iter + 1):
        p = D(u)
        residual = tau * u + (1.0 - tau) * p - s
        rn = norm(residual)
        if trace:
            residuals.append(rn)
        if previous is not None and previous > 1e-7:
            max_ratio = max(max_ratio, rn / previous)
        if rn <= threshold:
            return p, u, {
                "calls": calls,
                "residual": rn,
                "threshold": threshold,
                "output_bound": rn / min(1.0, tau),
                "max_residual_ratio": max_ratio,
                "residuals": residuals,
                "met_tolerance": True,
            }
        previous = rn
        u = u - eta * residual
    return p, u, {
        "calls": max_iter,
        "residual": rn,
        "threshold": threshold,
        "output_bound": rn / min(1.0, tau),
        "max_residual_ratio": max_ratio,
        "residuals": residuals,
        "met_tolerance": False,
    }


def make_operator(root: Path, task: str, device: str, shape):
    if task == "deblur":
        phi_np, adj_np = get_observation_operators(
            "blur", str(root / "blur_models" / "blur_1.mat"), 1.0
        )
        impulse = np.zeros(shape, dtype=np.float64)
        impulse[:, 0, 0] = 1.0
        spectrum = torch.fft.fft2(
            torch.tensor(phi_np(impulse), device=device, dtype=torch.float64)
        )[None]

        def phi(x):
            return torch.fft.ifft2(torch.fft.fft2(x) * spectrum).real

        def adj(x):
            return torch.fft.ifft2(torch.fft.fft2(x) * spectrum.conj()).real

    else:
        phi_np, adj_np = get_observation_operators(
            "random_sampling", str(root / "blur_models" / "blur_1.mat"), 0.8
        )
        mask_np = np.load(root / "formal_inputs/fne_locked_20261013/inpaint_mask.npy")
        mask = torch.tensor(mask_np, device=device, dtype=torch.float64)[None]

        def phi(x):
            return x * mask

        adj = phi

    rng = np.random.RandomState(901)
    probe = rng.randn(*shape).astype(np.float64)
    probe_t = torch.tensor(probe, device=device)[None]
    phi_error = float(np.max(np.abs(phi(probe_t)[0].cpu().numpy() - phi_np(probe))))
    adj_error = float(np.max(np.abs(adj(probe_t)[0].cpu().numpy() - adj_np(probe))))
    if max(phi_error, adj_error) > 2e-5:
        raise RuntimeError((task, phi_error, adj_error))
    return phi, adj, {"forward_max_abs": phi_error, "adjoint_max_abs": adj_error}


def one_primal_step(D, method, s, tau, delta, inner_max):
    if method == "direct":
        p = D(s)
        return p, s, {
            "calls": 1,
            "residual": 0.0,
            "threshold": 0.0,
            "output_bound": 0.0,
            "max_residual_ratio": 0.0,
            "residuals": [],
            "met_tolerance": True,
        }
    return solve_scaled(D, s, tau, delta, inner_max)


def dual_step(x_old, p, y_old, v_old, phi, observation, radius, sigma_p):
    extrapolated = 2 * p - x_old
    y = y_old + sigma_p * phi(extrapolated)
    v = v_old + sigma_p * extrapolated
    y = y - sigma_p * projection_ball(y / sigma_p, observation, radius)
    v = v - sigma_p * (v / sigma_p).clamp(0, 1)
    return y, v


def image_metrics(ground_truth, estimate):
    gt = ground_truth[0].detach().cpu().numpy()
    est = estimate[0].detach().cpu().numpy()
    mse = float(np.mean((gt - est) ** 2))
    psnr = float("inf") if mse == 0 else float(-10 * np.log10(mse))
    ssim = float(structural_similarity(gt, est, data_range=1.0, channel_axis=0))
    return psnr, ssim


def save_png(path, tensor):
    array = np.moveaxis(tensor[0].detach().cpu().numpy(), 0, -1)
    array = array[..., ::-1]  # frozen inputs use BGR
    Image.fromarray(np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)).save(path)


@torch.no_grad()
def run_one(root, out, manifest, D, task, method, image_entry, sigma, iterations,
            device, inner_c, inner_p, inner_max, tau, sigma_p):
    image_name = image_entry["file"]
    stem = image_name.removesuffix(".png")
    tag = SIGMA_TAG[sigma]
    folder = out / task / tag / method / stem
    summary_path = folder / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    folder.mkdir(parents=True, exist_ok=True)

    gt_path = root / image_entry["ground_truth"]["path"]
    obs_path = root / image_entry[task][str(sigma)]["observation"]["path"]
    gt_np = np.load(gt_path)
    obs_np = np.load(obs_path)
    gt = torch.tensor(gt_np, device=device, dtype=torch.float64)[None]
    observation = torch.tensor(obs_np, device=device, dtype=torch.float64)[None]
    phi, adj, operator_check = make_operator(root, task, device, gt_np.shape)

    entry = image_entry[task][str(sigma)]
    radius = float(entry.get("radius", entry.get("radius_repository_formula")))
    x = observation.clone()
    y = torch.zeros_like(x)
    v = torch.zeros_like(x)
    start_calls = D.calls
    start = time.perf_counter()
    psnr_curve, relative_update, state_step = [], [], []
    inner_calls, inner_residual, inner_threshold = [], [], []
    inner_output_bound, inner_ratio, inner_met = [], [], []
    checkpoint_iterations, checkpoint_ssim = [], []
    ssim_points = {1, 10, 50, 100, 300, 600, 900, 1200, 2000, 3000, iterations}
    final_native = final_cross = None

    for n in range(1, iterations + 1):
        x0, y0, v0 = x, y, v
        s = x0 - tau * (adj(y0) + v0)
        delta = inner_c / (n ** inner_p)
        p, u, info = one_primal_step(D, method, s, tau, delta, inner_max)
        if not info["met_tolerance"] or not torch.isfinite(p).all() or not torch.isfinite(u).all():
            safe_info = {
                key: (value if not isinstance(value, float) or math.isfinite(value) else None)
                for key, value in info.items()
                if key != "residuals"
            }
            failure = {
                "task": task,
                "sigma": sigma,
                "method": method,
                "image": image_name,
                "outer_iteration": n,
                "delta": delta,
                "inner_info": safe_info,
                "s_norm": norm(s) if torch.isfinite(s).all() else None,
                "u_finite": bool(torch.isfinite(u).all()),
                "p_finite": bool(torch.isfinite(p).all()),
            }
            dump(folder / "FAILURE.json", failure)
            raise RuntimeError(f"inner solver failure: {failure}")
        yy, vv = dual_step(x0, p, y0, v0, phi, observation, radius, sigma_p)

        dx, dy, dv = p - x0, yy - y0, vv - v0
        psnr = float(-10 * torch.log10(torch.mean((p - gt) ** 2)))
        psnr_curve.append(psnr)
        relative_update.append(norm(dx) / max(norm(x0), 1e-30))
        state_step.append(pnorm(dx, dy, dv, phi, tau, sigma_p))
        inner_calls.append(info["calls"])
        inner_residual.append(info["residual"])
        inner_threshold.append(info["threshold"])
        inner_output_bound.append(info["output_bound"])
        inner_ratio.append(info["max_residual_ratio"])
        inner_met.append(info["met_tolerance"])

        a = u - p
        ry = (y0 - yy) / sigma_p + phi(p - x0)
        rv = (v0 - vv) / sigma_p + (p - x0)
        residual_A = math.sqrt(norm(a + adj(yy) + vv) ** 2 + norm(ry) ** 2 + norm(rv) ** 2)
        residual_A_over_tau = math.sqrt(
            norm(a / tau + adj(yy) + vv) ** 2 + norm(ry) ** 2 + norm(rv) ** 2
        )
        if method == "scaled":
            final_native, final_cross = residual_A, residual_A_over_tau
        else:
            final_native, final_cross = residual_A_over_tau, residual_A

        x, y, v = p, yy, vv
        if n in ssim_points:
            _, ssim = image_metrics(gt, x)
            checkpoint_iterations.append(n)
            checkpoint_ssim.append(ssim)
        if n % 100 == 0 or n == iterations:
            print(json.dumps({
                "task": task, "sigma": sigma, "method": method,
                "image": image_name, "n": n, "N": iterations,
                "psnr": psnr, "state_step_P": state_step[-1],
                "inner_calls": info["calls"], "inner_residual": info["residual"],
                "elapsed_s": time.perf_counter() - start,
            }), flush=True)

    # A genuine post-run fixed-point residual at the final state.
    s_post = x - tau * (adj(y) + v)
    delta_post = inner_c / ((iterations + 1) ** inner_p)
    p_post, _, post_info = one_primal_step(D, method, s_post, tau, delta_post, inner_max)
    y_post, v_post = dual_step(x, p_post, y, v, phi, observation, radius, sigma_p)
    post_fixed = pnorm(p_post - x, y_post - y, v_post - v, phi, tau, sigma_p)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    final_psnr, final_ssim = image_metrics(gt, x)

    arrays = {
        "psnr": np.asarray(psnr_curve),
        "relative_update": np.asarray(relative_update),
        "state_step_P": np.asarray(state_step),
        "inner_calls": np.asarray(inner_calls),
        "inner_residual": np.asarray(inner_residual),
        "inner_threshold": np.asarray(inner_threshold),
        "inner_output_bound": np.asarray(inner_output_bound),
        "inner_max_residual_ratio": np.asarray(inner_ratio),
        "inner_met_tolerance": np.asarray(inner_met),
        "ssim_checkpoint_iterations": np.asarray(checkpoint_iterations),
        "ssim_checkpoint_values": np.asarray(checkpoint_ssim),
    }
    for key, value in arrays.items():
        if value.dtype != np.bool_ and not np.isfinite(value).all():
            raise RuntimeError(f"nonfinite {key}")
    np.savez_compressed(folder / "curves.npz", **arrays)
    np.savez_compressed(
        folder / "final_state.npz",
        x=x[0].cpu().numpy(), y=y[0].cpu().numpy(), v=v[0].cpu().numpy(),
        observation=observation[0].cpu().numpy(), ground_truth=gt[0].cpu().numpy(),
    )
    save_png(folder / "restored.png", x)
    save_png(folder / "ground_truth.png", gt)
    save_png(folder / "observation.png", observation)

    summary = {
        "task": task,
        "sigma": sigma,
        "method": method,
        "image": image_name,
        "iterations": iterations,
        "tau": tau,
        "sigma_p": sigma_p,
        "radius": radius,
        "alpha_n": entry["alpha_n"],
        "native_model": "A" if method == "scaled" else "A/tau",
        "final_psnr": final_psnr,
        "final_ssim": final_ssim,
        "best_psnr": float(np.max(psnr_curve)),
        "best_psnr_iteration": int(np.argmax(psnr_curve) + 1),
        "final_state_step_P": state_step[-1],
        "postrun_fixed_point_residual_P": post_fixed,
        "final_native_inclusion_residual": final_native,
        "final_cross_model_inclusion_residual": final_cross,
        "restoration_denoiser_calls": int(sum(inner_calls)),
        "postrun_diagnostic_calls": int(post_info["calls"]),
        "total_denoiser_calls_measured": D.calls - start_calls,
        "mean_inner_calls": float(np.mean(inner_calls)),
        "max_inner_calls": int(max(inner_calls)),
        "tolerance_failures": int(sum(not value for value in inner_met)),
        "max_inner_residual_over_threshold": float(max(
            (r / t if t > 0 else 0.0) for r, t in zip(inner_residual, inner_threshold)
        )),
        "max_observed_inner_residual_ratio": float(max(inner_ratio)),
        "postrun_inner": post_info,
        "wall_seconds": wall,
        "operator_equivalence": operator_check,
        "all_finite": True,
    }
    dump(summary_path, summary)
    return summary


def aggregate(rows, checkpoint_hash, manifest_hash, args):
    fields = [
        "final_psnr", "final_ssim", "best_psnr", "final_state_step_P",
        "postrun_fixed_point_residual_P", "final_native_inclusion_residual",
        "restoration_denoiser_calls", "mean_inner_calls", "wall_seconds",
    ]
    result = {
        "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": manifest_hash,
        "arguments": vars(args),
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        },
        "runs": rows,
        "averages": {},
        "paired_scaled_minus_direct": {},
    }
    for task in sorted({r["task"] for r in rows}):
        result["averages"][task] = {}
        result["paired_scaled_minus_direct"][task] = {}
        for sigma in sorted({r["sigma"] for r in rows if r["task"] == task}):
            skey = str(sigma)
            result["averages"][task][skey] = {}
            selected = [r for r in rows if r["task"] == task and r["sigma"] == sigma]
            for method in sorted({r["method"] for r in selected}):
                subset = [r for r in selected if r["method"] == method]
                result["averages"][task][skey][method] = {
                    **{k: float(np.mean([r[k] for r in subset])) for k in fields},
                    "n_images": len(subset),
                    "total_tolerance_failures": int(sum(r["tolerance_failures"] for r in subset)),
                }
            direct = {r["image"]: r for r in selected if r["method"] == "direct"}
            scaled = {r["image"]: r for r in selected if r["method"] == "scaled"}
            common = sorted(set(direct) & set(scaled))
            if common:
                result["paired_scaled_minus_direct"][task][skey] = {
                    "final_psnr": float(np.mean([scaled[i]["final_psnr"] - direct[i]["final_psnr"] for i in common])),
                    "final_ssim": float(np.mean([scaled[i]["final_ssim"] - direct[i]["final_ssim"] for i in common])),
                    "n_images": len(common),
                }
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--task", choices=["deblur", "inpaint", "both"], default="deblur")
    parser.add_argument("--methods", nargs="+", choices=["direct", "scaled"], default=["direct", "scaled"])
    parser.add_argument("--sigmas", nargs="+", type=float, default=list(SIGMA_TAG))
    parser.add_argument("--max-images", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=0, help="0 uses 1200 deblur / 3000 inpaint")
    parser.add_argument("--inner-c", type=float, default=0.1)
    parser.add_argument("--inner-p", type=float, default=1.1)
    parser.add_argument("--inner-max", type=int, default=200)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--sigma-p", type=float, default=0.99)
    args = parser.parse_args()

    root = Path.cwd()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    input_root = root / "formal_inputs/fne_locked_20261013"
    manifest_path = input_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint = Path(
        "/root/autodl-tmp/PnP-MMO-imaging/"
        "certified_results/cert_a08_clean_fullmodel.pth"
    )
    checkpoint_hash = sha256(checkpoint)
    manifest_hash = sha256(manifest_path)
    if checkpoint_hash != "aa34c52880c1a11091cfc9c36128c400ae3ded3db575f34c43a1c298afd0f0c0":
        raise RuntimeError("unexpected checkpoint")
    if manifest_hash != "454f0278b41f9d5fa5a69c3478829a7c89030907834fd732697aa929dd5fe141":
        raise RuntimeError("unexpected manifest")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    # Both tasks use L=(Phi,I), with ||Phi||<=1, hence ||L||^2<=2.
    if not (args.tau > 0 and args.sigma_p > 0 and 2 * args.tau * args.sigma_p < 1):
        raise ValueError("Need tau>0, sigma_p>0 and 2*tau*sigma_p<1")
    torch.set_num_threads(4)
    torch.manual_seed(20261013)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = "cuda"
    D = CertifiedDenoiser(checkpoint, out, device)

    tasks = ["deblur", "inpaint"] if args.task == "both" else [args.task]
    rows = []
    for task in tasks:
        default_iterations = 1200 if task == "deblur" else 3000
        iterations = args.iterations or default_iterations
        for sigma in args.sigmas:
            if sigma not in SIGMA_TAG:
                raise ValueError(sigma)
            for method in args.methods:
                for image_entry in manifest["images"][: args.max_images]:
                    row = run_one(
                        root, out, manifest, D, task, method, image_entry, sigma,
                        iterations, device, args.inner_c, args.inner_p, args.inner_max,
                        args.tau, args.sigma_p,
                    )
                    rows.append(row)
                    dump(out / "progress.json", {
                        "completed": len(rows), "rows": rows,
                        "denoiser_calls_this_process": D.calls,
                    })
                    dump(out / "CURRENT.json", aggregate(rows, checkpoint_hash, manifest_hash, args))
    complete = aggregate(rows, checkpoint_hash, manifest_hash, args)
    dump(out / "COMPLETE.json", complete)
    print("COMPLETE", json.dumps(complete["averages"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
