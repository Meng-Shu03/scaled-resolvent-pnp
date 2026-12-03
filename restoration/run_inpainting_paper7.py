import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from pnppds.operators import get_observation_operators


def parse_args():
    parser = argparse.ArgumentParser(
        description="Exact seven-image Gaussian inpainting protocol from Suzuki et al."
    )
    parser.add_argument("--mode", choices=["original", "proposed"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--noise_sigma", type=float, default=0.01)
    parser.add_argument("--sampling_rate", type=float, default=0.8)
    parser.add_argument("--alpha_n", type=float, default=0.82)
    parser.add_argument("--gamma1", type=float, default=0.5)
    parser.add_argument("--gamma2", type=float, default=0.99)
    parser.add_argument("--theta", type=float, default=0.625)
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--inner_tol", type=float, default=0.1)
    parser.add_argument("--inner_tol_exponent", type=float, default=1.1)
    parser.add_argument("--inner_max_iter", type=int, default=10)
    return parser.parse_args()


ARGS = parse_args()
ROOT = Path(
    "/root/autodl-tmp/"
    "Convergent_Primal-Dual_Plug-and-Play_Image_Restoration_"
    "A_General_Algorithm_and_Applications-main"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_chw(x, path):
    arr = np.clip(np.moveaxis(x, 0, -1), 0, 1)
    Image.fromarray(np.rint(arr * 255).astype(np.uint8)).save(path)


def main():
    files = sorted((ROOT / "datasets" / "imagenet").glob("*.png"))
    if len(files) != 7:
        raise RuntimeError(f"Expected exactly seven paper images, found {len(files)}")
    if ARGS.max_images is not None:
        files = files[: ARGS.max_images]

    model = Path(ARGS.model).resolve()
    if not model.is_file():
        raise FileNotFoundError(model)

    if ARGS.mode == "original":
        from pnppds.iteration import test_iter
    else:
        from pnppds.iteration_proposed import test_iter

        if abs(ARGS.tau - ARGS.gamma1) > 1e-12:
            raise ValueError("Theory-aligned experiment requires tau == gamma1")
        if ARGS.inner_tol_exponent <= 1:
            raise ValueError("Summable error schedule requires exponent > 1")

    outdir = ROOT / "formal_results" / f"{ARGS.tag}_{ARGS.mode}"
    outdir.mkdir(parents=True, exist_ok=True)

    # Official implementation: r=0.8 means 80% observed and 20% masked.
    # The same seed (1234) is reset for the mask and Gaussian noise for every image.
    phi, adj = get_observation_operators(
        "random_sampling", str(ROOT / "blur_models" / "blur_1.mat"), ARGS.sampling_rate
    )
    probe = np.ones((3, 128, 128), dtype=np.float32)
    observed_fraction = float(np.count_nonzero(phi(probe)[0]) / (128 * 128))
    vals = []

    for path in files:
        # Match the official code: cv2.imread produces BGR, then CHW conversion.
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read {path}")
        if image.shape[:2] != (128, 128):
            raise RuntimeError(f"Unexpected image size for {path}: {image.shape}")
        true = np.moveaxis(image.astype(np.float32) / 255.0, -1, 0)

        sampled = phi(true)
        rng = np.random.RandomState(1234)
        noise = phi(ARGS.noise_sigma * rng.randn(*sampled.shape))
        observation = sampled + noise

        common = dict(
            x_0=np.copy(observation),
            x_obsrv=observation,
            x_true=true,
            phi=phi,
            adj_phi=adj,
            gamma1=ARGS.gamma1,
            gamma2=ARGS.gamma2,
            alpha_s=0,
            alpha_n=ARGS.alpha_n,
            myLambda=0,
            m1=0,
            m2=0,
            gammaInADMMStep1=0,
            lambydaInStep2=0,
            gaussian_nl=ARGS.noise_sigma,
            sp_nl=0,
            poisson_eta=0,
            path_prox=str(model),
            max_iter=ARGS.iterations,
            method="Gaussian-PnPPDS",
            ch=3,
            r=ARGS.sampling_rate,
        )
        if ARGS.mode == "proposed":
            common.update(
                theta=ARGS.theta,
                tau=ARGS.tau,
                inner_tol=ARGS.inner_tol,
                inner_tol_exponent=ARGS.inner_tol_exponent,
                inner_max_iter=ARGS.inner_max_iter,
            )

        started = time.perf_counter()
        restored, _, updates, psnr, ssim, reported_time, other = test_iter(**common)
        wall = time.perf_counter() - started

        inner_iters = np.asarray(
            other.get("inner_iter_data", np.ones(ARGS.iterations, dtype=int))
        )
        inner_res = np.asarray(
            other.get("inner_residual_data", np.zeros(ARGS.iterations))
        )
        inner_tols = np.asarray(
            other.get("inner_tol_data", np.full(ARGS.iterations, ARGS.inner_tol))
        )
        inner_met = np.asarray(
            other.get(
                "inner_met_tolerance_data", np.ones(ARGS.iterations, dtype=bool)
            )
        )
        calls = int(other.get("total_denoiser_calls", ARGS.iterations))
        stem = path.stem
        np.savez_compressed(
            outdir / f"{stem}_curves.npz",
            psnr=psnr,
            ssim=ssim,
            update_rate=updates,
            inner_iterations=inner_iters,
            inner_residual=inner_res,
            inner_tolerance=inner_tols,
            inner_met_tolerance=inner_met,
        )
        save_chw(true, outdir / f"{stem}_ground_truth.png")
        save_chw(observation, outdir / f"{stem}_observation.png")
        save_chw(restored, outdir / f"{stem}_restored.png")
        np.save(
            outdir / f"{stem}_restored_float32.npy",
            np.asarray(restored, dtype=np.float32),
        )

        row = {
            "file": path.name,
            "final_psnr": float(psnr[-1]),
            "best_psnr": float(np.max(psnr)),
            "best_psnr_iteration": int(np.argmax(psnr) + 1),
            "final_ssim": float(ssim[-1]),
            "best_ssim": float(np.max(ssim)),
            "best_ssim_iteration": int(np.argmax(ssim) + 1),
            "final_update_rate": float(updates[-1]),
            "wall_seconds": wall,
            "reported_seconds_per_iteration": float(reported_time),
            "calls": calls,
            "avg_inner_iterations": float(np.mean(inner_iters)),
            "max_inner_iterations": int(np.max(inner_iters)),
            "inner_max_iter_hits": int(np.sum(inner_iters >= ARGS.inner_max_iter)),
            "inner_tolerance_failures": int(np.sum(~inner_met)),
            "all_finite": bool(
                np.isfinite(restored).all()
                and np.isfinite(psnr).all()
                and np.isfinite(ssim).all()
            ),
        }
        vals.append(row)
        print(
            ARGS.tag,
            ARGS.mode,
            path.name,
            f"PSNR={row['final_psnr']:.6f}",
            f"SSIM={row['final_ssim']:.6f}",
            f"calls={calls}",
            flush=True,
        )
        with (outdir / "per_image_partial.json").open("w") as stream:
            json.dump(vals, stream, indent=2)

    summary = {
        "tag": ARGS.tag,
        "mode": ARGS.mode,
        "model": str(model),
        "model_sha256": sha256(model),
        "protocol": {
            "source": "Suzuki et al. Table V Gaussian inpainting",
            "images": 7,
            "image_size": "128x128",
            "color_order": "BGR (official cv2 implementation)",
            "sampling_rate_observed": ARGS.sampling_rate,
            "sampling_rate_measured": observed_fraction,
            "masked_fraction": 1.0 - ARGS.sampling_rate,
            "mask_seed": 1234,
            "noise_sigma": ARGS.noise_sigma,
            "noise_seed_per_image": 1234,
            "noise_applied_only_to_observed_pixels": True,
            "observation_clipped": False,
            "iterations": ARGS.iterations,
            "alpha_n": ARGS.alpha_n,
            "gamma1": ARGS.gamma1,
            "gamma2": ARGS.gamma2,
            "theta": ARGS.theta if ARGS.mode == "proposed" else None,
            "tau": ARGS.tau if ARGS.mode == "proposed" else None,
            "inner_tol_C": ARGS.inner_tol if ARGS.mode == "proposed" else None,
            "inner_tol_exponent": (
                ARGS.inner_tol_exponent if ARGS.mode == "proposed" else None
            ),
            "inner_max_iter": (
                ARGS.inner_max_iter if ARGS.mode == "proposed" else None
            ),
        },
        "n": len(vals),
        "avg_final_psnr": float(np.mean([x["final_psnr"] for x in vals])),
        "avg_best_psnr": float(np.mean([x["best_psnr"] for x in vals])),
        "avg_final_ssim": float(np.mean([x["final_ssim"] for x in vals])),
        "avg_best_ssim": float(np.mean([x["best_ssim"] for x in vals])),
        "avg_final_update_rate": float(
            np.mean([x["final_update_rate"] for x in vals])
        ),
        "avg_wall_seconds": float(np.mean([x["wall_seconds"] for x in vals])),
        "avg_calls": float(np.mean([x["calls"] for x in vals])),
        "total_inner_max_iter_hits": int(
            sum(x["inner_max_iter_hits"] for x in vals)
        ),
        "total_inner_tolerance_failures": int(
            sum(x["inner_tolerance_failures"] for x in vals)
        ),
        "all_finite": bool(all(x["all_finite"] for x in vals)),
        "per_image": vals,
    }
    with (outdir / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_image"}, indent=2))
    print("saved", outdir / "summary.json")


if __name__ == "__main__":
    main()
