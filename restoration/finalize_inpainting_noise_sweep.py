import csv
import json
from pathlib import Path


ROOT = Path(
    "/root/autodl-tmp/"
    "Convergent_Primal-Dual_Plug-and-Play_Image_Restoration_"
    "A_General_Algorithm_and_Applications-main"
)
FORMAL = ROOT / "formal_results"

SETTINGS = [
    (0.0025, 0.90, "sig0025"),
    (0.005, 0.82, "sig005"),
    (0.01, 0.82, "sig010"),
    (0.02, 1.00, "sig020"),
    (0.04, 1.00, "sig040"),
]
METHODS = {
    "official_fne_original": "inpaint_official_fne_{label}_original",
    "soft_a08_original": "inpaint_soft_a08_{label}_original",
    "soft_a08_scaled_M30": "inpaint_soft_a08_scaled_{label}_M30_proposed",
    "certified_a08_scaled_M30": "inpaint_certified_a08_scaled_{label}_M30_proposed",
}
FIELDS = [
    "avg_final_psnr",
    "avg_best_psnr",
    "avg_final_ssim",
    "avg_best_ssim",
    "avg_final_update_rate",
    "avg_wall_seconds",
    "avg_calls",
    "total_inner_max_iter_hits",
    "total_inner_tolerance_failures",
    "all_finite",
]


records = []
nested = {}
for sigma, alpha_n, label in SETTINGS:
    nested[str(sigma)] = {"alpha_n": alpha_n, "methods": {}}
    for method, pattern in METHODS.items():
        path = FORMAL / pattern.format(label=label) / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        data = json.loads(path.read_text())
        if data.get("n") != 7:
            raise RuntimeError(f"Expected seven images in {path}, got {data.get('n')}")
        if not data.get("all_finite"):
            raise RuntimeError(f"Non-finite result in {path}")
        if "scaled" in method:
            if data.get("total_inner_max_iter_hits") != 0:
                raise RuntimeError(f"Inner max-iteration hit in {path}")
            if data.get("total_inner_tolerance_failures") != 0:
                raise RuntimeError(f"Inner tolerance failure in {path}")
        metrics = {field: data[field] for field in FIELDS}
        nested[str(sigma)]["methods"][method] = metrics
        records.append(
            {"sigma": sigma, "alpha_n": alpha_n, "method": method, **metrics}
        )

    methods = nested[str(sigma)]["methods"]
    nested[str(sigma)]["deltas"] = {
        "soft_scaled_minus_soft_original_psnr": (
            methods["soft_a08_scaled_M30"]["avg_final_psnr"]
            - methods["soft_a08_original"]["avg_final_psnr"]
        ),
        "soft_scaled_minus_soft_original_ssim": (
            methods["soft_a08_scaled_M30"]["avg_final_ssim"]
            - methods["soft_a08_original"]["avg_final_ssim"]
        ),
        "soft_scaled_minus_official_psnr": (
            methods["soft_a08_scaled_M30"]["avg_final_psnr"]
            - methods["official_fne_original"]["avg_final_psnr"]
        ),
    }

payload = {
    "protocol": {
        "source": "Suzuki et al. Table V Gaussian inpainting",
        "images": 7,
        "size": "128x128",
        "observed_fraction": 0.8,
        "masked_fraction": 0.2,
        "mask_seed": 1234,
        "noise_seed_per_image": 1234,
        "outer_iterations": 3000,
        "gamma1": 0.5,
        "gamma2": 0.99,
        "scaled_theta": 0.625,
        "scaled_tau": 0.5,
        "scaled_inner_tol_C": 0.1,
        "scaled_inner_tol_exponent": 1.1,
        "scaled_inner_max_iter": 30,
    },
    "results": nested,
}

json_path = FORMAL / "inpainting_all_noise_fourway_M30.json"
csv_path = FORMAL / "inpainting_all_noise_fourway_M30.csv"
json_path.write_text(json.dumps(payload, indent=2))
with csv_path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)

print(json.dumps(payload, indent=2))
print("saved", json_path)
print("saved", csv_path)
