"""Validate the computable scaled-resolvent output certificate on a certified FNE network.

The experiment has two parts:
1. diagonal monotone operators with an analytic scaled resolvent;
2. right-hand sides sampled from real PnP-PDS image-restoration trajectories.

For M_t u = t u + (1-t)D(u), e=M_t u-s, and p=D(u), Proposition 2 gives
    ||p-J_{tA}s|| <= ||e||.
The numerical reference in the network experiment has its own certified residual,
which is retained in every comparison.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from run_certified_fne_locked import CertifiedDenoiser, dump, norm, sha256
from run_fne_external_20261014 import external_operator
from run_fne_soft_model_20261014 import solve


VERSION = "scaled-certificate-validation-v1"
CKHASH = "aa34c52880c1a11091cfc9c36128c400ae3ded3db575f34c43a1c298afd0f0c0"
SCALES = (0.2, 0.4, 0.8, 1.5, 2.0, 5.0)
CHECKPOINTS = (1, 10, 100, 1000)
REF_RMS_TARGET = 1e-13
TRACE_RMS_TARGET = 1e-8


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("empty CSV")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def array_sha256(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


@torch.no_grad()
def scaled_trace(D, s, t, target_rms, cap, p_ref=None, ref_cert_rms=0.0):
    """Cold-start relaxed residual iteration, retaining output-certificate diagnostics."""
    u = s.clone()
    eta = 2.0 / (1.0 + t)
    root_n = math.sqrt(s.numel())
    rows = []
    for k in range(1, cap + 1):
        p = D(u)
        e = t * u + (1.0 - t) * p - s
        residual_rms = norm(e) / root_n
        row = dict(inner_iteration=k, residual_rms=residual_rms)
        if p_ref is not None:
            error_ref_rms = norm(p - p_ref) / root_n
            row.update(
                output_error_ref_rms=error_ref_rms,
                reference_certificate_rms=ref_cert_rms,
                error_to_certificate_ratio=error_ref_rms / max(residual_rms, 1e-300),
                certified_upper_rms=error_ref_rms + ref_cert_rms,
                certified_upper_ratio=(error_ref_rms + ref_cert_rms) / max(residual_rms, 1e-300),
            )
        rows.append(row)
        if residual_rms <= target_rms:
            return p, u, residual_rms, rows
        u = u - eta * e
    raise RuntimeError(f"inner cap: t={t}, residual_rms={residual_rms}, target={target_rms}")


@torch.no_grad()
def analytic_validation(out: Path, device: str):
    generator = torch.Generator(device=device)
    generator.manual_seed(20261112)
    s = torch.randn(4096, generator=generator, device=device, dtype=torch.float64)
    values = torch.tensor([0.0, 0.01, 0.1, 1.0, 10.0, 100.0], device=device, dtype=torch.float64)
    a_diag = values.repeat(math.ceil(s.numel() / values.numel()))[:s.numel()]
    cases = {"identity": torch.zeros_like(s), "diagonal": a_diag}
    rows = []
    summaries = []
    for case, a in cases.items():
        def D(v):
            return v / (1.0 + a)

        for t in SCALES:
            p_exact = s / (1.0 + t * a)
            u = torch.zeros_like(s)
            eta = 2.0 / (1.0 + t)
            root_n = math.sqrt(s.numel())
            case_rows = []
            for k in range(1, 501):
                p = D(u)
                e = t * u + (1.0 - t) * p - s
                cert = norm(e) / root_n
                err = norm(p - p_exact) / root_n
                ratio = err / max(cert, 1e-300)
                row = dict(case=case, t=t, inner_iteration=k,
                           certificate_rms=cert, exact_output_error_rms=err,
                           error_to_certificate_ratio=ratio,
                           above_roundoff=cert >= 1e-10,
                           theoretical_contraction=abs(1.0 - t) / (1.0 + t))
                rows.append(row)
                case_rows.append(row)
                if err > cert * (1.0 + 2e-10) + 2e-14:
                    raise RuntimeError((case, t, k, err, cert))
                if cert <= 1e-12:
                    break
                u = u - eta * e
            stable_rows = [r for r in case_rows if r["above_roundoff"]]
            summaries.append(dict(
                case=case, t=t, calls=len(case_rows),
                max_error_to_certificate_ratio=max(r["error_to_certificate_ratio"] for r in stable_rows),
                raw_max_error_to_certificate_ratio=max(r["error_to_certificate_ratio"] for r in case_rows),
                final_certificate_rms=case_rows[-1]["certificate_rms"],
                final_exact_error_rms=case_rows[-1]["exact_output_error_rms"],
                theoretical_contraction=abs(1.0 - t) / (1.0 + t),
            ))
    write_csv(out / "analytic_trace.csv", rows)
    write_csv(out / "analytic_summary.csv", summaries)
    stable_rows = [r for r in rows if r["above_roundoff"]]
    dump(out / "ANALYTIC_COMPLETE.json", dict(
        cases=len(summaries), all_exact_bounds_verified=True,
        maximum_ratio_above_roundoff=max(r["error_to_certificate_ratio"] for r in stable_rows),
        raw_maximum_ratio=max(r["error_to_certificate_ratio"] for r in rows),
        identity_maximum_ratio_above_roundoff=max(r["error_to_certificate_ratio"] for r in stable_rows if r["case"] == "identity"),
        roundoff_threshold_rms=1e-10,
        numerical_acceptance="error <= certificate*(1+2e-10)+2e-14",
    ))
    return rows, summaries


@torch.no_grad()
def capture_trajectory_inputs(root: Path, out: Path, D, manifest: dict):
    sample_file = out / "trajectory_inputs.npz"
    meta_file = out / "trajectory_inputs.json"
    if sample_file.exists() and meta_file.exists():
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        archive = np.load(sample_file)
        samples = [(m, archive[m["key"]]) for m in metadata]
        for m, arr in samples:
            assert array_sha256(arr) == m["array_sha256"]
        return samples

    entries = [e for e in manifest["images"] if e["rank"] < 2 and e["seed"] == manifest["seeds"][0]]
    assert len(entries) == 2
    arrays = {}
    metadata = []
    for entry in entries:
        for task in ("inpaint", "deblur"):
            for meta in (entry["ground_truth"], entry[task]["0.01"]["observation"], entry["mask"]):
                assert sha256(root / meta["path"]) == meta["sha256"]
            gt = torch.tensor(np.load(root / entry["ground_truth"]["path"]), device="cuda", dtype=torch.float64)[None]
            b = torch.tensor(np.load(root / entry[task]["0.01"]["observation"]["path"]), device="cuda", dtype=torch.float64)[None]
            f, ft, _ = external_operator(root, entry, task, "cuda", tuple(gt.shape[1:]))
            atb = ft(b)
            x = b.clone()
            y = torch.zeros_like(x)
            u = None
            for outer_k in range(1, max(CHECKPOINTS) + 1):
                s = x - 0.4 * ((ft(f(x)) - atb) / 0.25 + y)
                if outer_k in CHECKPOINTS:
                    arr = s.detach().cpu().numpy()
                    key = f"sample_{len(metadata):03d}"
                    arrays[key] = arr
                    metadata.append(dict(
                        key=key, source_id=entry["source_id"], seed=entry["seed"],
                        task=task, outer_iteration=outer_k, source_trajectory_t=0.4,
                        shape=list(arr.shape), dtype=str(arr.dtype), array_sha256=array_sha256(arr),
                    ))
                delta = 0.1 / outer_k ** 1.1
                p, u, _ = solve(D, s, 0.4, delta, u, cap=400)
                temp = y + 0.25 * (2.0 * p - x)
                w = (temp / 0.25).clamp(0, 1)
                normal = temp - 0.25 * w
                x, y = p, normal
    np.savez_compressed(sample_file, **arrays)
    dump(meta_file, metadata)
    assert len(metadata) == 16
    return [(m, arrays[m["key"]]) for m in metadata]


@torch.no_grad()
def network_validation(out: Path, D, samples):
    rows = []
    refs = []
    for sample_meta, s_np in samples:
        s = torch.tensor(s_np, device="cuda", dtype=torch.float64)
        for t in SCALES:
            p_ref, _, ref_cert, ref_rows = scaled_trace(
                D, s, t, REF_RMS_TARGET, 700, p_ref=None
            )
            refs.append(dict(
                sample_key=sample_meta["key"], source_id=sample_meta["source_id"],
                task=sample_meta["task"], outer_iteration=sample_meta["outer_iteration"],
                t=t, reference_calls=len(ref_rows), reference_certificate_rms=ref_cert,
                reference_target_rms=REF_RMS_TARGET,
            ))
            _, _, final_cert, trace = scaled_trace(
                D, s, t, TRACE_RMS_TARGET, 500, p_ref=p_ref, ref_cert_rms=ref_cert
            )
            for row in trace:
                row.update(
                    sample_key=sample_meta["key"], source_id=sample_meta["source_id"],
                    seed=sample_meta["seed"], task=sample_meta["task"],
                    outer_iteration=sample_meta["outer_iteration"], t=t,
                    theoretical_contraction=abs(1.0 - t) / (1.0 + t),
                    stable_reference=row["residual_rms"] >= 100.0 * ref_cert,
                )
                rows.append(row)
    write_csv(out / "network_trace.csv", rows)
    write_csv(out / "network_references.csv", refs)

    summaries = []
    for t in SCALES:
        trows = [r for r in rows if r["t"] == t]
        final = []
        for key in sorted({r["sample_key"] for r in trows}):
            kr = [r for r in trows if r["sample_key"] == key]
            final.append(kr[-1])
        stable = [r for r in trows if r["stable_reference"]]
        robust_violations = [r for r in stable if r["certified_upper_ratio"] > 1.0 + 1e-8]
        summaries.append(dict(
            t=t, samples=len(final), theoretical_contraction=abs(1.0 - t) / (1.0 + t),
            mean_trace_calls=float(np.mean([r["inner_iteration"] for r in final])),
            max_trace_calls=max(r["inner_iteration"] for r in final),
            mean_reference_calls=float(np.mean([r["reference_calls"] for r in refs if r["t"] == t])),
            max_reference_certificate_rms=max(r["reference_certificate_rms"] for r in refs if r["t"] == t),
            max_error_to_certificate_ratio=max(r["error_to_certificate_ratio"] for r in stable),
            median_error_to_certificate_ratio=float(np.median([r["error_to_certificate_ratio"] for r in stable])),
            max_certified_upper_ratio=max(r["certified_upper_ratio"] for r in stable),
            stable_records=len(stable), robust_violations=len(robust_violations),
            final_max_certificate_rms=max(r["residual_rms"] for r in final),
            final_max_output_error_ref_rms=max(r["output_error_ref_rms"] for r in final),
        ))
    write_csv(out / "network_summary.csv", summaries)
    dump(out / "NETWORK_COMPLETE.json", dict(
        samples=len(samples), scales=list(SCALES), evaluated_pairs=len(samples) * len(SCALES),
        trace_records=len(rows), stable_records=sum(r["stable_records"] for r in summaries),
        robust_violations=sum(r["robust_violations"] for r in summaries),
        all_robust_checks_passed=all(r["robust_violations"] == 0 for r in summaries),
        maximum_error_to_certificate_ratio=max(r["max_error_to_certificate_ratio"] for r in summaries),
        maximum_certified_upper_ratio=max(r["max_certified_upper_ratio"] for r in summaries),
        summaries=summaries,
    ))
    return rows, summaries


def make_plots(out: Path, analytic_rows, network_rows, network_summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=False, sharey=True)
    representative = dict(source_id="241048", task="deblur", outer_iteration=100)
    for ax, t in zip(axes.flat, SCALES):
        z = [r for r in network_rows if r["t"] == t and all(r[k] == v for k, v in representative.items())]
        ax.semilogy([r["inner_iteration"] for r in z], [r["residual_rms"] for r in z], label=r"certificate $\|e_k\|/\sqrt{N}$")
        ax.semilogy([r["inner_iteration"] for r in z], [r["output_error_ref_rms"] for r in z], "--", label="output error to reference")
        ax.axhline(max(r["reference_certificate_rms"] for r in z), color="0.4", ls=":", label="reference certificate")
        ax.set_title(f"t={t:g}")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_xlabel("inner iteration")
        ax.set_ylabel("RMS")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Certified FNE network: computable certificate and output error", y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.958), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out / "network_certificate_curves.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "network_certificate_curves.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(7.4, 4.2))
    data = []
    for t in SCALES:
        data.append([r["error_to_certificate_ratio"] for r in network_rows if r["t"] == t and r["stable_reference"]])
    ax1.boxplot(data, labels=[f"{t:g}" for t in SCALES], showfliers=False)
    ax1.set_xlabel("scale t")
    ax1.set_ylabel(r"output error / $\|e_k\|$")
    ax1.set_ylim(bottom=0)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.set_title("Certificate tightness over 16 trajectory inputs")
    fig.tight_layout()
    fig.savefig(out / "network_certificate_ratios.png", dpi=220)
    fig.savefig(out / "network_certificate_ratios.pdf")
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(7.4, 4.2))
    ax1.plot([r["t"] for r in network_summaries], [r["mean_trace_calls"] for r in network_summaries], "o-", label="observed mean calls")
    ax1.set_xscale("log")
    ax1.set_xlabel("scale t")
    ax1.set_ylabel("calls to reach RMS residual $10^{-8}$")
    ax1.grid(True, which="both", alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot([r["t"] for r in network_summaries], [r["theoretical_contraction"] for r in network_summaries], "s--", color="tab:red", label="theoretical q(t)")
    ax2.set_ylabel(r"$q(t)=|1-t|/(1+t)$")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [x.get_label() for x in lines], frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(out / "scale_vs_inner_cost.png", dpi=220)
    fig.savefig(out / "scale_vs_inner_cost.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True)
    for ax, t in zip(axes.flat, SCALES):
        z = [r for r in analytic_rows if r["case"] == "diagonal" and r["t"] == t]
        ax.semilogy([r["inner_iteration"] for r in z], [r["certificate_rms"] for r in z], label="certificate")
        ax.semilogy([r["inner_iteration"] for r in z], [r["exact_output_error_rms"] for r in z], "--", label="exact error")
        ax.set_title(f"t={t:g}")
        ax.set_xlabel("inner iteration")
        ax.set_ylabel("RMS")
        ax.grid(True, which="both", alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Analytic diagonal operator", y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.958), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(out / "analytic_certificate_curves.png", dpi=220, bbox_inches="tight")
    fig.savefig(out / "analytic_certificate_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("analytic", "network", "all"), default="all")
    args = parser.parse_args()
    root = Path.cwd()
    out = root / "formal_results/scaled_certificate_validation_20261112"
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    assert torch.cuda.is_available()

    ck = Path("/root/autodl-tmp/PnP-MMO-imaging/certified_results/cert_a08_clean_fullmodel.pth")
    assert sha256(ck) == CKHASH
    manifest_path = root / "formal_inputs/fne_external_20261014/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = dict(
        version=VERSION, source_sha256=sha256(Path(__file__)), checkpoint_sha256=CKHASH,
        manifest_sha256=sha256(manifest_path), scales=list(SCALES), checkpoints=list(CHECKPOINTS),
        images="rank<2, first frozen seed", tasks=["inpaint", "deblur"],
        reference_rms_target=REF_RMS_TARGET, trace_rms_target=TRACE_RMS_TARGET,
        initialization="cold u0=s for certificate evaluation",
        sampling="s from actual scaled-PDS trajectory at t=0.4",
        certificate="||D(u_k)-J_{tA}s|| <= ||t u_k+(1-t)D(u_k)-s||",
        dtype="float64", no_training=True,
    )
    dump(out / "protocol.json", protocol)
    D = CertifiedDenoiser(ck, out, "cuda")
    D(torch.zeros((1, 3, 128, 128), device="cuda", dtype=torch.float64))
    D(torch.zeros((1, 3, 128, 128), device="cuda", dtype=torch.float64))

    analytic_rows = analytic_summaries = None
    network_rows = network_summaries = None
    if args.phase in ("analytic", "all"):
        analytic_rows, analytic_summaries = analytic_validation(out, "cuda")
        print("ANALYTIC_PASS", len(analytic_summaries), flush=True)
    if args.phase in ("network", "all"):
        samples = capture_trajectory_inputs(root, out, D, manifest)
        network_rows, network_summaries = network_validation(out, D, samples)
        print("NETWORK_PASS", len(samples), len(network_summaries), flush=True)
    if args.phase == "all":
        make_plots(out, analytic_rows, network_rows, network_summaries)
        analytic_complete = json.loads((out / "ANALYTIC_COMPLETE.json").read_text())
        network_complete = json.loads((out / "NETWORK_COMPLETE.json").read_text())
        complete = dict(
            analytic=analytic_complete, network=network_complete,
            required_files=[
                "analytic_trace.csv", "analytic_summary.csv", "network_trace.csv",
                "network_references.csv", "network_summary.csv", "trajectory_inputs.npz",
                "network_certificate_curves.png", "network_certificate_ratios.png",
                "scale_vs_inner_cost.png", "analytic_certificate_curves.png",
            ],
        )
        assert analytic_complete["all_exact_bounds_verified"]
        assert network_complete["all_robust_checks_passed"]
        assert all((out / name).exists() for name in complete["required_files"])
        dump(out / "EXPERIMENT_COMPLETE.json", complete)
        print("EXPERIMENT_COMPLETE", json.dumps(network_complete), flush=True)


if __name__ == "__main__":
    main()
