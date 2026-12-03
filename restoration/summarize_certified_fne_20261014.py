import csv
import json
from pathlib import Path


ROOT = Path(
    "/root/autodl-tmp/"
    "Convergent_Primal-Dual_Plug-and-Play_Image_Restoration_"
    "A_General_Algorithm_and_Applications-main"
)
FR = ROOT / "formal_results"
OUT = FR / "certified_fne_summary_20261014"
OUT.mkdir(parents=True, exist_ok=True)


def load(name):
    return json.loads((FR / name / "COMPLETE.json").read_text(encoding="utf-8"))


main = load("certified_fne_locked_full_20261014")
tau_runs = {
    0.25: load("certified_fne_tau025_sig010_20261014"),
    0.40: load("certified_fne_tau040_sig010_20261014"),
    0.50: main,
}
inner_runs = {
    1.0: load("certified_fne_innerC1_sig010_20261014"),
    0.1: main,
    0.01: load("certified_fne_innerC001_sig010_20261014"),
}

metrics = [
    "final_psnr",
    "final_ssim",
    "final_state_step_P",
    "postrun_fixed_point_residual_P",
    "final_native_inclusion_residual",
    "restoration_denoiser_calls",
    "mean_inner_calls",
    "wall_seconds",
    "total_tolerance_failures",
]

main_rows = []
for task, by_sigma in main["averages"].items():
    for sigma, by_method in by_sigma.items():
        for method, values in by_method.items():
            row = {"task": task, "sigma": float(sigma), "method": method}
            row.update({key: values[key] for key in metrics})
            row["n_images"] = values["n_images"]
            main_rows.append(row)

with (OUT / "main_results.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(main_rows[0]))
    writer.writeheader()
    writer.writerows(main_rows)


def scaled_row(run, task):
    return run["averages"][task]["0.01"]["scaled"]


tau_rows = []
for tau, run in tau_runs.items():
    for task in ("deblur", "inpaint"):
        values = scaled_row(run, task)
        tau_rows.append({"task": task, "tau": tau, **{key: values[key] for key in metrics}})

inner_rows = []
for c, run in inner_runs.items():
    for task in ("deblur", "inpaint"):
        values = scaled_row(run, task)
        inner_rows.append({"task": task, "inner_C": c, **{key: values[key] for key in metrics}})

for filename, rows in (("tau_ablation.csv", tau_rows), ("inner_C_ablation.csv", inner_rows)):
    with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def inner_m_status(max_inner):
    name = f"certified_fne_innerM{max_inner}_sig010_20261014"
    run_dir = FR / name
    complete = run_dir / "COMPLETE.json"
    exit_file = ROOT / f"{name}.exitcode"
    failures = []
    for path in run_dir.rglob("FAILURE.json") if run_dir.exists() else []:
        item = json.loads(path.read_text(encoding="utf-8"))
        residual = item["inner_info"]["residual"]
        threshold = item["inner_info"]["threshold"]
        item["absolute_excess"] = residual - threshold
        item["relative_excess"] = residual / threshold - 1.0
        failures.append(item)
    status = {
        "max_inner": max_inner,
        "complete": complete.exists(),
        "exit_code": int(exit_file.read_text().strip()) if exit_file.exists() else None,
        "failure_count": len(failures),
        "failures": failures,
    }
    if complete.exists():
        status["results"] = json.loads(complete.read_text(encoding="utf-8"))["averages"]
    return status


m10 = inner_m_status(10)
m11 = inner_m_status(11)

paired = main["paired_scaled_minus_direct"]
summary = {
    "checkpoint_sha256": main["checkpoint_sha256"],
    "manifest_sha256": main["manifest_sha256"],
    "main_rows": main_rows,
    "paired_scaled_minus_direct": paired,
    "tau_rows": tau_rows,
    "inner_C_rows": inner_rows,
    "inner_M10": m10,
    "inner_M11": m11,
    "all_main_tolerances_passed": all(row["total_tolerance_failures"] == 0 for row in main_rows),
    "max_abs_main_paired_psnr_difference": max(
        abs(v["final_psnr"])
        for task in paired.values()
        for v in task.values()
    ),
}
(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
    encoding="utf-8",
)


def fnum(x, digits=6):
    return f"{x:.{digits}f}"


lines = [
    "# Certified-FNE 正式实验汇总（2026-10-14）",
    "",
    "固定模型为全局认证的 $F=(I+R)/2$，锁定同一七图、观测、掩膜、噪声和外层迭代预算。",
    "Direct 对应先验算子 $A/\\tau$，Scaled 对应 $A$；在本纯约束模型中正尺度不改变原始变量解集，但会改变对偶尺度和数值轨迹。",
    "",
]
for task in ("deblur", "inpaint"):
    lines.extend([
        f"## {task}: Direct 与 Scaled",
        "",
        "| sigma | 方法 | Final PSNR | Final SSIM | 固定点残差 | 包含残差 | 平均内层调用 | 总调用 | 时间/图(s) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in sorted((r for r in main_rows if r["task"] == task), key=lambda x: (x["sigma"], x["method"])):
        lines.append(
            f"| {row['sigma']:.4g} | {row['method']} | {fnum(row['final_psnr'])} | "
            f"{fnum(row['final_ssim'])} | {row['postrun_fixed_point_residual_P']:.3e} | "
            f"{row['final_native_inclusion_residual']:.3e} | {row['mean_inner_calls']:.3f} | "
            f"{row['restoration_denoiser_calls']:.1f} | {row['wall_seconds']:.3f} |"
        )
    lines.append("")

lines.extend([
    "## tau 消融（Scaled, sigma=0.01）",
    "",
    "| 任务 | tau | Final PSNR | Final SSIM | 固定点残差 | 包含残差 | 平均内层调用 | 时间/图(s) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
])
for row in tau_rows:
    lines.append(
        f"| {row['task']} | {row['tau']:.2f} | {fnum(row['final_psnr'])} | {fnum(row['final_ssim'])} | "
        f"{row['postrun_fixed_point_residual_P']:.3e} | {row['final_native_inclusion_residual']:.3e} | "
        f"{row['mean_inner_calls']:.3f} | {row['wall_seconds']:.3f} |"
    )

lines.extend([
    "",
    "## 内层容差常数消融（Scaled, sigma=0.01, p=1.1）",
    "",
    "| 任务 | C | Final PSNR | Final SSIM | 固定点残差 | 包含残差 | 平均内层调用 | 时间/图(s) |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
])
for row in inner_rows:
    lines.append(
        f"| {row['task']} | {row['inner_C']:.2g} | {fnum(row['final_psnr'])} | {fnum(row['final_ssim'])} | "
        f"{row['postrun_fixed_point_residual_P']:.3e} | {row['final_native_inclusion_residual']:.3e} | "
        f"{row['mean_inner_calls']:.3f} | {row['wall_seconds']:.3f} |"
    )

lines.extend([
    "",
    "## 自动核验",
    "",
    f"- 主实验全部内层容差通过：{summary['all_main_tolerances_passed']}。",
    f"- Direct/Scaled 最大平均 Final PSNR 绝对差：{summary['max_abs_main_paired_psnr_difference']:.6f} dB。",
    f"- 最大内层次数 M=10 完整通过：{m10['complete']}；进程退出码：{m10['exit_code']}。",
    f"- M=10 失败数：{m10['failure_count']}；若失败，其绝对/相对超差已写入 summary.json。",
    f"- 最大内层次数 M=11 完整通过：{m11['complete']}；进程退出码：{m11['exit_code']}；失败数：{m11['failure_count']}。",
])
(OUT / "实验汇总.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

print(json.dumps({
    "out": str(OUT),
    "main_rows": len(main_rows),
    "tau_rows": len(tau_rows),
    "inner_rows": len(inner_rows),
    "m10": m10,
    "m11": m11,
    "all_main_tolerances_passed": summary["all_main_tolerances_passed"],
    "max_abs_main_paired_psnr_difference": summary["max_abs_main_paired_psnr_difference"],
}, indent=2, ensure_ascii=False))
