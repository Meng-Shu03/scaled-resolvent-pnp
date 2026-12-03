Title: Research results
Description: Per-run summaries, protocols, input manifests and certificate traces supporting the manuscript tables and numerical claims.

Associated article: Certified scale control for fixed denoising priors in primal-dual image restoration
This archive provides numerical records for verification. It is not a fresh rerun. See experiment_map.csv for manuscript correspondence. Archived failure and counterexample records are retained where relevant.

formal_results/: per-run JSON and CSV records, aggregate outputs and protocols. Paths within those JSON files are historical server paths; a referenced large state or image file need not be present in this lightweight archive.
certificate_validation/: all 1638 network CSV records, 12 analytical case summaries and their traces, high-accuracy reference certificates, six-scale summaries, protocol, model-certificate metadata and additional diagnostic plots. These plots are supplied as supporting diagnostics and are not new figures inserted into the manuscript.
input_manifests/: selected image identities, seeds, frozen-input provenance and hashes. Actual images and model weights are not in this lightweight archive.

The full external suite contains 1140 runs: 240 restricted-regime runs and 900 external-regime runs. The main manuscript tables select particular methods. Do not infer a larger independent image count from the number of runs or inner records.

CSV NORMS AND RATIOS
network_trace.csv residual_rms = ||e_k||/sqrt(N); output_error_ref_rms = ||D(u_k)-p_ref||/sqrt(N); reference_certificate_rms bounds the numerical reference error under the operator assumptions. certified_upper_ratio = (output_error_ref_rms+reference_certificate_rms)/residual_rms. All 1638 network rows have this ratio below one. The analytical floating-point check is E <= C*(1+2e-10)+2e-14 in RMS units.

The certificate concerns the exact real map represented by the coefficients. Floating-point GPU rounding is not enclosed by interval bounds. Table 9 ratios are computed against a numerical reference; reference uncertainty is separately included in the sufficient certificate check.

Hash manifests validate file integrity; they are not independent evidence of mathematical correctness. Full trajectories and binary assets are listed in the private author archive for later repository deposit or reviewer access after rights checks.
