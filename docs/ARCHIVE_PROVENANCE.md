# Archive provenance

The release is mapped to the 45-page English submission manuscript revised on
8 December 2026, by Meng Shu, Wei Huang, and Manxia Cao.
`docs/experiment_map.csv` is the current section/table map.

The restoration and training Python sources and numerical result files are
copied from the sealed 13 November 2026 submission archive. Original filenames,
protocol hashes, failure records, and scalar values are preserved. Older map,
README, and audit files inside `results/` describe that historical snapshot;
use the root README and `docs/experiment_map.csv` for this release.

`restoration/summarize_fne_external_20261014.py` is the early analysis script
(4000 bootstrap replicates, seed 20261014). For the final manuscript confidence
intervals use `scripts/reproduce_tables.py` (10000 replicates, seed 20261015,
image-level paired statistics after averaging the three seed-level quantities).
Historical analysis JSON/CSV files have not been overwritten with final values.

The main release utilities do not change any solver or denoiser implementation.
The portable launcher rewrites checkpoint Path literals in a NEW working copy,
copies the class definition needed for loading the archived author checkpoint,
and logs hashes of each adaptation. New outputs are separate from `results/`.

Reanalysis of archived scalar records does not rerun image restoration. GPU
timings are historical measurements on the recorded machine; another machine
will produce different timings. Neural experiments use float64 and disabled
TF32. The certificate applies to the map represented by the fixed coefficients;
the records do not constitute a directed-rounding verification of GPU arithmetic.

The archive also contains early linear/non-FNE diagnostics used during method
development. They are supporting records, not additional experimental groups
claimed by the current manuscript. No comparison to a competing solver should
be inferred from the Direct/Scaled comparisons alone.
