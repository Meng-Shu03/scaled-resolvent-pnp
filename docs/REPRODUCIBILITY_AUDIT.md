# Reproducibility audit and revision

The archived certified run used the command-line option `seed=0`, but the
historical data loader used its default `random_seed=30` and reset the global
PyTorch and NumPy generators. The resulting run therefore used a split seed of
30 and an effective training seed of 30. The revised training entry point keeps
`--seed` for compatibility and exposes `--split_seed` and `--train_seed`
explicitly; the archived configuration is represented by `0, 30, 30`.

The 5,000-image clean subset is split into 4,900 training and 100 validation
images. Input filenames are sorted before dataset construction. The full
49,981-image clean manifest describes a different dataset view and should not
be read as the split used by the certified 5,000-image run.

The training script stores a dictionary with `state_dict`, configuration, and
the selected epoch record. `restoration/run_certified_theory_audit.py` now
reconstructs `CertifiedAveragedCNN` from that dictionary and also accepts the
historical full-model serialization. This conversion does not publish the
trained weights and does not alter the archived numerical results.

The public package does not include the author-trained checkpoint. Exact
neural reruns still require that private file and the SHA-256 identifiers in
`docs/ASSETS.md`.
