# External and private assets

No image data or trained weights are included in the public repository. The
following layout is used by the launcher, with `--assets` pointing to its root:

```text
assets/
  restoration/
    blur_models/blur_1.mat
    nn/DnCNN_nobn_nch_3_nlev_0.01.pth       # official baseline only
    formal_inputs/fne_locked_20261013/... # seven-image experiments
    formal_inputs/fne_external_20261014/... # BSDS experiments
  training/
    certified_results/cert_a08_clean_fullmodel.pth # private author model
```

## Sources and identifiers

- BSDS300: [original project page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/)
  and [image archive](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/BSDS300-images.tgz).
  The frozen manifest names the 30 selected test images and three seeds.
- ImageNet: [original project](https://www.image-net.org/). The seven evaluation
  images and the 5,000-image training selection are identified in the archived
  manifests. The seven evaluation source files are the PNG files used by the
  upstream restoration experiment, not arbitrarily re-encoded JPEGs.
- Original PnP-PDS implementation, seven-image inputs, blur kernel and baseline
  checkpoint: [upstream repository](https://github.com/MDI-ScienceTokyo/Convergent_Primal-Dual_Plug-and-Play_Image_Restoration_A_General_Algorithm_and_Applications).
- Denoiser architecture and training lineage:
  [PnP-MMO-imaging](https://github.com/basp-group/PnP-MMO-imaging).
- Author-trained certified checkpoint: **not publicly distributed**. Its exact
  identity is recorded below; the code package does not supply a download URL.

| Asset | SHA-256 |
|---|---|
| Certified full-model checkpoint | `aa34c52880c1a11091cfc9c36128c400ae3ded3db575f34c43a1c298afd0f0c0` |
| Effective certified float64 coefficients | `d4d2d1b9ed48bb3ea28859ee64434e9217ce982aaf2561b51f4278c1d44b1c0c` |
| Official baseline checkpoint | `c626f5ad955801ee03a6cc14b60b98309b9d8865e3c1ccaebf3cde35de9585f9` |
| Blur kernel | `69a4e92738f89ab98dfa539178d99b29cb7fdee36bcce715bfaefb8b2702c3af` |
| BSDS300 archive | `7f855a00491a3f1ca2609b3c96651b88b265fe59b70a7b007cc7a2850a22b386` |

Checkpoint filenames alone do not identify their contents. The launcher verifies
the hashes before loading the legacy serialized model. Only use the trusted
checkpoint matching the recorded hash.

## Generate observations without a GPU

After obtaining the source assets and installing the experiment dependencies:

```bash
python scripts/prepare_inputs.py --dataset external --destination assets-bsds --kernel /path/to/blur_1.mat --bsds-archive /path/to/BSDS300-images.tgz
python scripts/prepare_inputs.py --dataset locked --destination assets-seven --kernel /path/to/blur_1.mat --seven-images-dir /path/to/seven-png-images
```

Each destination must be new or empty. Original sources are not modified. The
generated image-array hashes must match the frozen manifests. Source-manifest
bytes are restored only after the array checks pass, because the solver verifies
the manifest's exact hash. `regenerated_manifest.json` records the new preparation.
The historical training-set overlap audit is not repeated by this public helper.

Add the private certified checkpoint to the matching assets tree before neural
reruns. For the official baseline, add the separately obtained official checkpoint.
The 96-case certificate experiment regenerates its trajectory inputs from the
frozen BSDS observations rather than requiring a public trajectory-image archive.

## Optional private weight audit

With access to the private effective coefficients:

```bash
python scripts/check_certificate_cpu.py --weights /path/to/certified_effective_weights.npz
```

This independently checks all 45 rational matrix bounds. Without `--weights`,
the command runs only the analytic operator tests and explicitly reports that
the weight check was not performed.
