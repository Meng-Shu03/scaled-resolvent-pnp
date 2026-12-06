# Training provenance and reruns

The manuscript's training run used the first 5,000 filenames in the
lexicographically ordered cleaned ImageNet view. The split contains 4,900
training images and 100 validation images. The archived command line used
`seed=0`, while the data split and the effective training RNG used seed 30.
The revised entry point exposes these as `--split_seed` and `--train_seed`.
The batch size was 32, the Adam learning rate was 1e-4, and the Gaussian noise
level was 0.01. The network had five convolutional layers and width 16.
Training ran for 30 epochs; the checkpoint used for the certified experiments
was selected at epoch 3. The network used the prescribed near-identity
initialization and did not load an official pretrained denoiser. The inference
experiments use the fixed FNE map formed with averaging coefficient 1/2, rather
than using the source model's training averaging coefficient 0.8 directly.

Use the frozen image-selection metadata in
`training/configfiles/clean_dataset_manifest.json`. Obtain the images separately.
The configuration corresponding to the paper's certified training run is
`training/configfiles/setup_imagenet_clean5000.json`; copy it to a working config
and change its dataset paths for your installation. Do not edit the archived
config. The similarly named `training/configfiles/setup_imagenet5000.json` is a
legacy generic 5,000-image configuration and is not the configuration recorded
in the paper's training lineage. Do not substitute it for the clean-data config.
Update `path_dataset`, `path_dataset_pnp`, and `root_folder` to the corresponding
local directories; preserve the archived image selection and filename pattern.

From a working copy of `training/`, run:

```bash
python train_certified_averaged.py --alpha_avg 0.8 --width 16 --depth 5 --epochs 30 --batchSize 32 --learning_rate 0.0001 --noise_level 0.01 --seed 0 --split_seed 30 --train_seed 30 --pth_config_file /path/to/local_setup.json --outf /path/to/new_training_run
```

Install the experiment requirements and matching torchvision for the training
data loader. Source training configurations and dependencies are preserved for
provenance. This package did not validate a fresh training run. New training
produces a new checkpoint identity and requires a new certificate and experiment
record; it is not a substitute for the private archived checkpoint when matching
the reported numerical values exactly.

The training script writes a checkpoint dictionary containing `state_dict` and
its configuration. The certified restoration runner accepts this dictionary
directly and reconstructs the model before extracting the effective weights;
it also continues to accept the historical serialized full-model format.
