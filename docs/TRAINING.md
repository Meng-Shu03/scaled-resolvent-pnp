# Training provenance and reruns

The manuscript's training run used the archived 5,000-image clean ImageNet
selection, seed 0, batch size 32, learning rate 1e-4 and Gaussian noise level
0.01. The network had five convolutional layers and width 16. Training ran for
30 epochs; the checkpoint used for the certified experiments was selected at
epoch 3. The inference experiments use the fixed FNE map formed with averaging
coefficient 1/2, as implemented in the archived certified runner, rather than
using the source model's training averaging coefficient 0.8 directly.

Use the frozen image-selection metadata in
`training/configfiles/clean_dataset_manifest.json`. Obtain the images separately.
Copy `training/configfiles/setup_imagenet_clean5000.json` to a working config and
change its dataset paths for your installation. Do not edit the archived config.
Update `path_dataset`, `path_dataset_pnp`, and `root_folder` to the corresponding
local directories; preserve the archived image selection and filename pattern.

From a working copy of `training/`, run:

```bash
python train_certified_averaged.py --alpha_avg 0.8 --width 16 --depth 5 --epochs 30 --batchSize 32 --learning_rate 0.0001 --noise_level 0.01 --seed 0 --pth_config_file /path/to/local_setup.json --outf /path/to/new_training_run
```

Install the experiment requirements and matching torchvision for the training
data loader. Source training configurations and dependencies are preserved for
provenance. This package did not validate a fresh training run. New training
produces a new checkpoint identity and requires a new certificate and experiment
record; it is not a substitute for the private archived checkpoint when matching
the reported numerical values exactly.
