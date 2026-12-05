import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from models.certified_averaged import CertifiedAveragedCNN
from utils.im_class import get_dataset
from utils.helpers import create_dir, snr_torch


def parse_args():
    p = argparse.ArgumentParser(description='Train certified averaged denoiser')
    p.add_argument('--alpha_avg', type=float, required=True)
    p.add_argument('--width', type=int, default=16)
    p.add_argument('--depth', type=int, default=5)
    p.add_argument('--layer_norm', type=float, default=0.999)
    p.add_argument('--random_init', action='store_true',
                   help='use random initialization instead of the certified near-identity path')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batchSize', type=int, default=32)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--noise_level', type=float, default=0.01)
    # Retain the archived process seed, while exposing the two effective
    # random streams explicitly.
    p.add_argument('--seed', type=int, default=0,
                   help='initial process seed retained for historical commands')
    p.add_argument('--split_seed', type=int, default=30,
                   help='seed used to shuffle train/validation indices')
    p.add_argument('--train_seed', type=int, default=30,
                   help='seed restored after data loading for training RNG')
    p.add_argument('--pth_config_file', type=str, required=True)
    p.add_argument('--outf', type=str, default='certified_runs')
    p.add_argument('--resume', type=str, default='',
                   help='optional checkpoint produced by this script')
    p.add_argument('--max_train_batches', type=int, default=-1)
    p.add_argument('--max_val_batches', type=int, default=-1)
    return p.parse_args()


def main():
    opt = parse_args()
    if not (0.0 < opt.alpha_avg < 1.0):
        raise ValueError('alpha_avg must lie in (0, 1)')
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)
    torch.cuda.manual_seed_all(opt.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(opt.pth_config_file, 'r') as f:
        config = json.load(f)
    train_loader, val_loader, _ = get_dataset(
        path_dataset=config['path_dataset'],
        path_red_dataset=config['path_dataset_pnp'],
        patchSize=45, red=True, red_size=10, channels=3,
        bs=opt.batchSize, pattern_red=config['pattern_red'],
        random_seed=opt.split_seed)

    # The loader seeds sampler construction. Restore a separate training seed
    # so the effective RNG is explicit rather than an implementation detail.
    torch.manual_seed(opt.train_seed)
    np.random.seed(opt.train_seed)
    torch.cuda.manual_seed_all(opt.train_seed)

    model = CertifiedAveragedCNN(
        channels=3, width=opt.width, depth=opt.depth,
        alpha=opt.alpha_avg, layer_norm=opt.layer_norm,
        identity_init=not opt.random_init).to(device)
    if opt.resume:
        payload = torch.load(opt.resume, map_location=device, weights_only=False)
        resume_config = payload.get('config', {})
        expected = {
            'alpha_avg': opt.alpha_avg,
            'width': opt.width,
            'depth': opt.depth,
            'layer_norm': opt.layer_norm,
        }
        for key, value in expected.items():
            if key in resume_config and resume_config[key] != value:
                raise ValueError(
                    'Resume checkpoint {} mismatch: {} != {}'.format(
                        key, resume_config[key], value))
        model.load_state_dict(payload['state_dict'])
        print('Resumed model weights from:', opt.resume)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.learning_rate)
    criterion = nn.MSELoss(reduction='mean')
    parameter_count = sum(p.numel() for p in model.parameters())
    tag = 'cert_w{}_d{}_a{}_s{}'.format(
        opt.width, opt.depth, str(opt.alpha_avg).replace('.', 'p'), opt.seed)
    run_dir = os.path.join(opt.outf, tag)
    create_dir(run_dir)
    history_path = os.path.join(run_dir, 'history.jsonl')
    best_path = os.path.join(run_dir, 'best_state.pt')
    last_path = os.path.join(run_dir, 'last_state.pt')
    best_loss = float('inf')

    print('Device:', device)
    print('Run:', tag, 'parameters:', parameter_count)
    for epoch in range(1, opt.epochs + 1):
        started = time.time()
        model.train()
        tr_loss = tr_snr = tr_in = 0.0
        tr_n = 0
        for batch_index, data in enumerate(train_loader):
            if opt.max_train_batches >= 0 and batch_index >= opt.max_train_batches:
                break
            clean = data['image_true'][:, :3].to(device)
            noisy = clean + opt.noise_level * torch.randn_like(clean)
            optimizer.zero_grad(set_to_none=True)
            output = model(noisy)
            loss = criterion(output, clean)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += float(loss.detach())
            tr_snr += float(snr_torch(clean, output))
            tr_in += float(snr_torch(clean, noisy))
            tr_n += 1
        if tr_n == 0:
            raise RuntimeError('No training batches processed')

        model.eval()
        va_loss = va_snr = va_in = 0.0
        va_n = 0
        with torch.no_grad():
            for batch_index, data in enumerate(val_loader):
                if opt.max_val_batches >= 0 and batch_index >= opt.max_val_batches:
                    break
                clean = data['image_true'][:, :3].to(device)
                noisy = clean + opt.noise_level * torch.randn_like(clean)
                output = model(noisy)
                va_loss += float(criterion(output, clean))
                va_snr += float(snr_torch(clean, output))
                va_in += float(snr_torch(clean, noisy))
                va_n += 1
        if va_n == 0:
            raise RuntimeError('No validation batches processed')

        record = {
            'epoch': epoch,
            'seconds': time.time() - started,
            'train_loss': tr_loss / tr_n,
            'train_input_snr': tr_in / tr_n,
            'train_output_snr': tr_snr / tr_n,
            'validation_loss': va_loss / va_n,
            'validation_input_snr': va_in / va_n,
            'validation_output_snr': va_snr / va_n,
            'certificate': model.certificate(),
            'seed': opt.train_seed,
            'split_seed': opt.split_seed,
        }
        with open(history_path, 'a') as f:
            f.write(json.dumps(record) + '\n')
        payload = {
            'state_dict': model.state_dict(),
            'config': vars(opt),
            'parameters': parameter_count,
            'record': record,
        }
        torch.save(payload, last_path)
        if record['validation_loss'] < best_loss:
            torch.save(payload, best_path)
            best_loss = record['validation_loss']
        print(json.dumps({
            'epoch': epoch,
            'seconds': round(record['seconds'], 2),
            'val_snr': round(record['validation_output_snr'], 4),
            'R_bound': record['certificate']['R_lipschitz_upper_bound'],
        }))

    with open(os.path.join(run_dir, 'run_summary.json'), 'w') as f:
        json.dump({
            'tag': tag,
            'parameters': parameter_count,
            'best_validation_loss': best_loss,
            'last_record': record,
            'config': vars(opt),
        }, f, indent=2)


if __name__ == '__main__':
    main()
