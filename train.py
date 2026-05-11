import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml
import segmentation_models_pytorch as smp

from dataset import EOSARDataset
from utils.metrics import binary_confusion, iou_score, precision, recall, f1_score


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probs = torch.sigmoid(logits)
        intersection = (probs * targets).sum(dim=(2, 3))
        dice = 1 - (2 * intersection + self.smooth) / (probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + self.smooth)
        return bce + dice.mean()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config, in_channels: int):
    model_name = config.get('model_name', 'Unet')
    encoder = config.get('encoder', 'resnet34')
    encoder_weights = config.get('encoder_weights', 'imagenet')
    model_cls = getattr(smp, model_name, smp.Unet)
    return model_cls(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=1,
    )


def build_loader(data_path, split, image_size, batch_size, num_workers, shuffle=False, pin_memory=False):
    dataset = EOSARDataset(data_path, split, image_size=image_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)


def evaluate(model, loader, device, threshold):
    model.eval()
    total_loss = 0.0
    totals = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
    loss_fn = BCEDiceLoss()

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            total_loss += loss_fn(outputs, masks).item() * images.size(0)
            probs = torch.sigmoid(outputs)
            tp, fp, tn, fn = binary_confusion(probs, masks, threshold)
            totals['tp'] += tp
            totals['fp'] += fp
            totals['tn'] += tn
            totals['fn'] += fn

    count = len(loader.dataset)
    metrics = {
        'loss': total_loss / max(count, 1),
        'iou': iou_score(totals['tp'], totals['fp'], totals['fn']),
        'precision': precision(totals['tp'], totals['fp']),
        'recall': recall(totals['tp'], totals['fn']),
        'f1': f1_score(totals['tp'], totals['fp'], totals['fn']),
        'confusion': totals,
    }
    return metrics


def train(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    set_seed(config.get('random_seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pin_memory = device.type == 'cuda'
    print(f'Using device: {device}')

    train_loader = build_loader(
        config['data_path'],
        'train',
        config['image_size'],
        config['batch_size'],
        config['num_workers'],
        shuffle=True,
        pin_memory=pin_memory,
    )
    val_loader = build_loader(
        config['data_path'],
        'val',
        config['image_size'],
        config['batch_size'],
        config['num_workers'],
        shuffle=False,
        pin_memory=pin_memory,
    )

    sample_image, _ = train_loader.dataset[0]
    in_channels = sample_image.shape[0]
    model = build_model(config, in_channels).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('weight_decay', 1e-4))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        patience=config.get('scheduler_patience', 4),
        factor=0.5,
    )
    loss_fn = BCEDiceLoss()

    checkpoint_dir = Path(config.get('checkpoint_dir', 'outputs/checkpoints'))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    patience = config.get('early_stopping_patience', 8)
    epochs_without_improve = 0
    start_epoch = 1

    latest_path = checkpoint_dir / 'latest.pth'
    if config.get('resume', True) and latest_path.exists():
        checkpoint = torch.load(latest_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_path = checkpoint_dir / 'best.pth'
        if best_path.exists():
            best_checkpoint = torch.load(best_path, map_location='cpu')
            best_score = best_checkpoint.get('best_score', best_score)
        print(f'Resuming from {latest_path} at epoch {start_epoch}.')

    for epoch in range(start_epoch, config['epochs'] + 1):
        model.train()
        train_loss = 0.0
        for step, (images, masks) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=pin_memory)
            masks = masks.to(device, non_blocking=pin_memory)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            if step % config.get('log_interval', 20) == 0:
                print(f'Epoch {epoch} Step {step}/{len(train_loader)} Train loss {loss.item():.4f}')

        train_loss /= len(train_loader)
        val_metrics = evaluate(model, val_loader, device, config.get('threshold', 0.5))
        scheduler.step(val_metrics['iou'])

        print(
            f"Epoch {epoch}/{config['epochs']} "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"Val IoU: {val_metrics['iou']:.4f} "
            f"Val F1: {val_metrics['f1']:.4f} "
        )

        torch.save(
            {
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_score': best_score,
            },
            latest_path,
        )

        if val_metrics['iou'] > best_score:
            best_score = val_metrics['iou']
            torch.save(
                {
                    'epoch': epoch,
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'best_score': best_score,
                },
                checkpoint_dir / 'best.pth',
            )
            epochs_without_improve = 0
            print(f'New best IoU: {best_score:.4f}. Saved best checkpoint.')
        else:
            epochs_without_improve += 1
            print(f'No improvement for {epochs_without_improve}/{patience} epochs.')

        if epochs_without_improve >= patience:
            print('Early stopping triggered.')
            break

    print('Training completed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    args = parser.parse_args()
    train(args.config)
