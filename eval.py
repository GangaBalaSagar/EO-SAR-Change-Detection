import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

from dataset import EOSARDataset
from utils.metrics import binary_confusion, iou_score, precision, recall, f1_score


def load_model(config, weights_path, in_channels, device):
    model_cls = getattr(smp, config.get('model_name', 'Unet'), smp.Unet)
    model = model_cls(
        encoder_name=config.get('encoder', 'resnet34'),
        encoder_weights=None,
        in_channels=in_channels,
        classes=1,
    )
    state = torch.load(weights_path, map_location=device)
    if 'model_state' in state:
        model.load_state_dict(state['model_state'])
    else:
        model.load_state_dict(state)
    return model.to(device)


def evaluate(model, loader, device, threshold):
    model.eval()
    totals = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            tp, fp, tn, fn = binary_confusion(probs, masks, threshold)
            totals['tp'] += tp
            totals['fp'] += fp
            totals['tn'] += tn
            totals['fn'] += fn

    metrics = {
        'iou': iou_score(totals['tp'], totals['fp'], totals['fn']),
        'precision': precision(totals['tp'], totals['fp']),
        'recall': recall(totals['tp'], totals['fn']),
        'f1': f1_score(totals['tp'], totals['fp'], totals['fn']),
        'confusion': totals,
    }
    return metrics


def save_predictions(model, dataset, device, output_dir, threshold, max_samples=5):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for idx in range(min(max_samples, len(dataset))):
            images, masks = dataset[idx]
            image = images.unsqueeze(0).to(device)
            logits = model(image)
            pred = torch.sigmoid(logits) > threshold
            pred_mask = pred.squeeze().cpu().numpy().astype(np.uint8)
            gt_mask = masks.squeeze().numpy().astype(np.uint8)

            sample = dataset.samples[idx]
            pre = dataset._read_image(sample['pre'], cv2.IMREAD_UNCHANGED)
            post = dataset._read_image(sample['post'], cv2.IMREAD_UNCHANGED)
            pre = cv2.cvtColor(pre, cv2.COLOR_BGR2RGB) if pre.ndim == 3 else pre
            post = cv2.cvtColor(post, cv2.COLOR_BGR2RGB) if post.ndim == 3 else post

            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(pre)
            axes[0].set_title('Pre-event')
            axes[0].axis('off')
            axes[1].imshow(post, cmap='gray' if post.ndim == 2 else None)
            axes[1].set_title('Post-event')
            axes[1].axis('off')
            axes[2].imshow(gt_mask, cmap='gray')
            axes[2].set_title('GT Mask')
            axes[2].axis('off')
            axes[3].imshow(pred_mask, cmap='gray')
            axes[3].set_title('Predicted Mask')
            axes[3].axis('off')
            plt.tight_layout()
            plt.savefig(output_dir / f'prediction_{idx + 1}.png')
            plt.close(fig)


if __name__ == '__main__':
    import cv2

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--max_samples', type=int, default=5)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val_dataset = EOSARDataset(config['data_path'], 'val', image_size=config['image_size'])
    test_dataset = EOSARDataset(config['data_path'], 'test', image_size=config['image_size'])

    model = load_model(config, args.weights, val_dataset[0][0].shape[0], device)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=config.get('num_workers', 4))
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=config.get('num_workers', 4))

    val_metrics = evaluate(model, val_loader, device, args.threshold)
    test_metrics = evaluate(model, test_loader, device, args.threshold)

    print('Validation metrics:', val_metrics)
    print('Test metrics:', test_metrics)

    save_dir = config.get('prediction_dir', 'outputs/predictions')
    save_predictions(model, test_dataset, device, save_dir, args.threshold, max_samples=args.max_samples)
    print(f'Saved prediction visuals to {save_dir}')
