import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
import segmentation_models_pytorch as smp

from dataset import EOSARDataset


def load_model(config, weights_path, in_channels, device):
    model_cls = getattr(smp, config.get('model_name', 'Unet'), smp.Unet)
    model = model_cls(
        encoder_name=config.get('encoder', 'resnet34'),
        encoder_weights=None,
        in_channels=in_channels,
        classes=1,
    )
    state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and 'model_state' in state:
        model.load_state_dict(state['model_state'])
    else:
        model.load_state_dict(state)
    return model.to(device)


def main(config_path, weights_path, sample_idx=0):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    dataset = EOSARDataset(config['data_path'], 'test', image_size=config['image_size'])
    image, mask = dataset[sample_idx]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(config, weights_path, image.shape[0], device)
    model.eval()

    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        pred = (torch.sigmoid(logits) > config.get('threshold', 0.5)).squeeze(0).cpu().numpy().astype(np.uint8)

    sample = dataset.samples[sample_idx]
    pre = dataset._read_image(sample['pre'], cv2.IMREAD_UNCHANGED)
    post = dataset._read_image(sample['post'], cv2.IMREAD_UNCHANGED)
    pre = cv2.cvtColor(pre, cv2.COLOR_BGR2RGB) if pre.ndim == 3 else pre
    post = cv2.cvtColor(post, cv2.COLOR_BGR2RGB) if post.ndim == 3 else post

    output_dir = Path(config.get('prediction_dir', 'outputs/predictions'))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    axes[0].imshow(pre)
    axes[0].set_title('Pre-event')
    axes[0].axis('off')
    axes[1].imshow(post, cmap='gray' if post.ndim == 2 else None)
    axes[1].set_title('Post-event')
    axes[1].axis('off')
    axes[2].imshow(mask.numpy(), cmap='gray')
    axes[2].set_title('Mask')
    axes[2].axis('off')
    axes[3].imshow(pred.squeeze(), cmap='gray')
    axes[3].set_title('Prediction')
    axes[3].axis('off')
    plt.tight_layout()
    plt.savefig(output_dir / f'inference_sample_{sample_idx}.png')
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--weights', type=str, required=True)
    parser.add_argument('--sample_idx', type=int, default=0)
    args = parser.parse_args()
    main(args.config, args.weights, args.sample_idx)