import cv2
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset

# Suppress OpenCV warnings (GeoTIFF metadata)
if hasattr(cv2, 'setLogLevel'):
    cv2.setLogLevel(0)  # Silent mode
elif hasattr(cv2, 'utils') and hasattr(cv2.utils, 'logging'):
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)


def default_transforms(image_size, is_train=False):
    import albumentations as A

    transforms = [A.Resize(image_size, image_size)]
    if is_train:
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.GaussNoise(p=0.2),
        ])

    return A.Compose(transforms, additional_targets={'mask': 'mask'})


class EOSARDataset(Dataset):
    def __init__(self, data_path, split='train', transform=None, image_size=256):
        self.root = self._find_split_root(Path(data_path), split)
        self.transform = transform if transform is not None else default_transforms(image_size, is_train=(split == 'train'))
        self.samples = self._load_samples()

    def _find_split_root(self, root: Path, split: str) -> Path:
        split_root = root / split
        nested = split_root / split
        if nested.exists() and nested.is_dir():
            return nested
        if split_root.exists() and split_root.is_dir():
            return split_root
        raise FileNotFoundError(f'Cannot find split directory for {split} in {root}')

    def _load_samples(self):
        pre_dir = self.root / 'pre-event'
        post_dir = self.root / 'post-event'
        target_dir = self.root / 'target'

        if not pre_dir.exists() or not post_dir.exists() or not target_dir.exists():
            raise FileNotFoundError('Expected pre-event, post-event, and target directories inside each split')

        samples = []
        for target_file in sorted(target_dir.glob('*.tif')):
            sample_name = target_file.name
            pre_file = pre_dir / sample_name
            post_file = post_dir / sample_name
            if pre_file.exists() and post_file.exists():
                samples.append({'pre': pre_file, 'post': post_file, 'mask': target_file})

        return samples

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _read_image(path, flags=cv2.IMREAD_UNCHANGED):
        image = cv2.imread(str(path), flags)
        if image is None:
            raise FileNotFoundError(f'Unable to read image: {path}')
        return image

    @staticmethod
    def _remap_mask(mask):
        remapped = np.zeros_like(mask, dtype=np.uint8)
        remapped[np.isin(mask, [2, 3])] = 1
        return remapped

    def _build_input(self, pre_image, post_image):
        if pre_image.ndim == 2:
            pre_image = pre_image[..., None]
        if post_image.ndim == 2:
            post_image = post_image[..., None]

        if pre_image.shape[2] == 3:
            pre_image = cv2.cvtColor(pre_image, cv2.COLOR_BGR2RGB)

        if post_image.shape[2] == 3:
            post_image = cv2.cvtColor(post_image, cv2.COLOR_BGR2RGB)

        return np.concatenate([pre_image, post_image], axis=2)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        pre_image = self._read_image(sample['pre'], cv2.IMREAD_UNCHANGED)
        post_image = self._read_image(sample['post'], cv2.IMREAD_UNCHANGED)
        mask = self._read_image(sample['mask'], cv2.IMREAD_UNCHANGED)

        mask = self._remap_mask(mask)
        image = self._build_input(pre_image, post_image)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        mask = torch.from_numpy(mask).float().unsqueeze(0)

        return image, mask
