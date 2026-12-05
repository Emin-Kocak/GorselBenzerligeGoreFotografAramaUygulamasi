"""Ön işleme: RGB, 224x224, ImageNet normalizasyonu."""
from PIL import Image
from torchvision import transforms

import config


def get_transform():
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


def load_image(path) -> Image.Image:
    """Gri tonlu görseller dahil her görseli 3 kanallı RGB olarak açar."""
    return Image.open(path).convert("RGB")
