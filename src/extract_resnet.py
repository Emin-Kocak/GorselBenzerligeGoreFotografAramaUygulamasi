"""[Kişi 1] ResNet50 ile 2048 boyutlu özellik çıkarımı.

Çıktı: features/resnet50.npy  (N, 2048), float32, L2-normalize
Çalıştırma (proje kökünden):  python -m src.extract_resnet
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50
from tqdm import tqdm

import config
from src.dataset import abs_path, load_index
from src.preprocess import get_transform, load_image
from src.utils import l2_normalize


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(device=None):
    """Sınıflandırma katmanı atılmış, eval modunda ResNet50 (ince ayar yok)."""
    device = device or get_device()
    model = resnet50(weights=ResNet50_Weights[config.RESNET_WEIGHTS])
    model.fc = nn.Identity()  # global ortalama havuzlama çıktısı (2048)
    return model.eval().to(device)


@torch.no_grad()
def encode_image(model, pil_image, device=None):
    """Tek bir PIL görselinden (1, 2048) L2-normalize vektör üretir."""
    device = device or next(model.parameters()).device
    x = get_transform()(pil_image.convert("RGB")).unsqueeze(0).to(device)
    return l2_normalize(model(x).cpu().numpy())


class ImageDataset(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.tf = get_transform()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(load_image(abs_path(self.paths[i])))


@torch.no_grad()
def main():
    paths, _, _ = load_index()
    device = get_device()
    print(f"Cihaz: {device}, görsel sayısı: {len(paths)}")
    model = build_model(device)
    loader = DataLoader(ImageDataset(paths), batch_size=config.BATCH_SIZE,
                        shuffle=False, num_workers=config.NUM_WORKERS)
    chunks = []
    for batch in tqdm(loader):
        chunks.append(model(batch.to(device)).cpu().numpy())
    feats = l2_normalize(np.concatenate(chunks))
    np.save(config.FEATURE_DIR / "resnet50.npy", feats)
    print("Kaydedildi:", config.FEATURE_DIR / "resnet50.npy", feats.shape)


if __name__ == "__main__":
    main()
