"""[Kişi 3] HSV renk histogramı (baseline). Başlangıç iskeleti; Kişi 3 geliştirir.

Çıktı: features/hist.npy  (N, 512), float32, L2-normalize
Çalıştırma (proje kökünden):  python -m src.extract_hist
"""
import cv2
import numpy as np
from tqdm import tqdm

import config
from src.dataset import abs_path, load_index
from src.preprocess import load_image
from src.utils import l2_normalize


def compute_histogram(pil_image):
    img = pil_image.convert("RGB").resize((config.IMG_SIZE, config.IMG_SIZE))
    hsv = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    return hist.flatten().astype("float32")  # 512 boyut


def encode_image(pil_image):
    """Tek görselden (1, 512) L2-normalize vektör. search.py bunu kullanır."""
    return l2_normalize(compute_histogram(pil_image)[None, :])


def main():
    paths, _, _ = load_index()
    feats = np.stack([compute_histogram(load_image(abs_path(p))) for p in tqdm(paths)])
    feats = l2_normalize(feats)
    np.save(config.FEATURE_DIR / "hist.npy", feats)
    print("Kaydedildi:", config.FEATURE_DIR / "hist.npy", feats.shape)


if __name__ == "__main__":
    main()
