"""[Kişi 1] FAISS ile benzerlik araması. Projenin ortak arama sözleşmesi burasıdır.

    from src.search import search
    sonuc = search(gorsel, method="resnet50", k=10)
    # -> [(goreli_dosya_yolu, benzerlik_skoru), ...]  (skor yüksek = daha benzer)

gorsel: PIL.Image veya dosya yolu. Dönen yollar data/ klasörüne görelidir (config.DATA_DIR).
Hızlı test (proje kökünden):  python -m src.search resim.jpg resnet50
"""
import sys
from pathlib import Path

import faiss
import numpy as np
from PIL import Image

import config
from src.dataset import load_index


class SearchEngine:
    def __init__(self, method="resnet50"):
        if method not in config.METHODS:
            raise ValueError(f"Bilinmeyen yöntem: {method}. Seçenekler: {config.METHODS}")
        self.method = method
        feat_path = config.FEATURE_DIR / f"{method}.npy"
        if not feat_path.exists():
            raise FileNotFoundError(
                f"{feat_path} yok. Önce çalıştırın: python -m src.dataset ve "
                f"python -m src.extract_{'resnet' if method == 'resnet50' else 'hist'}"
            )
        self.features = np.load(feat_path).astype("float32")
        self.paths, self.labels, self.classes = load_index()
        if len(self.features) != len(self.paths):
            raise ValueError("Özellik sayısı ile görsel sayısı uyuşmuyor; vektörleri yeniden çıkarın.")
        self.index = faiss.IndexFlatIP(self.features.shape[1])  # tam (exact) iç çarpım
        self.index.add(self.features)
        self._model = None

    def encode(self, image):
        if isinstance(image, (str, Path)):
            image = Image.open(image)
        image = image.convert("RGB")
        if self.method == "resnet50":
            from src.extract_resnet import build_model, encode_image
            if self._model is None:
                self._model = build_model()
            return encode_image(self._model, image)
        from src import extract_hist
        return extract_hist.encode_image(image)

    def _format(self, scores, ids):
        return [(str(self.paths[j]), float(s)) for s, j in zip(scores, ids) if j >= 0]

    def search(self, image, k=config.TOP_K):
        """Yüklenen/harici bir sorgu görseli için en benzer k sonuç."""
        scores, ids = self.index.search(self.encode(image), k)
        return self._format(scores[0], ids[0])

    def search_by_index(self, i, k=config.TOP_K):
        """Koleksiyondaki i. görsel sorgu iken en benzer k sonuç (kendisi hariç).
        Değerlendirme için kullanılır; vektörü yeniden hesaplamaz."""
        scores, ids = self.index.search(self.features[i:i + 1], k + 1)
        pairs = [(s, j) for s, j in zip(scores[0], ids[0]) if j != i][:k]
        return self._format([s for s, _ in pairs], [j for _, j in pairs])


_ENGINES = {}


def get_engine(method="resnet50"):
    if method not in _ENGINES:
        _ENGINES[method] = SearchEngine(method)
    return _ENGINES[method]


def search(query_image, method="resnet50", k=config.TOP_K):
    return get_engine(method).search(query_image, k)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Kullanım: python -m src.search <gorsel_yolu> [hist|resnet50]")
    m = sys.argv[2] if len(sys.argv) > 2 else "resnet50"
    for path, score in search(sys.argv[1], m):
        print(f"{score:.4f}  {path}")
