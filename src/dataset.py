"""Caltech-101 indirme ve indeks dosyalarının oluşturulması.

Çıktılar (features/ altında): paths.npy, labels.npy, classes.npy
Tüm özellik dosyalarında i. satır, paths.npy'deki i. görsele aittir.
Çalıştırma (proje kökünden):  python -m src.dataset
"""
import numpy as np

import config


def download():
    from torchvision.datasets import Caltech101
    config.DATA_DIR.mkdir(exist_ok=True)
    Caltech101(root=str(config.DATA_DIR), target_type="category", download=True)


def build_index():
    classes = sorted(
        d.name for d in config.CALTECH_DIR.iterdir()
        if d.is_dir() and d.name not in config.EXCLUDED_CLASSES
    )
    paths, labels = [], []
    for ci, cname in enumerate(classes):
        for f in sorted((config.CALTECH_DIR / cname).glob("*.jpg")):
            paths.append(f.relative_to(config.DATA_DIR).as_posix())
            labels.append(ci)
    return np.array(paths), np.array(labels, dtype="int64"), np.array(classes)


def save_index():
    paths, labels, classes = build_index()
    config.FEATURE_DIR.mkdir(exist_ok=True)
    np.save(config.FEATURE_DIR / "paths.npy", paths)
    np.save(config.FEATURE_DIR / "labels.npy", labels)
    np.save(config.FEATURE_DIR / "classes.npy", classes)
    return paths, labels, classes


def load_index():
    """(paths, labels, classes) döndürür. paths, data/ klasörüne göre göreli yollardır."""
    d = config.FEATURE_DIR
    for name in ("paths.npy", "labels.npy", "classes.npy"):
        if not (d / name).exists():
            raise FileNotFoundError(f"{d / name} yok. Önce çalıştırın: python -m src.dataset")
    return np.load(d / "paths.npy"), np.load(d / "labels.npy"), np.load(d / "classes.npy")


def abs_path(rel_path):
    return config.DATA_DIR / str(rel_path)


if __name__ == "__main__":
    if not config.CALTECH_DIR.exists():
        print("Caltech-101 indiriliyor...")
        try:
            download()
        except Exception as e:  # torchvision indirmesi bazen başarısız olur
            raise SystemExit(
                f"İndirme başarısız: {e}\n"
                "Elle indirip şu klasöre açın: data/caltech101/101_ObjectCategories/"
            )
    paths, labels, classes = save_index()
    print(f"{len(paths)} görsel, {len(classes)} sınıf (background hariç) indekslendi.")
