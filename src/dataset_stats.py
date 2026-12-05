"""[Kişi 1] Veri seti istatistikleri (sınıf dengesizliği). Çıktı: results/dataset_stats.txt
Çalıştırma (proje kökünden):  python -m src.dataset_stats
"""
import numpy as np

import config
from src.dataset import load_index


def main():
    _, labels, classes = load_index()
    counts = np.bincount(labels, minlength=len(classes))
    order = np.argsort(counts)
    k = config.TOP_K
    lines = [
        f"Toplam görsel: {len(labels)} (background hariç)",
        f"Sınıf sayısı: {len(classes)}",
        f"Sınıf başına görsel: en az {counts.min()}, medyan {int(np.median(counts))}, "
        f"ortalama {counts.mean():.1f}, en çok {counts.max()}",
        f"En az görselli 5 sınıf: " + ", ".join(f"{classes[i]} ({counts[i]})" for i in order[:5]),
        f"En çok görselli 5 sınıf: " + ", ".join(f"{classes[i]} ({counts[i]})" for i in order[::-1][:5]),
        f"{counts.max() / counts.min():.1f} kat dengesizlik (en çok / en az)",
        f"İlgili sonuç sayısı {k}'dan az olan sınıf (n-1 < {k}): {int((counts - 1 < k).sum())}",
        f"En çok görselli 5 sınıfın toplam payı: %{100 * counts[order[::-1][:5]].sum() / counts.sum():.1f}",
    ]
    text = "\n".join(lines)
    print(text)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "dataset_stats.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()