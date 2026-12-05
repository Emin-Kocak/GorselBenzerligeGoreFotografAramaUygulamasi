"""Tanıtım arayüzlerinin (Streamlit ve özel site) ortak mantığı: örnekler ve iki yöntemin karşılaştırması."""
import time

from PIL import Image

import config
from src.search import get_engine

# Renk yönteminin yanılıp ResNet50'nin 10/10 bulduğu koleksiyon fotoğrafları (göreli yol, gösterilen ad)
EXAMPLES = [
    ("caltech101/101_ObjectCategories/dalmatian/image_0001.jpg", "Dalmaçyalı"),
    ("caltech101/101_ObjectCategories/panda/image_0001.jpg", "Panda"),
    ("caltech101/101_ObjectCategories/sunflower/image_0001.jpg", "Ayçiçeği"),
    ("caltech101/101_ObjectCategories/cellphone/image_0001.jpg", "Cep telefonu"),
    ("caltech101/101_ObjectCategories/pizza/image_0001.jpg", "Pizza"),
    ("caltech101/101_ObjectCategories/airplanes/image_0003.jpg", "Uçak"),
]
METHODS = (
    ("hist", "Renk yöntemi", "Yalnızca renklerin dağılımına bakar."),
    ("resnet50", "Yapay zekâ (ResNet50)", "Fotoğraftaki şekli ve nesneyi tanır."),
)


def load_engines():
    """İki motoru yükler ve birer kez çalıştırır; ilk arama da hızlı olsun."""
    engines = {m: get_engine(m) for m, _, _ in METHODS}
    warm = Image.new("RGB", (config.IMG_SIZE, config.IMG_SIZE))
    for eng in engines.values():
        eng.encode(warm)
    return engines


def _index_of(engine, rel_path):
    return int((engine.paths == rel_path).nonzero()[0][0])


def compare(engines, image=None, example=None, k=config.TOP_K):
    """Aynı sorguyu iki yöntemle arar.

    image: PIL görseli (yüklenen fotoğraf) ya da example: EXAMPLES indeksi.
    Dönen: [{"key", "name", "desc", "ms", "hits", "results": [{"path", "cls", "ok"}]}]
    Örnekte gerçek kategori bilindiği için ok/hits dolu; yüklenen fotoğrafta None.
    """
    if (image is None) == (example is None):
        raise ValueError("image ya da example'dan yalnızca biri verilmeli")
    q_idx = q_label = None
    if example is not None:
        q_idx = _index_of(engines["resnet50"], EXAMPLES[example][0])
        q_label = engines["resnet50"].labels[q_idx]

    out = []
    for key, name, desc in METHODS:
        eng = engines[key]
        t0 = time.perf_counter()
        found = eng.search_by_index(q_idx, k) if q_idx is not None else eng.search(image, k)
        ms = (time.perf_counter() - t0) * 1000
        rows = []
        for path, _ in found:
            lab = eng.labels[_index_of(eng, path)]
            rows.append({"path": path, "cls": str(eng.classes[lab]),
                         "ok": None if q_label is None else bool(lab == q_label)})
        hits = None if q_label is None else sum(r["ok"] for r in rows)
        # Örnekte vektör hazır; süre gerçek aramayı yansıtmaz, gösterilmez
        out.append({"key": key, "name": name, "desc": desc, "ms": None if q_idx is not None else round(ms),
                    "hits": hits, "results": rows})
    return out
