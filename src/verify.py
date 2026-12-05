"""[Kişi 1] Arama motoru doğrulaması. Sonuçlar results/verify_<yontem>.txt dosyasına yazılır.

Kontroller:
  1. Vektörler L2-normalize mi?
  2. FAISS (IndexFlatIP) sonuçları NumPy ile brute-force hesaplananla aynı mı?
  3. Çevrimiçi yol (görseli tek tek kodlama) çevrimdışı vektörle tutarlı mı?
  4. Tek sorgunun süresi (kodlama + arama) hedefin (2 sn) altında mı?

Çalıştırma (proje kökünden):  python -m src.verify [resnet50|hist]
"""
import sys
import time

import numpy as np
from PIL import Image

import config
from src.dataset import abs_path
from src.search import get_engine

TIME_TARGET_MS = 2000


def check_norms(eng):
    return float(np.abs(np.linalg.norm(eng.features, axis=1) - 1).max())


def check_faiss_vs_numpy(eng, n_queries=500, k=10):
    rng = np.random.default_rng(config.SEED)
    qs = rng.choice(len(eng.paths), size=min(n_queries, len(eng.paths)), replace=False)
    f_scores, f_ids = eng.index.search(eng.features[qs], k)
    sims = eng.features[qs] @ eng.features.T
    n_ids = np.argsort(-sims, axis=1)[:, :k]
    n_scores = np.take_along_axis(sims, n_ids, axis=1)
    same_order = np.mean([(a == b).all() for a, b in zip(f_ids, n_ids)])
    same_set = np.mean([set(a) == set(b) for a, b in zip(f_ids, n_ids)])
    return {
        "n_queries": len(qs),
        "max_score_diff": float(np.abs(f_scores - n_scores).max()),
        "same_order": float(same_order),
        "same_set": float(same_set),
    }


def check_online_offline(eng, n=20):
    """Tek tek kodlanan vektör, kaydedilmiş vektörle ne kadar örtüşüyor? Kendini 1. sırada buluyor mu?"""
    rng = np.random.default_rng(config.SEED)
    idx = rng.choice(len(eng.paths), size=n, replace=False)
    cos, top1 = [], 0
    for i in idx:
        img = Image.open(abs_path(eng.paths[i])).convert("RGB")
        v = eng.encode(img)
        cos.append(float(v[0] @ eng.features[i]))
        top1 += eng.search(img, k=1)[0][0] == str(eng.paths[i])
    return {"n": n, "min_cos": min(cos), "mean_cos": float(np.mean(cos)), "top1_self": top1 / n}


def measure_time(eng, n=30, k=config.TOP_K):
    rng = np.random.default_rng(config.SEED + 1)
    idx = rng.choice(len(eng.paths), size=n, replace=False)
    eng.encode(Image.open(abs_path(eng.paths[idx[0]])))  # ısınma (model yükleme burada olur)
    enc, srch = [], []
    for i in idx:
        img = Image.open(abs_path(eng.paths[i])).convert("RGB")
        t0 = time.perf_counter()
        q = eng.encode(img)
        t1 = time.perf_counter()
        eng.index.search(q, k)
        t2 = time.perf_counter()
        enc.append((t1 - t0) * 1000)
        srch.append((t2 - t1) * 1000)
    total = np.array(enc) + np.array(srch)
    return {
        "n": n,
        "encode_median_ms": float(np.median(enc)),
        "search_median_ms": float(np.median(srch)),
        "total_median_ms": float(np.median(total)),
        "total_p95_ms": float(np.percentile(total, 95)),
    }


def main():
    method = sys.argv[1] if len(sys.argv) > 1 else "resnet50"
    eng = get_engine(method)
    out = [f"Yöntem: {method}",
           f"Koleksiyon: {len(eng.paths)} görsel, {eng.features.shape[1]} boyut", ""]

    nd = check_norms(eng)
    out.append(f"[1] L2 norm sapması (en büyük): {nd:.2e}  -> {'GEÇTİ' if nd < 1e-4 else 'KALDI'}")

    r = check_faiss_vs_numpy(eng)
    ok = r["max_score_diff"] < 1e-4
    out.append(f"[2] FAISS vs NumPy ({r['n_queries']} sorgu): en büyük skor farkı {r['max_score_diff']:.2e}, "
               f"aynı sıra %{100 * r['same_order']:.1f}, aynı küme %{100 * r['same_set']:.1f}  "
               f"-> {'GEÇTİ' if ok else 'KALDI'}")
    out.append("    (Sıra farkı yalnızca eşit skorlu - örn. aynı görselin kopyaları - sonuçlarda beklenir.)")

    c = check_online_offline(eng)
    ok = c["min_cos"] > 0.999
    out.append(f"[3] Çevrimiçi/çevrimdışı vektör tutarlılığı ({c['n']} görsel): en düşük kosinüs {c['min_cos']:.5f}, "
               f"ortalama {c['mean_cos']:.5f}, kendini 1. bulma %{100 * c['top1_self']:.0f}  "
               f"-> {'GEÇTİ' if ok else 'KALDI'}")

    t = measure_time(eng)
    ok = t["total_p95_ms"] < TIME_TARGET_MS
    out.append(f"[4] Sorgu süresi ({t['n']} sorgu): kodlama {t['encode_median_ms']:.0f} ms, "
               f"arama {t['search_median_ms']:.1f} ms, toplam medyan {t['total_median_ms']:.0f} ms, "
               f"p95 {t['total_p95_ms']:.0f} ms  -> {'GEÇTİ (<2 sn)' if ok else 'KALDI (>2 sn)'}")

    text = "\n".join(out)
    print(text)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / f"verify_{method}.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()