"""Resmî değerlendirme: sorgu kümesi, Precision@K, AP/mAP, sorgu süresi, istatistik.

Protokol (rapordaki Yöntem bölümüyle aynı):
  - Her sınıftan rastgele 5 sorgu (seed=42), background hariç
  - Sorgu görseli sonuçlardan çıkarılır; aynı sınıftan olan sonuç "ilgili" sayılır
  - AP, sorgu hariç tüm koleksiyonun sıralaması üzerinden hesaplanır; mAP = AP ortalaması
  - Sorgu süresi = görseli kodlama + FAISS araması (ilk 10), her sorgu `--repeats` kez çalıştırılıp ortalaması alınır
  - %95 güven aralığı: bootstrap (1000); yöntem farkı: eşleştirilmiş t-testi ve Wilcoxon

Önce vektörler çıkarılmış olmalı:  python -m src.extract_hist  ve  python -m src.extract_resnet
Çalıştırma (proje kökünden):       python -m src.evaluate [--repeats 10]
Çıktılar: results/evaluation_summary.txt, results/per_query_<yontem>.csv, results/per_class_p10.csv
"""
import argparse
import csv
import time

import numpy as np
from PIL import Image
from scipy import stats

import config
from src.dataset import abs_path, load_index
from src.search import get_engine

KS = (1, 5, 10, 20)
METHOD_NAMES = {"hist": "HSV renk histogramı (baseline)", "resnet50": "ResNet50"}


def select_queries(labels, per_class=config.QUERIES_PER_CLASS, seed=config.SEED):
    """Her sınıftan rastgele per_class sorgu indeksi seçer (seed sabit)."""
    rng = np.random.default_rng(seed)
    qs = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        qs.extend(rng.choice(idx, size=min(per_class, len(idx)), replace=False))
    return np.array(sorted(qs))


def precision_at_k(rel, k):
    """rel: sıralı sonuçların ilgili (aynı sınıf) olup olmadığını gösteren bool dizisi."""
    return float(np.mean(rel[:k]))


def average_precision(rel):
    """Tek sorgu için AP: ilgili sonuçların bulunduğu sıralardaki kesinliklerin ortalaması."""
    n_rel = int(rel.sum())
    if n_rel == 0:
        return 0.0
    ranks = np.arange(1, len(rel) + 1)
    precisions = np.cumsum(rel) / ranks
    return float(precisions[rel].sum() / n_rel)


def rank_all(eng, qs):
    """Her sorgu için tüm koleksiyonu sıralar (sorgunun kendisi çıkarılır) ve ilgililik dizisini döndürür."""
    _, ids = eng.index.search(eng.features[qs], len(eng.paths))
    rels = []
    for q, row in zip(qs, ids):
        row = row[row != q]
        rels.append(eng.labels[row] == eng.labels[q])
    return rels


def time_queries(eng, qs, repeats):
    """Sorgu başına ortalama süre (ms): kodlama + FAISS araması. Diskten okuma dahil değil."""
    imgs = [Image.open(abs_path(eng.paths[i])).convert("RGB") for i in qs]
    eng.index.search(eng.encode(imgs[0]), config.TOP_K)  # ısınma (model yükleme)
    out = []
    for img in imgs:
        t = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            eng.index.search(eng.encode(img), config.TOP_K)
            t.append((time.perf_counter() - t0) * 1000)
        out.append(np.mean(t))
    return np.array(out)


def bootstrap_ci(x, n_boot=1000, seed=config.SEED):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def paired_tests(a, b):
    """b - a farkı için Shapiro normallik, eşleştirilmiş t-testi ve Wilcoxon p-değerleri."""
    d = np.asarray(b) - np.asarray(a)
    res = {"shapiro_p": float("nan"), "ttest_p": float("nan"), "wilcoxon_p": float("nan")}
    try:
        res["shapiro_p"] = float(stats.shapiro(d).pvalue)
        res["ttest_p"] = float(stats.ttest_rel(b, a).pvalue)
        res["wilcoxon_p"] = float(stats.wilcoxon(b, a).pvalue)
    except ValueError:
        pass  # tüm farklar sıfırsa testler tanımsız
    return res


def evaluate_method(method, qs, repeats):
    eng = get_engine(method)
    rels = rank_all(eng, qs)
    m = {f"P@{k}": np.array([precision_at_k(r, k) for r in rels]) for k in KS}
    m["AP"] = np.array([average_precision(r) for r in rels])
    m["time_ms"] = time_queries(eng, qs, repeats)
    m["eng"] = eng
    return m


def write_per_query(method, qs, m):
    eng = m["eng"]
    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.RESULTS_DIR / f"per_query_{method}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "class"] + [f"P@{k}" for k in KS] + ["AP", "time_ms"])
        for j, q in enumerate(qs):
            w.writerow([eng.paths[q], eng.classes[eng.labels[q]]]
                       + [f"{m[f'P@{k}'][j]:.4f}" for k in KS]
                       + [f"{m['AP'][j]:.4f}", f"{m['time_ms'][j]:.2f}"])


def write_per_class(methods, qs, results):
    eng = results[methods[0]]["eng"]
    rows = []
    for c in np.unique(eng.labels[qs]):
        mask = eng.labels[qs] == c
        rows.append([eng.classes[c]] + [float(results[me]["P@10"][mask].mean()) for me in methods])
    rows.sort(key=lambda r: r[-1])
    with open(config.RESULTS_DIR / "per_class_p10.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [f"P@10_{me}" for me in methods])
        for r in rows:
            w.writerow([r[0]] + [f"{v:.4f}" for v in r[1:]])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10, help="her sorgunun süre ölçümü için tekrar sayısı")
    ap.add_argument("--methods", nargs="+", default=list(config.METHODS))
    args = ap.parse_args()

    _, labels, classes = load_index()
    qs = select_queries(labels)
    print(f"{len(qs)} sorgu ({len(np.unique(labels[qs]))} sınıf), seed={config.SEED}")

    results = {}
    for me in args.methods:
        print(f"Değerlendiriliyor: {me} ...")
        results[me] = evaluate_method(me, qs, args.repeats)
        write_per_query(me, qs, results[me])

    out = [f"Sorgu sayısı: {len(qs)} (her sınıftan {config.QUERIES_PER_CLASS}, seed={config.SEED})",
           f"Koleksiyon: {len(labels)} görsel, {len(classes)} sınıf",
           f"Süre ölçümü: her sorgu {args.repeats} kez, kodlama + FAISS (K={config.TOP_K})", "",
           "=== Rapor tablosu için değerler ==="]
    for me in args.methods:
        r = results[me]
        out.append(f"{METHOD_NAMES.get(me, me)}: Precision@10 = %{100 * r['P@10'].mean():.1f}, "
                   f"mAP = {r['AP'].mean():.3f}, ortalama sorgu süresi = {r['time_ms'].mean():.1f} ms")
    out += ["", "=== Ayrıntılar (ortalama ± std, %95 bootstrap güven aralığı) ==="]
    for me in args.methods:
        r = results[me]
        out.append(METHOD_NAMES.get(me, me))
        for k in KS:
            x = r[f"P@{k}"]; lo, hi = bootstrap_ci(x)
            out.append(f"  Precision@{k}: {x.mean():.3f} ± {x.std(ddof=1):.3f}  [{lo:.3f}, {hi:.3f}]")
        x = r["AP"]; lo, hi = bootstrap_ci(x)
        out.append(f"  mAP: {x.mean():.3f} ± {x.std(ddof=1):.3f}  [{lo:.3f}, {hi:.3f}]")
        out.append(f"  Sorgu süresi: {r['time_ms'].mean():.1f} ms (medyan {np.median(r['time_ms']):.1f}, "
                   f"en yüksek {r['time_ms'].max():.1f})")
    if "hist" in results and "resnet50" in results:
        out += ["", "=== Yöntem karşılaştırması (ResNet50 - histogram, aynı sorgular) ==="]
        for key, name in (("P@10", "Precision@10"), ("AP", "AP (mAP)")):
            t = paired_tests(results["hist"][key], results["resnet50"][key])
            normal = t["shapiro_p"] > 0.05
            out.append(f"  {name}: fark ortalaması {np.mean(results['resnet50'][key] - results['hist'][key]):+.3f}; "
                       f"Shapiro p={t['shapiro_p']:.3g} ({'normal' if normal else 'normal değil'}); "
                       f"eşleştirilmiş t-testi p={t['ttest_p']:.3g}; Wilcoxon p={t['wilcoxon_p']:.3g}  "
                       f"-> raporda {'t-testi' if normal else 'Wilcoxon'} kullanılır (α=0,05)")
    out += ["", "=== Hedef kontrolü ==="]
    for me in args.methods:
        r = results[me]
        out.append(f"  {METHOD_NAMES.get(me, me)}: Precision@10 >= %70: "
                   f"{'EVET' if r['P@10'].mean() >= 0.70 else 'HAYIR'}; "
                   f"sorgu süresi < 2000 ms: {'EVET' if r['time_ms'].mean() < 2000 else 'HAYIR'}")
    rows = write_per_class(args.methods, qs, results)
    out += ["", f"En düşük 5 sınıf (Precision@10, {args.methods[-1]}): "
            + ", ".join(f"{r[0]} ({r[-1]:.2f})" for r in rows[:5]),
            f"En yüksek 5 sınıf: " + ", ".join(f"{r[0]} ({r[-1]:.2f})" for r in rows[::-1][:5])]

    text = "\n".join(out)
    print("\n" + text)
    (config.RESULTS_DIR / "evaluation_summary.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()