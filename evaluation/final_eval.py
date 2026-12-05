import platform
import time
from collections import Counter
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image
from scipy import stats

import config
from src.dataset import abs_path, load_index
from src.extract_resnet import build_model
from src.search import get_engine

SEED = 42
BOOTSTRAP_N = 10_000
E2E_SAMPLES = 100


def average_precision(relevance):
    relevance = np.asarray(relevance, dtype=bool)
    relevant_count = int(relevance.sum())
    if relevant_count == 0:
        return 0.0
    ranks = np.arange(1, len(relevance) + 1)
    return float((np.cumsum(relevance) / ranks)[relevance].sum() / relevant_count)


def percentile_bootstrap(values, n_boot=BOOTSTRAP_N, seed=SEED):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[indices].mean(axis=1)
    return float(means.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a, b, n_boot=BOOTSTRAP_N, seed=SEED):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    differences = b - a
    indices = rng.integers(0, len(differences), size=(n_boot, len(differences)))
    means = differences[indices].mean(axis=1)
    return float(differences.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(a, b):
    try:
        return float(stats.wilcoxon(np.asarray(b) - np.asarray(a), zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def rank_all(engine, queries):
    relevance_rows = []
    ids_rows = []
    for query_index in queries:
        _, ids = engine.index.search(engine.features[query_index:query_index + 1], len(engine.paths))
        row = ids[0]
        row = row[row != query_index]
        ids_rows.append(row)
        relevance_rows.append(engine.labels[row] == engine.labels[query_index])
    return relevance_rows, ids_rows


def format_p(value):
    return f"{100 * value:.1f}"


def format_m(value):
    return f"{value:.3f}"


def main():
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths, labels, classes = load_index()

    rng = np.random.default_rng(SEED)
    queries = []
    for class_index in np.unique(labels):
        candidates = np.flatnonzero(labels == class_index)
        queries.extend(rng.choice(candidates, size=min(config.QUERIES_PER_CLASS, len(candidates)), replace=False))
    queries = np.array(sorted(queries), dtype=int)

    engines = {method: get_engine(method) for method in config.METHODS}
    metrics = {}
    all_ids = {}

    per_query_rows = []
    for method, engine in engines.items():
        relevance_rows, ids_rows = rank_all(engine, queries)
        p10 = np.array([float(np.mean(row[:10])) for row in relevance_rows])
        aps = np.array([average_precision(row) for row in relevance_rows])
        metrics[method] = {"p10": p10, "ap": aps}
        all_ids[method] = ids_rows

        for offset, query_index in enumerate(queries):
            per_query_rows.append({
                "sorgu_dosyası": str(engine.paths[query_index]),
                "sınıf": str(engine.classes[engine.labels[query_index]]),
                "yöntem": method,
                "p10": float(p10[offset]),
                "ap": float(aps[offset]),
            })

    pd.DataFrame(per_query_rows).to_csv(config.RESULTS_DIR / "per_query.csv", index=False, encoding="utf-8-sig")

    summary = {}
    for method in config.METHODS:
        p10_mean, p10_lo, p10_hi = percentile_bootstrap(metrics[method]["p10"])
        ap_mean, ap_lo, ap_hi = percentile_bootstrap(metrics[method]["ap"])
        summary[method] = {
            "p10_mean": p10_mean,
            "p10_ci": (p10_lo, p10_hi),
            "ap_mean": ap_mean,
            "ap_ci": (ap_lo, ap_hi),
        }

    p10_diff, p10_diff_lo, p10_diff_hi = paired_bootstrap(metrics["hist"]["p10"], metrics["resnet50"]["p10"])
    ap_diff, ap_diff_lo, ap_diff_hi = paired_bootstrap(metrics["hist"]["ap"], metrics["resnet50"]["ap"])
    p10_wilcoxon = wilcoxon_p(metrics["hist"]["p10"], metrics["resnet50"]["p10"])
    ap_wilcoxon = wilcoxon_p(metrics["hist"]["ap"], metrics["resnet50"]["ap"])

    class_rows = []
    for class_index in np.unique(labels):
        class_mask = labels == class_index
        class_query_mask = np.array([labels[q] == class_index for q in queries])
        class_name = str(classes[class_index])
        class_rows.append({
            "sınıf": class_name,
            "toplam_görsel": int(class_mask.sum()),
            "hist_p10": float(metrics["hist"]["p10"][class_query_mask].mean()),
            "resnet50_p10": float(metrics["resnet50"]["p10"][class_query_mask].mean()),
        })
    per_class = pd.DataFrame(class_rows)
    per_class.to_csv(config.RESULTS_DIR / "per_class.csv", index=False, encoding="utf-8-sig")

    highest_resnet = per_class.nlargest(3, "resnet50_p10")
    lowest_resnet = per_class.nsmallest(3, "resnet50_p10")
    highest_hist = per_class.nlargest(3, "hist_p10")

    error_pairs = {}
    for method in config.METHODS:
        counter = Counter()
        for offset, query_index in enumerate(queries):
            query_class = str(classes[labels[query_index]])
            ids = all_ids[method][offset][:10]
            for result_index in ids:
                result_class = str(classes[labels[result_index]])
                if result_class != query_class:
                    counter[(query_class, result_class)] += 1
        error_pairs[method] = counter

    cpu_brand = "bilinmiyor"
    try:
        import cpuinfo
        cpu_brand = cpuinfo.get_cpu_info().get("brand_raw", "bilinmiyor")
    except Exception:
        cpu_brand = platform.processor() or "bilinmiyor"
    ram_gb = psutil.virtual_memory().total / (1024 ** 3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Bulunmuyor (CPU kullanılıyor)"

    search_times = {}
    for method, engine in engines.items():
        loaded_images = [Image.open(abs_path(engine.paths[i])).convert("RGB") for i in queries]
        engine.index.search(engine.encode(loaded_images[0]), config.TOP_K)
        per_query_times = []
        for image in loaded_images:
            repeats = []
            for _ in range(10):
                t0 = time.perf_counter()
                engine.index.search(engine.encode(image), config.TOP_K)
                repeats.append((time.perf_counter() - t0) * 1000)
            per_query_times.append(float(np.mean(repeats)))
        search_times[method] = np.array(per_query_times)

    end_to_end_times = {}
    for method, engine in engines.items():
        for i in queries[:10]:
            image = Image.open(abs_path(engine.paths[i])).convert("RGB")
            engine.search(image, k=config.TOP_K)
        timing_query_indices = queries[:max(E2E_SAMPLES, len(queries))] if len(queries) >= E2E_SAMPLES else queries
        timings = []
        for i in timing_query_indices:
            t0 = time.perf_counter()
            image = Image.open(abs_path(engine.paths[i])).convert("RGB")
            engine.search(image, k=config.TOP_K)
            timings.append((time.perf_counter() - t0) * 1000)
        end_to_end_times[method] = np.array(timings)

    t0 = time.perf_counter()
    resnet_load_model = build_model(device)
    resnet_load_seconds = time.perf_counter() - t0
    del resnet_load_model

    # Türkçe grafikler
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(2)
    p10_values = [summary["hist"]["p10_mean"] * 100, summary["resnet50"]["p10_mean"] * 100]
    ap_values = [summary["hist"]["ap_mean"], summary["resnet50"]["ap_mean"]]
    p10_err = np.array([[(summary["hist"]["p10_mean"] - summary["hist"]["p10_ci"][0]) * 100,
                         (summary["hist"]["p10_ci"][1] - summary["hist"]["p10_mean"]) * 100],
                        [(summary["resnet50"]["p10_mean"] - summary["resnet50"]["p10_ci"][0]) * 100,
                         (summary["resnet50"]["p10_ci"][1] - summary["resnet50"]["p10_mean"]) * 100]]).T
    ap_err = np.array([[(summary["hist"]["ap_mean"] - summary["hist"]["ap_ci"][0]),
                        (summary["hist"]["ap_ci"][1] - summary["hist"]["ap_mean"])],
                       [(summary["resnet50"]["ap_mean"] - summary["resnet50"]["ap_ci"][0]),
                        (summary["resnet50"]["ap_ci"][1] - summary["resnet50"]["ap_mean"])]]).T
    width = 0.32
    ax.bar(x - width/2, p10_values, width, yerr=p10_err, capsize=5, color="#5b8ff9", label="P@10 (%)")
    ax2 = ax.twinx()
    ax2.bar(x + width/2, ap_values, width, yerr=ap_err, capsize=5, color="#61ddaa", label="mAP")
    ax.set_xticks(x, ["HSV renk histogramı", "ResNet50"])
    ax.set_ylabel("P@10 (%)")
    ax2.set_ylabel("mAP")
    ax.set_ylim(0, 100)
    ax2.set_ylim(0, 1)
    ax.set_title("Yöntem Karşılaştırması (505 sorgu)")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "fig1_yontem_karsilastirma.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    successful = [i for i, q in enumerate(queries) if metrics["resnet50"]["p10"][i] >= 0.9]
    failed = [i for i, q in enumerate(queries) if metrics["resnet50"]["p10"][i] == 0]
    success_offset = successful[0] if successful else int(np.argmax(metrics["resnet50"]["p10"]))
    failed_offset = failed[0] if failed else int(np.argmin(metrics["resnet50"]["p10"]))
    success_query = int(queries[success_offset])
    failed_query = int(queries[failed_offset])

    fig = plt.figure(figsize=(20, 12))
    grid = fig.add_gridspec(2, 21)
    for grid_row, (title, query_index, offset) in enumerate([
        ("Başarılı", success_query, success_offset),
        ("Başarısız", failed_query, failed_offset),
    ]):
        axes = [fig.add_subplot(grid[grid_row, col]) for col in range(21)]
        query_class = str(classes[labels[query_index]])
        axes[0].imshow(Image.open(abs_path(paths[query_index])).convert("RGB"))
        axes[0].set_title(title + " sorgu\n" + query_class)
        axes[0].axis("off")
        for method_offset, method in enumerate(("resnet50", "hist")):
            ids = all_ids[method][offset][:10]
            start = 1 if method_offset == 0 else 11
            method_title = "ResNet50" if method == "resnet50" else "HSV"
            axes[start].annotate(method_title, xy=(-0.15, 1.20), xycoords="axes fraction", ha="left", va="bottom", fontsize=12, fontweight="bold")
            for result_slot, result_index in enumerate(ids):
                ax = axes[start + result_slot]
                ax.imshow(Image.open(abs_path(paths[result_index])).convert("RGB"))
                result_class = str(classes[labels[result_index]])
                correct = labels[result_index] == labels[query_index]
                for spine in ax.spines.values():
                    spine.set_edgecolor("green" if correct else "red")
                    spine.set_linewidth(4)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(result_class[:14])
    fig.suptitle("Örnek Sonuçlar: Sorgu Görseli ve İlk 10 Sonuç", fontsize=16)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "fig2_ornek_sonuclar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    ordered = per_class.sort_values("resnet50_p10")
    fig, ax = plt.subplots(figsize=(15, 9))
    ax.barh(ordered["sınıf"], ordered["resnet50_p10"] * 100, color="#5b8ff9")
    ax.set_xlabel("ResNet50 P@10 (%)")
    ax.set_ylabel("Sınıf")
    ax.set_title("Sınıf Bazlı ResNet50 P@10 Dağılımı")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "fig3_sinif_bazli.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# Final Değerlendirme Sonuçları",
        "",
        "## Deneysel Ayarlar",
        f"- Koleksiyon: {len(labels)} görsel, {len(classes)} sınıf (arıka plan sınıfı hariç).",
        f"- Sorgu sayısı: {len(queries)} (her sınıftan 5; seed={SEED}).",
        "- Sorgunun kendisi çıkarıldı; ilgili sonuçlar sorguyla aynı sınıftan gelen sonuçlar olarak değerlendirildi.",
        "- Sıralama derinliği: AP için sorgu dışındaki tüm koleksiyon; P@10 için ilk 10 sonuç.",
        f"- Kullanılan indeks: {type(engines['resnet50'].index).__name__}, tam (exact) iç çarpım.",
        "",
        "## 1. Ana Sonuçlar",
        "| Yöntem | P@10 (%) | Ham P@10 | mAP | Ham mAP |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in config.METHODS:
        name = "HSV renk histogramı" if method == "hist" else "ResNet50"
        lines.append(f"| {name} | {format_p(summary[method]['p10_mean'])} | {summary[method]['p10_mean']:.6f} | {format_m(summary[method]['ap_mean'])} | {summary[method]['ap_mean']:.6f} |")

    lines += ["", "## 2. Bootstrap Güven Aralıkları", "| Yöntem | P@10 (%) [%95 GA] | Ham P@10 GA | mAP [%95 GA] | Ham mAP GA |", "|---|---:|---:|---:|---:|"]
    for method in config.METHODS:
        name = "HSV renk histogramı" if method == "hist" else "ResNet50"
        p_lo, p_hi = summary[method]["p10_ci"]
        a_lo, a_hi = summary[method]["ap_ci"]
        lines.append(f"| {name} | {format_p(summary[method]['p10_mean'])} [{format_p(p_lo)}, {format_p(p_hi)}] | [{p_lo:.6f}, {p_hi:.6f}] | {format_m(summary[method]['ap_mean'])} [{format_m(a_lo)}, {format_m(a_hi)}] | [{a_lo:.6f}, {a_hi:.6f}] |")

    p10_p_text = f"{p10_wilcoxon:.3g}" if p10_wilcoxon >= 0.001 else "< 0,001"
    ap_p_text = f"{ap_wilcoxon:.3g}" if ap_wilcoxon >= 0.001 else "< 0,001"
    lines += ["", "## 3. Yöntemler Arası Eşleştirilmiş Fark", "| Metrik | Ortalama fark (ResNet50 − HSV) | Ham fark | %95 GA | Wilcoxon p |", "|---|---:|---:|---:|---:|",
              f"| P@10 | {(p10_diff*100):.1f} puan | {p10_diff:.6f} | [{p10_diff_lo:.6f}, {p10_diff_hi:.6f}] | {p10_p_text} (ham: {p10_wilcoxon:.12g}) |",
              f"| AP/mAP | {ap_diff:+.3f} | {ap_diff:.6f} | [{ap_diff_lo:.6f}, {ap_diff_hi:.6f}] | {ap_p_text} (ham: {ap_wilcoxon:.12g}) |"]

    lines += ["", "## 4. Sınıf Bazlı Analiz", "| Sınıf | Görsel sayısı | HSV P@10 (%) | ResNet50 P@10 (%) |", "|---|---:|---:|---:|"]
    for row in per_class.sort_values("sınıf").itertuples(index=False):
        lines.append(f"| {row.sınıf} | {row.toplam_görsel} | {row.hist_p10*100:.1f} | {row.resnet50_p10*100:.1f} |")

    lines += ["", "### ResNet50'ye göre P@10 en yüksek 3 sınıf", "| Sınıf | Görsel sayısı | ResNet50 P@10 (%) | Ham ResNet50 | HSV P@10 (%) | Ham HSV |", "|---|---:|---:|---:|---:|---:|"]
    for row in highest_resnet.itertuples(index=False):
        lines.append(f"| {row.sınıf} | {row.toplam_görsel} | {row.resnet50_p10*100:.1f} | {row.resnet50_p10:.6f} | {row.hist_p10*100:.1f} | {row.hist_p10:.6f} |")

    lines += ["", "### ResNet50'ye göre P@10 en düşük 3 sınıf", "| Sınıf | Görsel sayısı | ResNet50 P@10 (%) | Ham ResNet50 | HSV P@10 (%) | Ham HSV |", "|---|---:|---:|---:|---:|---:|"]
    for row in lowest_resnet.itertuples(index=False):
        lines.append(f"| {row.sınıf} | {row.toplam_görsel} | {row.resnet50_p10*100:.1f} | {row.resnet50_p10:.6f} | {row.hist_p10*100:.1f} | {row.hist_p10:.6f} |")

    lines += ["", "### HSV P@10 en yüksek ilk 3 sınıf", "| Sınıf | Görsel sayısı | HSV P@10 (%) | Ham HSV |", "|---|---:|---:|---:|"]
    for row in highest_hist.itertuples(index=False):
        lines.append(f"| {row.sınıf} | {row.toplam_görsel} | {row.hist_p10*100:.1f} | {row.hist_p10:.6f} |")

    lines += ["", "## 5. Hata Analizi", "### ResNet50: en sık ilk 10 yanlış eşleşme çiftleri", "| Sorgu sınıfı | Yanlış çıkan sınıf | Sıklık |", "|---|---|---:|"]
    for (query_class, wrong_class), count in error_pairs["resnet50"].most_common(10):
        lines.append(f"| {query_class} | {wrong_class} | {count} |")

    lines += ["", "### HSV: en sık ilk 10 yanlış eşleşme çiftleri", "| Sorgu sınıfı | Yanlış çıkan sınıf | Sıklık |", "|---|---|---:|"]
    for (query_class, wrong_class), count in error_pairs["hist"].most_common(10):
        lines.append(f"| {query_class} | {wrong_class} | {count} |")

    lines += ["", "## 6. Süre Ölçümleri", "### Donanım", f"- CPU: {cpu_brand}", f"- GPU: {gpu_name}", f"- PyTorch cihazı: {device}", f"- RAM: {ram_gb:.2f} GB", "", "### a) Yalnız arama süresi", "| Yöntem | Ortalama (ms) | Medyan (ms) |", "|---|---:|---:|"]
    for method in config.METHODS:
        name = "HSV renk histogramı" if method == "hist" else "ResNet50"
        lines.append(f"| {name} | {search_times[method].mean():.3f} | {np.median(search_times[method]):.3f} |")
    lines += ["- Kapsam: 505 sorgu, her sorgu 10 tekrar; özellik çıkarımı + FAISS indeks arama değil, yalnız işlenen sorgu görselinin vektörle encode edilmesi ve FAISS aramasıdır. Görsel diskten okunmadı."]

    lines += ["", "### b) Uygulama içi uçtan uca süre", "| Yöntem | Ortalama (ms) | Medyan (ms) | Örnek sayısı |", "|---|---:|---:|---:|"]
    for method in config.METHODS:
        name = "HSV renk histogramı" if method == "hist" else "ResNet50"
        lines.append(f"| {name} | {end_to_end_times[method].mean():.3f} | {np.median(end_to_end_times[method]):.3f} | {len(end_to_end_times[method])} |")
    lines += ["- Kapsam: diskten görsel yükleme, RGB dönüşümü, ön işleme, özellik çıkarımı, FAISS araması ve sonuç listeleme. İlk 10 çağrı ısınma için atıldı."]

    lines += ["", "### c) ResNet50 model ilk yükleme süresi", f"- {resnet_load_seconds:.3f} sn (yüklendikten sonra hazır model; ağırlıkları indirme önbelleğine bağlı olabilir)."]

    lines += ["", "## 7. Grafik Dosyaları", "- `fig1_yontem_karsilastirma.png`", "- `fig2_ornek_sonuclar.png`", "- `fig3_sinif_bazli.png`", "",
              f"## Örnek sorgular", f"- Başarılı ResNet50 sorgusu: `{paths[success_query]}` (P@10={metrics['resnet50']['p10'][success_offset]*100:.1f}%, AP={metrics['resnet50']['ap'][success_offset]:.3f})", f"- Başarısız ResNet50 sorgusu: `{paths[failed_query]}` (P@10={metrics['resnet50']['p10'][failed_offset]*100:.1f}%, AP={metrics['resnet50']['ap'][failed_offset]:.3f})",
              "", "## Dikkat edilecekler",
              "- Hafta 5 hedefleri: HSV P@10 ≈ %8,3 ve mAP ≈ 0,041; ResNet50 P@10 ≈ %81,1 ve mAP ≈ 0,641.",
              f"- Bu çalışmadaki HSV P@10: {format_p(summary['hist']['p10_mean'])}%; mAP: {format_m(summary['hist']['ap_mean'])}.", 
              f"- Bu çalışmadaki ResNet50 P@10: {format_p(summary['resnet50']['p10_mean'])}%; mAP: {format_m(summary['resnet50']['ap_mean'])}.",
              "- Sorgunun kendisi kodda `row = row[row != query_index]` satırıyla sonuçlardan çıkarıldı.",
              "- AP, sorgu çıkarıldıktan sonra kalan tüm koleksiyon sıralaması üzerinde hesaplandı.",
              "- Arama süresi özellik çıkarımını kapsamaz; uçtan uca süre disk yükleme ve çıkarımı kapsar.",
              "- Bootstrap yineleme sayısı 10.000 ve seed 42; Wilcoxon testindeki sıfır farklar SciPy'nin varsayılan zero_method='wilcox' yöntemiyle işlendi.",
              "- Bu çıkarımda mevcut özellik dosyaları ve mevcut `SearchEngine`/`evaluate.py` sözleşmeleri kullanıldı; yeni ana kod değiştirilmedi."]

    report = "\n".join(lines) + "\n"
    (config.RESULTS_DIR / "final_results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
