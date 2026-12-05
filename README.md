# Görsel Benzerliğe Göre Fotoğraf Arama Uygulaması

Bir sorgu fotoğrafına en çok benzeyen fotoğrafları Caltech-101 içinden bulur.
Yöntemler: HSV renk histogramı (baseline) ve ResNet50 (derin özellik). Arama: FAISS + kosinüs benzerliği.

## Klasör yapısı

    config.py            ortak ayarlar (yollar, sabitler)
    src/
      dataset.py         veri seti indirme + indeks (paths/labels/classes)     [Kişi 1]
      preprocess.py      ön işleme (RGB, 224x224, normalizasyon)               [Kişi 1]
      extract_resnet.py  ResNet50 özellik çıkarımı                             [Kişi 1]
      search.py          FAISS arama (ortak sözleşme)                          [Kişi 1]
      extract_hist.py    HSV renk histogramı                                   [Kişi 3]
      evaluate.py        sorgu kümesi, Precision@K, mAP, istatistik            [Kişi 3]
    app/server.py        tanıtım sitesi (Starlette) + app/static/index.html    [Kişi 2]
    app/demo.py          sitenin arama/karşılaştırma mantığı
    data/                veri seti (Git'e eklenmez)
    features/            .npy vektörleri (Git'e eklenmez)
    results/             grafikler ve ölçüm çıktıları
    docs/                rapor ve notlar

## Kurulum

    python -m venv .venv
    .venv\Scripts\activate        # Linux/Mac: source .venv/bin/activate
    pip install -r requirements.txt

## Çalıştırma sırası (hep proje kökünden, -m ile)

    python -m src.dataset          # veri setini indirir, features/paths.npy vb. üretir
    python -m src.extract_hist     # features/hist.npy
    python -m src.extract_resnet   # features/resnet50.npy
    python -m src.search resim.jpg resnet50
    python -m app.server           # tanıtım sitesi -> http://localhost:8000

## Ortak sözleşme (herkes buna uyar)

- `search(gorsel, method="resnet50", k=10)` -> `[(goreli_dosya_yolu, skor), ...]`
  - gorsel: PIL.Image veya yol; method: "hist" veya "resnet50"; skor yüksek = daha benzer
  - Dönen yollar `data/` klasörüne görelidir: gerçek yol = `config.DATA_DIR / yol`
- Vektör dosyaları `features/` altında: `hist.npy` (N, 512), `resnet50.npy` (N, 2048),
  hepsi float32 ve L2-normalize.
- `paths.npy`, `labels.npy`, `classes.npy`: tüm dosyalarda i. satır aynı görsele aittir.
  Sıra asla değiştirilmez. Background sınıfı hariç tutulur.
- Değerlendirmede koleksiyon içi sorgular için `get_engine(m).search_by_index(i, k)` kullanılır
  (sorgu sonuçlardan otomatik çıkarılır).

## Git kuralları

- Herkes kendi dosyalarında çalışır; ortak dosyaları (`config.py`, README) değiştirmeden önce haber verir.
- Her kişi kendi dalında çalışır (`git checkout -b burhan`), bitince `main`'e birleştirir.
- `data/` ve `features/*.npy` Git'e eklenmez; her kişi komutları kendi bilgisayarında çalıştırır.
