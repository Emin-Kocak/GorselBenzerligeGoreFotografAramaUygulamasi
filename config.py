"""Proje genelinde ortak ayarlar. Yollar ve sabitler yalnızca buradan okunur."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CALTECH_DIR = DATA_DIR / "caltech101" / "101_ObjectCategories"
FEATURE_DIR = ROOT / "features"
RESULTS_DIR = ROOT / "results"

# Veri seti
EXCLUDED_CLASSES = ["BACKGROUND_Google"]

# Ön işleme (ImageNet normalizasyonu)
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Arama ve değerlendirme
TOP_K = 10
SEED = 42
QUERIES_PER_CLASS = 5

# Yöntemler ve vektör boyutları
METHODS = ("hist", "resnet50")
FEATURE_DIMS = {"hist": 512, "resnet50": 2048}

# ResNet50 ağırlıkları: "IMAGENET1K_V1" (klasik) veya "IMAGENET1K_V2"
RESNET_WEIGHTS = "IMAGENET1K_V1"
BATCH_SIZE = 64
NUM_WORKERS = 0  # Windows'ta sorun çıkarsa 0 bırakın
