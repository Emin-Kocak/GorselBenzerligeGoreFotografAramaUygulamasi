import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Satır bazında L2 normalizasyon. Girdi (N, D), çıktı (N, D) float32."""
    x = np.asarray(x, dtype="float32")
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)
