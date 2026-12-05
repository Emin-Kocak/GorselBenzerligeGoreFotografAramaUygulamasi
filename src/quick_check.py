import numpy as np
import config
from src.search import get_engine

eng = get_engine("resnet50")
rng = np.random.default_rng(config.SEED)
queries = rng.choice(len(eng.paths), size=500, replace=False)

_, ids = eng.index.search(eng.features[queries], 11)
p10 = []
for q, row in zip(queries, ids):
    row = [j for j in row if j != q][:10]
    p10.append(np.mean(eng.labels[row] == eng.labels[q]))
print("Precision@10 (500 rastgele sorgu):", round(float(np.mean(p10)), 3))