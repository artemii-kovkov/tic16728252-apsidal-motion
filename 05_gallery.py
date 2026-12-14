"""Шаг 5. Галерея кандидатов с отмеченными провалами (для проверки глазами)."""
import json, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("classified.csv", index_col="tic")
classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["aperiodic", "periodic_varying"]
sel = df[df.cls.isin(classes)]
out = sys.argv[2] if len(sys.argv) > 2 else "gallery_candidates.png"
fig, axs = plt.subplots(len(sel), 1, figsize=(11, 1.8 * len(sel)), squeeze=False)
for ax, (tic, r) in zip(axs[:, 0], sel.iterrows()):
    d = np.load(f"data_s14/{tic}.npz")
    ax.plot(d["t"], d["f"], ".", ms=1.5, color="k")
    for tt, dep in json.loads(r.events):
        ax.axvline(tt, color="r", alpha=0.35, lw=0.8)
    ax.set_title(f"TIC {tic}  {r.cls}  событий={r.n_events}  макс.глубина={r.max_depth*100:.2f}%  T={r.tmag:.1f}",
                 fontsize=8, loc="left")
    ax.tick_params(labelsize=6)
plt.tight_layout(); plt.savefig(out, dpi=85)
print(out)
