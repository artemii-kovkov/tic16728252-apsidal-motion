"""Шаг 3. Ищем самые необычные звёзды.
Два независимых подхода:
 1) ИИ (Isolation Forest) — без подсказок ищет звёзды, непохожие на остальные;
 2) правило «как у звезды Бояджиан» — глубокие НЕпериодичные провалы.
Результат: anomalies.csv и галерея графиков top_anomalies.png
"""
import os, json, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

OUT = "data_s14"
rows = []
for fn in os.listdir(OUT):
    if fn.endswith(".npz"):
        rows.append(json.loads(str(np.load(f"{OUT}/{fn}")["feat"])))
df = pd.DataFrame(rows).set_index("tic")
print("Звёзд в анализе:", len(df))

cols = ["mad", "skew", "kurt", "depth", "height", "depth_sig", "frac_below",
        "n_dips", "max_dip_len", "ls_power", "vonneumann"]
X = df[cols].copy()
for c in ["mad", "depth", "height", "depth_sig", "max_dip_len", "n_dips"]:
    X[c] = np.log10(np.abs(X[c]) + 1e-6)
X = RobustScaler().fit_transform(X.fillna(0))
iso = IsolationForest(n_estimators=500, contamination="auto", random_state=0).fit(X)
df["ai_score"] = -iso.score_samples(X)

# «Бояджиан-подобность»: провалы глубокие, вниз сильнее чем вверх, и не строго периодические
df["dip_asym"] = df["depth"] / (df["height"] + 1e-9)
df["boyajian_like"] = ((df["depth_sig"] > 8) & (df["dip_asym"] > 2) & (df["ls_power"] < 0.3)).astype(int)

df = df.sort_values("ai_score", ascending=False)
df.to_csv("anomalies.csv")
print("\nТоп-20 по оценке ИИ:")
print(df[["ai_score", "depth", "n_dips", "max_dip_len", "ls_period", "ls_power", "boyajian_like", "tmag"]]
      .head(20).round(4).to_string())
print("\nКандидатов «как Бояджиан»:", df["boyajian_like"].sum())
print(df[df.boyajian_like == 1][["ai_score", "depth", "n_dips", "max_dip_len", "tmag"]].round(4).to_string())

top = list(df.head(16).index)
extra = [t for t in df[df.boyajian_like == 1].index if t not in top][:8]
show = top + extra
fig, axs = plt.subplots(len(show), 1, figsize=(11, 1.7 * len(show)))
for ax, tic in zip(axs, show):
    d = np.load(f"{OUT}/{tic}.npz")
    r = df.loc[tic]
    ax.plot(d["t"], d["f"], ".", ms=1.5, color="k")
    tag = " [как Бояджиан]" if r.boyajian_like else ""
    ax.set_title(f"TIC {tic}  ИИ={r.ai_score:.2f}  глубина={r.depth*100:.2f}%  T={r.tmag:.1f}{tag}", fontsize=8, loc="left")
    ax.tick_params(labelsize=6)
plt.tight_layout(); plt.savefig("top_anomalies.png", dpi=90)
print("\nГалерея: top_anomalies.png")
