"""Шаг 7. Детальный взгляд на провал по полным 2-минутным данным:
поток PDCSAP и SAP, фоновое небо и смещение центра звезды (центроид).
Если провал виден в фоне или звезда «сдвигается» — это, скорее всего, соседний объект или помеха.
Запуск: python 07_zoom.py TIC [время_провала]
"""
import sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightkurve as lk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

tic = int(sys.argv[1])
if len(sys.argv) > 2: tdip = float(sys.argv[2])
else:
    ev = json.loads(pd.read_csv("classified.csv", index_col="tic").loc[tic, "events"]); tdip = ev[0][0]
lc = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC", sector=14, exptime=120).download(quality_bitmask="default")
w = (lc.time.value > tdip - 1.5) & (lc.time.value < tdip + 1.5)
t = lc.time.value[w]
panels = [("PDCSAP (исправленный поток)", lc.flux.value[w] / np.nanmedian(lc.flux.value[w])),
          ("SAP (сырой поток)", lc.sap_flux.value[w] / np.nanmedian(lc.sap_flux.value[w])),
          ("Фон неба", lc.sap_bkg.value[w]),
          ("Центроид X (пикс)", lc.centroid_col.value[w]),
          ("Центроид Y (пикс)", lc.centroid_row.value[w])]
fig, axs = plt.subplots(len(panels), 1, figsize=(9, 10), sharex=True)
for ax, (name, y) in zip(axs, panels):
    ax.plot(t, y, ".", ms=2, color="k"); ax.axvline(tdip, color="r", alpha=0.3); ax.set_ylabel(name, fontsize=8)
axs[0].set_title(f"TIC {tic}: провал около {tdip:.3f} (сектор 14, данные 2 мин)")
plt.tight_layout(); out = f"zoom_{tic}.png"; plt.savefig(out, dpi=90); print(out)
