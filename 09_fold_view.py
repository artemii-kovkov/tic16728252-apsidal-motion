"""Свёрнутая по периоду кривая TIC 16728252 по всем секторам — смотрим форму затмений."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, lightkurve as lk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P, T0 = 4.8506288, 1685.259
lcs = lk.search_lightcurve("TIC 16728252", mission="TESS", author="SPOC", exptime=120).download_all(quality_bitmask="default")
fig, axs = plt.subplots(len(lcs) + 1, 1, figsize=(11, 2.3 * (len(lcs) + 1)))
for ax, lc in zip(axs[1:], lcs):
    lc = lc.remove_nans().normalize()
    ph = ((lc.time.value - T0) / P) % 1
    axs[0].plot(ph, lc.flux.value, ".", ms=0.5, alpha=0.3, label=f"S{lc.sector}")
    ax.plot(lc.time.value, lc.flux.value, ".", ms=0.5, color="k"); ax.set_title(f"Сектор {lc.sector}", fontsize=8, loc="left")
    ax.tick_params(labelsize=6)
axs[0].set_title("Свёрнутая кривая (фаза 0 = главное затмение)"); axs[0].legend(markerscale=10, fontsize=7)
plt.tight_layout(); plt.savefig("tic16728252_fold.png", dpi=85); print("ok")
