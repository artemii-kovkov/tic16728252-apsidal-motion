"""Проверка метода: находим известную планету Pi Mensae c (TESS, период ~6.27 сут)."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import lightkurve as lk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET = "Pi Mensae"
lc = lk.search_lightcurve(TARGET, mission="TESS", author="SPOC", exptime=120, sector=1).download()
lc = lc.remove_nans().normalize().remove_outliers(sigma_upper=4)
flat = lc.flatten(window_length=901)

periods = np.linspace(1, 15, 20000)
bls = flat.to_periodogram(method="bls", period=periods, duration=[0.05, 0.08, 0.12, 0.16])
P = bls.period_at_max_power.value
t0 = bls.transit_time_at_max_power.value
depth = bls.depth_at_max_power.value
print(f"Найденный период: {P:.3f} сут (известный: 6.268)")
print(f"Глубина транзита: {depth*1e6:.0f} ppm")

fig, ax = plt.subplots(3, 1, figsize=(10, 11))
lc.scatter(ax=ax[0], s=1); ax[0].set_title(f"{TARGET}: исходная кривая блеска (TESS, сектор 1)")
bls.plot(ax=ax[1]); ax[1].set_title("Поиск периодичности (BLS)")
flat.fold(period=P, epoch_time=t0).scatter(ax=ax[2], s=1, alpha=0.4)
ax[2].set_xlim(-0.5, 0.5); ax[2].set_title(f"Свёрнутая кривая: транзит планеты, P = {P:.3f} сут")
plt.tight_layout(); plt.savefig("01_pi_men_result.png", dpi=110)
print("График сохранён: 01_pi_men_result.png")
