"""Шаг 14. Независимая проверка по фотометрии Gaia DR3 (2014–2017).
Время Gaia: BJD − 2455197.5 → BTJD = t − 1802.5.
Форму затмений берём из модели TESS; подбираем только e·cos ω (положение вторичного),
сдвиг эпохи и глубины (другая полоса → другое J). e·sin ω фиксируем (среднее TESS).
Сравниваем с экстраполяцией тренда TESS назад во времени.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import ebmodel as M

g = pd.read_csv("gaia_epoch_16728252.csv")
fit = pd.read_csv("tic16728252_fit.csv")
r1, r2, inc, P = 0.2886, 0.0848, 78.21, 4.852403
T0_tess = 1685.259 + np.median([0])  # ориентир: главное затмение сектора 14
tim = pd.read_csv("tic16728252_timing.csv")
pS14 = tim[(tim.sector == 14) & (tim.kind == "primary")].t.values
pr = tim[tim.kind == "primary"]; n = np.round((pr.t - pS14[0]) / 4.8522888)
P, T0 = np.polyfit(n, pr.t, 1)          # эфемерида главных затмений TESS 2019–2024
print(f"Эфемерида главных: P = {P:.7f}, T0 = {T0:.5f}; разброс O−C = {np.std(pr.t - (T0 + n * P)) * 1440:.1f} мин")
DT_ERR = 10 / 1440                       # допуск на экстраполяцию главного назад на ~3 года: 10 мин

bands = {}
for b, tcol, fcol, ecol, rej in [("G", "g_transit_time", "g_transit_flux", "g_transit_flux_error", "variability_flag_g_reject"),
                                 ("BP", "bp_obs_time", "bp_flux", "bp_flux_error", "variability_flag_bp_reject"),
                                 ("RP", "rp_obs_time", "rp_flux", "rp_flux_error", "variability_flag_rp_reject")]:
    d = g[np.isfinite(g[tcol]) & np.isfinite(g[fcol]) & (~g[rej].astype(bool))]
    t = d[tcol].values - 1802.5
    f = d[fcol].values; e = d[ecol].values
    bands[b] = (t, f / np.median(f), e / np.median(f))
    ph = ((t - T0) / P) % 1
    print(f"{b}: {len(t)} точек, {t.min() + 2457000 - 2451544.5 + 0:.0f}… годы {2000 + (t.min() + 2457000 - 2451544.5) / 365.25:.2f}–{2000 + (t.max() + 2457000 - 2451544.5) / 365.25:.2f}")
    print("   фазы в главном (|φ|<0.06):", np.round(ph[(ph < 0.06) | (ph > 0.94)], 3))
    print("   фазы около вторичного (0.36–0.48):", np.round(np.sort(ph[(ph > 0.36) & (ph < 0.48)]), 3))

# подгонка: общие ecosw, dT; для каждой полосы свой J и нормировка
esw = fit.esinw.mean()
t_mid = np.median(bands["RP"][0]); yr_gaia = 2000 + (t_mid + 2457000 - 2451544.5) / 365.25
def resid(p):
    ecw, dT = p[0], p[1]; out = []
    for k, b in enumerate(bands):
        t, f, e = bands[b]; J, norm = p[2 + 2 * k], p[3 + 2 * k]
        out.append((f - norm * M.lightcurve(t, P, T0 + dT, r1, r2, inc, J, ecw, esw)) / e)
    out.append(np.array([dT / DT_ERR * 30]))   # сильная привязка момента главного к эфемериде TESS
    return np.concatenate(out)
best = None
for ecw0 in np.linspace(-0.16, -0.08, 9):          # несколько стартов — избегаем ложного минимума
    p0 = [ecw0, 0.0] + [0.53, 1.0] * 3
    r = least_squares(resid, p0, bounds=([-0.3, -0.3] + [0.05, 0.8] * 3, [0.1, 0.3] + [3, 1.2] * 3))
    if best is None or r.cost < best.cost: best = r
chi2r = 2 * best.cost / (len(best.fun) - len(best.x))
cov = np.linalg.pinv(best.jac.T @ best.jac) * max(chi2r, 1)
ecw, ecw_err = best.x[0], np.sqrt(cov[0, 0])
# профиль χ² по ecosw для честной ошибки
grid = np.linspace(-0.2, -0.05, 151); prof = []
for v in grid:
    def r_(q): return resid(np.r_[v, q])
    rr = least_squares(r_, best.x[1:], bounds=([-0.3] + [0.05, 0.8] * 3, [0.3] + [3, 1.2] * 3)); prof.append(2 * rr.cost)
prof = np.array(prof) / max(chi2r, 1); prof -= prof.min()
inside = grid[prof < 1]
print(f"\nGaia ({yr_gaia:.2f}): e cos ω = {ecw:.4f}  (Δχ²<1: {inside.min():.4f} … {inside.max():.4f}),  χ²r={chi2r:.2f}")
c = np.polyfit(fit.year, fit.ecosw, 1)
pred = np.polyval(c, yr_gaia)
print(f"Предсказание по тренду TESS на {yr_gaia:.2f}: e cos ω = {pred:.4f}")
print(f"Значение TESS 2019.6: {fit.ecosw.iloc[0]:.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(grid, prof, "k-"); ax[0].axvline(pred, color="r", ls="--", label="тренд TESS")
ax[0].axvline(fit.ecosw.iloc[0], color="b", ls=":", label="TESS 2019")
ax[0].set_ylim(0, 10); ax[0].set_xlabel("e cos ω"); ax[0].set_ylabel("Δχ²"); ax[0].legend(fontsize=7)
ax[0].set_title(f"Gaia {yr_gaia:.1f}")
ax[1].errorbar(fit.year, fit.ecosw, fit.ecosw_err, fmt="ko", label="TESS")
ax[1].errorbar([yr_gaia], [ecw], [[ecw - inside.min()], [inside.max() - ecw]], fmt="rs", label="Gaia")
x = np.linspace(2014, 2025, 10); ax[1].plot(x, np.polyval(c, x), "k--", lw=0.8)
ax[1].set_xlabel("год"); ax[1].set_ylabel("e cos ω"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig("tic16728252_gaia.png", dpi=100); print("tic16728252_gaia.png")

