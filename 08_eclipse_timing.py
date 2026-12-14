"""Шаг 8. Точные моменты затмений TIC 16728252 (диаграмма O−C, «наблюдение минус расчёт»).
Если пара звёзд одна, затмения идут как часы: O−C — прямая линия.
Третье тело, вращаясь вокруг пары, заставляет затмения то опаздывать, то спешить (волна на O−C).
Вытянутая орбита с поворотом (апсидальное движение) — первичные и вторичные сдвигаются в ПРОТИВОФАЗЕ.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, lightkurve as lk, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

TIC = 16728252
P0, T0 = 4.8506288, 1685.259      # из каталога TESS EB и нашего первого замера
HW = 0.40                           # полуширина окна вокруг затмения, сутки (затмения ~0.4 сут)

lcs = lk.search_lightcurve(f"TIC {TIC}", mission="TESS", author="SPOC", exptime=120).download_all(quality_bitmask="default")
T, F, S = [], [], []
for lc in lcs:
    lc = lc.remove_nans().normalize()
    T.append(lc.time.value); F.append(lc.flux.value); S.append(np.full(len(lc), lc.sector))
t, f, sec = map(np.concatenate, (T, F, S))
print("Секторы:", sorted(set(sec)), " точек:", len(t))

def phase(x, P, t0): return ((x - t0) / P + 0.5) % 1 - 0.5

# 0) грубые минимумы: самая глубокая точка (сглаженная) около каждого ожидаемого затмения
def smooth_min(tc, hw):
    w = np.abs(t - tc) < hw
    if w.sum() < 100: return None
    tt, ff = t[w], f[w]
    sm = np.convolve(ff, np.ones(15) / 15, mode="same")
    k = np.argmin(sm[7:-7]) + 7
    if abs(tt[k] - tc) > hw - 0.3: return None     # минимум у края окна — затмение не попало
    return tt[k], 1 - sm[k]

def rough_ephem(P, T, ph0, hw, n_iter=3):
    for _ in range(n_iter):
        ep, tm = [], []
        for n in range(int((t.min() - T) / P) - 1, int((t.max() - T) / P) + 2):
            r = smooth_min(T + (n + ph0) * P, hw)
            if r: ep.append(n); tm.append(r[0])
        P, T = np.polyfit(ep, tm, 1); T -= ph0 * P
        hw = max(0.5, hw * 0.6)
    return P, T

P0, T0 = rough_ephem(P0, T0, 0.0, 1.2)
print(f"Грубо уточнённый период: {P0:.7f}")
# фаза вторичного: первое приближение 0.4377 (из сектора 14), уточняем по всем данным
sec_phase = 0.4377
for _ in range(2):
    ph_list = []
    for n in range(int((t.min() - T0) / P0) - 1, int((t.max() - T0) / P0) + 2):
        r = smooth_min(T0 + (n + sec_phase) * P0, 0.8)
        if r: ph_list.append(((r[0] - T0) / P0) % 1)
    sec_phase = np.median(ph_list)
print(f"Средняя фаза вторичного затмения: {sec_phase:.4f}")

def local_norm(tt, ff, tc):
    """Нормируем по краям окна линейной функцией (убирает медленные изменения звезды)."""
    out = np.abs(tt - tc) > 0.28
    if out.sum() < 20: return None
    c = np.polyfit(tt[out] - tc, ff[out], 1)
    return ff / np.polyval(c, tt - tc)

def template(tc_list):
    xs, ys = [], []
    for tc in tc_list:
        w = np.abs(t - tc) < HW
        if w.sum() < 200: continue
        y = local_norm(t[w], f[w], tc)
        if y is not None: xs.append(t[w] - tc); ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    b = np.linspace(-HW, HW, 241); i = np.digitize(x, b)
    tm = np.array([np.median(y[i == k]) if np.any(i == k) else 1.0 for k in range(1, len(b))])
    return 0.5 * (b[1:] + b[:-1]), tm

def measure(tc_guess, tx, ty):
    w = np.abs(t - tc_guess) < HW + 0.1
    if w.sum() < 250: return None
    tt, ff = t[w], f[w]
    # должны быть данные и в самом затмении, и по обе стороны
    if np.sum(np.abs(tt - tc_guess) < 0.05) < 30 or np.sum(tt < tc_guess - 0.28) < 30 or np.sum(tt > tc_guess + 0.28) < 30:
        return None
    y = local_norm(tt, ff, tc_guess)
    shifts = np.arange(-0.15, 0.15, 0.0003); chi = []
    for s in shifts:
        m = np.interp(tt - tc_guess - s, tx, ty, left=1, right=1)
        A = np.vstack([m, np.ones_like(m)]).T
        coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
        chi.append(np.sum((y - A @ coef) ** 2))
    chi = np.array(chi); k = np.argmin(chi)
    if k in (0, len(chi) - 1): return None
    a, b_, c = np.polyfit(shifts[k - 3:k + 4], chi[k - 3:k + 4], 2)
    best = -b_ / (2 * a)
    sigma2 = chi[k] / (len(y) - 3)                       # дисперсия шума
    err = np.sqrt(sigma2 / a) if a > 0 else np.nan       # Δχ² = 1 в единицах шума
    return tc_guess + best, err

rows = []
for kind, ph0 in [("primary", 0.0), ("secondary", sec_phase)]:
    n0, n1 = int(np.floor((t.min() - T0) / P0)) - 1, int(np.ceil((t.max() - T0) / P0)) + 1
    guesses = [T0 + (n + ph0) * P0 for n in range(n0, n1 + 1)]
    guesses = [g for g in guesses if np.any(np.abs(t - g) < 0.02)]
    tx, ty = template(guesses)
    for it in range(2):  # уточняем шаблон по измеренным моментам
        meas = [(g, measure(g, tx, ty)) for g in guesses]
        good = [m[0] for g, m in meas if m is not None]
        tx, ty = template(good)
    for g, m in meas:
        if m is None: continue
        n = round((m[0] - T0) / P0 - ph0)
        rows.append(dict(kind=kind, epoch=n, t=m[0], err=m[1], sector=int(sec[np.argmin(np.abs(t - m[0]))])))

df = pd.DataFrame(rows)
# общий линейный эфемерид по первичным
p = df[df.kind == "primary"]
c = np.polyfit(p.epoch, p.t, 1, w=1 / p.err); P, T0f = c
print(f"Уточнённый период: {P:.7f} сут")
df["oc_min"] = (df.t - (T0f + (df.epoch + np.where(df.kind == "secondary", sec_phase, 0)) * P)) * 1440
df["err_min"] = df.err * 1440
df.to_csv("tic16728252_timing.csv", index=False)
pd.set_option("display.width", 200)
print(df.round(5).to_string())

for kind in ["primary", "secondary"]:
    d = df[df.kind == kind]
    for s, g in d.groupby("sector"):
        print(f"{kind:9s} сектор {s}: средний O−C = {np.average(g.oc_min, weights=1/g.err_min**2):7.2f} мин, "
              f"разброс = {g.oc_min.std():5.2f} мин, типичная ошибка = {g.err_min.median():4.2f} мин, n={len(g)}")
# фаза вторичного для каждого вторичного затмения
d2 = df[df.kind == "secondary"].copy()
d2["sec_phase"] = ((d2.t - T0f) / P) % 1
print("\nФаза каждого вторичного затмения:")
print(d2[["sector", "epoch", "sec_phase", "err_min"]].round(5).to_string(index=False))

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
for kind, col in [("primary", "k"), ("secondary", "r")]:
    d = df[df.kind == kind]
    ax.errorbar(d.t, d.oc_min, d.err_min, fmt="o", ms=4, color=col, label="первичные" if kind == "primary" else "вторичные")
ax.set_xlabel("Время, BTJD (сутки)"); ax.set_ylabel("O − C, минуты")
ax.set_title(f"TIC {TIC}: отклонение моментов затмений от строгого периода (TESS, 2019–2024)")
ax.legend(); plt.tight_layout(); plt.savefig("tic16728252_oc.png", dpi=100); print("tic16728252_oc.png")

