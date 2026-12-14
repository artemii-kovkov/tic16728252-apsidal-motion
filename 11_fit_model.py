"""Шаг 11. Подгонка физической модели к затмениям TIC 16728252 по 5 секторам TESS.
Общие для всех лет: r1, r2, наклон i, отношение яркостей J, период P.
Свои для каждого сектора: e cos ω, e sin ω, момент T0 (поворот орбиты меняет их со временем).
Пятна учитываем линейной поправкой базы для каждого отдельного затмения.
Ошибки: (а) по матрице ковариаций, (б) «складной нож» — выкидываем по одному затмению и смотрим разброс
(честнее, т.к. учитывает влияние пятен).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightkurve as lk
from scipy.optimize import least_squares
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import ebmodel as M

HW = 0.42
tim = pd.read_csv("tic16728252_timing.csv")
lcs = lk.search_lightcurve("TIC 16728252", mission="TESS", author="SPOC", exptime=120).download_all(quality_bitmask="default")
segs = []   # (сектор, id затмения, t, f, err)
for lc in lcs:
    lc = lc.remove_nans().normalize(); s = lc.sector
    t, f, fe = lc.time.value, lc.flux.value, lc.flux_err.value
    for _, r in tim[tim.sector == s].iterrows():
        w = np.abs(t - r.t) < HW
        out = w & (np.abs(t - r.t) > 0.28)
        if w.sum() < 400 or (out & (t < r.t)).sum() < 40 or (out & (t > r.t)).sum() < 40: continue
        c = np.polyfit(t[out] - r.t, f[out], 1)
        base = np.polyval(c, t[w] - r.t)
        segs.append((s, len(segs), t[w], f[w] / base, fe[w] / base))
sectors = sorted(set(x[0] for x in segs))
print("Затмений в подгонке:", len(segs), " по секторам:", {s: sum(x[0] == s for x in segs) for s in sectors})

T = np.concatenate([x[2] for x in segs]); F = np.concatenate([x[3] for x in segs]); E = np.concatenate([x[4] for x in segs])
SEC = np.concatenate([np.full(len(x[2]), x[0]) for x in segs]); SID = np.concatenate([np.full(len(x[2]), x[1]) for x in segs])
nS = len(sectors); si = {s: k for k, s in enumerate(sectors)}

P_INIT, T0_INIT = 4.8522888, 1685.259
def t0_guess(s):
    p = tim[(tim.sector == s) & (tim.kind == "primary")].t.values
    n = np.round((p - T0_INIT) / P_INIT)
    return np.median(p - n * P_INIT)

# параметры: [r1, r2, inc, J, P] + по сектору [ecosw, esinw, dT0]
def unpack(p):
    g = p[:5]; loc = p[5:].reshape(nS, 3); return g, loc

def model(p, mask=None):
    g, loc = unpack(p); r1, r2, inc, J, P = g
    out = np.empty_like(T)
    for s in sectors:
        m = SEC == s
        if mask is not None: m &= mask
        ec, es, dT = loc[si[s]]
        out[m] = M.lightcurve(T[m], P, T0_INIT + dT, r1, r2, inc, J, ec, es)
    return out

def resid(p, mask):
    return ((F - model(p, mask)) / E)[mask]

p0 = [0.075, 0.065, 88.0, 0.75, P_INIT]
for s in sectors: p0 += [-0.11, -0.02, t0_guess(s) - T0_INIT]
p0 = np.array(p0)
lo = [0.01, 0.01, 75, 0.05, P_INIT - 0.01] + [-0.5, -0.5, -0.5] * nS
hi = [0.30, 0.30, 90, 3.00, P_INIT + 0.01] + [0.5, 0.5, 0.5] * nS
ALL = np.ones_like(T, bool)

res = least_squares(resid, p0, args=(ALL,), bounds=(lo, hi), x_scale="jac")
chi2r = np.sum(res.fun**2) / (len(res.fun) - len(p0))
cov = np.linalg.pinv(res.jac.T @ res.jac) * chi2r
perr = np.sqrt(np.diag(cov))
g, loc = unpack(res.x); ge, le = unpack(perr)
print(f"\nПриведённый χ² = {chi2r:.2f}  (больше 1 → пятна/систематика, ошибки масштабированы)")
for n, v, e_ in zip(["r1", "r2", "наклон i", "J", "P"], g, ge): print(f"  {n:9s} = {v:.6f} ± {e_:.6f}")

# складной нож по затмениям внутри каждого сектора (общие параметры фиксируем)
def fit_sector(s, drop=None):
    m = SEC == s
    if drop is not None: m &= SID != drop
    def r(q):
        pp = res.x.copy(); pp[5 + 3 * si[s]: 8 + 3 * si[s]] = q
        return resid(pp, m)
    return least_squares(r, res.x[5 + 3 * si[s]: 8 + 3 * si[s]]).x

rows = []
for s in sectors:
    base = loc[si[s]]
    ids = sorted(set(SID[SEC == s]))
    jk = np.array([fit_sector(s, d) for d in ids]); n = len(ids)
    jk_err = np.sqrt((n - 1) / n * np.sum((jk - jk.mean(0))**2, axis=0))
    ec, es = base[0], base[1]
    e = np.hypot(ec, es); w = np.degrees(np.arctan2(es, ec)) % 360
    # ошибки e и ω через разброс складного ножа
    e_jk = np.hypot(jk[:, 0], jk[:, 1]); w_jk = np.degrees(np.arctan2(jk[:, 1], jk[:, 0])) % 360
    f_ = np.sqrt((n - 1) / n)
    t_mid = np.median(T[SEC == s])
    rows.append(dict(sector=s, year=2000 + (t_mid + 2457000 - 2451544.5) / 365.25, n_ecl=n,
                     ecosw=ec, ecosw_err=max(jk_err[0], le[si[s]][0]),
                     esinw=es, esinw_err=max(jk_err[1], le[si[s]][1]),
                     e=e, e_err=f_ * np.sqrt(np.sum((e_jk - e_jk.mean())**2)),
                     omega=w, omega_err=f_ * np.sqrt(np.sum((w_jk - w_jk.mean())**2))))
df = pd.DataFrame(rows); df.to_csv("tic16728252_fit.csv", index=False)
pd.set_option("display.width", 220); print("\n" + df.round(4).to_string(index=False))

# линейные тренды со временем (взвешенно)
def trend(y, ye):
    w = 1 / ye**2; A = np.vstack([df.year - 2022, np.ones(len(df))]).T
    C = np.linalg.inv(A.T @ (A * w[:, None])); b = C @ (A.T @ (w * y))
    chi = np.sum(w * (y - A @ b)**2) / (len(y) - 2)
    return b[0], np.sqrt(C[0, 0] * max(chi, 1)), chi
for name in ["ecosw", "esinw", "e", "omega"]:
    sl, se, chi = trend(df[name].values, df[name + "_err"].values)
    print(f"  d({name})/dt = {sl:+.5f} ± {se:.5f} в год   (значимость {abs(sl) / se:.1f}σ, χ²r={chi:.1f})")
sl, se, _ = trend(df.omega.values, df.omega_err.values)
if abs(sl) > 2 * se: print(f"  → период полного поворота орбиты U = {360 / abs(sl):.0f} лет (диапазон {360 / (abs(sl) + 2 * se):.0f}–{360 / max(abs(sl) - 2 * se, 1e-9):.0f} лет, 2σ)")

# графики: данные и модель для каждого сектора
fig, axs = plt.subplots(nS, 2, figsize=(11, 2.4 * nS))
mod = model(res.x)
for k, s in enumerate(sectors):
    ec, es, dT = loc[k]; P = g[4]
    for j, (kind, ph0) in enumerate([("главное", 0.0), ("вторичное", None)]):
        m = SEC == s
        ph = ((T[m] - (T0_INIT + dT)) / P) % 1
        if ph0 is None: sel = (ph > 0.25) & (ph < 0.75); x = ph[sel]
        else: sel = (ph < 0.25) | (ph > 0.75); x = (ph[sel] + 0.5) % 1 - 0.5
        o = np.argsort(x)
        axs[k, j].plot(x, F[m][sel], ".", ms=0.6, color="0.6")
        axs[k, j].plot(x[o], mod[m][sel][o], "r-", lw=1)
        axs[k, j].set_title(f"Сектор {s}: {kind} затмение", fontsize=8, loc="left"); axs[k, j].tick_params(labelsize=6)
plt.tight_layout(); plt.savefig("tic16728252_model.png", dpi=85)

fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, name, lab in zip(axs, ["ecosw", "esinw", "omega"], ["e·cos ω", "e·sin ω", "ω, градусы"]):
    ax.errorbar(df.year, df[name], df[name + "_err"], fmt="o", color="k"); ax.set_xlabel("год"); ax.set_title(lab)
plt.suptitle("TIC 16728252: изменение орбиты по данным TESS"); plt.tight_layout(); plt.savefig("tic16728252_orbit_trend.png", dpi=95)
print("графики: tic16728252_model.png, tic16728252_orbit_trend.png")
