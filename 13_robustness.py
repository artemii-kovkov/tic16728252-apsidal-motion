"""Шаг 13. Проверка устойчивости dω/dt к допущениям модели.
Варианты:
 A  базовый: потемнение (0.33, 0.22), l3 = 0, линейная база, окно ±0.42 сут
 B  потемнение для горячей звезды (≈10 000 K): (0.15, 0.25) — приближённо
 C  потемнение подбирается свободно
 D  посторонний свет l3 подбирается свободно
 E  квадратичная (а не линейная) база для каждого затмения
 F  узкое окно ±0.36 сут
 G  C + D одновременно (самая свободная модель)
"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, lightkurve as lk
from scipy.optimize import least_squares
import ebmodel as M

tim = pd.read_csv("tic16728252_timing.csv")
LCS = {}
for lc in lk.search_lightcurve("TIC 16728252", mission="TESS", author="SPOC", exptime=120).download_all(quality_bitmask="default"):
    lc = lc.remove_nans().normalize(); LCS[lc.sector] = (lc.time.value, lc.flux.value, lc.flux_err.value)
P0, T00 = 4.852403, 1685.259

def prepare(HW, order):
    segs = []
    for s, (t, f, fe) in LCS.items():
        for _, r in tim[tim.sector == s].iterrows():
            w = np.abs(t - r.t) < HW; out = w & (np.abs(t - r.t) > 0.28)
            if w.sum() < 350 or (out & (t < r.t)).sum() < 30 or (out & (t > r.t)).sum() < 30: continue
            c = np.polyfit(t[out] - r.t, f[out], order); b = np.polyval(c, t[w] - r.t)
            segs.append((s, t[w], f[w] / b, fe[w] / b))
    T = np.concatenate([x[1] for x in segs]); F = np.concatenate([x[2] for x in segs])
    E = np.concatenate([x[3] for x in segs]); S = np.concatenate([np.full(len(x[1]), x[0]) for x in segs])
    return T, F, E, S

def run(name, ld=(0.33, 0.22), ld_free=False, l3_free=False, HW=0.42, order=1):
    T, F, E, S = prepare(HW, order); secs = sorted(set(S)); nS = len(secs)
    prev = pd.read_csv("tic16728252_fit.csv").set_index("sector")
    # глобальные: r1 r2 inc J P u1 u2 l3
    p0 = [0.2886, 0.0848, 78.2, 0.53, P0, ld[0], ld[1], 0.0]
    free = [True] * 5 + [ld_free, ld_free, l3_free]
    loc0 = []
    for s in secs:
        tp = tim[(tim.sector == s) & (tim.kind == "primary")].t.values
        dT = np.median(tp - np.round((tp - T00) / P0) * P0) - T00
        loc0 += [prev.loc[s, "ecosw"], prev.loc[s, "esinw"], dT]
    gfix = np.array(p0)
    x0 = np.array([v for v, fr in zip(p0, free) if fr] + loc0)
    lo = [0.05, 0.01, 70, 0.05, P0 - 0.001] + ([0, -0.5] if ld_free else []) + ([0] if l3_free else []) + [-0.5, -0.5, -0.5] * nS
    hi = [0.45, 0.30, 90, 3.0, P0 + 0.001] + ([1, 1] if ld_free else []) + ([0.8] if l3_free else []) + [0.5, 0.5, 0.5] * nS
    nf = sum(free)
    def full(x):
        g = gfix.copy(); g[np.array(free)] = x[:nf]; return g, x[nf:].reshape(nS, 3)
    def resid(x):
        g, loc = full(x); r1, r2, inc, J, P, u1, u2, l3 = g
        M.set_ld(u1, u2); out = np.empty_like(T)
        for k, s in enumerate(secs):
            m = S == s; ec, es, dT = loc[k]
            out[m] = M.lightcurve(T[m], P, T00 + dT, r1, r2, inc, J, ec, es, l3)
        return (F - out) / E
    res = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac")
    chi2r = np.sum(res.fun**2) / (len(res.fun) - len(x0))
    cov = np.linalg.pinv(res.jac.T @ res.jac) * chi2r
    g, loc = full(res.x)
    # ω и его ошибка по каждому сектору (через ковариацию ecosw/esinw)
    om, ome, yrs = [], [], []
    for k, s in enumerate(secs):
        i = nf + 3 * k; ec, es = loc[k][0], loc[k][1]
        C = cov[i:i + 2, i:i + 2]; e2 = ec**2 + es**2
        J_ = np.array([-es / e2, ec / e2])                      # dω/d(ecosw, esinw)
        om.append(np.degrees(np.arctan2(es, ec)) % 360); ome.append(np.degrees(np.sqrt(J_ @ C @ J_)))
        yrs.append(2000 + (np.median(T[S == s]) + 2457000 - 2451544.5) / 365.25)
    om, ome, yrs = map(np.array, (om, ome, yrs))
    w = 1 / ome**2; A = np.vstack([yrs - 2022, np.ones_like(yrs)]).T
    Cw = np.linalg.inv(A.T @ (A * w[:, None])); b = Cw @ (A.T @ (w * om))
    red = np.sum(w * (om - A @ b)**2) / (len(om) - 2)
    slope, serr = b[0], np.sqrt(Cw[0, 0] * max(red, 1))
    e_mean = np.mean(np.hypot(loc[:, 0], loc[:, 1]))
    ecw_slope = np.polyfit(yrs, loc[:, 0], 1)[0]
    r = dict(variant=name, chi2r=chi2r, r1=g[0], r2=g[1], inc=g[2], J=g[3], u1=g[5], u2=g[6], l3=g[7],
             e=e_mean, omega_2019=om[0], omega_2024=om[-1], dEcosw_dt=ecw_slope, domega_dt=slope, err=serr)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return r

variants = {
    "A базовый": dict(),
    "B горячая звезда": dict(ld=(0.15, 0.25)),
    "C потемнение свободно": dict(ld_free=True),
    "D посторонний свет свободно": dict(l3_free=True),
    "E квадратичная база": dict(order=2),
    "F узкое окно": dict(HW=0.36),
    "G потемнение+свет свободно": dict(ld_free=True, l3_free=True),
}
rows = [run(k, **v) for k, v in variants.items()]
df = pd.DataFrame(rows); df.to_csv("tic16728252_robustness.csv", index=False)
pd.set_option("display.width", 250)
print("\n" + df[["variant", "chi2r", "r1", "r2", "inc", "u1", "u2", "l3", "e", "dEcosw_dt", "domega_dt", "err"]].round(4).to_string(index=False))
sp = df.domega_dt.max() - df.domega_dt.min()
print(f"\ndω/dt по вариантам: от {df.domega_dt.min():.2f} до {df.domega_dt.max():.2f} °/год (разброс {sp:.2f})")
