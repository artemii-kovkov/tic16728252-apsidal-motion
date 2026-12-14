"""Шаг 10. Форма орбиты TIC 16728252 по затмениям.
  e·cos ω  — из положения вторичного затмения (фаза φ2):  e cos ω ≈ (π/2)(φ2 − 0.5)   (для i ≈ 90°)
  e·sin ω  — из отношения длительностей:  (d2 − d1)/(d2 + d1) ≈ e sin ω
Ширину меряем по уровню половины глубины (FWHM) на усреднённом профиле каждого сектора.
Это первая оценка; точные значения даёт полная модель кривой блеска (напр. ellc/PHOEBE).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightkurve as lk

tim = pd.read_csv("tic16728252_timing.csv")
lcs = lk.search_lightcurve("TIC 16728252", mission="TESS", author="SPOC", exptime=120).download_all(quality_bitmask="default")
data = {lc.sector: lc.remove_nans().normalize() for lc in lcs}

def profile(lc, times, hw=0.4):
    t, f = lc.time.value, lc.flux.value
    xs, ys = [], []
    for tc in times:
        w = np.abs(t - tc) < hw
        if w.sum() < 300: continue
        out = w & (np.abs(t - tc) > 0.28)
        c = np.polyfit(t[out] - tc, f[out], 1)
        xs.append(t[w] - tc); ys.append(f[w] / np.polyval(c, t[w] - tc))
    x, y = np.concatenate(xs), np.concatenate(ys)
    b = np.arange(-hw, hw + 1e-9, 0.004); i = np.digitize(x, b)
    yb = np.array([np.median(y[i == k]) if np.any(i == k) else np.nan for k in range(1, len(b))])
    return 0.5 * (b[1:] + b[:-1]), yb

def width(x, y, level=0.5):
    depth = 1 - np.nanmin(y); thr = 1 - level * depth
    below = np.where(y < thr)[0]
    a, b = below[0], below[-1]
    # линейная интерполяция по краям
    xl = np.interp(thr, [y[a], y[a - 1]], [x[a], x[a - 1]])
    xr = np.interp(thr, [y[b], y[b + 1]], [x[b], x[b + 1]])
    return xr - xl, depth

P = 4.8522888
rows = []
for s, lc in data.items():
    tp = tim[(tim.sector == s) & (tim.kind == "primary")].t.values
    ts = tim[(tim.sector == s) & (tim.kind == "secondary")].t.values
    if len(tp) < 2 or len(ts) < 2: continue
    d1, dep1 = width(*profile(lc, tp)); d2, dep2 = width(*profile(lc, ts))
    phi2 = np.median(((ts[:, None] - tp[None, :]) / P % 1).min(axis=1))
    ecw = np.pi / 2 * (phi2 - 0.5); esw = (d2 - d1) / (d2 + d1)
    rows.append(dict(sector=s, year=round(2000 + (np.median(tp) + 2457000 - 2451544.5) / 365.25, 2),
                     phi2=phi2, d1_h=d1 * 24, d2_h=d2 * 24, depth1=dep1, depth2=dep2,
                     ecosw=ecw, esinw=esw, e=np.hypot(ecw, esw), omega_deg=np.degrees(np.arctan2(esw, ecw)) % 360))
df = pd.DataFrame(rows).sort_values("year"); df.to_csv("tic16728252_orbit.csv", index=False)
pd.set_option("display.width", 200); print(df.round(4).to_string(index=False))

# скорость поворота орбиты
c = np.polyfit(df.year, df.omega_deg, 1)
print(f"\nСредняя вытянутость орбиты e ≈ {df.e.mean():.3f}")
print(f"Поворот: dω/dt ≈ {c[0]:.2f} °/год  →  полный оборот U ≈ {360 / abs(c[0]):.0f} лет")
# альтернативно — только по e cos ω, считая e и e sin ω постоянными в среднем
ecw_rate = np.polyfit(df.year, df.ecosw, 1)[0]
om = np.radians(df.omega_deg.mean()); e = df.e.mean()
print(f"По изменению e cos ω: d(e cos ω)/dt = {ecw_rate:.4f} /год  →  dω/dt ≈ {np.degrees(-ecw_rate / (e * np.sin(om))):.2f} °/год")
