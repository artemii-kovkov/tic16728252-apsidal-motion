"""Шаг 16. Затмения действительно происходят на TIC 16728252, а не на соседней звезде?
1) Засорение апертуры соседями (CROWDSAP из заголовков SPOC, 1 = весь свет от цели).
2) Смещение центроида в затмении: если затменная пара — сосед, центр света сдвигается в его сторону.
   Сравниваем средний центроид в глубине главного затмения и вне затмений.
3) Ближайшие соседи из Gaia DR3 в радиусе 60″.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightkurve as lk
from astroquery.gaia import Gaia
tim = pd.read_csv("tic16728252_timing.csv")
for lc in lk.search_lightcurve("TIC 16728252", mission="TESS", author="SPOC", exptime=120).download_all(quality_bitmask="default"):
    lc = lc.remove_nans(); s = lc.sector; t = lc.time.value
    crowd = lc.meta.get("CROWDSAP"); flfr = lc.meta.get("FLFRCSAP")
    pr = tim[(tim.sector == s) & (tim.kind == "primary")].t.values
    near = np.min(np.abs(t[:, None] - pr[None, :]), axis=1)
    inn, out = near < 0.05, (near > 0.4) & (near < 1.0)
    dep = 1 - np.median(lc.flux.value[inn]) / np.median(lc.flux.value[out])
    res = []
    for col in ["centroid_col", "centroid_row"]:
        c = getattr(lc, col).value
        d = np.median(c[inn]) - np.median(c[out])
        err = 1.4826 * np.median(np.abs(c[out] - np.median(c[out]))) / np.sqrt(inn.sum())
        res.append((d, err))
    shift = np.hypot(res[0][0], res[1][0]) * 21.0  # пиксель TESS = 21″
    print(f"S{s}: CROWDSAP={crowd:.4f}  глубина={dep * 100:.2f}%  сдвиг центроида: "
          f"dX={res[0][0] * 1000:+.2f}±{res[0][1] * 1000:.2f} мпикс, dY={res[1][0] * 1000:+.2f}±{res[1][1] * 1000:.2f} мпикс  (|Δ|≈{shift:.3f}″)")
q = """SELECT source_id, phot_g_mean_mag, DISTANCE(POINT(ra,dec), POINT(307.793942,41.531516))*3600 AS sep
FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT(ra,dec), CIRCLE(307.793942,41.531516,60/3600.)) ORDER BY phot_g_mean_mag"""
nb = Gaia.launch_job(q).get_results().to_pandas()
g0 = nb.phot_g_mean_mag.min()
print(f"\nGaia-соседи в 60″: {len(nb)}; самый яркий сосед после цели:")
print(nb.iloc[1:6].round(2).to_string(index=False))
d_flux = 10**(-0.4 * (nb.phot_g_mean_mag.iloc[1] - g0))
print(f"Самый яркий сосед даёт {d_flux * 100:.2f}% света цели. Чтобы дать затмение 7% цели, ему нужна глубина {0.07 / d_flux * 100:.0f}% своего света")
