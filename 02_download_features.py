"""Шаг 2. Скачиваем кривые блеска TESS (сектор 14), считаем признаки «странности».
Сам FITS после обработки удаляется, хранятся только признаки и сжатая кривая (биннинг 30 мин).
Запуск: python 02_download_features.py N   (N — сколько звёзд взять, по умолчанию 800)
"""
import os, io, sys, random, warnings, json
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, requests
from astropy.io import fits
from scipy import stats
from astropy.timeseries import LombScargle
warnings.filterwarnings("ignore")

N = int(sys.argv[1]) if len(sys.argv) > 1 else 800
SECTOR = 14
CONTROL = ["0000000185336364"]  # звезда Бояджиан — контроль
OUT = "data_s14"; os.makedirs(OUT, exist_ok=True)

urls = [l.split()[-1] for l in open("sector14_lc.sh") if l.startswith("curl")]
ctrl = [u for u in urls if any(c in u for c in CONTROL)]
random.seed(42)
sample = ctrl + random.sample([u for u in urls if u not in ctrl], N)

def tic_of(u): return int(u.split("-")[2])

def features(t, f):
    med = np.nanmedian(f); f = f / med - 1
    mad = 1.4826 * np.nanmedian(np.abs(f - np.nanmedian(f))) + 1e-9
    z = f / mad
    below = z < -5
    # отдельные «провалы»: непрерывные участки ниже порога
    runs, cur = [], 0
    for b in below:
        if b: cur += 1
        elif cur: runs.append(cur); cur = 0
    if cur: runs.append(cur)
    dips = [r for r in runs if r >= 3]
    freq, power = LombScargle(t, f).autopower(minimum_frequency=1/13, maximum_frequency=24, samples_per_peak=5)
    i = np.argmax(power)
    d = np.diff(f)
    return dict(
        mad=mad, std=np.nanstd(f), skew=stats.skew(f), kurt=stats.kurtosis(f),
        depth=-np.nanpercentile(f, 0.5), height=np.nanpercentile(f, 99.5),
        depth_sig=-np.nanpercentile(z, 0.5), frac_below=below.mean(),
        n_dips=len(dips), max_dip_len=max(dips) if dips else 0,
        ls_power=power[i], ls_period=1/freq[i],
        vonneumann=np.nanmean(d**2) / (np.nanvar(f) + 1e-12),
    )

def process(u):
    tic = tic_of(u)
    if os.path.exists(f"{OUT}/{tic}.npz"): return tic, "cached"
    r = requests.get(u, timeout=120); r.raise_for_status()
    if True:
        with fits.open(io.BytesIO(r.content)) as h:
            d = h[1].data; hdr = h[0].header
            m = (d["QUALITY"] == 0) & np.isfinite(d["PDCSAP_FLUX"]) & np.isfinite(d["TIME"])
            t, f = d["TIME"][m].astype(float), d["PDCSAP_FLUX"][m].astype(float)
            tmag = hdr.get("TESSMAG", np.nan); teff = hdr.get("TEFF", np.nan); rad = hdr.get("RADIUS", np.nan)
        if len(t) < 2000: return tic, "short"
        # убираем одиночные выбросы вверх (космические лучи)
        hi = f > np.nanmedian(f) + 6 * 1.4826 * np.nanmedian(np.abs(f - np.nanmedian(f)))
        t, f = t[~hi], f[~hi]
        feat = features(t, f)
        feat.update(tic=tic, tmag=tmag, teff=teff or np.nan, radius=rad or np.nan)
        # сжатая кривая для графиков
        bins = np.arange(t.min(), t.max() + 0.0209, 0.0208)
        idx = np.digitize(t, bins)
        tb = np.array([t[idx == k].mean() for k in np.unique(idx)])
        fb = np.array([f[idx == k].mean() for k in np.unique(idx)]) / np.nanmedian(f)
        np.savez_compressed(f"{OUT}/{tic}.npz", t=tb, f=fb, feat=json.dumps(feat, default=float))
        return tic, "ok"

done = 0
with ThreadPoolExecutor(12) as ex:
    futs = [ex.submit(process, u) for u in sample]
    for fu in as_completed(futs):
        done += 1
        try: fu.result()
        except Exception as e: print("ошибка:", e)
        if done % 50 == 0: print(f"{done}/{len(sample)}", flush=True)
print("Готово:", len([f for f in os.listdir(OUT) if f.endswith('.npz')]), "звёзд обработано")
