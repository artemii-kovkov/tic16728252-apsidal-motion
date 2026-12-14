"""Рисунок для заметки RNAAS: (a) вторичное затмение по секторам относительно главного, (b) ω(t) с линейной подгонкой."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightkurve as lk
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

fit = pd.read_csv("tic16728252_fit.csv"); tim = pd.read_csv("tic16728252_timing.csv")
P = 4.852403
lcs = lk.search_lightcurve("TIC 16728252", mission="TESS", author="SPOC", exptime=120).download_all(quality_bitmask="default")
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
cols = plt.cm.viridis(np.linspace(0, 0.9, len(lcs)))
for c, lc in zip(cols, lcs):
    lc = lc.remove_nans().normalize(); s = lc.sector
    tp = tim[(tim.sector == s) & (tim.kind == "primary")].t.values
    n = np.round((tp - tp[0]) / P); T0 = np.median(tp - n * P)
    ph = ((lc.time.value - T0) / P) % 1
    m = (ph > 0.37) & (ph < 0.52)
    bins = np.arange(0.37, 0.52, 0.0015); i = np.digitize(ph[m], bins)
    y = [np.median(lc.flux.value[m][i == k]) for k in range(1, len(bins))]
    yr = fit.loc[fit.sector == s, "year"].values[0]
    a.plot(0.5 * (bins[1:] + bins[:-1]), y, "-", color=c, lw=1.3, label=f"S{s} ({yr:.1f})")
a.set_xlabel("Orbital phase (primary eclipse = 0)"); a.set_ylabel("Normalized flux")
a.set_title("(a) Secondary eclipse, TESS 2019–2024"); a.legend(fontsize=7)
b.errorbar(fit.year, fit.ecosw, fit.ecosw_err, fmt="o", color="k", label="TESS (model fits)")
w = 1 / fit.ecosw_err**2; c = np.polyfit(fit.year, fit.ecosw, 1, w=np.sqrt(w))
x = np.linspace(2015.5, 2024.6, 10); b.plot(x, np.polyval(c, x), "k--", lw=0.8, label="TESS linear trend")
b.errorbar([2016.21], [-0.1300], [[0.0130], [0.0060]], fmt="s", color="tab:red", label="Gaia DR3 epoch photometry")
b.set_xlabel("Year"); b.set_ylabel(r"$e\cos\omega$")
b.set_title(r"(b) Secondary-eclipse displacement, 2016–2024", fontsize=10); b.legend(fontsize=7)
plt.tight_layout(); plt.savefig("figure1_tic16728252.png", dpi=200); plt.savefig("figure1_tic16728252.pdf")
print("ok")

