"""Шаг 17. Независимая проверка нашей модели ebmodel.py.
1) Сравнение с batman (Kreidberg 2015) — широко используемый код для транзитов.
   При J = 0 (тёмный спутник) наше главное затмение — это ровно транзит непрозрачного диска
   на звезде с потемнением к краю, на той же эксцентричной орбите.
2) Сходимость численного интегрирования: 160 колец против 4000.
"""
import numpy as np, batman
import ebmodel as M

P, r1, r2, inc = 4.852403, 0.2886, 0.0848, 78.21
for (ecw, esw) in [(-0.108, -0.154), (-0.086, -0.168)]:
    e = np.hypot(ecw, esw); w = np.degrees(np.arctan2(esw, ecw)) % 360
    t = np.linspace(-0.3, 0.3, 3001)
    for u in [(0.33, 0.22), (0.15, 0.25)]:
        M.set_ld(*u)
        ours = M.lightcurve(t, P, 0.0, r1, r2, inc, 0.0, ecw, esw)
        p = batman.TransitParams()
        p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = 0.0, P, r2 / r1, 1 / r1, inc, e, w
        p.limb_dark, p.u = "quadratic", list(u)
        bat = batman.TransitModel(p, t).light_curve(p)
        print(f"e={e:.3f} ω={w:.1f}° u={u}: глубина наша {1 - ours.min():.5f}, batman {1 - bat.min():.5f}; "
              f"макс. расхождение {np.abs(ours - bat).max() * 1e6:.0f} ppm; "
              f"середина (наша/batman) {t[np.argmin(ours)] * 1440:+.2f}/{t[np.argmin(bat)] * 1440:+.2f} мин")

# сходимость по числу колец
M.set_ld(0.33, 0.22)
t = np.linspace(-0.3, 0.3, 2001)
ref_NR = 4000
def lc_with(NR):
    M.NR = NR; M._rr = (np.arange(NR) + 0.5) / NR; M.set_ld(0.33, 0.22)
    return M.lightcurve(t, P, 0.0, r1, r2, inc, 0.53, -0.1, -0.16)
a = lc_with(160); b = lc_with(ref_NR)
print(f"\nСходимость: 160 колец против {ref_NR}: макс. разница {np.abs(a - b).max() * 1e6:.1f} ppm "
      f"(шум TESS на точку ~3000 ppm)")
