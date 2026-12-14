"""Простая физическая модель затменной двойной звезды.
- Две сферические звезды, квадратичное потемнение к краю (TESS-полоса, ~6000 K: u1=0.33, u2=0.22).
- Кеплерова эллиптическая орбита (e, ω), наклон i.
- Радиусы в долях большой полуоси: r1, r2. J — отношение центральных яркостей звезды 2 к звезде 1.
Приближения: звёзды сферические (без приливного вытягивания и отражения) — для разделённой пары
с P≈4.85 сут и r ≈ 0.1 это допустимо в первом приближении.
"""
import numpy as np

U1, U2 = 0.33, 0.22
NR = 160
_rr = (np.arange(NR) + 0.5) / NR            # кольца в долях радиуса
_I = 1 - U1 * (1 - np.sqrt(1 - _rr**2)) - U2 * (1 - np.sqrt(1 - _rr**2))**2
_W = _I * 2 * np.pi * _rr / NR              # вес кольца (для радиуса 1)
_LTOT = _W.sum()

def set_ld(u1, u2):
    """Задать коэффициенты квадратичного потемнения к краю (общие для обеих звёзд)."""
    global _I, _W, _LTOT
    mu = np.sqrt(1 - _rr**2)
    _I = 1 - u1 * (1 - mu) - u2 * (1 - mu)**2
    _W = _I * 2 * np.pi * _rr / NR; _LTOT = _W.sum()

def blocked_fraction(d, R, Rc):
    """Доля света звезды радиуса R, закрытая диском радиуса Rc на расстоянии d (векторно по d)."""
    d = np.atleast_1d(d)[:, None]; r = _rr[None, :] * R
    with np.errstate(invalid="ignore", divide="ignore"):
        c = (d**2 + r**2 - Rc**2) / (2 * d * r)
    frac = np.arccos(np.clip(c, -1, 1)) / np.pi
    frac = np.where(d[:, 0:1] + r <= Rc, 1.0, frac)      # кольцо целиком внутри
    frac = np.where(r >= d + Rc, 0.0, frac)              # кольцо целиком вне
    frac = np.where(r + Rc <= d, 0.0, frac)
    return (frac * _W[None, :]).sum(1) / _LTOT

def kepler_E(M, e):
    E = M.copy()
    for _ in range(30):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E

def lightcurve(t, P, T0, r1, r2, incl_deg, J, ecosw, esinw, l3=0.0):
    """Нормированный поток (1 вне затмений). T0 — момент главного затмения.
    l3 — доля постороннего света (третья звезда/соседи) в общем потоке."""
    return (1 - l3) * _lc(t, P, T0, r1, r2, incl_deg, J, ecosw, esinw) + l3

def _lc(t, P, T0, r1, r2, incl_deg, J, ecosw, esinw):
    e = np.hypot(ecosw, esinw); w = np.arctan2(esinw, ecosw)
    inc = np.radians(incl_deg)
    nu0 = np.pi / 2 - w                                   # истинная аномалия в главном затмении
    E0 = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu0 / 2))
    M0 = E0 - e * np.sin(E0)
    M = 2 * np.pi * (t - T0) / P + M0
    E = kepler_E(np.mod(M, 2 * np.pi), e)
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    rsep = (1 - e**2) / (1 + e * np.cos(nu))
    s = np.sin(nu + w)
    d = rsep * np.sqrt(np.clip(1 - np.sin(inc)**2 * s**2, 0, None))
    front2 = s > 0                                        # звезда 2 впереди → затмевается звезда 1
    L1 = 1.0; L2 = J * (r2 / r1)**2                       # светимости (одинаковый закон потемнения)
    f = np.full_like(t, L1 + L2, dtype=float)
    m1 = front2 & (d < r1 + r2); m2 = (~front2) & (d < r1 + r2)
    if m1.any(): f[m1] -= L1 * blocked_fraction(d[m1], r1, r2)
    if m2.any(): f[m2] -= L2 * blocked_fraction(d[m2], r2, r1)
    return f / (L1 + L2)

if __name__ == "__main__":
    # Проверка 1: равномерный диск (без потемнения) — точная площадь перекрытия двух кругов
    def overlap(d, R, r):
        if d >= R + r: return 0
        if d <= abs(R - r): return np.pi * min(R, r)**2
        a = r*r*np.arccos((d*d + r*r - R*R)/(2*d*r)) + R*R*np.arccos((d*d + R*R - r*r)/(2*d*R))
        return a - 0.5*np.sqrt((-d+r+R)*(d+r-R)*(d-r+R)*(d+r+R))
    _I[:] = 1; _W[:] = _I * 2*np.pi*_rr/NR; _LTOT = _W.sum()
    globals()["_LTOT"] = _LTOT
    for d in [0.0, 0.05, 0.1, 0.15, 0.19]:
        num = blocked_fraction(d, 0.1, 0.08)[0]; ex = overlap(d, 0.1, 0.08) / (np.pi*0.01)
        print(f"d={d:.2f}: модель {num:.5f}  точно {ex:.5f}")
