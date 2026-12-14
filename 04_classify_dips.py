"""Шаг 4. Точная классификация провалов яркости.
Для каждой звезды находим отдельные «события» (провалы) и проверяем,
укладываются ли они в строгий период (как у двойной звезды или планеты).

Классы:
  periodic        — все провалы строго периодичны (затменная двойная / транзит): обычно не интересно
  periodic_varying — периодичны, но глубина заметно меняется: интересно (третье тело, пыль и т.п.)
  aperiodic       — 3+ провала, которые НЕ укладываются ни в какой период: самое интересное
  few_events      — 1–2 провала: возможна долгопериодическая планета/двойная
  none            — провалов нет
Работает по уже сохранённым кривым в data_s14, повторное скачивание не нужно.
"""
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

OUT = "data_s14"
TOL = 0.07          # допуск по времени, сутки
SIG = 5.0           # порог провала, в сигмах

def running_median(t, f, win=1.5):
    out = np.empty_like(f)
    for i in range(len(t)):
        m = np.abs(t - t[i]) < win / 2
        out[i] = np.nanmedian(f[m])
    return out

def near_edge(t, x, gap=0.3, pad=0.3):
    """Провал рядом с началом/концом данных или с перерывом — ненадёжен."""
    if x - t.min() < pad or t.max() - x < pad: return True
    gaps = np.where(np.diff(t) > gap)[0]
    for g in gaps:
        if t[g] - pad < x < t[g + 1] + pad: return True
    return False

def two_sided(t, f, k, depth):
    """Яркость и слева, и справа от провала должна подняться хотя бы на 70% его глубины."""
    x, base = t[k], f[k]
    L = f[(t > x - 0.45) & (t < x - 0.15)]; R = f[(t > x + 0.15) & (t < x + 0.45)]
    if len(L) < 4 or len(R) < 4: return False
    return (np.median(L) - base) / np.median(L) > 0.7 * depth and \
           (np.median(R) - base) / np.median(R) > 0.7 * depth

def find_events(t, f):
    trend = running_median(t, f, win=0.75)
    r = f / trend - 1
    mad = 1.4826 * np.nanmedian(np.abs(r - np.nanmedian(r))) + 1e-9
    low = r < -SIG * mad
    ev, i = [], 0
    while i < len(r):
        if low[i]:
            j = i
            while j + 1 < len(r) and low[j + 1] and t[j + 1] - t[j] < 0.1: j += 1
            if j - i >= 1:                       # минимум 2 точки (≈1 час)
                k = i + np.argmin(r[i:j + 1])
                # глубину меряем по исходному потоку относительно медианы соседей (а не тренда)
                nb = f[(np.abs(t - t[k]) > 0.15) & (np.abs(t - t[k]) < 0.45)]
                depth = (np.median(nb) - f[k]) / np.median(nb) if len(nb) else -r[k]
                if depth > 0.003 and not near_edge(t, t[k]) and two_sided(t, f, k, depth):
                    ev.append((t[k], depth, t[j] - t[i] + 0.0208))
            i = j + 1
        else: i += 1
    # провалы ближе чем 0.3 сут — одно событие (оставляем глубокий)
    ev.sort(key=lambda e: e[0])
    merged = []
    for e in ev:
        if merged and e[0] - merged[-1][0] < 0.3:
            if e[1] > merged[-1][1]: merged[-1] = e
        else: merged.append(e)
    return merged, mad

def covered(t, x):
    return np.any(np.abs(t - x) < TOL)

def test_period(t, times, P):
    """Возвращает (ok, groups): все события ложатся в ≤2 фазовые группы и
    почти во все предсказанные моменты (где есть данные) событие действительно есть."""
    ph = np.mod(times, P)
    order = np.argsort(ph); phs = ph[order]
    groups, cur = [], [order[0]]
    for a, b in zip(range(len(phs) - 1), range(1, len(phs))):
        if phs[b] - phs[a] < TOL: cur.append(order[b])
        else: groups.append(cur); cur = [order[b]]
    groups.append(cur)
    if len(groups) > 1 and (phs[0] + P - phs[-1]) < TOL:
        groups[0] += groups.pop()
    if len(groups) > 2: return False, None
    for g in groups:
        phi = np.median(ph[g])
        k0 = np.ceil((t.min() - phi) / P); k1 = np.floor((t.max() - phi) / P)
        pred = phi + np.arange(k0, k1 + 1) * P
        pred = [x for x in pred if covered(t, x) and not near_edge(t, x)]
        hit = sum(np.any(np.abs(times - x) < TOL) for x in pred)
        if len(pred) == 0 or hit / len(pred) < 0.8: return False, None
    return True, groups

def classify(t, events):
    n = len(events)
    if n == 0: return "none", np.nan, 0.0
    if n <= 2: return "few_events", np.nan, 0.0
    times = np.array([e[0] for e in events]); depths = np.array([e[1] for e in events])
    cands = set()
    for i in range(n):
        for j in range(i + 1, n):
            d = times[j] - times[i]
            for k in range(1, 40):
                P = d / k
                if P < 6 * TOL: break
                cands.add(round(P, 4))
    best = None
    for P in sorted(cands, reverse=True):           # с длинных периодов: первый подходящий — основной
        ok, groups = test_period(t, times, P)
        if ok: best = (P, groups); break
    if best is None: return "aperiodic", np.nan, 0.0
    P, groups = best
    var = 0.0
    for g in groups:
        if len(g) >= 3:
            dg = depths[g]; var = max(var, np.std(dg) / np.mean(dg))
    return ("periodic_varying" if var > 0.25 else "periodic"), P, var

if __name__ == "__main__":
    rows = []
    for fn in os.listdir(OUT):
        if not fn.endswith(".npz"): continue
        d = np.load(f"{OUT}/{fn}")
        t, f = d["t"], d["f"]; m = np.isfinite(f); t, f = t[m], f[m]
        feat = json.loads(str(d["feat"]))
        if not (feat["tmag"] < 13.5): continue        # слишком тусклые — шум сильнее сигнала
        ev, mad = find_events(t, f)
        cls, P, var = classify(t, ev)
        rows.append(dict(tic=feat["tic"], tmag=feat["tmag"], cls=cls, n_events=len(ev),
                         period=P, depth_var=var, max_depth=max([e[1] for e in ev], default=0),
                         noise=mad, events=json.dumps([[round(e[0], 3), round(e[1], 4)] for e in ev])))
    df = pd.DataFrame(rows).set_index("tic")
    old = pd.read_csv("anomalies.csv", index_col="tic")[["ai_score"]]
    df = df.join(old)
    prio = {"aperiodic": 0, "periodic_varying": 1, "few_events": 2, "periodic": 3, "none": 4}
    df["prio"] = df.cls.map(prio)
    df = df.sort_values(["prio", "ai_score"], ascending=[True, False])
    df.to_csv("classified.csv")
    print(df.cls.value_counts().to_string())
    print("\nИнтересные (не строго периодичные):")
    print(df[df.prio <= 2][["cls", "n_events", "max_depth", "period", "depth_var", "ai_score", "tmag"]].round(4).to_string())
