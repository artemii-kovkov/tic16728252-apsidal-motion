"""Шаг 6. Проверяем, известны ли кандидаты науке:
 - TIC (MAST): координаты звезды
 - SIMBAD: что за объект, есть ли статьи
 - VSX (AAVSO): каталог переменных звёзд
 - каталог затменных двойных TESS (Prša et al. 2022, VizieR J/ApJS/258/16)
"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.mast import Catalogs
from astroquery.simbad import Simbad
from astroquery.vizier import Vizier

df = pd.read_csv("classified.csv", index_col="tic")
cand = df[df.prio <= 2].copy()
tic = Catalogs.query_criteria(catalog="Tic", ID=[int(x) for x in cand.index]).to_pandas()
tic["ID"] = tic["ID"].astype(int); tic = tic.set_index("ID")
import requests, re
def simbad_lookup(ra, dec):
    """Простой запрос к SIMBAD по координатам (радиус 10″)."""
    url = "https://simbad.cfa.harvard.edu/simbad/sim-coo"
    p = {"Coord": f"{ra} {dec}", "Radius": 10, "Radius.unit": "arcsec", "output.format": "ASCII",
         "list.idsel": "off", "list.bibsel": "off", "list.mesdisp": "off", "list.notesel": "off"}
    txt = requests.get(url, params=p, timeout=60).text
    if "No astronomical object found" in txt: return "", "", ""
    m = re.search(r"Object (.+?)\s+---\s+(\S+)\s+---", txt)
    refs = re.search(r"Bibcodes\s+\d+-\d+\s+\(\)\s+\((\d+)\)", txt) or re.search(r"(\d+)\s+bibcodes?", txt, re.I)
    if m: return m.group(1).strip(), m.group(2), (refs.group(1) if refs else "?")
    # несколько объектов: таблица — берём первую строку
    lines = [l for l in txt.splitlines() if re.match(r"^\s*1\s*\|", l)]
    if lines:
        parts = [x.strip() for x in lines[0].split("|")]
        return parts[2], parts[3], (parts[-1] if parts[-1].isdigit() else "?")
    return "?", "", ""
viz = Vizier(columns=["**"], row_limit=5); viz.VIZIER_SERVER = "vizier.cfa.harvard.edu"

rows = []
for t in cand.index:
    ra, dec = tic.loc[t, "ra"], tic.loc[t, "dec"]
    c = SkyCoord(ra * u.deg, dec * u.deg)
    sim_name = sim_type = sim_refs = ""
    try:
        sim_name, sim_type, sim_refs = simbad_lookup(ra, dec)
    except Exception as e: sim_name = f"ошибка: {e}"
    vsx = ""
    try:
        v = viz.query_region(c, radius=15 * u.arcsec, catalog="B/vsx/vsx")
        if len(v): vsx = f"{v[0]['Name'][0]} ({v[0]['Type'][0]}, P={v[0]['Period'][0]})"
    except Exception as e: vsx = f"ошибка: {e}"
    eb = ""
    try:
        e = viz.query_constraints(catalog="J/ApJS/258/16/tess-ebs", TIC=str(t))
        if len(e): eb = f"да, P={e[0]['Per'][0]}"
    except Exception as ex: eb = f"ошибка: {ex}"
    rows.append(dict(tic=t, cls=cand.loc[t, "cls"], ra=round(ra, 5), dec=round(dec, 5),
                     simbad=sim_name, simbad_type=sim_type, refs=sim_refs, vsx=vsx, tess_eb=eb))
res = pd.DataFrame(rows).set_index("tic")
res.to_csv("catalog_check.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
print(res.to_string())

