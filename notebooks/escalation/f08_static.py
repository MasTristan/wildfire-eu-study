"""Q6, static variables at the start point: what is on disk, and the size of what
would have to be fetched (HEAD requests only, nothing is downloaded).

    uv run python notebooks/escalation/f08_static.py     # needs f06 outputs
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import common
import numpy as np
import pandas as pd
import requests
import xarray as xr

REMOTE = {
    "GHS-POP R2023A 1 km, epoque 2015": "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/"
        "GHS_POP_E2015_GLOBE_R2023A_54009_1000/V1-0/GHS_POP_E2015_GLOBE_R2023A_54009_1000_V1_0.zip",
    "GHS-POP R2023A 1 km, epoque 2020": "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/"
        "GHS_POP_E2020_GLOBE_R2023A_54009_1000/V1-0/GHS_POP_E2020_GLOBE_R2023A_54009_1000_V1_0.zip",
    "GRIP4 densite routiere totale 5 arcmin": "https://zenodo.org/records/6420961/files/GRIP4_density_total.zip",
    "OpenStreetMap Europe (extrait Geofabrik)": "https://download.geofabrik.de/europe-latest.osm.pbf",
}
DEM = "https://copernicus-dem-90m.s3.eu-central-1.amazonaws.com/{name}/{name}.tif"
LOCAL_PATTERNS = ["*corine*", "*clc*", "*dem*.tif", "*ghs*", "*worldpop*", "*grip*", "*road*", "*.osm.pbf",
                  "*land_cover*", "*landcover*", "*natura*"]


def local_inventory(pop: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for path in sorted(common.SPIKE_RAW.glob("static_*.nc")):
        with xr.open_dataset(path) as ds:
            variables = " ".join(v for v in ds.data_vars)
            lat, lon = ds["latitude"].values, ds["longitude"].values
        inside = pop["lat"].between(lat.min(), lat.max()) & pop["lon"].between(lon.min(), lon.max())
        rows.append({"item": path.name, "detail": f"champs statiques ERA5 0.25 deg : {variables}",
                     "mb": path.stat().st_size / 1e6, "share_of_population_inside": float(inside.mean())})
    roots = [common.lake.BRONZE, common.lake.GOLD_STAR.parent.parent]
    for pattern in LOCAL_PATTERNS:
        hits = sorted({p for root in roots if root.exists() for p in root.rglob(pattern) if p.is_file()})
        rows.append({"item": f"recherche {pattern}", "detail": " ".join(p.name for p in hits[:5]) or "aucun fichier",
                     "mb": sum(p.stat().st_size for p in hits) / 1e6, "share_of_population_inside": np.nan})
    return pd.DataFrame(rows)


def head(session: requests.Session, url: str) -> tuple[int, float]:
    r = session.head(url, timeout=90, allow_redirects=True)
    size = float(r.headers.get("Content-Length", "nan")) if r.status_code == 200 else float("nan")
    return r.status_code, size


def remote_sizes(session: requests.Session) -> pd.DataFrame:
    rows = []
    for item, url in REMOTE.items():
        status, size = head(session, url)
        rows.append({"measured_on": date.today().isoformat(), "item": item, "files": 1, "http_status": status,
                     "mb": size / 1e6, "url": url})
    return pd.DataFrame(rows)


def dem_tiles(pop: pd.DataFrame, buffer_deg: float = 0.05) -> list[str]:
    """Names of the 1 degree GLO-90 tiles touched by a small box around each start point."""
    corners = {(int(np.floor(la + dy)), int(np.floor(lo + dx)))
               for la, lo in zip(pop["lat"], pop["lon"], strict=True)
               for dy in (-buffer_deg, buffer_deg) for dx in (-buffer_deg, buffer_deg)}
    return [f"Copernicus_DSM_COG_30_{'N' if la >= 0 else 'S'}{abs(la):02d}_00_{'E' if lo >= 0 else 'W'}{abs(lo):03d}_00_DEM"
            for la, lo in sorted(corners)]


def dem_size(session: requests.Session, pop: pd.DataFrame) -> pd.DataFrame:
    names = dem_tiles(pop)
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(lambda n: head(session, DEM.format(name=n)), names))
    sizes = np.array([s for _, s in answers])
    found = sum(code == 200 for code, _ in answers)
    return pd.DataFrame([{"measured_on": date.today().isoformat(), "item": "Copernicus DEM GLO-90, tuiles des points de depart",
                          "files": len(names), "http_status": f"200: {found}, autres: {len(names) - found}",
                          "mb": float(np.nansum(sizes) / 1e6), "url": DEM}])


def arco_static() -> pd.DataFrame:
    t = pd.read_csv(common.OUT / "f06_arco_mb_per_hour.csv")
    s = t[t["kind"] == "static"]
    return pd.DataFrame([{"measured_on": date.today().isoformat(),
                          "item": f"ERA5 statique mondial depuis ARCO ({len(s)} champs, une heure)",
                          "files": len(s), "http_status": "voir f06", "mb": float(s["mb_per_hour"].sum()), "url": "ARCO-ERA5"}])


def main() -> None:
    pop = common.population(common.load_perimeters(), years=common.ALL_YEARS)
    common.write(local_inventory(pop), "f08_local_inventory.csv")
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=5))
    session.headers["User-Agent"] = "wildfire-eu-study (research)"
    common.write(pd.concat([remote_sizes(session), dem_size(session, pop), arco_static()], ignore_index=True),
                 "f08_download_sizes.csv")


if __name__ == "__main__":
    main()
