"""Download the static layers of the escalation question: relief, population,
road density and land cover. Anonymous downloads only, no account and no key.

    uv run python notebooks/escalation/e02_static_download.py

Files go to <WILDFIRE_BRONZE>/escalation/static. WILDFIRE_BRONZE and
WILDFIRE_GOLD_STAR locate the inputs (see src/lake.py). The run stops before
downloading anything if the planned total exceeds the cap. Files already on
disk with the expected size are kept.
"""

from __future__ import annotations

import hashlib
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import common
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer

STATIC = common.lake.BRONZE / "escalation" / "static"
RADIUS_M = 5000.0
CAP_BYTES = 5_000_000_000

DEM_ROOT = "https://copernicus-dem-90m.s3.eu-central-1.amazonaws.com"
DEM_TILE = "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM"
GHS_ROOT = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A"
GHS_NAME = "GHS_POP_E{epoch}_GLOBE_R2023A_54009_1000"
GRIP_URL = "https://zenodo.org/records/6420961/files/GRIP4_density_total.zip"
CLC_ROOT = "https://zenodo.org/records/12696960/files"
GRIP_GRID = "grip4_total_dens_m_km2.asc"  # the archive also holds the land area of each cell
POP_EPOCHS = (2015, 2020)
CLC_VINTAGES = (2012, 2018)
# md5 published by Zenodo
MD5 = {
    "GRIP4_density_total.zip": "24d3ed5c079f7a898fbc4a5d68be337a",
    "CLC_Annual_TS_2012.tif": "b4afabbb163df7a094fcaefa878a6057",
    "CLC_Annual_TS_2018.tif": "9a0276a2212c05bfe0c7675c0ede5274",
}

SOURCES = {
    "dem": ("Copernicus DEM GLO-90, version 2021, issu de TanDEM-X (AWS open data)",
            "Licence Copernicus DEM GLO-90 (libre et gratuite)",
            "produced using Copernicus WorldDEM-90 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space "
            "GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved"),
    "ghs_pop": ("GHS-POP R2023A, 1 km Mollweide, epoques 2015 et 2020",
                "CC BY 4.0 (copyright.txt du serveur JRC)", "(c) European Union, GHSL, GHS-POP R2023A"),
    "grip4": ("GRIP4, version 4 publiee en 2018, densite routiere totale, 5 arcmin (Zenodo 6420961)",
              "contradictoire : champ de la notice CC BY 4.0, texte de la description CC0 ; traitee en CC BY 4.0",
              "Meijer et al. 2018, doi 10.1088/1748-9326/aabd42 ; doi 10.5281/zenodo.6420961"),
    "clc": ("CORINE Land Cover, couches de comptabilite 2012 et 2018 100 m, redistribuees par LAMASUS (Zenodo 12696960)",
            "CC BY 4.0 (notice Zenodo) ; politique de donnees Copernicus Land Monitoring Service",
            "European Union's Copernicus Land Monitoring Service information ; See et al., doi 10.5281/zenodo.12696960"),
}


@dataclass(frozen=True)
class Item:
    source: str
    url: str
    path: Path


def fires() -> pd.DataFrame:
    """The population as (fire_id, year, lon, lat): identifiers, start year and centroid only."""
    ids = set("EFFIS_" + common.population(common.load_perimeters())["id"])
    events = pd.read_parquet(common.EVENTS,
                             columns=["fire_event_key", "firedate_key", "centroid_lon", "centroid_lat"])
    df = events[events["fire_event_key"].isin(ids)]
    if len(df) != len(ids) or df["fire_event_key"].duplicated().any():
        raise ValueError(f"{len(ids)} fires in the population, {len(df)} rows found in fact_fireevent")
    out = pd.DataFrame({"fire_id": df["fire_event_key"], "year": df["firedate_key"].dt.year,
                        "lon": df["centroid_lon"], "lat": df["centroid_lat"]})
    return out.sort_values("fire_id", ignore_index=True)


def tile_name(lat: int, lon: int) -> str:
    return DEM_TILE.format(ns="N" if lat >= 0 else "S", lat=abs(lat), ew="E" if lon >= 0 else "W", lon=abs(lon))


def dem_tiles(df: pd.DataFrame, margin_m: float = 500.0, margin_deg: float = 0.01) -> list[str]:
    """Names of the 1 degree tiles under the square around each disk (existing or not)."""
    to_metric = Transformer.from_crs("EPSG:4326", common.METRIC_CRS, always_xy=True)
    to_geo = Transformer.from_crs(common.METRIC_CRS, "EPSG:4326", always_xy=True)
    x, y = to_metric.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    edge = np.linspace(-1, 1, 5) * (RADIUS_M + margin_m)
    dx, dy = (a.ravel() for a in np.meshgrid(edge, edge))
    lon, lat = to_geo.transform(x[:, None] + dx, y[:, None] + dy)
    names: set[str] = set()
    for w, e, s, n in zip(lon.min(1) - margin_deg, lon.max(1) + margin_deg,
                          lat.min(1) - margin_deg, lat.max(1) + margin_deg, strict=True):
        names |= {tile_name(la, lo) for la in range(int(np.floor(s)), int(np.floor(n)) + 1)
                  for lo in range(int(np.floor(w)), int(np.floor(e)) + 1)}
    return sorted(names)


def plan(session: requests.Session, df: pd.DataFrame) -> list[Item]:
    r = session.get(f"{DEM_ROOT}/tileList.txt", timeout=120)
    r.raise_for_status()
    existing = set(r.text.split())
    wanted = dem_tiles(df)
    tiles = [n for n in wanted if n in existing]
    print(f"DEM: {len(wanted)} tiles under the disks, {len(tiles)} published (the others are open sea or absent)")
    items = [Item("dem", f"{DEM_ROOT}/{n}/{n}.tif", STATIC / "dem" / f"{n}.tif") for n in tiles]
    for epoch in POP_EPOCHS:
        name = GHS_NAME.format(epoch=epoch)
        items.append(Item("ghs_pop", f"{GHS_ROOT}/{name}/V1-0/{name}_V1_0.zip", STATIC / "ghs_pop" / f"{name}_V1_0.zip"))
    items.append(Item("grip4", GRIP_URL, STATIC / "grip4" / "GRIP4_density_total.zip"))
    for vintage in CLC_VINTAGES:
        name = f"CLC_Annual_TS_{vintage}.tif"
        items.append(Item("clc", f"{CLC_ROOT}/{name}?download=1", STATIC / "clc" / name))
    return items


def remote_size(session: requests.Session, item: Item) -> int:
    if item.path.exists() and item.source in ("clc", "grip4"):
        return item.path.stat().st_size  # checked by md5 below
    r = session.head(item.url, timeout=120, allow_redirects=True)
    r.raise_for_status()
    if "Content-Length" not in r.headers:
        raise ValueError(f"no size announced for {item.url}")
    return int(r.headers["Content-Length"])


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(session: requests.Session, item: Item, size: int) -> None:
    if not (item.path.exists() and item.path.stat().st_size == size):
        item.path.parent.mkdir(parents=True, exist_ok=True)
        part = item.path.with_name(item.path.name + ".part")
        for attempt in range(1, 4):
            try:
                with session.get(item.url, stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with part.open("wb") as fh:
                        for block in r.iter_content(1 << 20):
                            fh.write(block)
                if part.stat().st_size != size:
                    raise OSError(f"{part.name}: {part.stat().st_size} bytes instead of {size}")
                break
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
        part.replace(item.path)
    expected = MD5.get(item.path.name)
    if expected and md5(item.path) != expected:
        raise ValueError(f"md5 mismatch for {item.path}")


def extract(archive: Path, suffix: str) -> Path:
    """Extract the single member ending in `suffix` next to the archive, under its base name."""
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.namelist() if m.lower().endswith(suffix)]
        if len(members) != 1:
            raise ValueError(f"{archive.name}: expected one {suffix} member, found {members}")
        target = archive.parent / Path(members[0]).name
        if not (target.exists() and target.stat().st_size == z.getinfo(members[0]).file_size):
            with z.open(members[0]) as src, target.open("wb") as dst:
                for block in iter(lambda: src.read(1 << 20), b""):
                    dst.write(block)
    return target


def main() -> None:
    df = fires()
    print(f"{len(df)} fires")
    session = requests.Session()
    retries = requests.adapters.Retry(total=5, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retries, pool_maxsize=8))
    session.headers["User-Agent"] = "wildfire-eu-study (research)"
    items = plan(session, df)
    with ThreadPoolExecutor(max_workers=8) as pool:
        sizes = list(pool.map(lambda i: remote_size(session, i), items))
    total = sum(sizes)
    print(f"planned: {len(items)} files, {total / 1e9:.2f} GB")
    if total > CAP_BYTES:
        raise SystemExit(f"planned download {total / 1e9:.2f} GB is above the {CAP_BYTES / 1e9:.0f} GB cap: stopping")
    done = 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(lambda a: fetch(session, *a), zip(items, sizes, strict=True)):
            done += 1
            if done % 100 == 0 or done == len(items):
                print(f"  {done}/{len(items)} files", flush=True)
    for epoch in POP_EPOCHS:
        extract(STATIC / "ghs_pop" / f"{GHS_NAME.format(epoch=epoch)}_V1_0.zip", ".tif")
    extract(STATIC / "grip4" / "GRIP4_density_total.zip", GRIP_GRID)

    rows = []
    for source, (name, licence, attribution) in SOURCES.items():
        chosen = [(i, s) for i, s in zip(items, sizes, strict=True) if i.source == source]
        url = f"{DEM_ROOT}/<tuile>/<tuile>.tif" if source == "dem" else " ".join(i.url for i, _ in chosen)
        fetched_on = max(date.fromtimestamp(i.path.stat().st_mtime) for i, _ in chosen)
        rows.append({"source": source, "name": name, "files": len(chosen), "bytes": sum(s for _, s in chosen),
                     "downloaded_on": fetched_on.isoformat(), "licence": licence, "attribution": attribution,
                     "url": url})
    common.write(pd.DataFrame(rows), "e02_downloads.csv")


if __name__ == "__main__":
    main()
