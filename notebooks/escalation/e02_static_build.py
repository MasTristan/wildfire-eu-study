"""Build static.parquet: relief, population, road density and land cover on the
5 km disk around each fire centroid.

    uv run python notebooks/escalation/e02_static_build.py   # after e02_static_download.py

Needs WILDFIRE_BRONZE, WILDFIRE_GOLD_STAR and WILDFIRE_INTERIM (see src/lake.py).
The output is <WILDFIRE_INTERIM>/escalation/static.parquet. Of each fire, only
the identifier, the start year and the centroid are used.

Method:
- the disk is drawn in EPSG:3035 and covered by a regular lattice of points;
- relief: GLO-90 interpolated (bilinear) on a 90 m metric grid, slope by Horn's
  3 x 3 operator on that grid; sea points are left out;
- land cover: shares of the land points (sea excluded) of a 100 m lattice, from
  the latest layer strictly older than the fire year; missing when less than half
  of the disk is inside the CORINE coverage or the disk holds no land;
- population: mean density over the disk times the disk area, latest epoch not
  after the fire year;
- roads: mean of the GRIP4 cells over the disk, weighted by the area covered.

Known gap: the redistributed CORINE layers have no data for Turkey, apart from a
strip along its European neighbours (see out/e02_lc_coverage.csv).
"""

from __future__ import annotations

from functools import lru_cache

import common
import e02_static_download as dl
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

OUTPUT = common.lake.INTERIM / "escalation" / "static.parquet"
DISK_KM2 = np.pi * (dl.RADIUS_M / 1000) ** 2
DEM_STEP = 90.0
LC_STEP = 100.0
MIN_COVERAGE = 0.5
SEA = 523
# the layers store the rank of the class in the CORINE nomenclature (1 = 111 ... 44 = 523, legend
# clc_legend_qgis_raster.qml of the Zenodo record); anything else is outside the coverage
CLC_CODES = (111, 112, 121, 122, 123, 124, 131, 132, 133, 141, 142, 211, 212, 213, 221, 222, 223, 231, 241, 242,
             243, 244, 311, 312, 313, 321, 322, 323, 324, 331, 332, 333, 334, 335, 411, 412, 421, 422, 423, 511,
             512, 521, 522, 523)
CODE_OF = np.zeros(256, dtype="int16")
CODE_OF[1:len(CLC_CODES) + 1] = CLC_CODES
LC_CLASSES = {
    "lc_broadleaf": (311,),
    "lc_conifer": (312,),
    "lc_mixed": (313,),
    "lc_shrub_sclero": (322, 323),  # moors and heathland, sclerophyllous vegetation
    "lc_transitional": (324,),
    "lc_grass": (321,),  # natural grassland; pastures (231) count as agriculture
    "lc_agri": (211, 212, 213, 221, 222, 223, 231, 241, 242, 243, 244),
    "lc_artificial": (111, 112, 121, 122, 123, 124, 131, 132, 133, 141, 142),
    # open spaces with little vegetation, wetlands and inland or coastal water
    "lc_other": (331, 332, 333, 334, 335, 411, 412, 421, 422, 423, 511, 512, 521, 522),
}
RELIEF = ["elev_mean", "elev_std", "slope_mean"]
COLUMNS = ["fire_id", *RELIEF, "pop_sum", "road_density", *LC_CLASSES, "lc_vintage", "pop_epoch"]


def lc_vintage(year: np.ndarray) -> np.ndarray:
    """Latest land cover layer strictly before the fire year."""
    return np.where(year > dl.CLC_VINTAGES[1], dl.CLC_VINTAGES[1], dl.CLC_VINTAGES[0])


def pop_epoch(year: np.ndarray) -> np.ndarray:
    """Latest population epoch not after the fire year."""
    return np.where(year >= dl.POP_EPOCHS[1], dl.POP_EPOCHS[1], dl.POP_EPOCHS[0])


def lattice(step: float, margin: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """East and north offsets of a square grid over the disk, and the in-disk mask."""
    n = int(np.ceil(dl.RADIUS_M / step)) + margin
    offsets = np.arange(-n, n + 1) * step
    dx, dy = np.meshgrid(offsets, offsets[::-1])
    return dx, dy, np.hypot(dx, dy) <= dl.RADIUS_M


class Dem:
    """GLO-90 tiles, sampled at geographic points. Pixel centres of tile (lat, lon)
    run from lon eastwards and from lat + 1 southwards, one step short of the next tile."""

    def __init__(self):
        self.paths = {p.stem: p for p in (dl.STATIC / "dem").glob("*.tif")}
        if not self.paths:
            raise FileNotFoundError(f"no DEM tile in {dl.STATIC / 'dem'}")
        self.raw = lru_cache(maxsize=96)(self._raw)
        self.padded = lru_cache(maxsize=48)(self._padded)

    def _raw(self, lat: int, lon: int) -> np.ndarray | None:
        path = self.paths.get(dl.tile_name(lat, lon))
        if path is None:
            return None
        with rasterio.open(path) as ds:
            t = ds.transform
            if not (np.isclose(t.c + t.a / 2, lon, atol=1e-6) and np.isclose(t.f + t.e / 2, lat + 1, atol=1e-6)):
                raise ValueError(f"unexpected georeferencing in {path.name}: {t}")
            return ds.read(1).astype("float32")

    def _nearest(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Nearest pixel, 0 where no tile exists: used to pad a tile with its neighbours."""
        out = np.zeros(len(lon), dtype="float32")
        keys = np.stack([np.ceil(lat) - 1, np.floor(lon)], axis=1).astype(int)
        for la, lo in np.unique(keys, axis=0):
            a = self.raw(int(la), int(lo))
            if a is None:
                continue
            sel = (keys[:, 0] == la) & (keys[:, 1] == lo)
            h, w = a.shape
            i = np.clip(np.round((la + 1 - lat[sel]) * h).astype(int), 0, h - 1)
            j = np.clip(np.round((lon[sel] - lo) * w).astype(int), 0, w - 1)
            out[sel] = a[i, j]
        return out

    def _padded(self, lat: int, lon: int) -> np.ndarray | None:
        a = self.raw(lat, lon)
        if a is None:
            return None
        h, w = a.shape
        out = np.empty((h + 1, w + 1), dtype="float32")
        out[:h, :w] = a
        out[:h, w] = self._nearest(np.full(h, lon + 1.0), lat + 1 - np.arange(h) / h)
        out[h, :] = self._nearest(lon + np.arange(w + 1) / w, np.full(w + 1, float(lat)))
        return out

    def sample(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Bilinear elevation; NaN where no tile exists."""
        out = np.full(lon.shape, np.nan)
        tla, tlo = np.ceil(lat).astype(int) - 1, np.floor(lon).astype(int)
        code = tla * 1000 + tlo
        for c in np.unique(code):
            sel = code == c
            la, lo = int(tla[sel][0]), int(tlo[sel][0])
            a = self.padded(la, lo)
            if a is None:
                continue
            h, w = a.shape[0] - 1, a.shape[1] - 1
            i, j = (la + 1 - lat[sel]) * h, (lon[sel] - lo) * w
            i0 = np.clip(i.astype(int), 0, h - 1)
            j0 = np.clip(j.astype(int), 0, w - 1)
            fi, fj = i - i0, j - j0
            out[sel] = ((a[i0, j0] * (1 - fj) + a[i0, j0 + 1] * fj) * (1 - fi)
                        + (a[i0 + 1, j0] * (1 - fj) + a[i0 + 1, j0 + 1] * fj) * fi)
        return out


def horn_slope(z: np.ndarray, step: float) -> np.ndarray:
    """Slope in degrees on the inner cells of a north-up metric grid."""
    a, b, c = z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:]
    d, f = z[1:-1, :-2], z[1:-1, 2:]
    g, h, i = z[2:, :-2], z[2:, 1:-1], z[2:, 2:]
    dzdx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * step)
    dzdy = ((a + 2 * b + c) - (g + 2 * h + i)) / (8 * step)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy)))


class LandCover:
    """One CORINE layer, read window by window around each disk."""

    def __init__(self, vintage: int):
        self.ds = rasterio.open(dl.STATIC / "clc" / f"CLC_Annual_TS_{vintage}.tif")
        t = self.ds.transform
        if self.ds.crs.to_epsg() != 3035 or not (np.isclose(t.a, LC_STEP) and np.isclose(t.e, -LC_STEP)):
            raise ValueError(f"unexpected land cover grid: {self.ds.crs}, {t}")

    def window(self, x: float, y: float, half: float) -> tuple[np.ndarray, float, float]:
        """CORINE codes around (x, y), 0 outside the coverage, and the window's north-west corner."""
        t = self.ds.transform
        col = int(np.floor((x - half - t.c) / LC_STEP))
        row = int(np.floor((t.f - y - half) / LC_STEP))
        size = int(np.ceil(2 * half / LC_STEP)) + 2
        a = self.ds.read(1, window=Window(col, row, size, size), boundless=True, fill_value=self.ds.nodata)
        return CODE_OF[a], t.c + col * LC_STEP, t.f - row * LC_STEP

    @staticmethod
    def pick(window: tuple[np.ndarray, float, float], x: np.ndarray, y: np.ndarray) -> np.ndarray:
        a, west, north = window
        return a[((north - y) // LC_STEP).astype(int), ((x - west) // LC_STEP).astype(int)]


def lc_shares(codes: np.ndarray) -> tuple[dict[str, float], float]:
    """Shares of each group among land points, and the share of points inside the coverage."""
    inside = codes > 0
    land = codes[inside & (codes != SEA)]
    coverage = float(inside.mean())
    if coverage < MIN_COVERAGE or land.size == 0:
        return dict.fromkeys(LC_CLASSES, np.nan), coverage
    return {name: float(np.isin(land, group).mean()) for name, group in LC_CLASSES.items()}, coverage


class Population:
    """One GHS-POP epoch (people per 1 km2 pixel), the part covering the study area."""

    def __init__(self, epoch: int, bounds: tuple[float, float, float, float]):
        path = dl.STATIC / "ghs_pop" / f"{dl.GHS_NAME.format(epoch=epoch)}_V1_0.tif"
        with rasterio.open(path) as ds:
            if not (np.isclose(ds.transform.a, 1000) and np.isclose(ds.transform.e, -1000)):
                raise ValueError(f"unexpected population grid: {ds.transform}")
            self.crs = ds.crs.to_wkt()
            w = rasterio.windows.from_bounds(*bounds, transform=ds.transform).round_offsets().round_lengths()
            a = ds.read(1, window=w).astype("float64")
            a[(a == ds.nodata) | (a < 0)] = 0.0  # nodata lies outside the land mask
            self.values, self.transform = a, ds.window_transform(w)

    def disk_sum(self, x: np.ndarray, y: np.ndarray) -> float:
        t = self.transform
        i = ((t.f - y) // 1000).astype(int)
        j = ((x - t.c) // 1000).astype(int)
        if i.min() < 0 or j.min() < 0:
            raise IndexError("disk outside the population window")
        return float(self.values[i, j].mean() * DISK_KM2)  # 1 pixel = 1 km2 (equal area grid)


class Roads:
    """GRIP4 total road density (m of road per km2), 5 arc minutes."""

    def __init__(self):
        with rasterio.open(dl.STATIC / "grip4" / dl.GRIP_GRID) as ds:
            a = ds.read(1).astype("float64")
            if ds.nodata is not None:
                a[a == ds.nodata] = np.nan
            self.values, self.transform = a, ds.transform

    def disk_mean(self, lon: np.ndarray, lat: np.ndarray) -> float:
        t = self.transform
        v = self.values[((lat - t.f) // t.e).astype(int), ((lon - t.c) // t.a).astype(int)]
        return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def build(points: pd.DataFrame, progress: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Static variables for rows (fire_id, year, lon, lat); also the land cover coverage per row."""
    to_metric = Transformer.from_crs("EPSG:4326", common.METRIC_CRS, always_xy=True)
    to_geo = Transformer.from_crs(common.METRIC_CRS, "EPSG:4326", always_xy=True)
    x, y = to_metric.transform(points["lon"].to_numpy(), points["lat"].to_numpy())
    year = points["year"].to_numpy()
    vintage, epoch = lc_vintage(year), pop_epoch(year)

    dem = Dem()
    cover = {v: LandCover(v) for v in np.unique(vintage)}
    roads = Roads()
    with rasterio.open(dl.STATIC / "ghs_pop" / f"{dl.GHS_NAME.format(epoch=dl.POP_EPOCHS[0])}_V1_0.tif") as ds:
        to_pop = Transformer.from_crs("EPSG:4326", ds.crs.to_wkt(), always_xy=True)
    px, py = to_pop.transform(points["lon"].to_numpy(), points["lat"].to_numpy())
    pad = 4 * dl.RADIUS_M  # the equal-area grid stretches distances away from its central meridian
    bounds = (px.min() - pad, py.min() - pad, px.max() + pad, py.max() + pad)
    people = {e: Population(int(e), bounds) for e in np.unique(epoch)}

    rx, ry, relief_disk = lattice(DEM_STEP, margin=1)  # one ring more than the disk, for the slope
    cx, cy, cover_disk = lattice(LC_STEP)
    cx, cy = cx[cover_disk], cy[cover_disk]
    inner = relief_disk[1:-1, 1:-1]
    half = np.abs(rx).max()

    values = {c: np.full(len(points), np.nan) for c in [*RELIEF, "pop_sum", "road_density", *LC_CLASSES]}
    coverage = np.zeros(len(points))
    # neighbouring fires one after the other, so that tiles and raster blocks stay cached
    order = np.lexsort((points["lon"].to_numpy(), np.floor(points["lat"].to_numpy())))
    for done, k in enumerate(order, 1):
        layer = cover[vintage[k]]
        window = layer.window(x[k], y[k], half)
        shares, coverage[k] = lc_shares(layer.pick(window, x[k] + cx, y[k] + cy))
        for name, share in shares.items():
            values[name][k] = share

        gx, gy = x[k] + rx, y[k] + ry
        lon, lat = to_geo.transform(gx, gy)
        z = dem.sample(lon, lat)
        codes = layer.pick(window, gx, gy)
        sea = (codes == SEA) | ((codes == 0) & (z == 0))
        land = inner & ~sea[1:-1, 1:-1]
        elevation = z[1:-1, 1:-1][land]
        elevation = elevation[np.isfinite(elevation)]
        if elevation.size:
            values["elev_mean"][k], values["elev_std"][k] = elevation.mean(), elevation.std()
        slope = horn_slope(z, DEM_STEP)[land]
        slope = slope[np.isfinite(slope)]
        if slope.size:
            values["slope_mean"][k] = slope.mean()

        dlon, dlat = lon[relief_disk], lat[relief_disk]
        values["road_density"][k] = roads.disk_mean(dlon, dlat)
        values["pop_sum"][k] = people[epoch[k]].disk_sum(*to_pop.transform(dlon, dlat))
        if progress and (done % 2000 == 0 or done == len(points)):
            print(f"  {done}/{len(points)} fires", flush=True)

    table = pd.DataFrame({"fire_id": points["fire_id"].to_numpy(), **values,
                          "lc_vintage": vintage.astype("int16"), "pop_epoch": epoch.astype("int16")})
    return table[COLUMNS], coverage


def main() -> None:
    fires = dl.fires()
    print(f"{len(fires)} fires")
    table, coverage = build(fires, progress=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(OUTPUT, index=False)
    print(f"written: {OUTPUT} ({len(table)} rows)")

    country = pd.read_parquet(common.EVENTS, columns=["fire_event_key", "country_key"])
    status = pd.DataFrame({
        "country": fires["fire_id"].map(country.set_index("fire_event_key")["country_key"]),
        "fires": 1,
        "lc_full": coverage > 0.999,
        "lc_partial": (coverage <= 0.999) & table["lc_other"].notna().to_numpy(),
        "lc_missing": table["lc_other"].isna().to_numpy(),
    })
    common.write(status.groupby("country", as_index=False).sum(), "e02_lc_coverage.csv")


if __name__ == "__main__":
    main()
