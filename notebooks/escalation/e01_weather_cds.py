"""Download the hourly ERA5 point series of every 0.25 degree cell holding a fire start.

Dataset `reanalysis-era5-single-levels-timeseries` (CC-BY 4.0): one request
returns the whole period for one grid point, as a zip holding one CSV. Each
answer is kept as received, one file per cell, under
<WILDFIRE_BRONZE>/escalation/era5_ts/. A cell whose file is present and
readable is skipped, so an interrupted run is simply started again. Failed
requests are appended to failures.csv in the same folder and retried in later
passes. When the service rejects a request because too many are queued for this
dataset, the run goes on with one request at a time. It stops by itself when no
cell has completed for two hours.

The period ends on 2026-01-02, past the last study year: fires of late
December 2025 need days up to J+2, and the rain and gusts of a day end with the
stamp at 00:00 of the next one.

Needs a CDS key (src/config.py), the dataset licence accepted on the account,
and the WILDFIRE_BRONZE and WILDFIRE_GOLD_STAR variables of src/lake.py. The
final burnt area is never selected from the population.

    uv run python notebooks/escalation/e01_weather_cds.py --benchmark
    uv run python notebooks/escalation/e01_weather_cds.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, date, datetime
from pathlib import Path

import common
import numpy as np
import pandas as pd

from src import config

DATASET = "reanalysis-era5-single-levels-timeseries"
VARIABLES = {  # column of the CSV answer -> request name
    "t2m": "2m_temperature",
    "d2m": "2m_dewpoint_temperature",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "fg10": "10m_wind_gust_since_previous_post_processing",
    "tp": "total_precipitation",
}
START, END = "2017-12-01", "2026-01-02"
HOURS = pd.date_range(START, f"{END} 23:00", freq="h")
CELL_STEP = 0.25
RAW_DIR = common.lake.BRONZE / "escalation" / "era5_ts"
FAILURES = RAW_DIR / "failures.csv"
STALL_SECONDS = 2 * 3600
PASSES = 4
MAX_CONSECUTIVE_FAILURES = 40
QUEUE_REJECTION = "queued requests"  # in the message of a job refused for exceeding the queue limit
LEVELS = (1, 2, 4)
CELLS_PER_LEVEL = 12
COMPARISON_GROUPS = ("iberie", "balkans_grece", "france_italie")

_local = threading.local()


def fires() -> pd.DataFrame:
    """The study population: identifier of fact_fireevent, start date, centroid and nearest ERA5 cell."""
    pop = common.population(common.load_perimeters())
    out = pd.DataFrame({"fire_id": "EFFIS_" + pop["id"], "date": pop["date"], "group": pop["group"],
                        "lon": pop["lon"].astype("float64"), "lat": pop["lat"].astype("float64")})
    out["cell_lat"] = np.round(out["lat"] / CELL_STEP) * CELL_STEP
    out["cell_lon"] = np.round(out["lon"] / CELL_STEP) * CELL_STEP + 0.0  # no negative zero
    return out.sort_values(["date", "fire_id"]).reset_index(drop=True)


def distinct_cells(table: pd.DataFrame) -> list[tuple[float, float]]:
    cells = table[["cell_lat", "cell_lon"]].drop_duplicates().sort_values(["cell_lat", "cell_lon"])
    return [(float(a), float(b)) for a, b in cells.itertuples(index=False)]


def comparison_cells(table: pd.DataFrame) -> list[tuple[float, float]]:
    """The cell with most fires in each of three country groups, for the check against ARCO-ERA5."""
    out = []
    for group in COMPARISON_GROUPS:
        counts = table[table["group"] == group].groupby(["cell_lat", "cell_lon"]).size()
        lat, lon = counts.sort_values(ascending=False, kind="stable").index[0]
        out.append((float(lat), float(lon)))
    return out


def cell_path(lat: float, lon: float) -> Path:
    return RAW_DIR / f"cell_{lat:+06.2f}_{lon:+07.2f}.zip"


def read_cell(path: Path, lat: float, lon: float) -> pd.DataFrame:
    """Hourly series of one answer, indexed by UTC stamp; raises when it is not the expected cell and period."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        frames = []
        for name in names:
            with z.open(name) as f:
                frames.append(pd.read_csv(f, parse_dates=["valid_time"]).set_index("valid_time"))
    df = pd.concat(frames, axis=1)
    df = df.loc[:, ~df.columns.duplicated()]
    missing = [v for v in (*VARIABLES, "latitude", "longitude") if v not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: columns missing {missing}")
    if not df.index.equals(HOURS):
        raise ValueError(f"{path.name}: {len(df)} stamps, expected {len(HOURS)} hours from {START} to {END}")
    got_lat, got_lon = float(df["latitude"].iloc[0]), float(df["longitude"].iloc[0])
    if abs(got_lat - lat) > 1e-3 or abs((got_lon - lon + 180.0) % 360.0 - 180.0) > 1e-3:
        raise ValueError(f"{path.name}: answered for ({got_lat}, {got_lon}), asked ({lat}, {lon})")
    return df[list(VARIABLES)]


def client():
    if not hasattr(_local, "client"):
        _local.client = config.cds_client("cds", quiet=True, progress=False)
    return _local.client


def fetch(cell: tuple[float, float]) -> float:
    """Download one cell into its final file; returns the seconds the request took."""
    lat, lon = cell
    target = cell_path(lat, lon)
    part = target.with_suffix(".part")
    request = {"variable": list(VARIABLES.values()), "location": {"latitude": lat, "longitude": lon},
               "date": [f"{START}/{END}"], "data_format": "csv"}
    t0 = time.perf_counter()
    client().retrieve(DATASET, request, str(part))
    seconds = time.perf_counter() - t0
    read_cell(part, lat, lon)  # a truncated or unexpected answer must not count as done
    part.replace(target)
    return seconds


def is_done(cell: tuple[float, float]) -> bool:
    path = cell_path(*cell)
    return path.exists() and zipfile.is_zipfile(path)


def log_failure(cell: tuple[float, float], exc: BaseException) -> None:
    new = not FAILURES.exists()
    with FAILURES.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["utc", "cell_lat", "cell_lon", "error"])
        message = " ".join(str(exc).split())[:300]
        w.writerow([datetime.now(UTC).isoformat(timespec="seconds"), *cell, f"{type(exc).__name__}: {message}"])


def run(cells: list[tuple[float, float]], workers: int,
        step_down: bool = False) -> tuple[list[float], list[tuple[float, float]], int]:
    """Fetch `cells` with `workers` requests in flight.

    With `step_down`, a request refused for exceeding the queue limit goes back
    to the queue and the number in flight drops to one. Returns the request
    durations, the failed cells and the number in flight at the end.
    """
    durations: list[float] = []
    failed: list[tuple[float, float]] = []
    start = last_success = time.monotonic()
    consecutive = 0
    pool = ThreadPoolExecutor(max_workers=workers)
    queue = deque(cells)
    running = {}

    def fill() -> None:
        while queue and len(running) < workers:
            cell = queue.popleft()
            running[pool.submit(fetch, cell)] = cell

    fill()
    while running:
        done, _ = wait(running, timeout=60, return_when=FIRST_COMPLETED)
        for future in done:
            cell = running.pop(future)
            exc = future.exception()
            if exc is None:
                durations.append(future.result())
                last_success, consecutive = time.monotonic(), 0
                n = len(durations)
                if n % 25 == 0 or n == len(cells) or len(cells) <= 50:
                    rate = n / (time.monotonic() - start) * 3600
                    left = len(cells) - n - len(failed)
                    print(f"{datetime.now():%H:%M:%S} ok {n}/{len(cells)} failed {len(failed)} "
                          f"{rate:.0f} cells/h, {left / rate:.1f} h left", flush=True)
                continue
            log_failure(cell, exc)
            print(f"{datetime.now():%H:%M:%S} failed {cell}: {type(exc).__name__}: {str(exc)[-200:]}", flush=True)
            if step_down and QUEUE_REJECTION in str(exc):
                queue.appendleft(cell)
                if workers > 1:
                    workers = 1
                    print("queue limit reached: going on with one request at a time", flush=True)
                else:
                    time.sleep(120)
                continue
            failed.append(cell)
            consecutive += 1
            if consecutive >= MAX_CONSECUTIVE_FAILURES:
                print(f"stopping: {consecutive} failures in a row", flush=True)
                os._exit(3)  # request threads cannot be cancelled
            time.sleep(min(60, 2 ** min(consecutive, 6)))
        if time.monotonic() - last_success > STALL_SECONDS:
            print(f"stopping: no cell completed for {STALL_SECONDS / 3600:.0f} h, the CDS queue is blocked", flush=True)
            os._exit(2)
        fill()
    pool.shutdown()
    return durations, failed, workers


def benchmark(table: pd.DataFrame) -> None:
    """Time 12 new cells at 1, 2 then 4 requests in flight; the answers are kept for the full run."""
    cells = distinct_cells(table)
    first = [c for c in comparison_cells(table) if not is_done(c)]
    rest = [c for c in cells if not is_done(c) and c not in first]
    need = len(LEVELS) * CELLS_PER_LEVEL - len(first)
    drawn = first + [rest[k] for k in np.random.default_rng(8).choice(len(rest), need, replace=False)]
    rows = []
    for k, workers in enumerate(LEVELS):
        batch = drawn[k * CELLS_PER_LEVEL:(k + 1) * CELLS_PER_LEVEL]
        print(f"benchmark: {len(batch)} cells, {workers} in flight", flush=True)
        t0 = time.perf_counter()
        durations, failed, _ = run(batch, workers)
        wall = time.perf_counter() - t0
        sizes = [cell_path(*c).stat().st_size / 1e6 for c in batch if is_done(c)]
        rate = len(durations) / wall * 3600
        rows.append({"measured_on": date.today().isoformat(), "workers": workers, "cells": len(batch),
                     "ok": len(durations), "failed": len(failed), "wall_seconds": wall,
                     "mean_request_seconds": float(np.mean(durations)) if durations else np.nan,
                     "max_request_seconds": float(np.max(durations)) if durations else np.nan,
                     "cells_per_hour": rate, "hours_for_all_cells": len(cells) / rate if rate else np.nan,
                     "mean_mb": float(np.mean(sizes)) if sizes else np.nan})
        common.write(pd.DataFrame(rows), "e01_parallel.csv")


def full(table: pd.DataFrame, workers: int) -> int:
    cells = distinct_cells(table)
    todo = [c for c in cells if not is_done(c)]
    already = len(cells) - len(todo)
    print(f"{len(cells)} cells, {already} already on disk, {len(todo)} to fetch, {workers} in flight", flush=True)
    t0 = time.perf_counter()
    requests_failed, in_flight = 0, workers
    for attempt in range(1, PASSES + 1):
        if not todo:
            break
        if attempt > 1:
            print(f"pass {attempt}: retrying {len(todo)} cells", flush=True)
            time.sleep(300)
        _, failed, in_flight = run(todo, in_flight, step_down=True)
        requests_failed += len(failed)
        todo = failed
    wall = time.perf_counter() - t0
    present = [c for c in cells if is_done(c)]
    mb = sum(cell_path(*c).stat().st_size for c in present) / 1e6
    common.write(pd.DataFrame([{
        "finished_on": date.today().isoformat(), "workers": workers, "workers_at_end": in_flight, "cells": len(cells),
        "on_disk_before_this_run": already, "fetched_in_this_run": len(present) - already,
        "failed_requests": requests_failed, "cells_missing": len(todo), "run_hours": wall / 3600,
        "total_gb_on_disk": mb / 1000, "period": f"{START}/{END}",
    }]), "e01_extraction.csv")
    return 1 if todo else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark", action="store_true", help="measure 1, 2 and 4 requests in flight")
    parser.add_argument("--workers", type=int, default=1, help="requests in flight for the full run")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    table = fires()
    if args.benchmark:
        benchmark(table)
        return
    sys.exit(full(table, args.workers))


if __name__ == "__main__":
    main()
