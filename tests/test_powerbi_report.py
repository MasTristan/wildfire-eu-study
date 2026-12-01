"""The Power BI report definition (PBIR) is consistent with itself.

`pages.json` lists the pages in display order and each page lives in its own
folder. A name without a folder, or a folder left out of the list, comes from a
partial edit or a partial commit that no linter sees.
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

PAGES = Path(__file__).resolve().parents[1] / "powerbi" / "WildfireEU.Report" / "definition" / "pages"


def assert_page_order_matches_folders(pages_dir: Path) -> None:
    order = json.loads((pages_dir / "pages.json").read_text(encoding="utf-8"))["pageOrder"]
    folders = [p.name for p in pages_dir.iterdir() if p.is_dir()]
    # Sorted lists rather than sets, so a page listed twice fails too.
    assert sorted(order) == sorted(folders), (
        f"pageOrder and page folders differ: listed without a folder {sorted(set(order) - set(folders))}, "
        f"folder not listed {sorted(set(folders) - set(order))}, "
        f"listed twice {sorted({n for n in order if order.count(n) > 1})}"
    )


def test_page_order_matches_page_folders():
    assert_page_order_matches_folders(PAGES)


def _list_a_page_without_folder(pages_dir: Path) -> None:
    path = pages_dir / "pages.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["pageOrder"].append("pgghost")
    path.write_text(json.dumps(meta), encoding="utf-8")


def _add_a_folder_not_listed(pages_dir: Path) -> None:
    (pages_dir / "pgorphan").mkdir()


@pytest.mark.parametrize(
    ("break_report", "message"),
    [
        (_list_a_page_without_folder, r"listed without a folder \['pgghost'\]"),
        (_add_a_folder_not_listed, r"folder not listed \['pgorphan'\]"),
    ],
    ids=["listed_without_folder", "folder_not_listed"],
)
def test_page_order_mismatch_is_detected(tmp_path: Path, break_report: Callable[[Path], None], message: str):
    pages_dir = Path(shutil.copytree(PAGES, tmp_path / "pages"))
    assert_page_order_matches_folders(pages_dir)  # the untouched copy passes: the failure below is the edit's
    break_report(pages_dir)
    with pytest.raises(AssertionError, match=message):
        assert_page_order_matches_folders(pages_dir)
