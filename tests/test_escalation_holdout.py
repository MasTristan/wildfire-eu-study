"""The 2024-2025 lock, the prerequisites of a real run and the data manifest (C8)."""

import subprocess

import m00_spec as spec
import m05_holdout as holdout
import m06_pipeline as pipeline
import m08_run as program
import m09_pretraining as pretraining
import m10_synthetic as synthetic
import pytest
from m00_spec import CheckFailed
from m05_holdout import HoldoutLocked


def test_the_holdout_needs_the_flag_and_a_token(tmp_path):
    with pytest.raises(HoldoutLocked, match="single-pass"):
        holdout.open_single_pass(False, lambda: "abc", tmp_path / "holdout")
    with pytest.raises(HoldoutLocked):
        holdout.Token(tmp_path, 1, object())
    for years in ([2024], [2023, 2025]):
        with pytest.raises(HoldoutLocked):
            holdout.require_open(years, None)
    holdout.require_open([2022, 2023], None)
    assembly = synthetic.synthetic_assembly(fires_per_year=40)
    analyses = pipeline.available_analyses(assembly, ["main"])
    with pytest.raises(HoldoutLocked):
        pipeline.predict_all(assembly, spec.HOLDOUT_SPLIT, synthetic.SMALL_SETTINGS, analyses)
    with pytest.raises(HoldoutLocked):
        program.run_program(assembly, spec.HOLDOUT_SPLIT, synthetic.SMALL_SETTINGS)
    rows = assembly.frame[assembly.frame["year"] == 2024]
    with pytest.raises(HoldoutLocked):
        pipeline.evaluate(rows, rows["y500"].to_numpy(), {}, spec.ANALYSES["main"], 0.1, synthetic.SMALL_SETTINGS)


def test_a_second_pass_is_refused_and_an_early_stop_is_logged(tmp_path):
    out = tmp_path / "holdout"

    def failing() -> str:
        raise CheckFailed("not ready")

    with pytest.raises(CheckFailed):
        holdout.open_single_pass(True, failing, out)
    assert not out.exists() and not holdout.attempts_log(out).exists()
    first = holdout.open_single_pass(True, lambda: "abc", out)
    # stopped before anything was written: it may start again, and the verdict will know
    again = holdout.open_single_pass(True, lambda: "def", out)
    assert (first.attempts, again.attempts) == (1, 2) and not out.exists()
    holdout.seal(again, {"verdict.md": lambda path: path.write_text("done", encoding="utf-8")})
    assert (out / holdout.MARKER).exists() and (out / "verdict.md").read_text(encoding="utf-8") == "done"
    with pytest.raises(HoldoutLocked, match="second pass"):
        holdout.open_single_pass(True, lambda: "abc", out)
    with pytest.raises(HoldoutLocked, match="second pass"):
        holdout.seal(first, {})


def test_an_empty_output_folder_is_enough_to_refuse(tmp_path):
    (tmp_path / "holdout").mkdir()
    with pytest.raises(HoldoutLocked, match="second pass"):
        holdout.open_single_pass(True, lambda: "abc", tmp_path / "holdout")


def test_the_pass_needs_a_clean_pushed_tree(tmp_path):
    work, remote = tmp_path / "work", tmp_path / "remote.git"

    def git(*args: str, cwd=work) -> None:
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)

    work.mkdir()
    git("init", "--bare", str(remote), cwd=tmp_path)
    git("init")
    (work / "a.txt").write_text("a", encoding="utf-8")
    with pytest.raises(HoldoutLocked, match="clean"):
        holdout.pushed_commit(work)
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", "commit", "-m", "a")
    with pytest.raises(HoldoutLocked, match="push"):
        holdout.pushed_commit(work)
    git("remote", "add", "origin", str(remote))
    git("push", "origin", "HEAD:refs/heads/main")
    assert len(holdout.pushed_commit(work)) == 40


def test_real_runs_wait_for_the_recorded_checks_and_the_manifest(tmp_path):
    where = {"bronze": tmp_path, "tables": tmp_path}
    names = ["bronze:perimeters.geojson", "tables:static.csv"]
    (tmp_path / "perimeters.geojson").write_text("{}", encoding="utf-8")
    (tmp_path / "static.csv").write_text("x", encoding="utf-8")
    report, manifest = tmp_path / "checks.md", tmp_path / "manifest.csv"
    with pytest.raises(CheckFailed, match="section 2"):
        pretraining.prerequisites(report=report, manifest=manifest)
    report.write_text(f"## Météo {pretraining.TODO}", encoding="utf-8")
    with pytest.raises(CheckFailed, match="section 2"):
        pretraining.prerequisites(report=report, manifest=manifest)
    report.write_text("complete", encoding="utf-8")
    with pytest.raises(CheckFailed, match="C8"):
        pretraining.prerequisites(report=report, manifest=manifest)
    with pytest.raises(CheckFailed, match="section 9"):
        pretraining.prerequisites([tmp_path / "EXPLORATORY.md"], report=report, manifest=manifest)

    pretraining.build_manifest(names, where, {"fires": 3}).to_csv(manifest, index=False)
    pretraining.verify_manifest(manifest, where, names)
    with pytest.raises(CheckFailed, match="files differ"):
        pretraining.verify_manifest(manifest, where, [*names, "tables:weather.csv"])
    (tmp_path / "static.csv").write_text("y", encoding="utf-8")
    with pytest.raises(CheckFailed, match="changed"):
        pretraining.verify_manifest(manifest, where, names)
    with pytest.raises(CheckFailed, match="missing"):
        pretraining.build_manifest(["tables:weather.csv"], where, {})
