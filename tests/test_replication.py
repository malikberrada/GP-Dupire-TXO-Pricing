"""Integrity and restart tests for the checkout-level runner."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "reproduce.py").is_file():
    pytest.skip("Source checkout only", allow_module_level=True)
spec = importlib.util.spec_from_file_location("replication", ROOT / "reproduce.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def test_installed_wheel():
    app.installed_sources()


def test_snapshot_checksums():
    assert app.manifest_check(app.REF) > 20


def test_changed_reference_fails(tmp_path):
    data = tmp_path / "test.csv"
    data.write_text("validated")
    (tmp_path / "SHA256SUMS").write_text(f"{app.sha(data)}  test.csv\n")
    assert app.manifest_check(tmp_path) == 1
    data.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        app.manifest_check(tmp_path)


def test_external_file_is_rejected(tmp_path):
    folder = tmp_path / "snapshot"
    folder.mkdir()
    outside = tmp_path / "other"
    outside.write_text("x")
    (folder / "SHA256SUMS").write_text(f"{app.sha(outside)}  ../other\n")
    with pytest.raises(ValueError, match="checksum"):
        app.manifest_check(folder)


def test_output_guard():
    with pytest.raises(ValueError, match="fresh output"):
        app.run(SimpleNamespace(out=app.REF / "run"))


def test_resume_sealed_results(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "provenance", lambda a: {"version": 1})
    args = SimpleNamespace(out=tmp_path, command="paired", resume=True)
    for stage in ("paired", "audit"):
        (tmp_path / stage).mkdir()
        (tmp_path / stage / "test").write_text("original")
    state = dict(
        config={"version": 1},
        status="complete",
        seals={s: app.seal(tmp_path / s) for s in ("paired", "audit")},
    )
    app.save(tmp_path / "progress.json", state)
    app.run(args)
    (tmp_path / "audit" / "test").write_text("edited")
    with pytest.raises(ValueError, match="changed"):
        app.run(args)
    state["seals"] = {}
    app.save(tmp_path / "progress.json", state)
    with pytest.raises(ValueError, match="changed"):
        app.run(args)


def test_status_reads_nested_progress(tmp_path):
    job = tmp_path / "bench/01cp-1/native"
    job.mkdir(parents=True)
    app.save(tmp_path / "progress.json", {"status": "running", "phase": "bench"})
    app.save(tmp_path / "bench/status.json", {"folder": "01cp-1"})
    app.save(
        job.parent / "progression.json", {"phase": "native", "title": "Calibration"}
    )
    app.save(job / "status.json", {"step": 3})
    assert app.inspect(tmp_path)["detail"] == {"step": 3}
