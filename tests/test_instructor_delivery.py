"""Synthetic archive/setup safety checks; never package real participants in tests."""

import importlib.util
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("instructor_delivery", ROOT / "scripts/instructor.py")
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    root = tmp_path / "source with spaces"
    (root / "scripts").mkdir(parents=True)
    entries = {f"artifacts/example/{i}.bin": f"synthetic-{i}".encode() for i in range(6)}
    import hashlib

    (root / "scripts/instructor-runtime.sha256").write_text("".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in entries.items()
    ))
    path = tmp_path / "private runtime.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)
    monkeypatch.setattr(delivery, "ROOT", root)
    monkeypatch.setattr(delivery, "ENV", root / ".venv-instructor")
    return path, entries


def test_archive_install_spaces_hashes_and_no_overwrite(archive):
    path, entries = archive
    expected = delivery.inspect_archive(path, delivery.checksum(path))
    delivery.install_archive(path, expected)
    target = delivery.ROOT / next(iter(entries))
    old = target.stat().st_mtime_ns
    delivery.install_archive(path, expected)
    assert target.stat().st_mtime_ns == old
    target.write_bytes(b"existing different file")
    with pytest.raises(FileExistsError):
        delivery.inspect_archive(path, delivery.checksum(path))
    assert target.read_bytes() == b"existing different file"


@pytest.mark.parametrize("change", ["outer_hash", "contents", "traversal", "duplicate"])
def test_archive_rejects_corruption_and_unapproved_entries(archive, change):
    path, entries = archive
    if change != "outer_hash":
        with zipfile.ZipFile(path, "w") as z:
            for i, (name, data) in enumerate(entries.items()):
                if i == 0 and change == "traversal":
                    name = "../escape.bin"
                if i == 0 and change == "contents":
                    data = b"tampered"
                z.writestr(name, data)
            if change == "duplicate":
                with pytest.warns(UserWarning):
                    z.writestr(next(iter(entries)), b"duplicate")
    sha = "0" * 64 if change == "outer_hash" else delivery.checksum(path)
    with pytest.raises(ValueError):
        delivery.inspect_archive(path, sha)
    assert not (delivery.ROOT / "artifacts").exists()


def test_setup_never_modifies_existing_environment_or_config(archive):
    delivery.ENV.mkdir()
    sentinel = delivery.ENV / "keep"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError, match="already exists"):
        delivery.setup(SimpleNamespace())
    assert sentinel.read_text() == "original"
    sentinel.unlink()
    delivery.ENV.rmdir()
    config = delivery.ROOT / "configs/inference.local.yaml"
    config.parent.mkdir()
    config.write_text("existing")
    with pytest.raises(FileExistsError, match="config already exists"):
        delivery.setup(SimpleNamespace())
    assert config.read_text() == "existing"


def test_exact_python_version_required_before_setup(monkeypatch, capsys):
    monkeypatch.setattr(delivery.platform, "python_version", lambda: "3.11.9")
    assert delivery.main(["verify"]) == 2
    assert "Python 3.11.17 required" in capsys.readouterr().err


def test_public_manifest_matches_unchanged_frozen_contract():
    entries = delivery.runtime_files()
    contract = yaml.safe_load((ROOT / "configs/inference.frozen.yaml").read_text())
    example = yaml.safe_load((ROOT / "configs/inference.example.yaml").read_text())
    from brainage_xai.registration.template import MASK_SHA256, T1_SHA256

    expected = {**contract["artifact_sha256"], "template": T1_SHA256,
                "template_mask": MASK_SHA256}
    assert len(entries) == len(expected) == 6
    for key, sha in expected.items():
        path = (ROOT / "configs" / example[key]).resolve().relative_to(ROOT).as_posix()
        assert entries[path] == sha
