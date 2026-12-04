"""Synthetic-only preview boundaries; no weights, references or participant data."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.preview_fixtures import NOTICE, preview_bundle
from brainage_xai.inference import config, pipeline, reports

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("language", ["en", "tr"])
def test_preview_without_runtime_disables_inference_and_exports(monkeypatch, tmp_path, language):
    def forbidden(*args, **kwargs):
        raise AssertionError("Preview accessed real inference, private runtime or PDF export")

    monkeypatch.setenv("BRAINAGE_INTERFACE_PREVIEW", "1")
    monkeypatch.setenv("BRAINAGE_INFERENCE_CONFIG", str(tmp_path / "missing.local.yaml"))
    monkeypatch.setattr(config, "load_runtime_config", forbidden)
    monkeypatch.setattr(pipeline, "infer_upload", forbidden)
    monkeypatch.setattr(reports, "pdf_report", forbidden)
    app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"))
    # A stale real-session value must never be rendered in preview mode.
    app.session_state["analysis_bundle"] = object()
    app.session_state["localized_pdf"] = object()
    app.run(timeout=30)
    assert not app.exception
    assert "analysis_bundle" not in app.session_state
    assert "localized_pdf" not in app.session_state
    assert NOTICE in [w.value for w in app.warning]
    assert app.get("file_uploader")[0].proto.disabled
    assert app.number_input[0].disabled
    app.selectbox(key="ui_language").set_value(language).run(timeout=30)
    app.checkbox[0].check().run(timeout=30)
    assert not app.exception
    assert all("*" in m.value or m.value in {"Not run", "Çalıştırılmadı"} for m in app.metric)
    assert not app.get("download_button")
    assert all(
        button.disabled for button in app.button if button.label.startswith(("PDF", "JSON", "XAI"))
    )
    assert any("SYNTHETIC RESULT" in w.value or "YAPAY SONUÇ" in w.value for w in app.warning)


def test_preview_bundle_contains_only_explicit_synthetic_images():
    bundle = preview_bundle()
    assert bundle.result.analysis_id == "SYNTHETIC-UI-FIXTURE"
    assert not bundle.result.provenance["private_artifacts_loaded"]
    assert len(bundle.files) == 15
    assert all(name.startswith("synthetic/") and name.endswith(".png") for name in bundle.files)
    assert len(bundle.result.xai["slices"]) == 15
    assert bundle.result.preprocessing_qc["status"] == "not_run"
