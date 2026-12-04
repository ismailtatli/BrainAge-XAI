"""Synthetic interface fixtures only: no MRI, model, reference samples or predictions."""

import io
from types import SimpleNamespace

from PIL import Image, ImageDraw

NOTICE = (
    "INTERFACE PREVIEW / ARAYÜZ ÖNİZLEMESİ — SYNTHETIC UI FIXTURES ONLY. "
    "No MRI, inference, calibration, reference distribution or Grad-CAM was used. "
    "Yalnızca yapay arayüz örnekleri; gerçek MRI, tahmin veya bilimsel kanıt değildir."
)


def preview_bundle():
    files, records = {}, []
    for view in ("axial", "coronal", "sagittal"):
        for slot in range(1, 6):
            image = Image.new("RGB", (640, 320), "#edf3f6")
            draw = ImageDraw.Draw(image)
            draw.rectangle((18, 18, 621, 301), outline="#547c89", width=2)
            draw.text((38, 45), "SYNTHETIC UI FIXTURE", fill="#164e63", font_size=28)
            draw.text((38, 105), "NOT MRI / NOT GRAD-CAM", fill="#164e63", font_size=24)
            draw.text((38, 165), f"{view.upper()} / UI SLOT {slot}", fill="#526575", font_size=22)
            draw.text((38, 240), "LAYOUT INSPECTION ONLY / NO SCIENTIFIC DATA", fill="#526575")
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            name = f"synthetic/{view}-{slot}.png"
            files[name] = stream.getvalue()
            records.append(
                {
                    "view": view,
                    "mni_slice_index": slot,
                    "image": name,
                    "representative": slot == 3,
                    "zero_positive_map": False,
                }
            )
    result = SimpleNamespace(
        analysis_id="SYNTHETIC-UI-FIXTURE",
        timestamp_utc="NOT A REAL ANALYSIS",
        chronological_age=50.0,
        raw_predicted_brain_age=52.0,
        corrected_brain_age=51.0,
        raw_BAG=2.0,
        corrected_BAG=1.0,
        reference_percentile=50.0,
        empirical_uncertainty={
            "lower_years": 40.0,
            "upper_years": 60.0,
            "scope": "Synthetic layout values; not calculated uncertainty.",
        },
        preprocessing_qc={"status": "not_run"},
        registration_qc={"status": "not_run"},
        warnings=[],
        xai={"slices": records},
        provenance={
            "mode": "SYNTHETIC INTERFACE PREVIEW",
            "inference_executed": False,
            "private_artifacts_loaded": False,
        },
    )
    return SimpleNamespace(result=result, files=files)
