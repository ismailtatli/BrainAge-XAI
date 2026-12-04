"Local BrainAge-XAI workspace; scientific computation remains in the shared inference service."

import os
from contextlib import nullcontext
from pathlib import Path

import streamlit as st

from brainage_xai.inference.config import ROOT, load_runtime_config
from brainage_xai.inference.pipeline import infer_upload
from brainage_xai.inference.reports import (
    RESEARCH_SOURCES,
    AnalysisBundle,
    format_number,
    pdf_report,
    report_message,
    research_copy,
)
from brainage_xai.inference.result import (
    AGE_WARNING,
    LIMITATIONS,
    RESEARCH_DISCLAIMER,
    XAI_WORDING,
)

CSS = """
<style>
.block-container {max-width: 1120px; padding: 3.6rem 2.2rem 3rem;}
[data-testid="stAppViewContainer"] {background: #f3f6f8;}
[data-testid="stHeader"] {background: #f3f6f8;}
[data-testid="stAppDeployButton"], footer {display: none;}
h1,h2,h3 {letter-spacing: -.025em; color: #142f42;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 10px;}
[data-testid="stForm"] {background: #fff; border: 1px solid #dce4ea;
    border-radius: 10px; padding: 1.35rem 1.5rem;}
[data-testid="stFileUploaderDropzone"] {border: 1px dashed #a8bac7;
    border-radius: 7px; background: #f2f6f8; min-height: 73px;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #dce4ea;
    border-radius: 8px; padding: .75rem 1rem; min-height: 88px;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.7rem;}
[data-testid="stMetricLabel"] {font-weight: 600;}
[data-testid="stCaptionContainer"] {line-height: 1.5;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {
    min-height: 44px; border-radius: 7px; font-weight: 600;}
[data-testid="stTabs"] [role="tab"] {font-weight: 600;}
.ba-brand {display:flex; align-items:center; gap:12px; color:#142f42;
    font-size:1.5rem; font-weight:760; letter-spacing:-.035em; min-height:44px;}
.ba-logo {width:36px; height:36px; display:grid; place-items:center;
    background:#164e63; color:white; border-radius:9px; flex:none;}
.ba-logo svg {width:24px;height:24px;}
.ba-hero {display:grid; grid-template-columns:minmax(0,1fr) 232px; align-items:center;
    background:#15384a; color:#fff; border-radius:12px; padding:28px 32px;
    overflow:hidden; min-height:178px;}
.ba-hero h1 {font-size:2.1rem; color:#fff; line-height:1.15; margin:0 0 10px; padding:0;}
.ba-hero p {font-size:1rem; line-height:1.55; color:#dce8ed; margin:0; max-width:620px;}
.ba-overline {font-size:.73rem; font-weight:700; letter-spacing:.13em; color:#98c5d1;
    margin-bottom:11px; text-transform:uppercase;}
.ba-illustration {width:100%; height:150px; display:block;}
.ba-evidence {display:grid; grid-template-columns:repeat(3,minmax(0,1fr));
    border:1px solid #dce4ea; background:#fff; border-radius:9px; overflow:hidden;}
.ba-evidence > div {padding:14px 21px; border-right:1px solid #dce4ea;}
.ba-evidence > div:last-child {border:0;}
.ba-evidence strong {display:block; font-size:1.6rem; font-weight:730; color:#15384a;
    line-height:1.3; font-variant-numeric:tabular-nums;}
.ba-evidence span {display:block; font-size:.8rem; color:#526775; margin-top:3px;}
.ba-section {display:flex; align-items:baseline; justify-content:space-between;
    gap:12px; margin:8px 0 0;}
.ba-section h2 {font-size:1.35rem; margin:0; padding:0;}
.ba-section span {color:#566d7a; font-size:.79rem;}
.ba-legend {max-width:440px; font-size:.82rem; color:#344c5b;}
.ba-scale {height:10px; border-radius:3px; margin:6px 0 3px;
    background:linear-gradient(90deg,#000004,#420a68,#932667,#dd513a,#fca50a,#fcffa4);}
.ba-scale-labels {display:flex; justify-content:space-between;}
@media (max-width: 760px) {
    .block-container {padding:3.5rem 1rem 2rem;}
    .ba-hero {grid-template-columns:1fr; padding:23px;}
    .ba-hero h1 {font-size:1.65rem;}
    .ba-illustration {display:none;}
    .ba-evidence > div {padding:12px 10px;}
    .ba-evidence strong {font-size:1.2rem;}
    .ba-evidence span {font-size:.72rem;}
}
</style>
"""

LOGO = """<svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
<path d="M16 5v22M16 7c-4-5-10-1-10 3-5 3-4 9 0 11 0 5 7 8 10 3m0-17c4-5 10-1 10 3
5 3 4 9 0 11 0 5-7 8-10 3M6 10c2 0 5 2 5 4M6 21c2 0 5-2 5-4M26 10c-2 0-5 2-5 4
m5 7c-2 0-5-2-5-4" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
</svg>"""

HERO = """
<div class="ba-hero">
  <div>
    <div class="ba-overline">Structural MRI analysis</div>
    <h1>Explore brain age with explainable AI.</h1>
    <p>Estimate brain age from T1-weighted MRI, inspect model attribution and
    generate an individual research report.</p>
  </div>
  <svg class="ba-illustration" viewBox="0 0 232 150" fill="none" role="img"
       aria-label="Abstract MRI cross-section schematic, not a patient scan">
    <g stroke="#81b4c3" stroke-width="1" opacity=".35">
      <circle cx="119" cy="71" r="65"/><circle cx="119" cy="71" r="56"/>
      <path d="M119 0v142M45 71h148" stroke-dasharray="4 5"/>
      <path d="M12 25V10h16m176 0h16v15M12 117v15h16m176 0h16v-15"/>
    </g>
    <g stroke="#b8d9df" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
      <path d="M119 25c-13-13-32-9-39 2-13-1-24 12-20 24-13 9-11 29 1 37-3 16 10 29 23 29
      11 12 26 8 35-3 9 11 24 15 35 3 13 0 26-13 23-29 12-8 14-28 1-37
      4-12-7-25-20-24-7-11-26-15-39-2Z"/>
      <path d="M119 25v89M80 27c-3 11 2 19 12 22m-32 2c11-1 19 7 20 17m-19 20c12 0 21-5 24-15
      m-1 44c-3-11 2-20 13-23m-5-45c12-1 18 8 17 19m-24 5c7-5 16-4 21 3
      m52-49c3 11-2 19-12 22m32 2c-11-1-19 7-20 17m19 20c-12 0-21-5-24-15
      m1 44c3-11-2-20-13-23m5-45c-12-1-18 8-17 19m24 5c-7-5-16-4-21 3"/>
    </g>
    <g fill="#8ed5d5"><circle cx="92" cy="49" r="3"/><circle cx="153" cy="73" r="3"/>
      <circle cx="97" cy="94" r="3"/></g>
    <text x="119" y="148" text-anchor="middle" fill="#b8d9df" font-size="9" letter-spacing="1">
      MRI SCHEMATIC</text>
  </svg>
</div>
"""


def clear_analysis():
    for key in ("analysis_bundle", "analysis_error", "localized_pdf"):
        st.session_state.pop(key, None)
    st.session_state["upload_generation"] = st.session_state.get("upload_generation", 0) + 1
    st.rerun()


def translator(language):
    def t(en, tr):
        return tr if language == "tr" else en

    return t


def display_result(bundle, language, *, preview=False):
    t = translator(language)

    def f(value, digits=2, signed=False):
        return format_number(value, language, digits, signed) + (" *" if preview else "")

    def msg(value):
        if preview and value == "not_run":
            return t("Not run", "Çalıştırılmadı")
        return report_message(value, language)

    result = bundle.result
    if preview:
        st.warning(
            t(
                "SYNTHETIC RESULT LAYOUT — every * value is invented, not a prediction.",
                "YAPAY SONUÇ DÜZENİ — her * değer uydurma arayüz örneğidir; tahmin değildir.",
            )
        )
    year = t("years", "yıl")
    st.divider()
    st.subheader(
        t("Synthetic result layout", "Yapay sonuç düzeni")
        if preview
        else t("Analysis results", "Analiz sonuçları")
    )
    st.caption(
        t(
            (
                "Synthetic UI values · no real analysis"
                if preview
                else "Individual research estimate · not a clinical assessment"
            ),
            (
                "Yapay arayüz değerleri · gerçek analiz yok"
                if preview
                else "Bireysel araştırma tahmini · klinik değerlendirme değildir"
            ),
        )
    )
    if AGE_WARNING in result.warnings:
        st.warning(msg(AGE_WARNING))
    a, b, c = st.columns(3)
    a.metric(
        t("Chronological age", "Kronolojik yaş"),
        f"{f(result.chronological_age)} {year}",
    )
    b.metric(
        t("Corrected brain age", "Düzeltilmiş beyin yaşı"),
        f"{f(result.corrected_brain_age)} {year}",
    )
    c.metric(
        t("Corrected BAG", "Düzeltilmiş BAG"),
        f"{f(result.corrected_BAG, signed=True)} {year}",
    )
    st.caption(
        t(
            (
                "BAG = Brain Age Gap. Corrected brain age is a "
                "statistical adjustment, not a second model prediction."
            ),
            (
                "BAG = Beyin Yaşı Farkı. Düzeltilmiş yaş istatistiksel "
                "düzeltmedir, ikinci model tahmini değildir."
            ),
        )
    )
    with st.container(border=True):
        st.markdown("**" + t("How the result was calculated", "Sonuç nasıl hesaplandı?") + "**")
        a, b, c = st.columns(3)
        a.metric(
            t("Raw model prediction", "Modelin ham tahmini"),
            f"{f(result.raw_predicted_brain_age)} {year}",
        )
        b.metric(t("Raw BAG", "Ham BAG"), f"{f(result.raw_BAG, signed=True)} {year}")
        bias = result.raw_BAG - result.corrected_BAG
        c.metric(
            t("Learned signed bias", "Öğrenilen işaretli yanlılık"),
            f"{f(bias, signed=True)} {year}",
        )
        st.markdown(
            f"**{f(result.raw_BAG, signed=True)} − ({f(bias, signed=True)}) ≈ "
            f"{f(result.corrected_BAG, signed=True)} {year}**"
        )
        st.caption(
            t(
                (
                    "MRI prediction − entered age = raw BAG; raw BAG − "
                    "validation-derived bias = corrected BAG."
                ),
                (
                    "MRI tahmini − girilen yaş = ham BAG; ham BAG − "
                    "doğrulama grubundan öğrenilen yanlılık = düzeltilmiş "
                    "BAG."
                ),
            )
        )
    copy = (
        research_copy(result, language)
        if not preview
        else {
            "title": t("Synthetic interpretation layout", "Yapay yorum düzeni"),
            "meaning": t(
                "Invented numbers demonstrate card layout only.",
                "Uydurma sayılar yalnızca kart düzenini gösterir.",
            ),
            "context": t(
                "No individual or cohort finding is represented here.",
                "Burada bireysel veya grup bulgusu sunulmaz.",
            ),
            "caution": t(
                "No model or calibration was run.", "Model veya kalibrasyon çalıştırılmadı."
            ),
            "boundary": t(
                "Not scientific evidence or a medical report.",
                "Bilimsel kanıt veya tıbbi rapor değildir.",
            ),
        }
    )
    with st.container(border=True):
        st.markdown("### " + t("Research interpretation", "Bilimsel sonuç yorumu"))
        st.markdown("**" + copy["title"] + "**")
        st.write(copy["meaning"])
        st.markdown(
            "**"
            + t(
                "Literature context — not individual findings",
                "Literatür bağlamı — kişisel bulgu değildir",
            )
            + "**"
        )
        st.write(copy["context"])
        st.write(copy["caution"])
        st.caption(copy["boundary"])
        with st.expander(t("Scientific references", "Bilimsel kaynaklar")):
            for label, url in RESEARCH_SOURCES:
                st.markdown(f"[{label}]({url})")
    interval = result.empirical_uncertainty
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.metric(
            t("Research reference percentile", "Araştırma referans yüzdeliği"),
            f"{f(result.reference_percentile, 1)} / 100",
        )
        st.progress(min(1.0, max(0.0, result.reference_percentile / 100)))
        st.caption(
            t(
                ("Position among validation corrected BAGs; not a health score."),
                ("Doğrulama grubundaki düzeltilmiş BAG konumu; sağlık puanı değildir."),
            )
        )
    with b, st.container(border=True):
        st.metric(
            t("Empirical age reference interval", "Ampirik yaş referans aralığı"),
            f"{f(interval['lower_years'])}–{f(interval['upper_years'])} {year}",
        )
        st.caption(
            t(
                (
                    "From raw prediction and past validation errors; not an"
                    " individual confidence interval."
                ),
                ("Ham tahmin ve geçmiş doğrulama hatalarından; bireysel güven aralığı değildir."),
            )
        )
    records = result.xai["slices"]
    zero = sum(bool(r.get("zero_positive_map")) for r in records)
    limitations = list(dict.fromkeys(LIMITATIONS))
    notes = [w for w in dict.fromkeys(result.warnings) if w not in limitations and w != AGE_WARNING]
    reg = result.registration_qc["status"]
    if reg != "passed" and not preview:
        st.warning(
            t("Registration: ", "Hizalama: ")
            + msg(reg)
            + ". "
            + t(
                "Review quality checks and alignment.",
                "Kalite kontrollerini ve hizalamayı inceleyin.",
            )
        )
    gallery, status, context, provenance = st.tabs(
        [
            t("Attribution gallery", "Grad-CAM galerisi"),
            t("Quality checks", "Kalite kontrolleri"),
            t("Research limits", "Araştırma sınırları"),
            t("Provenance", "Bütünlük bilgileri"),
        ]
    )
    names = {
        "axial": t("Axial", "Aksiyal"),
        "coronal": t("Coronal", "Koronal"),
        "sagittal": t("Sagittal", "Sagital"),
    }
    with gallery:
        st.markdown(
            "#### "
            + (
                t("Synthetic image slots", "Yapay görüntü alanları")
                if preview
                else t("Representative views", "Temsilci MRI kesitleri")
            )
        )
        st.write(
            t(
                "Synthetic image slots only; no MRI or Grad-CAM was generated.",
                "Yalnızca yapay görüntü alanları; MRI veya Grad-CAM üretilmedi.",
            )
            if preview
            else msg(XAI_WORDING)
        )
        if not preview:
            low, high = t("0 · Low", "0 · Düşük"), t("1 · High", "1 · Yüksek")
            st.markdown(
                '<div class="ba-legend"><div class="ba-scale"></div>'
                '<div class="ba-scale-labels">'
                f"<span>{low}</span><span>{high}</span></div></div>",
                unsafe_allow_html=True,
            )
            st.caption(
                t(
                    (
                        "Scale before MRI blending. Each slice is normalized "
                        "independently. Colors are not disease probabilities."
                    ),
                    (
                        "MRI ile birleştirme öncesi skala. Her kesit ayrı "
                        "normalize edilir. Renkler hastalık olasılığı değildir."
                    ),
                )
            )
        reps = [r for r in records if r["representative"]]
        for column, record in zip(st.columns(3), reps, strict=True):
            with column, st.container(border=True):
                st.markdown(f"**{names[record['view']]}**")
                st.image(
                    bundle.files[record["image"]],
                    width="stretch",
                    caption=(
                        t("UI slot ", "Arayüz alanı ")
                        if preview
                        else t("MNI index ", "MNI kesiti ")
                    )
                    + str(record["mni_slice_index"]),
                )
                if record.get("zero_positive_map", False):
                    st.caption(t("Zero positive map", "Pozitif atıf haritası sıfır"))
        if not preview:
            st.caption(
                t(
                    f"{len(records) - zero}/{len(records)} nonzero positive maps; "
                    f"{zero} zero maps. Nonzero maps do not establish explanation quality.",
                    f"{len(records) - zero}/{len(records)} sıfır olmayan pozitif harita; "
                    f"{zero} sıfır harita. Bu sayılar açıklama kalitesini kanıtlamaz.",
                )
            )
        with st.expander(
            t("Explore all 15 input slices", "15 giriş kesitinin tamamını incele"),
            expanded=True,
        ):
            view = st.radio(
                t("Anatomical plane", "Anatomik düzlem"),
                tuple(names),
                format_func=names.get,
                horizontal=True,
                key=f"plane_{result.analysis_id}",
            )
            subset = [r for r in records if r["view"] == view]
            selected = st.select_slider(
                (
                    t("UI slot", "Arayüz alanı")
                    if preview
                    else t("MNI slice index", "MNI kesit indeksi")
                ),
                options=[r["mni_slice_index"] for r in subset],
                value=subset[len(subset) // 2]["mni_slice_index"],
                key=f"slice_{result.analysis_id}_{view}",
            )
            record = next(r for r in subset if r["mni_slice_index"] == selected)
            _, middle, _ = st.columns([1, 6, 1])
            with middle:
                st.image(
                    bundle.files[record["image"]],
                    width="stretch",
                    caption=f"{names[view]} · {'UI' if preview else 'MNI'} {selected}",
                )
                if record.get("zero_positive_map", False):
                    st.caption(t("Zero positive map", "Pozitif atıf haritası sıfır"))
        st.caption(
            t(
                ("Attribution explains the raw prediction, not disease or causal anatomy."),
                ("Atıf ham tahminle ilişkilidir; hastalığı veya nedensel anatomiyi açıklamaz."),
            )
        )
    with status:
        a, b = st.columns(2)
        a.metric(
            t("Input & preprocessing", "Girdi ve ön işleme"),
            msg(result.preprocessing_qc["status"]),
        )
        b.metric(t("Rigid registration", "Rijit hizalama"), msg(reg))
        st.caption(
            t(
                "No image or template was processed in preview.",
                "Önizlemede görüntü veya şablon işlenmedi.",
            )
            if preview
            else "193 × 229 × 193 · 1 mm · MNI152NLin2009cAsym · S2/O0"
        )
        st.caption(
            t(
                "Numerical QC does not certify anatomical alignment.",
                ("Sayısal kalite kontrolü anatomik hizalamayı garanti etmez."),
            )
        )
        if not notes:
            st.caption(t("No additional processing notes.", "Ek işlem uyarısı yok."))
        for note in notes:
            st.write("• " + msg(note))
        with st.expander(
            t(
                "Original technical QC details",
                "Özgün teknik kalite kontrol ayrıntıları",
            )
        ):
            st.json(
                {
                    "preprocessing": result.preprocessing_qc,
                    "registration": result.registration_qc,
                    "recorded_notes": result.warnings,
                }
            )
    with context:
        st.write(msg(RESEARCH_DISCLAIMER))
        st.markdown("**" + t("Measured IXI performance", "Ölçülen IXI performansı") + "**")
        st.write(
            t(
                (
                    "Locked-test MAE 6.094 years (95% bootstrap CI "
                    "5.154–7.101); RMSE 7.563 years; R² 0.796. Cohort-level"
                    " estimates."
                ),
                (
                    "Ayrılmış test MAE 6,094 yıl (%95 bootstrap güven "
                    "aralığı 5,154–7,101); RMSE 7,563 yıl; R² 0,796. Grup "
                    "düzeyinde ölçümlerdir."
                ),
            )
        )
        for limitation in limitations:
            st.write("• " + msg(limitation))
        st.caption(msg(interval["scope"]))
    with provenance:
        st.caption(
            t("Anonymous analysis ID", "Anonim analiz kimliği") + " · " + result.timestamp_utc
        )
        st.code(result.analysis_id, language=None)
        with st.expander(
            t("Model and reference checksums", "Model ve referans sağlama toplamları")
        ):
            st.json(result.provenance)
    st.subheader(t("Export analysis", "Analizi dışa aktar"))
    if preview:
        st.info(
            t(
                "Exports disabled in Interface Preview. No research report is generated.",
                "Arayüz Önizlemesinde dışa aktarım kapalıdır. Araştırma raporu üretilmez.",
            )
        )
        for column, label in zip(st.columns(3), ("PDF", "JSON", "XAI"), strict=True):
            column.button(label + t(" — disabled", " — kapalı"), disabled=True)
        return
    st.caption(
        t(
            (
                "PDF follows the selected language. JSON retains the "
                "stable technical schema. MRI derivatives are "
                "sensitive."
            ),
            (
                "PDF seçilen dilde hazırlanır. JSON teknik şemasını "
                "korur. MRI türevleri hassas veridir."
            ),
        )
    )
    # No second inference. Localized bytes remain confined to this session.
    key = (result.analysis_id, language)
    cached = st.session_state.get("localized_pdf")
    if cached is None or cached[0] != key:
        cached = (key, pdf_report(result, bundle.files, language=language))
        st.session_state["localized_pdf"] = cached
    files = dict(bundle.files)
    files["report.pdf"] = cached[1]
    localized = AnalysisBundle(result, files)
    a, b, c = st.columns(3)
    prefix = "brainage-" + result.analysis_id
    a.download_button(
        t("PDF report", "PDF raporu"),
        files["report.pdf"],
        prefix + "-" + language + ".pdf",
        "application/pdf",
        type="primary",
        width="stretch",
    )
    b.download_button(
        t("Result JSON", "Sonuç JSON"),
        files["result.json"],
        prefix + ".json",
        "application/json",
        width="stretch",
    )
    c.download_button(
        t("XAI package", "XAI paketi"),
        localized.zip_bytes(),
        prefix + "-" + language + ".zip",
        "application/zip",
        width="stretch",
    )


def render_project_overview(language):
    """Display the two-part research presentation without inference."""
    directory = Path(__file__).resolve().parent / "project_overview"
    locale = "tr" if language == "tr" else "en"
    labels = (
        ["1 · Veri ve modeller", "2 · Eğitim, sonuçlar ve demo"]
        if locale == "tr"
        else ["1 · Data and models", "2 · Training, results and demo"]
    )
    style = "<style>" + (directory / "overview.css").read_text(encoding="utf-8") + "</style>"
    for number, tab in enumerate(st.tabs(labels), start=1):
        body = (directory / f"{locale}_{number}.html").read_text(encoding="utf-8")
        with tab:
            st.markdown(style + body.removesuffix("\n"), unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="BrainAge-XAI",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    brand, selector, action = st.columns([3, 1, 1.4], vertical_alignment="center")
    brand.markdown(
        f'<div class="ba-brand"><span class="ba-logo">{LOGO}</span>BrainAge-XAI</div>',
        unsafe_allow_html=True,
    )
    language = selector.selectbox(
        "Language / Dil",
        ("en", "tr"),
        format_func=lambda x: {"en": "English", "tr": "Türkçe"}[x],
        key="ui_language",
    )
    t = translator(language)
    if action.button(
        t("Clear analysis and uploaded data", "Analizi ve yüklenen veriyi temizle"),
        width="stretch",
    ):
        clear_analysis()
    preview = os.environ.get("BRAINAGE_INTERFACE_PREVIEW") == "1"
    if preview:
        st.session_state.pop("analysis_bundle", None)
        st.session_state.pop("localized_pdf", None)
    has_result = "analysis_bundle" in st.session_state
    if not has_result:
        hero = HERO
        if language == "tr":
            hero = (
                hero.replace("Structural MRI analysis", "Yapısal MRI analizi")
                .replace(
                    "Explore brain age with explainable AI.",
                    "Açıklanabilir yapay zekâ ile beyin yaşı",
                )
                .replace(
                    "Estimate brain age from T1-weighted MRI, inspect model attribution and"
                    "\n    generate an individual research report.",
                    (
                        "T1 MRI ile beyin yaşı tahmini yapın, model atıflarını "
                        "inceleyin ve bireysel araştırma raporu oluşturun."
                    ),
                )
                .replace(
                    ("Abstract MRI cross-section schematic, not a patient scan"),
                    "Şematik MRI kesiti; gerçek hasta görüntüsü değildir",
                )
                .replace("MRI SCHEMATIC", "MRI ŞEMASI")
            )
        st.markdown(hero, unsafe_allow_html=True)
        subjects = t("IXI research subjects", "IXI araştırma katılımcısı")
        mae = t("6.094 years", "6,094 yıl")
        mae_label = t("Locked-test MAE", "Ayrılmış test MAE")
        r2 = t("0.796", "0,796")
        r2_label = t("Locked-test R²", "Ayrılmış test R²")
        st.markdown(
            '<div class="ba-evidence">'
            f"<div><strong>561</strong><span>{subjects}</span></div>"
            f"<div><strong>{mae}</strong><span>{mae_label}</span></div>"
            f"<div><strong>{r2}</strong><span>{r2_label}</span></div></div>",
            unsafe_allow_html=True,
        )
        st.caption(
            t(
                ("Research use only · BAG is not a diagnosis · No external clinical validation"),
                ("Araştırma amaçlı · BAG tanı değildir · Dış klinik doğrulama yoktur"),
            )
        )
    if preview:
        from app.preview_fixtures import NOTICE, preview_bundle

        st.warning(NOTICE)
        st.caption(
            t(
                "Example values marked * are synthetic, not accepted study results.",
                "* işaretli örnek değerler yapaydır; kabul edilmiş çalışma sonuçları değildir.",
            )
        )
        with st.form("preview-disabled-analysis"):
            st.file_uploader(t("MRI upload disabled", "MRI yükleme kapalı"), disabled=True)
            st.number_input(t("Age entry disabled", "Yaş girişi kapalı"), disabled=True)
            st.form_submit_button(
                t("Real inference disabled", "Gerçek analiz kapalı"), disabled=True
            )
        with st.expander(t("About the project", "Proje hakkında")):
            render_project_overview(language)
        if st.checkbox(t("Inspect synthetic result layout", "Yapay sonuç düzenini incele")):
            display_result(preview_bundle(), language, preview=True)
        return
    config_path = Path(
        os.environ.get("BRAINAGE_INFERENCE_CONFIG", str(ROOT / "configs/inference.local.yaml"))
    )
    ready, config = True, None
    try:
        config = load_runtime_config(config_path)
    except (ValueError, OSError, KeyError) as exc:
        ready = False
        st.warning(
            t(
                (
                    "Local runtime is not ready. Supply the accepted "
                    "checkpoint, template and validation artifacts."
                ),
                (
                    "Yerel çalışma ortamı hazır değil. Kabul edilmiş model,"
                    " şablon ve doğrulama dosyaları gerekli."
                ),
            )
        )
        with st.expander(t("Local setup details", "Yerel kurulum ayrıntıları")):
            st.code(str(exc))
            st.write(
                t(
                    "See docs/demo.md. No automatic downloads.",
                    "docs/demo.md dosyasına bakın. Otomatik indirme yok.",
                )
            )
    generation = st.session_state.get("upload_generation", 0)
    heading = t("New MRI analysis", "Yeni MRI analizi")
    scope = st.expander(heading, expanded=False) if has_result else nullcontext()
    with scope:
        if not has_result:
            st.subheader(heading)
        with st.form("analysis", clear_on_submit=True):
            image_col, age_col = st.columns(2, gap="large")
            with image_col:
                upload = st.file_uploader(
                    t("T1-weighted MRI", "T1 ağırlıklı MRI"),
                    type=["nii", "gz"],
                    key=f"upload_{generation}",
                    help=t(
                        (
                            "One 3D NIfTI (.nii or .nii.gz). T1 modality cannot be "
                            "verified automatically."
                        ),
                        ("Bir 3B NIfTI (.nii veya .nii.gz). T1 türü otomatik doğrulanamaz."),
                    ),
                )
            with age_col:
                age = st.number_input(
                    t("Chronological age (years)", "Kronolojik yaş (yıl)"),
                    min_value=0.0,
                    value=None,
                    step=0.1,
                    placeholder=t("Enter age", "Yaşı girin"),
                    key=f"age_{generation}",
                    help=t(
                        "Used only for BAG and reference calculations.",
                        "Yalnızca BAG ve referans hesaplamalarında kullanılır.",
                    ),
                )
                st.caption(
                    t(
                        "Age is not an input to the prediction model.",
                        "Yaş, tahmin modelinin girdisi değildir.",
                    )
                )
            submitted = st.form_submit_button(
                t("Run BrainAge-XAI analysis", "BrainAge-XAI analizini başlat"),
                disabled=not ready,
                type="primary",
                width="stretch",
            )
    with st.expander(t("About the project", "Proje hakkında"), expanded=False):
        render_project_overview(language)
        st.caption(report_message(RESEARCH_DISCLAIMER, language))
        if config:
            ranges = config.contract["age_ranges_years"]

            def span(name):
                return "–".join(format_number(x, language) for x in ranges[name])

            st.caption(
                t("Observed training ages: ", "Gözlenen eğitim yaşları: ")
                + span("train")
                + "; "
                + t("validation reference: ", "doğrulama referansı: ")
                + span("validation")
            )
            st.caption(
                t(
                    "Outside-range inference is extrapolative.",
                    "Aralık dışı tahmin ekstrapolasyondur.",
                )
            )
        st.caption(
            t("Runtime artifacts verified", "Çalışma dosyaları doğrulandı")
            if ready
            else t("Runtime setup required", "Kurulum gerekli")
        )
        st.caption(
            t(
                (
                    "No cloud upload, accounts or database. Temporary MRI "
                    "copies are removed after normal success or failure. "
                    "Derived results remain in this session until cleared."
                ),
                (
                    "Bulut yüklemesi, hesap veya veritabanı yok. Geçici MRI"
                    " kopyaları normal başarı/hata sonrasında silinir. "
                    "Türev sonuçlar temizlenene kadar bu oturumda kalır."
                ),
            )
        )
    if submitted:
        st.session_state.pop("analysis_bundle", None)
        st.session_state.pop("localized_pdf", None)
        if upload is None or age is None:
            st.warning(
                t(
                    "Provide one MRI and chronological age before analysis.",
                    "Analiz öncesinde bir MRI ve kronolojik yaş girin.",
                )
            )
        else:
            try:
                with st.status(
                    t("Analyzing MRI locally", "MRI yerel olarak analiz ediliyor"),
                    expanded=True,
                ) as status:
                    progress_bar = st.progress(
                        0,
                        text=t("Preparing local analysis", "Yerel analiz hazırlanıyor"),
                    )
                    stage = 0

                    def show_progress(message):
                        nonlocal stage
                        stage += 1
                        localized = report_message(message, language)
                        progress_bar.progress(min(stage / 6, 1.0), text=localized)
                        st.write(localized)

                    bundle = infer_upload(
                        upload.getvalue(),
                        upload.name,
                        age,
                        config_path,
                        progress=show_progress,
                    )
                    st.session_state["analysis_bundle"] = bundle
                    status.update(
                        label=t(
                            "Analysis complete · temporary MRI removed",
                            "Analiz tamamlandı · geçici MRI silindi",
                        ),
                        state="complete",
                    )
            except (ValueError, OSError, RuntimeError) as exc:
                st.session_state["analysis_error"] = str(exc)
            st.session_state["upload_generation"] = generation + 1
            st.rerun()
    if "analysis_error" in st.session_state:
        st.error(report_message(st.session_state.pop("analysis_error"), language))
        st.caption(
            t(
                ("No result was produced. Temporary processing files were cleaned."),
                "Sonuç üretilemedi. Geçici işlem dosyaları temizlendi.",
            )
        )
    if "analysis_bundle" in st.session_state:
        display_result(st.session_state["analysis_bundle"], language)


if __name__ == "__main__":
    main()
