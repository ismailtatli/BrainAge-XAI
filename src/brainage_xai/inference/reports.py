"""Local report/XAI rendering; identifiers and source MRI files are never embedded."""

import io
import threading
import zipfile
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .result import InferenceResult

_RENDER_LOCK = threading.RLock()


@dataclass
class AnalysisBundle:
    result: InferenceResult
    files: dict[str, bytes]

    def zip_bytes(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, data in self.files.items():
                archive.writestr(name, data)
        return buffer.getvalue()


def render_xai(gray, maps, indices):
    """All fifteen fixed slices; representative images always use each view's middle slice."""
    files, records = {}, []
    with _RENDER_LOCK:
        for vi, view in enumerate(("axial", "coronal", "sagittal")):
            for j, index in enumerate(indices[view]):
                offset = vi * 5 + j
                image = gray[offset, 0]
                cam = maps[offset]
                fig, axes = plt.subplots(1, 2, figsize=(6, 3))
                axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
                axes[1].imshow(image, cmap="gray", vmin=0, vmax=1)
                axes[1].imshow(cam, cmap="inferno", vmin=0, vmax=1, alpha=0.5)
                axes[0].set_title(f"{view} · MNI index {index}")
                axes[1].set_title("Grad-CAM overlay")
                for axis in axes:
                    axis.axis("off")
                fig.tight_layout(pad=0.3)
                data = io.BytesIO()
                fig.savefig(
                    data, format="png", dpi=120, bbox_inches="tight", pad_inches=0.1
                )
                plt.close(fig)
                name = f"xai/{view}-{index:03d}.png"
                files[name] = data.getvalue()
                records.append(
                    {
                        "view": view,
                        "mni_slice_index": int(index),
                        "input_offset": offset,
                        "image": name,
                        "representative": j == 2,
                        "zero_positive_map": bool(cam.max() == 0),
                    }
                )
    raw = io.BytesIO()
    np.save(raw, maps, allow_pickle=False)
    files["xai/gradcam.npy"] = raw.getvalue()
    return files, records


# Presentation-only translations and research context. No scientific computation is changed.


def research_copy(result, language="en"):
    "Return descriptive, non-diagnostic text derived from the corrected BAG."
    tr = language == "tr"
    bag = result.corrected_BAG
    amount = f"{abs(bag):.2f}"
    if tr:
        amount = amount.replace(".", ",")
    if abs(bag) <= 1.0:
        direction = "near"
        title = (
            "Kronolojik yaşa yakın tahmin"
            if tr
            else "Estimate close to chronological age"
        )
        meaning = (
            f"Düzeltilmiş yaş farkının mutlak değeri {amount} yıl. Bu küçük fark "
            "modelin tahmin belirsizliği içinde değerlendirilmelidir."
            if tr
            else f"The absolute adjusted gap is {amount} years. Interpret this small "
            "difference in light of model uncertainty."
        )
        context = (
            (
                "Yakın bir tahmin hastalık olmadığını veya normal beyin"
                " sağlığını kanıtlamaz. Araştırma referansı ve geçmiş "
                "tahmin hataları birlikte değerlendirilmelidir. [2, 3]"
            )
            if tr
            else (
                "A close estimate does not establish absence of disease"
                " or normal brain health. Consider the research "
                "reference and past prediction errors. [2, 3]"
            )
        )
    elif bag > 0:
        direction = "higher"
        title = (
            "Kronolojik yaştan yüksek tahmin"
            if tr
            else "Estimate above chronological age"
        )
        meaning = (
            f"Düzeltilmiş model tahmini girilen yaştan {amount} yıl yüksek."
            if tr
            else f"The adjusted model estimate is {amount} years above the entered age."
        )
        context = (
            (
                "Grup düzeyinde yapılan çalışmalar yüksek BAG ile bazı "
                "metabolik ve damar sağlığı göstergeleri, sigara ve "
                "bilişsel değişkenler arasındaki ilişkileri "
                "incelemiştir. Bunlar bu kişide ölçülmüş bulgular "
                "değildir. [1, 2]"
            )
            if tr
            else (
                "Population studies have examined associations of "
                "higher BAG with metabolic and vascular health "
                "indicators, smoking and cognitive measures. These are "
                "not findings measured in this person. [1, 2]"
            )
        )
    else:
        direction = "lower"
        title = (
            "Kronolojik yaştan düşük tahmin"
            if tr
            else "Estimate below chronological age"
        )
        meaning = (
            f"Düzeltilmiş model tahmini girilen yaştan {amount} yıl düşük."
            if tr
            else f"The adjusted model estimate is {amount} years below the entered age."
        )
        context = (
            (
                "Bazı çalışmalarda düşük BAG ile fiziksel aktivite gibi"
                " yaşam tarzı özellikleri arasında ilişki "
                "bildirilmiştir. Negatif BAG koruyucu etkiyi, sağlıklı "
                "beyni veya yavaş yaşlanmayı kanıtlamaz. [2, 3]"
            )
            if tr
            else (
                "Some studies report associations of lower BAG with "
                "lifestyle factors such as physical activity. Negative "
                "BAG does not establish protection, healthy brain "
                "structure or slower aging. [2, 3]"
            )
        )
    boundary = (
        (
            "|BAG| ≤ 1 yıl yalnızca anlatım için yakınlık "
            "ölçütüdür; doğrulanmış klinik eşik değildir."
        )
        if tr
        else (
            "|BAG| ≤ 1 year is a descriptive display convention, "
            "not a validated clinical cutoff."
        )
    )
    caution = (
        (
            "Bu analiz farkın nedenini, atrofi, hastalık, bireysel "
            "risk veya bilişsel gerilemeyi belirlemez. Tahmin "
            "hatası, çekim koşulları ve hizalama da sonucu "
            "etkileyebilir."
        )
        if tr
        else (
            "This analysis cannot identify the cause, atrophy, "
            "disease, individual risk or cognitive decline. "
            "Prediction error, scan conditions and alignment may "
            "affect the result."
        )
    )
    return {
        "direction": direction,
        "title": title,
        "meaning": meaning,
        "context": context,
        "boundary": boundary,
        "caution": caution,
    }


RESEARCH_SOURCES = (
    (
        ("[1] Cole, 2020. Multimodality neuroimaging brain-age in UK Biobank."),
        "https://pubmed.ncbi.nlm.nih.gov/32380363/",
    ),
    (
        (
            "[2] BrainAGE, brain health, and mental disorders: A "
            "systematic review (2024)."
        ),
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC11119273/",
    ),
    ("[3] Pitfalls in brain age analyses (2021).", "https://doi.org/10.1002/hbm.25533"),
)


def report_message(message, language="en"):
    if language != "tr":
        return message
    translations = {
        (
            "Age is outside the model's observed training/reference"
            " range; interpretation is extrapolative."
        ): (
            "Yaş, modelin gözlenen eğitim/referans aralığı dışında;"
            " yorum ekstrapolasyondur."
        ),
        (
            "Corrected test BAG retains age association (r = "
            "-0.279); correction reduces but does not guarantee "
            "age-independence."
        ): (
            "Düzeltilmiş test BAG yaşla ilişkisini koruyor (r = "
            "-0,279); düzeltme yaş bağımsızlığını garanti etmez."
        ),
        (
            "Zero Grad-CAM maps and background/nonbrain attribution"
            " may occur; attribution is not causal or diagnostic."
        ): (
            "Sıfır Grad-CAM haritaları ve beyin dışı atıflar "
            "olabilir; atıf nedensel veya tanısal değildir."
        ),
        (
            "IXI cohort size, site/scanner confounding, 2.5D inputs"
            " and residual rigid alignment limit generalization; "
            "IOP contrast/visibility limitations remain."
        ): (
            "IXI örneklem boyutu, merkez/cihaz etkileri, 2.5D "
            "girişler ve kalan hizalama farkları genellemeyi "
            "sınırlar; IOP kontrast/görünürlük sınırlamaları sürer."
        ),
        (
            "Reference context is validation-derived, not an "
            "age/site-specific clinical norm. No independent "
            "external cohort or clinical validation is available."
        ): (
            "Referans doğrulama grubundan türetilmiştir; "
            "yaşa/merkeze özel klinik norm değildir. Bağımsız dış "
            "grup veya klinik doğrulama yoktur."
        ),
        (
            "The upload's T1 modality and population similarity "
            "cannot be established automatically."
        ): (
            "Yüklenen görüntünün T1 türü ve araştırma grubuna "
            "benzerliği otomatik doğrulanamaz."
        ),
        ("Registration translation iteration budget reached; review alignment."): (
            "Öteleme iterasyon sınırına ulaşıldı; hizalamayı inceleyin."
        ),
        ("Registration rigid iteration budget reached; review alignment."): (
            "Rijit hizalama iterasyon sınırına ulaşıldı; hizalamayı inceleyin."
        ),
        (
            "Marginal empirical reference interval; no conditional "
            "coverage guarantee or clinical confidence "
            "interpretation."
        ): (
            "Ampirik referans aralığıdır; koşullu kapsama garantisi"
            " veya klinik güven yorumu yoktur."
        ),
        (
            "Grad-CAM indicates regions receiving relatively "
            "greater attribution for the model's prediction."
        ): (
            "Grad-CAM, model tahminine görece daha yüksek pozitif "
            "atıf alan bölgeleri gösterir."
        ),
        (
            "BrainAge-XAI is a research prototype. BAG is not a "
            "diagnosis. The model was trained/evaluated on IXI; "
            "external clinical validity has not been established. "
            "Corrected brain age is a bias-adjusted model estimate,"
            " not a medical measurement."
        ): (
            "BrainAge-XAI bir araştırma prototipidir. BAG tanı "
            "değildir. Model IXI ile eğitildi/değerlendirildi; dış "
            "klinik geçerlilik gösterilmedi. Düzeltilmiş beyin yaşı"
            " tıbbi ölçüm değil, yanlılığı düzeltilmiş model "
            "tahminidir."
        ),
        "Validating the MRI and physical geometry": "MRI ve fiziksel geometri doğrulanıyor",
        "Rigid registration to the MNI template": "MNI şablonuna rijit hizalama",
        (
            "Resampling once and applying frozen intensity normalization"
        ): "Yeniden örnekleme ve yoğunluk normalizasyonu",
        "Predicting with the frozen multi-view model": "Sabit çok düzlemli modelle tahmin",
        (
            "Generating all 15 Grad-CAM maps and the individual report"
        ): "15 Grad-CAM haritası ve rapor oluşturuluyor",
        "Analysis complete; temporary MRI removed": "Analiz tamamlandı; geçici MRI silindi",
        "passed": "Başarılı",
        "passed_with_warnings": "Uyarılarla tamamlandı",
        "failed": "Başarısız",
    }
    if message in translations:
        return translations[message]
    if "positive Grad-CAM maps are zero" in message:
        return message.split(" ", 1)[0] + (
            " pozitif Grad-CAM haritası sıfır; negatif katkılar gösterilmiyor."
        )
    return "Özgün teknik not: " + message


def format_number(value, language="en", digits=2, signed=False):
    number = format(value, ("+" if signed else "") + f".{digits}f")
    return number.replace(".", ",") if language == "tr" else number


def pdf_report(result, images, language="en"):
    "Generate a localized, non-diagnostic report; EN remains the CLI default."
    from datetime import datetime
    from pathlib import Path
    from xml.sax.saxutils import escape

    from PIL import Image as RasterImage
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph

    from .result import AGE_WARNING, LIMITATIONS

    if language not in ("en", "tr"):
        raise ValueError("Unsupported report language")

    def t(en, tr):
        return tr if language == "tr" else en

    def f(n, digits=2, signed=False):
        return format_number(n, language, digits, signed)

    with _RENDER_LOCK:
        font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
        regular, bold = "BrainAgeStory", "BrainAgeStoryBold"
        for name, filename in (
            (regular, "DejaVuSans.ttf"),
            (bold, "DejaVuSans-Bold.ttf"),
        ):
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, str(font_dir / filename)))
        w, h = A4
        m, right = 42, w - 42
        width = right - m
        navy = colors.HexColor("#132F40")
        teal = colors.HexColor("#176A72")
        ink = colors.HexColor("#243846")
        muted = colors.HexColor("#536B78")
        pale = colors.HexColor("#EDF5F5")
        line = colors.HexColor("#D8E4E8")
        white = colors.white
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4, pageCompression=1)
        c.setTitle(
            t(
                "BrainAge-XAI individual research report",
                "BrainAge-XAI bireysel araştırma raporu",
            )
        )
        c.setAuthor("BrainAge-XAI")
        c.setSubject(
            t(
                "Non-diagnostic research-model result",
                "Tanısal olmayan araştırma sonucu",
            )
        )

        def rect(x, top, ww, hh, fill, stroke=None, radius=0):
            c.setFillColor(fill)
            c.setStrokeColor(stroke or fill)
            c.setLineWidth(0.65)
            if radius:
                c.roundRect(
                    x, h - top - hh, ww, hh, radius, fill=1, stroke=bool(stroke)
                )
            else:
                c.rect(x, h - top - hh, ww, hh, fill=1, stroke=bool(stroke))

        def text(value, x, top, size=10, face=regular, color=ink, align="left"):
            c.setFillColor(color)
            c.setFont(face, size)
            fn = c.drawString if align == "left" else c.drawRightString
            fn(x, h - top - size, str(value))

        def paragraph(value, ww, size, leading, color, face):
            style = ParagraphStyle(
                "copy",
                fontName=face,
                fontSize=size,
                leading=leading,
                textColor=color,
                splitLongWords=True,
            )
            p = Paragraph(escape(str(value)), style)
            _, ph = p.wrap(ww, h)
            return p, ph

        def para(value, x, top, ww, size=9.4, leading=13, color=ink, face=regular):
            p, ph = paragraph(value, ww, size, leading, color, face)
            p.drawOn(c, x, h - top - ph)
            return top + ph

        def rule(top, x=m, end=right):
            c.setStrokeColor(line)
            c.setLineWidth(0.65)
            c.line(x, h - top, end, h - top)

        def frame(page, title, eyebrow):
            rect(0, 0, w, 52, navy)
            rect(m, 16, 4, 20, colors.HexColor("#70C1C3"))
            text("BrainAge-XAI", m + 13, 15, 15, bold, white)
            text(
                t("INDIVIDUAL RESEARCH REPORT", "BİREYSEL ARAŞTIRMA RAPORU"),
                right,
                20,
                8,
                regular,
                white,
                "right",
            )
            text(eyebrow, m, 68, 9, bold, teal)
            text(title, m, 84, 23, bold, navy)
            rule(118)
            rule(797)
            text(
                t(
                    "Research only · BAG is not a diagnosis",
                    "Araştırma amaçlı · BAG tanı değildir",
                ),
                m,
                807,
                8,
                regular,
                muted,
            )
            text(f"{page:02d}", right, 807, 8, bold, teal, "right")

        def step(n, title, top):
            rect(m, top, 26, 23, teal, radius=4)
            text(f"{n:02d}", m + 5, top + 4, 10, bold, white)
            text(title, m + 38, top + 2, 12, bold, navy)

        age, raw, gap = (
            result.chronological_age,
            result.raw_predicted_brain_age,
            result.raw_BAG,
        )
        bag, corrected = result.corrected_BAG, result.corrected_brain_age
        bias = gap - bag
        interval = result.empirical_uncertainty
        copy = research_copy(result, language)
        year = t("years", "yıl")
        frame(
            1,
            t("Research result summary", "Beyin yaşı analiz özeti"),
            t("01 / FROM MRI TO BRAIN AGE GAP", "01 / MRI'DAN BEYİN YAŞI FARKINA"),
        )
        step(
            1,
            t(
                "Start with MRI and chronological age",
                "MRI ve kronolojik yaşın alınması",
            ),
            131,
        )
        para(
            t(
                (
                    "T1 MRI is the model input. Entered age is used only "
                    "after prediction."
                ),
                (
                    "Modelin girdisi T1 MRI'dır. Girilen yaş yalnızca "
                    "tahmin sonrasında kullanılır."
                ),
            ),
            m + 38,
            157,
            width - 38,
            9,
            12,
        )
        rect(m + 38, 178, width - 38, 44, pale, radius=4)
        text(
            t("T1-WEIGHTED MRI · 3D", "T1 AĞIRLIKLI MRI · 3B"),
            m + 49,
            191,
            10,
            bold,
            teal,
        )
        text(f"{f(age)} {year}", right - 11, 188, 17, bold, navy, "right")
        step(2, t("Estimate age from the image", "Görüntüden yaş tahmini"), 233)
        para(
            t(
                (
                    "15 fixed slices · multi-view ResNet18. Actual age is "
                    "not a model input."
                ),
                (
                    "15 sabit kesit · çok düzlemli ResNet18. Gerçek yaş "
                    "model girdisi değildir."
                ),
            ),
            m + 38,
            259,
            width - 167,
            9,
            12,
        )
        text(f(raw), right, 252, 22, bold, teal, "right")
        text(
            t("raw prediction · years", "ham tahmin · yıl"),
            right,
            279,
            8,
            regular,
            muted,
            "right",
        )
        rule(295, m + 38)
        step(
            3,
            t(
                "Calculate the raw Brain Age Gap (BAG)",
                "Ham beyin yaşı farkını (BAG) hesapla",
            ),
            304,
        )
        text(
            f"{f(raw)} − {f(age)} ≈ {f(gap, signed=True)} {year}",
            m + 38,
            331,
            17,
            bold,
            navy,
        )
        rule(361, m + 38)
        step(
            4,
            t(
                "Adjust for learned age-related bias",
                "Öğrenilen yaş yanlılığını düzelt",
            ),
            370,
        )
        para(
            t(
                (
                    "Subtract the signed validation-derived bias; not a "
                    "second MRI prediction."
                ),
                (
                    "Doğrulama grubundan öğrenilen işaretli yanlılığı "
                    "çıkar; ikinci MRI tahmini değildir."
                ),
            ),
            m + 38,
            397,
            width - 38,
            9,
            12,
        )
        text(
            f"{f(gap, signed=True)} − ({f(bias, signed=True)}) ≈ {f(bag, signed=True)} {year}",
            m + 38,
            424,
            17,
            bold,
            navy,
        )
        rect(m, 458, width, 93, navy, radius=6)
        text(
            t("FINAL RESEARCH RESULT", "NİHAİ ARAŞTIRMA SONUCU"),
            m + 15,
            469,
            9,
            bold,
            colors.HexColor("#A8DBDD"),
        )
        text(f(bag, signed=True), m + 15, 485, 30, bold, white)
        text(
            t("years · corrected BAG", "yıl · düzeltilmiş BAG"),
            m + 16,
            523,
            9,
            regular,
            white,
        )
        text(
            t("Corrected brain age", "Düzeltilmiş beyin yaşı"),
            right - 15,
            478,
            10,
            regular,
            white,
            "right",
        )
        text(f"{f(corrected)} {year}", right - 15, 494, 22, bold, white, "right")
        text(
            t("Entered age + corrected BAG", "Girilen yaş + düzeltilmiş BAG"),
            right - 15,
            526,
            8,
            regular,
            white,
            "right",
        )
        y = para(copy["title"], m, 565, width, 12, 15, navy, bold) + 3
        y = para(copy["meaning"], m, y, width, 9.5, 12.5) + 5
        y = (
            para(
                t(
                    "Literature context (not personal findings)",
                    "Literatür bağlamı (kişisel bulgu değildir)",
                ),
                m,
                y,
                width,
                10,
                13,
                teal,
                bold,
            )
            + 3
        )
        y = para(copy["context"], m, y, width, 9, 12) + 3
        y = para(copy["caution"], m, y, width, 9, 12) + 3
        y = para(copy["boundary"], m, y, width, 7.6, 10, muted) + 4
        if AGE_WARNING in result.warnings:
            y = (
                para(report_message(AGE_WARNING, language), m, y, width, 8, 10, teal)
                + 3
            )
        y = para(
            report_message(result.disclaimer, language), m, y, width, 7.5, 9.5, muted
        )
        if y > 790:
            raise ValueError("Result summary exceeds printable area")
        c.showPage()

        frame(
            2,
            t("Explainable MRI analysis", "Açıklanabilir MRI analizi"),
            t(
                "02 / SEE WHAT THE MODEL ATTRIBUTES",
                "02 / MODELİN ATIF ALANLARINI İNCELE",
            ),
        )
        step(
            5,
            t(
                "Inspect the model's positive attribution",
                "Modelin pozitif atıflarını incele",
            ),
            131,
        )
        text(
            t(
                "Representative model attributions / Grad-CAM",
                "Temsilci model atıfları / Grad-CAM",
            ),
            m + 38,
            158,
            10,
            bold,
            teal,
        )
        para(
            t(
                (
                    "Left: processed MRI. Right: MRI + positive "
                    "attribution. Brighter colors show stronger relative "
                    "attribution, not damaged tissue."
                ),
                (
                    "Sol: işlenmiş MRI. Sağ: MRI + pozitif atıf. Açık "
                    "renkler daha güçlü göreli atıfı gösterir; hasarlı doku"
                    " değildir."
                ),
            ),
            m,
            179,
            width,
            9.2,
            12.5,
        )
        cmap = matplotlib.colormaps["inferno"]
        for i in range(100):
            rect(m + i * 2.05, 216, 2.12, 8, colors.Color(*cmap(i / 99)[:3]))
        text(t("0 · Low", "0 · Düşük"), m, 227, 8, regular, muted)
        text(t("1 · High", "1 · Yüksek"), m + 205, 227, 8, regular, muted, "right")
        para(
            t(
                ("Scale before MRI blending. Each slice is normalized separately."),
                ("MRI ile birleştirme öncesi skala. Her kesit ayrı normalize edilir."),
            ),
            m + 225,
            214,
            width - 225,
            8.4,
            11,
            muted,
        )
        descriptions = {
            "axial": (t("Axial", "Aksiyal"), t("Horizontal plane", "Yatay düzlem")),
            "coronal": (t("Coronal", "Koronal"), t("Frontal plane", "Ön düzlem")),
            "sagittal": (t("Sagittal", "Sagital"), t("Side plane", "Yan düzlem")),
        }
        representatives = [r for r in result.xai["slices"] if r["representative"]]
        for i, record in enumerate(representatives):
            top = 248 + i * 162
            rect(m, top, width, 152, white, line, 5)
            png = images[record["image"]]
            with RasterImage.open(io.BytesIO(png)) as raster:
                iw, ih = raster.size
            scale = min(346 / iw, 136 / ih)
            ww, hh = iw * scale, ih * scale
            c.drawImage(
                ImageReader(io.BytesIO(png)),
                m + 6 + (346 - ww) / 2,
                h - top - 8 - (136 - hh) / 2 - hh,
                ww,
                hh,
                mask="auto",
            )
            x = m + 361
            title, desc = descriptions[record["view"]]
            text(f"{i + 1:02d} / {title.upper()}", x, top + 18, 10, bold, teal)
            y = para(desc, x, top + 42, right - x - 10, 10, 13, navy, bold)
            text(
                t("MNI index ", "MNI kesiti ") + str(record["mni_slice_index"]),
                x,
                y + 10,
                9,
                regular,
                ink,
            )
            if record.get("zero_positive_map", False):
                para(
                    t("Zero positive map", "Pozitif harita sıfır"),
                    x,
                    y + 29,
                    right - x - 10,
                    8.5,
                    11,
                    teal,
                    bold,
                )
        para(
            t(
                (
                    "Three fixed middle slices shown; all 15 maps are in "
                    "the XAI export. Nonbrain attribution and zero maps may"
                    " occur; maps are not causal or diagnostic."
                ),
                (
                    "Üç sabit orta kesit gösterilir; 15 harita XAI "
                    "paketindedir. Beyin dışı atıf ve sıfır haritalar "
                    "olabilir; haritalar nedensel veya tanısal değildir."
                ),
            ),
            m,
            742,
            width,
            9,
            12,
            muted,
        )
        c.showPage()

        frame(
            3,
            t("Evidence and research limits", "Bilimsel kanıt ve sınırlamalar"),
            t(
                "03 / INTERPRET THE RESULT RESPONSIBLY",
                "03 / SONUCU ARAŞTIRMA BAĞLAMINDA YORUMLA",
            ),
        )
        step(6, t("Put the result in context", "Sonucu referansla karşılaştır"), 131)
        half = (width - 12) / 2
        rect(m, 162, half, 66, pale, radius=5)
        rect(m + half + 12, 162, half, 66, pale, radius=5)
        x = m + half + 23
        text(
            t("REFERENCE PERCENTILE", "REFERANS YÜZDELİĞİ"), m + 11, 170, 8, bold, teal
        )
        text(f"{f(result.reference_percentile, 1)} / 100", m + 11, 183, 16, bold, navy)
        para(
            t(
                "Position in validation BAGs, not a health score.",
                "Doğrulama BAG sırası; sağlık puanı değildir.",
            ),
            m + 11,
            204,
            half - 22,
            7.7,
            9,
            muted,
        )
        text(t("EMPIRICAL AGE INTERVAL", "AMPİRİK YAŞ ARALIĞI"), x, 170, 8, bold, teal)
        text(
            f"{f(interval['lower_years'])}–{f(interval['upper_years'])} {year}",
            x,
            183,
            14,
            bold,
            navy,
        )
        para(
            t(
                "Raw prediction and past validation errors.",
                "Ham tahmin ve geçmiş doğrulama hataları.",
            ),
            x,
            204,
            half - 22,
            7.7,
            9,
            muted,
        )
        y = (
            para(
                report_message(interval["scope"], language),
                m,
                232,
                width,
                7.8,
                10,
                muted,
            )
            + 5
        )
        text(
            t(
                "IXI locked test (n = 84) · raw model performance",
                "IXI ayrılmış test (n = 84) · ham model performansı",
            ),
            m,
            y,
            10,
            bold,
            navy,
        )
        y += 15
        for i, (label, value) in enumerate(
            (
                ("MAE · " + year, f(6.094, 3)),
                ("RMSE · " + year, f(7.563, 3)),
                ("R²", f(0.796, 3)),
            )
        ):
            xx = m + i * width / 3
            text(label, xx, y, 8, regular, muted)
            text(value, xx, y + 11, 16, bold, navy)
        y += 33
        y = (
            para(
                t(
                    (
                        "MAE: mean absolute error. 95% bootstrap CI for overall"
                        " MAE: 5.154–7.101 years; not an individual interval."
                    ),
                    (
                        "MAE: ortalama mutlak hata. Genel MAE için %95 "
                        "bootstrap güven aralığı: 5,154–7,101 yıl; bireysel "
                        "aralık değildir."
                    ),
                ),
                m,
                y,
                width,
                7.8,
                10,
                muted,
            )
            + 4
        )
        # Flow the appendix without dropping any technical warning. Extra pages only if necessary.
        entries = []

        def heading(s):
            entries.append((s, True, None))

        def item(s, url=None):
            entries.append((s, False, url))

        heading(t("Method and processing status", "Yöntem ve işlem durumu"))
        item(
            t(
                (
                    "T1 MRI → S2/O0 rigid → MNI152NLin2009cAsym (193 × 229 "
                    "× 193, 1 mm) → intensity normalization → 15 slices → "
                    "2.5D ResNet18 → validation-only correction. No "
                    "affine/crop/pad."
                ),
                (
                    "T1 MRI → S2/O0 rijit → MNI152NLin2009cAsym (193 × 229 "
                    "× 193, 1 mm) → yoğunluk normalizasyonu → 15 kesit → "
                    "2.5D ResNet18 → yalnız doğrulama ile düzeltme. "
                    "Afin/kırpma/doldurma yok."
                ),
            )
        )
        item(
            t("Preprocessing: ", "Ön işleme: ")
            + report_message(result.preprocessing_qc["status"], language)
            + t(" | Registration: ", " | Hizalama: ")
            + report_message(result.registration_qc["status"], language)
        )
        heading(t("Analysis-specific notes", "Analize özgü uyarılar"))
        notes = [s for s in dict.fromkeys(result.warnings) if s not in LIMITATIONS]
        for note in notes:
            item("• " + report_message(note, language))
        if not notes:
            item(t("No additional notes.", "Ek uyarı kaydedilmedi."))
        heading(t("Research limitations", "Araştırma sınırlamaları"))
        for note in LIMITATIONS:
            item("• " + report_message(note, language))
        heading(
            t(
                "Literature sources · group-level evidence",
                "Literatür kaynakları · grup düzeyinde kanıt",
            )
        )
        for label, url in RESEARCH_SOURCES:
            item(label + " " + url, url)
        heading(t("Provenance and integrity", "Kaynak ve bütünlük bilgileri"))
        try:
            stamp = datetime.fromisoformat(result.timestamp_utc).strftime(
                "%Y-%m-%d %H:%M UTC"
            )
        except ValueError:
            stamp = result.timestamp_utc
        item(
            f"{t('Analysis', 'Analiz')} {result.analysis_id} | {stamp} | "
            f"App {result.application_version}"
        )
        for key in (
            "checkpoint_sha256",
            "contract_sha256",
            "config_sha256",
            "reference_sha256",
            "correction_sha256",
        ):
            item(f"{key}: {result.provenance[key]}")
        item(
            t(
                (
                    "No source filename, participant identity or source "
                    "NIfTI embedded. MRI-derived images remain sensitive; "
                    "share only with permission."
                ),
                (
                    "Kaynak dosya adı, katılımcı kimliği veya NIfTI "
                    "içermez. MRI türevleri hassastır; yalnız izinle "
                    "paylaşın."
                ),
            )
        )

        def entry_style(is_heading, base):
            return (
                (base + 1.6, base + 4.0, navy, bold)
                if is_heading
                else (base, base + 2.2, ink, regular)
            )

        def height(base):
            total = 0
            for value, is_heading, _ in entries:
                size, leading, color, face = entry_style(is_heading, base)
                _, ph = paragraph(value, width, size, leading, color, face)
                total += ph + (3 if is_heading else 1.3)
            return total

        base = 8.4
        while base > 7.0 and y + height(base) > 789:
            base = round(base - 0.2, 1)
        page = 3
        for value, is_heading, url in entries:
            size, leading, color, face = entry_style(is_heading, base)
            _, ph = paragraph(value, width, size, leading, color, face)
            if y + ph > 789:
                c.showPage()
                page += 1
                frame(
                    page,
                    t("Technical appendix", "Teknik ek"),
                    t("RESEARCH TRACEABILITY", "ARAŞTIRMA İZLENEBİLİRLİĞİ"),
                )
                y = 132
            top = y
            y = para(value, m, y, width, size, leading, color, face)
            if url:
                c.linkURL(url, (m, h - y, right, h - top), relative=0, thickness=0)
            y += 3 if is_heading else 1.3
        c.showPage()
        c.save()
        return buffer.getvalue()
