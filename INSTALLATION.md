# Instructor installation / Öğretim elemanı kurulumu

## English

**Two separate downloads are required:** the project **source code** and a privately
provided **runtime ZIP plus SHA-256** from the project owner. GitHub's source ZIP
and v1.0.0 do not include the trained checkpoint, calibration/reference or templates.
This delivery tooling does not change v1.0.0 or the article baseline
`1c593b09d18684def4e98a3b327539537e4148b9`.
Use a source archive containing these delivery additions; the historical v1.0.0
source alone does not contain the new setup/launch scripts. The owner must approve
and publish the public-safe delivery changes separately before a GitHub download
can include them. The private runtime must not be a public release asset.

### Prerequisites

- A writable, fully extracted source folder on a local disk (spaces are supported).
  Do not run from inside a ZIP or a cloud-synchronized folder containing MRI data.
- **Python 3.11.17 exactly**, including venv and pip. Check `python3.11 --version`
  (macOS) or `py -3.11 --version` (Windows). A different 3.11 patch version is rejected.
  Obtain a trusted build; some Python 3.11 security releases lack official desktop
  installers. Do not substitute an older Python or relax the frozen version checks.
- Internet access for the initial pinned dependency installation, and several GB
  of free disk/RAM. Installation downloads packages, never MRI or model weights.
- The owner's authorized runtime ZIP and independently communicated SHA-256.
  Do not unpack it manually; setup verifies and installs only its six allowed files.

### macOS

Open Terminal in the extracted source folder, then run (replace the two placeholders):

```sh
bash setup-macos.command --runtime-zip "/path with spaces/brainage-runtime.zip" --sha256 "OWNER_PROVIDED_SHA256" --device cpu
bash launch-macos.command
```

If Python is installed at a custom location, prefix setup with
`BRAINAGE_PYTHON="/full/path/to/python3.11"`. For Apple Silicon GPU use
`--device auto` instead of `cpu` during setup: existing MPS support is preserved.
Explicit `--device mps` requires an available MPS device. CPU runs without MPS.
After setup, double-clicking `launch-macos.command` also works if executable
permissions are preserved; Terminal plus `bash` works for GitHub ZIP downloads.

### Windows — native execution not yet verified

Open **Command Prompt** in the extracted source folder (not PowerShell), then run:

```bat
setup-windows.cmd --runtime-zip "C:\path with spaces\brainage-runtime.zip" --sha256 "OWNER_PROVIDED_SHA256" --device cpu
launch-windows.cmd
```

Setup uses `py -3.11`, or `python` if the Python launcher is unavailable. It still
requires exactly 3.11.17. Double-click `launch-windows.cmd` after successful setup.
Use a supported 64-bit Python and wheels. Windows has CPU support in the existing
pipeline; native Windows installation/inference must still be tested before
claiming platform validation. MPS is available only on supported Apple hardware.

### Use and verification

1. Open **http://127.0.0.1:8501** after launch. Stop with Ctrl+C in the terminal.
   If occupied, use `bash launch-macos.command --port 8502` or
   `launch-windows.cmd --port 8502` and open that loopback address.
2. Select **English / Türkçe** in the existing app. Upload one authorized 3D T1
   `.nii`/`.nii.gz`, enter chronological age and run analysis. No training occurs.
3. Review raw/corrected brain age, BAG, research reference, QC and all 15 Grad-CAM
   maps. Download PDF (selected language), technical JSON or the complete XAI ZIP.
   Switching language reuses the completed analysis; it does not rerun inference.
4. Research only; BAG/Grad-CAM are non-diagnostic. MRI-derived exports remain
   sensitive. Normal success/error removes temporary MRI copies; abrupt termination
   can leave temporary files. Keep source MRI and downloads private.

Readiness without starting a server:

```sh
# macOS
bash launch-macos.command --check
```

```bat
rem Windows
launch-windows.cmd --check
```

Setup creates only `.venv-instructor`, ignored `configs/inference.local.yaml` and
six files under ignored `artifacts/`. Existing `.venv` is untouched. Identical
artifact files may be reused; different files are never overwritten. Any existing
instructor environment or local config stops setup; use launch for a completed
installation, or retry in a **fresh source copy** after failure. Nothing is silently
removed, upgraded or repaired. Save the error message; do not bypass a failed hash
or version check. Setup and launch both enforce the original `load_runtime_config`.
Missing resources, package/network errors or checksum mismatches stop with an error.
The separate SHA-256 detects corruption, not authenticity of an untrusted sender.

## Türkçe

**İki ayrı paket gerekir:** GitHub'dan kaynak kod ve proje sahibinden özel olarak
alınan **çalışma ZIP'i + SHA-256 özeti**. Kaynak kod/v1.0.0; eğitilmiş ağırlıkları,
kalibrasyon/referans dosyalarını ve şablonları içermez. Bu betikler makaledeki
sürümü, mevcut arayüzü veya bilimsel sonuçları değiştirmez.

1. Kaynak ZIP'ini yazılabilir, yerel bir klasöre çıkarın. Klasör adında boşluk olabilir.
   **Python 3.11.17** kurulu olmalıdır; başka yama sürümü kabul edilmez. İlk bağımlılık
   kurulumu internet gerektirir. MRI veya model otomatik indirilmez.
2. macOS Terminal'de yukarıdaki `bash setup-macos.command ... --device cpu` komutunu;
   Windows **Komut İstemi**'nde `setup-windows.cmd ... --device cpu` komutunu çalıştırın.
   ZIP yolunu ve proje sahibinin ayrı ilettiği SHA-256 değerini yazın. ZIP'i elle açmayın.
   Apple Silicon'da MPS için kurulumda `--device auto` kullanılabilir.
3. macOS: `bash launch-macos.command`; Windows: `launch-windows.cmd`.
   Tarayıcıda **http://127.0.0.1:8501** adresini açın. Durdurmak için Ctrl+C kullanın.
   `--check` yalnızca hazır oluşu doğrular; `--port 8502` başka yerel bağlantı noktasıdır.
4. **Türkçe** dilini seçin; izinli bir T1 MRI yükleyin, kronolojik yaşı girin ve analizi
   başlatın. BAG, 15 Grad-CAM haritası ve kalite uyarılarını inceleyin. PDF seçili dilde,
   JSON sabit teknik şemada indirilir. Dil değişimi yeni tahmin çalıştırmaz.
5. Mevcut ortam veya yerel ayar dosyası varsa kurulum üzerine yazmaz. Tamamlanmış
   kurulumda başlatma betiğini kullanın; başarısız kurulum için temiz kaynak kopyasında
   yeniden deneyin. Sürüm/özet hatalarını atlamayın. `.venv` değiştirilmez.
6. Araştırma amaçlıdır; tanı koymaz. MRI ve türev raporları gizli tutun. Ani kapanmada
   geçici dosyalar kalabilir. Windows gerçek cihazda henüz doğrulanmamıştır.

## Private runtime contents and sharing restrictions / Gizlilik ve paylaşım

The public [six-file checksum manifest](scripts/instructor-runtime.sha256) specifies
exact relative paths: B checkpoint, `bias_correction.json`, `reference.json`,
`slices.json`, MNI T1 population template and its mask. No subject MRI, spreadsheet,
cohort manifest, prediction CSV, Grad-CAM participant export or environment is packaged.
**However, correction/reference retain 84 validation subject identifiers;
reference.json also contains individual corrected-BAG values. The checkpoint's
metadata contains 393 training and 84 validation subject identifiers.** The archive is
therefore private, not anonymized. Original bytes and frozen checksums are preserved.
It is not approved for upload to GitHub, a public release, or general distribution.
Instructor transfer requires explicit owner authorization and privacy/rights review.

- IXI specifies [CC BY-SA 3.0 and source acknowledgement](https://brain-development.org/ixi-dataset/).
  This does not by itself establish permission for every checkpoint/derived-data use.
- The [MNI template license](https://github.com/templateflow/tpl-MNI152NLin2009cAsym/blob/master/LICENSE)
  permits distribution with its copyright notice. Retain that notice with any
  authorized delivery: Copyright (C) 1993–2004 Louis Collins, McConnell Brain Imaging
  Centre, Montreal Neurological Institute, McGill University. The six-file ZIP does
  not add a license file; accompany it with this guide and the upstream license.
- [TorchVision warns that pretrained weights may have dataset-specific terms](https://docs.pytorch.org/vision/0.25/models.html).
  Review ImageNet/pretraining and trained-checkpoint redistribution rights separately.
- No project software LICENSE is currently supplied; resolve source redistribution
  licensing before wider publication. Existing GitHub availability is not a blanket
  permission for model/data redistribution. No new rights are granted by these scripts.

ZIP özel kalmalıdır: eğitim/doğrulama kimlikleri ve bireysel BAG değerleri içerir.
Kimlikler sessizce silinmez, dosyalar yeniden yazılmaz. Öğretim elemanına aktarım için
proje sahibinin açık izni ve ilgili gizlilik/lisans değerlendirmesi gerekir.

### Owner-only packaging (never uploads)

Using an already verified local environment, choose a **new private directory
outside the source repository** (0700 on macOS) and a new ZIP filename:

```sh
.venv/bin/python scripts/instructor.py package --output "/private/owner-folder/brainage-runtime.zip"
```

It verifies the original runtime, writes exactly six files to a private ZIP (0600
on macOS), and creates a separate `.zip.sha256` file. Existing files are refused.
Windows transfer needs a private user folder/NTFS ACL; POSIX mode bits in a ZIP do
not establish Windows access control. Never upload the runtime or private smoke outputs.

## Delivery verification — 2026-12-03

Verified on macOS with Python 3.11.17 in a fresh source copy with spaces in its path:
new isolated environment, pinned installation, pip check, frozen-runtime verification,
launch readiness and loopback HTTP 200. One existing **training** subject completed
CPU inference, all 15 Grad-CAM maps, bilingual UI switching and three-page EN/TR
PDFs plus JSON, with temporary-MRI cleanup and unchanged source MRI. This was one
technical smoke, not a test-set evaluation or new scientific result. Private inputs
and outputs are not in the delivery archive. The full regression suite passed
339 tests (331 existing + 8 delivery checks); Ruff and Git diff checks passed.
No native Windows environment was available; Windows remains unverified.
