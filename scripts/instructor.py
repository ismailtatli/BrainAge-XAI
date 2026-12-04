"""Instructor setup/launch; frozen inference code and checks remain authoritative."""

import argparse
import hashlib
import importlib.metadata
import os
import platform
import re
import stat
import subprocess
import sys
import venv
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-instructor"
PREVIEW_ENV = ROOT / ".venv-preview"
PYTHON_VERSION = "3.11.17"


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def checksum(path):
    with Path(path).open("rb") as stream:
        return digest(stream)


def runtime_files():
    entries = {}
    for line in (ROOT / "scripts/instructor-runtime.sha256").read_text().splitlines():
        sha, name = line.split("  ", 1)
        if not re.fullmatch(r"[0-9a-f]{64}", sha) or not name.startswith("artifacts/"):
            raise ValueError("Invalid public runtime manifest")
        if ".." in Path(name).parts or "\\" in name or name in entries:
            raise ValueError("Unsafe runtime manifest")
        entries[name] = sha
    if len(entries) != 6:
        raise ValueError("Exactly six runtime artifacts are required")
    return entries


def inspect_archive(archive, expected_sha):
    """Validate all bytes and destinations before installing anything; never extractall."""
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha):
        raise ValueError("Supply the SHA-256 received separately from the project owner")
    if checksum(archive) != expected_sha.lower():
        raise ValueError("Runtime ZIP SHA-256 mismatch; do not use this archive")
    expected = runtime_files()
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if len(infos) != 6 or {i.filename for i in infos} != set(expected):
            raise ValueError("ZIP must contain exactly the six approved relative file paths")
        for info in infos:
            if stat.S_ISLNK(info.external_attr >> 16) or info.file_size > 512 * 1024**2:
                raise ValueError("Unsupported ZIP entry")
            with z.open(info) as stream:
                if digest(stream) != expected[info.filename]:
                    raise ValueError(f"Frozen artifact checksum mismatch: {info.filename}")
            destination = ROOT / info.filename
            if destination.resolve() != ROOT.resolve() / info.filename:
                raise ValueError("Runtime destination traverses a symbolic link")
            if destination.exists() and checksum(destination) != expected[info.filename]:
                raise FileExistsError(f"Different artifact already exists: {info.filename}")
    return expected


def install_archive(archive, expected):
    with zipfile.ZipFile(archive) as z:
        for name, sha in expected.items():
            destination = ROOT / name
            if destination.exists():
                if checksum(destination) != sha:
                    raise FileExistsError(f"Refusing to overwrite {name}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as output, z.open(name) as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    output.write(block)
            if checksum(destination) != sha:
                raise ValueError(f"Installed artifact checksum mismatch: {name}")


def env_python(environment=None):
    return (environment or ENV) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(command):
    subprocess.run([str(c) for c in command], cwd=ROOT, check=True)


def verify_runtime():
    from brainage_xai.inference.config import ROOT as installed_root
    from brainage_xai.inference.config import load_runtime_config

    if installed_root.resolve() != ROOT.resolve():
        raise ValueError("The installed package belongs to another source copy; run setup here")
    cfg = load_runtime_config(ROOT / "configs/inference.local.yaml")
    expected = runtime_files()
    for key in ("checkpoint", "correction", "reference", "slices", "template", "template_mask"):
        name = cfg.paths[key].relative_to(ROOT).as_posix()
        if name not in expected or checksum(cfg.paths[key]) != expected[name]:
            raise ValueError(f"Unexpected runtime resource: {key}")
    constraints = (ROOT / "configs/runtime-constraints.txt").read_text().splitlines()
    for line in constraints:
        if "==" in line:
            name, version = line.split("==")
            if name not in {"pytest", "ruff", "pypdf"}:
                if importlib.metadata.version(name) != version:
                    raise ValueError(f"Frozen version required: {name}=={version}")
    import torch

    if cfg.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS requested but unavailable; choose cpu or auto in the local config")
    print(f"FROZEN_RUNTIME=PASS | Python {platform.python_version()} | device={cfg.device}")


def setup(args):
    # Refuse all existing environments, including partial/failed installations.
    if ENV.exists():
        raise FileExistsError(
            ".venv-instructor already exists; nothing was installed. Use launch/verify if ready, "
            "or retry setup in a fresh source copy. The existing environment is untouched."
        )
    config = ROOT / "configs/inference.local.yaml"
    if config.exists():
        raise FileExistsError("Local config already exists; use a fresh source copy for setup")
    expected = inspect_archive(args.runtime_zip.resolve(), args.sha256)
    print("Archive integrity PASS. Creating a separate instructor environment...", flush=True)
    venv.EnvBuilder(with_pip=True).create(ENV)
    run([env_python(), "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
         "-c", ROOT / "configs/runtime-constraints.txt", "-e", ".[modeling,app]"])
    install_archive(args.runtime_zip.resolve(), expected)
    content = (ROOT / "configs/inference.example.yaml").read_text()
    content, count = re.subn(r"(?m)^device: auto$", f"device: {args.device}", content)
    if count != 1:
        raise ValueError("Unexpected example config device field")
    fd = os.open(config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(content)
    run([env_python(), "-m", "pip", "check"])
    run([env_python(), Path(__file__), "verify"])
    print("Setup complete / Kurulum tamamlandı. Run the launch script / Başlatma betiğini açın.")


def verify_preview():
    # No runtime config, checkpoint, reference distribution or template is read.
    from brainage_xai.inference.config import ROOT as installed_root

    if installed_root.resolve() != ROOT.resolve():
        raise ValueError("Installed package belongs to another source copy")
    for line in (ROOT / "configs/runtime-constraints.txt").read_text().splitlines():
        if "==" in line:
            name, version = line.split("==")
            if name not in {"pytest", "ruff", "pypdf"}:
                if importlib.metadata.version(name) != version:
                    raise ValueError(f"Preview dependency required: {name}=={version}")
    print("INTERFACE_PREVIEW=PASS | synthetic UI only | no private runtime required")


def setup_preview():
    if PREVIEW_ENV.exists():
        raise FileExistsError(".venv-preview already exists; launch it or use a fresh source copy")
    venv.EnvBuilder(with_pip=True).create(PREVIEW_ENV)
    run([env_python(PREVIEW_ENV), "-m", "pip", "install", "--no-cache-dir",
         "-c", ROOT / "configs/runtime-constraints.txt", "-e", ".[modeling,app]"])
    run([env_python(PREVIEW_ENV), "-m", "pip", "check"])
    run([env_python(PREVIEW_ENV), Path(__file__), "preview", "--check"])


def package(args):
    from brainage_xai.inference.config import load_runtime_config

    cfg = load_runtime_config(ROOT / "configs/inference.local.yaml")
    expected = runtime_files()
    actual = {cfg.paths[k].relative_to(ROOT).as_posix() for k in
              ("checkpoint", "correction", "reference", "slices", "template", "template_mask")}
    if actual != set(expected):
        raise ValueError("Configured artifact paths differ from the delivery manifest")
    output = args.output.resolve()
    if output == ROOT or output.is_relative_to(ROOT):
        raise ValueError("Private runtime ZIP must be outside the source repository")
    sha_file = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or sha_file.exists():
        raise FileExistsError("Refusing to overwrite an archive or checksum")
    if not output.parent.exists():
        output.parent.mkdir(mode=0o700, parents=True)
    if os.name != "nt" and stat.S_IMODE(output.parent.stat().st_mode) & 0o077:
        raise ValueError("Runtime archive parent must have private permissions (0700)")
    fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file, zipfile.ZipFile(
        file, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as z:
        for name, sha in expected.items():
            if checksum(ROOT / name) != sha:
                raise ValueError(f"Frozen artifact mismatch: {name}")
            z.write(ROOT / name, name)
    sha = checksum(output)
    inspect_archive(output, sha)
    fd = os.open(sha_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(f"{sha}  {output.name}\n")
    print(f"PRIVATE ONLY: {output}\nBytes: {output.stat().st_size}\nSHA-256: {sha}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="BrainAge-XAI instructor setup / öğretim kurulumu")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("setup", help="Create a new isolated environment; never overwrite")
    p.add_argument("--runtime-zip", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    sub.add_parser("preview-setup", help="Install interface-only preview without private artifacts")
    sub.add_parser("verify", help="Verify frozen resources/software without inference")
    p = sub.add_parser("launch", help="Verify then start the existing bilingual app")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--check", action="store_true", help="Check readiness without starting a server")
    p = sub.add_parser("preview", help="Launch synthetic preview; no inference or exports")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("package", help="Owner only: create a private six-artifact ZIP")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if platform.python_version() != PYTHON_VERSION:
            raise ValueError(f"Python {PYTHON_VERSION} required; found {platform.python_version()}")
        if args.command == "setup":
            setup(args)
        elif args.command == "preview-setup":
            setup_preview()
        elif args.command == "package":
            package(args)
        else:
            if args.command == "preview":
                verify_preview()
            else:
                verify_runtime()
            if args.command in {"launch", "preview"} and not args.check:
                if not 1 <= args.port <= 65535:
                    raise ValueError("Port must be between 1 and 65535")
                env = dict(os.environ, BRAINAGE_INFERENCE_CONFIG=str(
                    ROOT / "configs/inference.local.yaml"
                ))
                env.pop("BRAINAGE_INTERFACE_PREVIEW", None)
                if args.command == "preview":
                    env["BRAINAGE_INTERFACE_PREVIEW"] = "1"
                subprocess.run([
                    sys.executable, "-m", "streamlit", "run", str(ROOT / "app/streamlit_app.py"),
                    "--server.address", "127.0.0.1", "--server.port", str(args.port),
                ], cwd=ROOT, env=env, check=True)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError,
            zipfile.BadZipFile, RuntimeError) as exc:
        print(f"ERROR / HATA: {exc}\nSee / Bakınız: INSTALLATION.md. "
              "No training or fallback model is used.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
