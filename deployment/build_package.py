"""Build a no-Python-runtime-required package for the current OS."""

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

from PyInstaller.__main__ import run as run_pyinstaller


ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build" / "radioml2018"
DIST_ROOT = ROOT / "dist"
MODEL = ROOT / "models" / "hierarchical_2018_model.joblib"
ENTRY = ROOT / "deployment" / "infer_npy.py"
NATIVE_SOURCE = ROOT / "deployment" / "native" / "radioml2018_api.c"
PACKAGE_NAME = "radioml2018-snr10-30"
UNUSED_OPTIONAL_MODULES = (
    "PyQt6",
    "PySide6",
    "PyQt5",
    "torch",
    "torchvision",
    "torchaudio",
    "torchtext",
    "tensorflow",
    "keras",
    "transformers",
    "datasets",
    "pyarrow",
    "pandas",
    "matplotlib",
    "seaborn",
    "onnxruntime",
    "lightning",
    "pytorch_lightning",
    "hydra",
    "xgboost",
    "lightgbm",
    "catboost",
    "jax",
    "jaxlib",
    "cupy",
    "dask",
    "ray",
    "h5py",
    "IPython",
    "jupyter",
    "notebook",
)


def remove_readonly(func, path, exc_info) -> None:
    error = exc_info[1]
    if not isinstance(error, PermissionError):
        raise error
    os.chmod(path, stat.S_IWRITE)
    func(path)


def build_worker(worker_dist: Path, work_dir: Path) -> Path:
    if not MODEL.is_file():
        raise FileNotFoundError(f"Required trained model not found: {MODEL}")

    args = [
        "--clean",
        "--noconfirm",
        "--onedir",
        "--name",
        "radioml2018_infer",
        "--distpath",
        str(worker_dist),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--paths",
        str(ROOT),
        "--add-data",
        f"{MODEL}{os.pathsep}models",
    ]
    for module in UNUSED_OPTIONAL_MODULES:
        args.extend(("--exclude-module", module))
    args.append(str(ENTRY))
    run_pyinstaller(args)
    worker = worker_dist / "radioml2018_infer" / "radioml2018_infer"
    if os.name == "nt":
        worker = worker.with_suffix(".exe")
    if not worker.exists():
        raise FileNotFoundError(f"PyInstaller did not create the worker: {worker}")
    return worker


def build_native_api(package_dir: Path) -> None:
    compiler = os.environ.get("CC", "gcc")
    if os.name == "nt":
        output = package_dir / "radioml2018_api.dll"
        command = [
            compiler, "-O2", "-std=c11", "-shared", "-static-libgcc",
            str(NATIVE_SOURCE), "-o", str(output),
        ]
    else:
        output = package_dir / "libradioml2018_api.so"
        command = [
            compiler, "-O2", "-std=c11", "-shared", "-fPIC",
            str(NATIVE_SOURCE), "-o", str(output), "-ldl",
        ]
    subprocess.run(command, check=True, cwd=ROOT)


def main() -> None:
    if sys.platform not in ("win32", "linux"):
        raise RuntimeError("Build packages on Windows or Linux x64 hosts.")

    worker_dist = BUILD_DIR / "worker-dist"
    work_dir = BUILD_DIR / "pyinstaller"
    package_dir = DIST_ROOT / PACKAGE_NAME
    for path in (worker_dist, work_dir, package_dir):
        if path.exists():
            shutil.rmtree(path, onerror=remove_readonly)
    package_dir.mkdir(parents=True)

    worker = build_worker(worker_dist, work_dir)
    shutil.copytree(worker.parent, package_dir / "worker")
    build_native_api(package_dir)

    readme = ROOT / "deployment" / "PACKAGE_README.txt"
    shutil.copy2(readme, package_dir / readme.name)
    api_doc = ROOT / "docs" / "RADIOML2018_API.md"
    shutil.copy2(api_doc, package_dir / api_doc.name)
    include_dir = package_dir / "include"
    include_dir.mkdir()
    shutil.copy2(
        ROOT / "deployment" / "include" / "radioml2018_api.h",
        include_dir / "radioml2018_api.h",
    )
    platform_name = "windows" if os.name == "nt" else "linux"
    archive = DIST_ROOT / f"{PACKAGE_NAME}-{platform_name}-x64"
    archive_path = Path(shutil.make_archive(
        str(archive), "zip", root_dir=DIST_ROOT, base_dir=PACKAGE_NAME
    ))
    print(f"Package created: {package_dir}")
    print(f"Archive created: {archive_path}")


if __name__ == "__main__":
    main()
