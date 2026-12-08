"""Logging, file, hashing, and table-lookup helpers."""
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import dill
import numpy as np
import pandas as pd
from typing import Sequence

# =============================================================================
# Generic utilities
# =============================================================================

def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"Cannot serialize {type(value)!r}")


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )


def save_pickle(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        dill.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return dill.load(handle)


def sha256(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path, hash_content: bool) -> dict[str, Any]:
    result = {"path": str(path), "exists": path.exists()}
    if path.exists() and path.is_file():
        stat = path.stat()
        result.update({"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        if hash_content:
            result["sha256"] = sha256(path)
    return result


def prepare_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)


def create_zip(directory: Path) -> Path:
    zip_path = directory.parent / f"{directory.name}_UPLOAD.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in sorted(directory.iterdir()):
            if path.is_file():
                archive.write(path, arcname=f"{directory.name}/{path.name}")
    return zip_path


def find_table(root: Path, stem: str) -> Path:
    candidates = [
        root / stem,
        root / f"{stem}.csv",
        root / f"{stem}.csv.gz",
        root / stem.upper(),
        root / f"{stem.upper()}.csv",
        root / f"{stem.upper()}.csv.gz",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    if root.exists():
        target_names = {candidate.name.lower() for candidate in candidates}
        for item in root.iterdir():
            if item.name.lower() in target_names:
                return item

    raise FileNotFoundError(
        "Could not locate table. Checked:\n"
        + "\n".join(str(candidate) for candidate in candidates)
    )


def choose_column(frame: pd.DataFrame, candidates: Sequence[str]) -> str:
    mapping = {str(column).strip().lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in mapping:
            return mapping[candidate.lower()]
    raise ValueError(
        f"Missing one of {list(candidates)}; available={list(frame.columns)}"
    )


def describe(values: Sequence[int | float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
        }
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.quantile(array, 0.90)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "max": int(array.max()),
    }
