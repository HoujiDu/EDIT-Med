"""Shared I/O, seeding, device, and run-environment helpers."""
from __future__ import annotations

import json
import os
import pickle
import platform
import random
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

try:
    import dill as _pickle
except ImportError:
    import pickle as _pickle

from .config import TrainingConfig

def project_root() -> Path:
    # Directory of the EDIT-Med method (methods/editmed), one level above this package.
    return Path(__file__).resolve().parent.parent


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open('r', encoding='utf-8') as handle:
        return json.load(handle)


def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=_json_default)


def _json_default(value: Any) -> Any:
    if hasattr(value, 'item'):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f'Cannot serialize {type(value)!r}')


def save_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def load_pickle(path: str | Path) -> Any:
    path = Path(path)
    try:
        with path.open('rb') as handle:
            return _pickle.load(handle)
    except Exception:
        with path.open('rb') as handle:
            return pickle.load(handle)


def save_pickle(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        _pickle.dump(value, handle)


def resolve_existing(candidates: Iterable[str | Path], base: str | Path | None=None) -> Path | None:
    roots = [Path.cwd(), project_root()]
    if base is not None:
        roots.insert(0, Path(base))
    expanded_roots: list[Path] = []
    for root in roots:
        root = root.resolve()
        expanded_roots.append(root)
        expanded_roots.extend(list(root.parents)[:4])
    seen: set[Path] = set()
    for raw in candidates:
        candidate = Path(raw)
        checks = [candidate] if candidate.is_absolute() else [root / candidate for root in expanded_roots]
        if not candidate.is_absolute():
            checks.extend((root / 'data' / candidate.name for root in expanded_roots))
        for path in checks:
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            if path.exists():
                return path
    return None


def atomic_marker(path: str | Path, text: str='completed') -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def set_seed(seed: int, deterministic: bool=False) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def parameter_count(module: nn.Module, *, trainable_only: bool=False) -> int:
    """Count model parameters, optionally excluding frozen parameters."""
    return sum((parameter.numel() for parameter in module.parameters() if not trainable_only or parameter.requires_grad))


def buffer_value_count(module: nn.Module) -> int:
    """Count persistent and non-persistent tensor values registered as buffers."""
    return sum((buffer.numel() for buffer in module.buffers()))


def tensor_storage_megabytes(module: nn.Module) -> float:
    """Estimate parameter-plus-buffer tensor storage in MiB."""
    bytes_used = sum((value.numel() * value.element_size() for value in list(module.parameters()) + list(module.buffers())))
    return float(bytes_used / 1024.0 ** 2)


def safe_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else 0.0


def progress(message: str) -> None:
    sys.stdout.write(message)
    sys.stdout.flush()


def nonfinite_tensor_names(mapping: dict[str, Any]) -> list[str]:
    return [name for name, value in mapping.items() if torch.is_tensor(value) and value.is_floating_point() and (not torch.isfinite(value).all())]


def _progress(message: str) -> None:
    print(message, end='', flush=True)


def _device(config: TrainingConfig) -> torch.device:
    if torch.cuda.is_available() and config.device.startswith('cuda'):
        return torch.device(config.device)
    return torch.device('cpu')


def _torch_load(path: str | Path, map_location: Any = 'cpu') -> Any:
    """Load checkpoints across old and new PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _make_grad_scaler(device: torch.device, enabled: bool) -> Any:
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['torch_cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if torch.cuda.is_available() and 'torch_cuda' in state:
        torch.cuda.set_rng_state_all(state['torch_cuda'])


def environment_manifest() -> dict[str, Any]:
    gpu_names = []
    if torch.cuda.is_available():
        gpu_names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    return {
        'created_at': datetime.now().isoformat(),
        'platform': platform.platform(),
        'python': platform.python_version(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'cuda_available': torch.cuda.is_available(),
        'torch_cuda_version': torch.version.cuda,
        'cudnn_version': torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        'gpu_names': gpu_names,
        'command': ' '.join(sys.argv),
    }
