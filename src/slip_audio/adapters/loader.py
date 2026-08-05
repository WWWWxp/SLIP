from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

from slip_audio.types import VAEAdapter, VAEInfo


def load_mapping(path: str | Path | None) -> dict[str, Any]:
    if path is None or not str(path).strip():
        return {}
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Configuration file not found: {source}")
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
    else:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration must contain a mapping: {source}")
    return payload


def _load_module(target: str) -> tuple[ModuleType, str]:
    if ":" not in target:
        raise ValueError("Adapter target must use 'module:object' or 'adapter.py:object' syntax.")
    module_text, object_name = target.rsplit(":", 1)
    candidate = Path(module_text).expanduser()
    if candidate.suffix == ".py" or candidate.exists():
        path = candidate.resolve()
        if not path.exists():
            raise FileNotFoundError(f"Adapter module file not found: {path}")
        module_name = f"slip_user_adapter_{path.stem}_{abs(hash(str(path)))}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not import adapter module from {path}.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, object_name
    return importlib.import_module(module_text), object_name


def load_adapter(target: str, kwargs: dict[str, Any] | None = None) -> VAEAdapter:
    """Load an adapter class/factory from ``module:object`` or ``file.py:object``."""

    target = str(target)
    module, object_name = _load_module(target)
    try:
        factory = getattr(module, object_name)
    except AttributeError as exc:
        raise AttributeError(f"Adapter object {object_name!r} not found in {module.__name__!r}.") from exc
    if not callable(factory):
        raise TypeError(f"Adapter target must be callable, got {type(factory).__name__}.")
    adapter = factory(**dict(kwargs or {}))
    for attribute in ("info", "encode", "decode", "to", "eval"):
        if not hasattr(adapter, attribute):
            raise TypeError(f"Adapter {target!r} is missing required attribute {attribute!r}.")
    if not isinstance(adapter.info, VAEInfo):
        raise TypeError(f"Adapter.info must be VAEInfo, got {type(adapter.info).__name__}.")
    for method in ("encode", "decode", "to", "eval"):
        if not inspect.ismethod(getattr(adapter, method)) and not callable(getattr(adapter, method)):
            raise TypeError(f"Adapter.{method} must be callable.")
    return adapter
