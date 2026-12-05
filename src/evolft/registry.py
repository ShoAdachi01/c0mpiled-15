"""Registry & loader for built-in and external TaskSpec plugins."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

from evolft.tasks.json_extract import JsonExtractTask
from evolft.tasks.python_code import PythonCodeTask
from evolft.types import TaskSpec

_BUILTIN_FACTORIES: dict[str, type[Any]] = {
    "json_extract": JsonExtractTask,
    "python_code": PythonCodeTask,
}

try:
    from power_pcb.task import PowerPcbTask

    _BUILTIN_FACTORIES["power_pcb"] = PowerPcbTask
except ImportError:
    pass


def list_builtin_tasks() -> list[tuple[str, str]]:
    """Return `(name, description)` pairs for all built-in TaskSpecs."""
    out: list[tuple[str, str]] = []
    for name, cls in _BUILTIN_FACTORIES.items():
        inst = cls()
        out.append((name, inst.description))
    return out


def _instantiate_or_validate(obj: Any, ref: str) -> TaskSpec:
    candidate = obj() if isinstance(obj, type) else obj
    if not isinstance(candidate, TaskSpec):
        raise TypeError(f"Loaded object from {ref!r} does not satisfy TaskSpec protocol")
    return candidate


def load_task_spec(spec_ref: str) -> TaskSpec:
    """Resolve a built-in name, `module.path:attr`, or `file.py:attr` TaskSpec."""
    if spec_ref in _BUILTIN_FACTORIES:
        return _BUILTIN_FACTORIES[spec_ref]()

    if ":" not in spec_ref:
        available = ", ".join(sorted(_BUILTIN_FACTORIES))
        raise ValueError(
            f"Unknown task {spec_ref!r}. Built-ins: [{available}]. "
            "Or pass 'module.path:attr' / 'path/to/task.py:attr'."
        )

    target, attr_name = spec_ref.rsplit(":", 1)
    target_path = Path(target)
    if target.endswith(".py") or target_path.exists():
        resolved = target_path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"TaskSpec file not found: {resolved}")
        spec = importlib.util.spec_from_file_location("evolft_custom_task", resolved)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module from {resolved}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)

    if not hasattr(mod, attr_name):
        raise AttributeError(f"Attribute {attr_name!r} not found in {target!r}")
    return _instantiate_or_validate(getattr(mod, attr_name), spec_ref)
