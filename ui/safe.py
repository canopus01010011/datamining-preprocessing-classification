"""
ui/safe.py - the door between the interface and the teammates' modules/.

Two kinds of teammate code:

1. REAL, finished modules (modules/data_loader.py, modules/explore.py).
   Views call them directly; `real_module()` only imports them lazily so a
   missing dependency becomes a styled banner instead of a crash at start-up.

2. STUB modules still being written (preprocessing, classifiers, evaluation,
   prediction). Views reach them ONLY through this file:

       ok, result = safe.core("train_model", model_id, df, target, params, 0.2)
       ops        = safe.registry("PREPROCESSING_OPS")
       ok, result = safe.safe_call(op["apply"], df, **params)

   * DEMO_MODE (ui/demo_data.py): the same names are served by
     ui/demo_data.py instead, so every page can be previewed fully populated.
   * NotImplementedError -> "Not implemented yet. Waiting for modules/<file>.py" card
   * ValueError          -> styled error banner with the teammate's message
   * anything else       -> generic error banner + collapsed technical detail
   * a module that fails to import -> banner naming the file; the app keeps running

3. REAL algorithms registered in modules/classifiers.py MODELS (today: KNN).
   They are used in BOTH modes, like data_loader / explore: in DEMO_MODE the
   registry shows the real entry instead of the demo one, and train_model /
   predict_one for that model id go to modules/classifiers.py.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from ui import components as ui
from ui import demo_data

_ROOT = Path(__file__).resolve().parent.parent

# Stub functions used by the interface -> module that must provide them.
STUB_FUNCTIONS: dict[str, str] = {
    "train_model": "modules.classifiers",
    "predict_one": "modules.classifiers",
    "compute_metrics": "modules.evaluation",
    "input_schema": "modules.prediction",
    "predict_instance": "modules.prediction",
    "accuracy_vs_k": "modules.algos.knn",   # real (KNN), no demo twin needed
}
STUB_REGISTRIES: dict[str, str] = {
    "PREPROCESSING_OPS": "modules.preprocessing",
    "MODELS": "modules.classifiers",
}


class _Pending:
    """Returned as `result` by safe_call when the function is not implemented yet."""

    def __repr__(self) -> str:
        return "PENDING"


PENDING = _Pending()


def demo_mode() -> bool:
    return bool(demo_data.DEMO_MODE)


def owner_file(module_name: str) -> str:
    """'modules.classifiers' -> 'modules/classifiers.py' (path relative to the repo)."""
    try:
        path = Path(importlib.import_module(module_name).__file__).resolve()
        return path.relative_to(_ROOT).as_posix()
    except Exception:  # noqa: BLE001
        return module_name.replace(".", "/") + ".py"


def _import_failed(module_name: str, exc: Exception) -> None:
    hint = ("A required package is missing: run pip install -r requirements.txt."
            if isinstance(exc, ModuleNotFoundError) and not str(getattr(exc, "name", "")).startswith("modules")
            else "The file contains an error, so this part of the page is unavailable. Ask its owner to check it.")
    ui.banner("error", f"{module_name.replace('.', '/')}.py could not be loaded", hint)
    with st.expander("Technical details"):
        st.caption(f"{type(exc).__name__}: {exc}")


def real_module(module_name: str):
    """Import a teammate module, or show a styled banner and return None."""
    try:
        return importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001 - never crash the whole app on import
        _import_failed(module_name, exc)
        return None


def _real_models() -> list[dict[str, Any]]:
    """Entries of modules/classifiers.py MODELS (quiet: no banner on failure)."""
    try:
        return list(getattr(importlib.import_module("modules.classifiers"), "MODELS", None) or [])
    except Exception:  # noqa: BLE001 - the normal path shows the banner
        return []


def is_real_model(model_id: str | None) -> bool:
    """True when `model_id` is registered in modules/classifiers.py (implemented)."""
    return any(m.get("id") == model_id for m in _real_models())


def registry(name: str, show_pending: bool = True) -> list[dict[str, Any]]:
    """Return a registry (demo or modules/). When it is empty and show_pending
    is True, render the "Waiting for modules/..." card in place."""
    if demo_mode():
        items = list(getattr(demo_data, name))
        if name == "MODELS":   # real algorithms replace their demo twin
            real = {m["id"]: m for m in _real_models()}
            items = [real.pop(m["id"], m) for m in items] + list(real.values())
        return items
    module_name = STUB_REGISTRIES[name]
    mod = real_module(module_name)
    items = list(getattr(mod, name, None) or []) if mod else []
    if mod and not items and show_pending:
        ui.pending_card(owner_file(module_name), name, is_registry=True)
    return items


def safe_call(fn: Callable[..., Any], *args: Any, error_title: str = "Something went wrong",
              quiet_pending: bool = False, **kwargs: Any) -> tuple[bool, Any]:
    """Run `fn` and turn every failure into a styled message.

    Returns (ok, result). On failure a card or banner has already been
    rendered at the current position and result is None, or PENDING when the
    function raised NotImplementedError. With quiet_pending=True nothing is
    rendered in that case, so the caller can fall back to something else.
    """
    try:
        return True, fn(*args, **kwargs)
    except NotImplementedError as exc:
        if not quiet_pending:
            name = getattr(fn, "__name__", "function")
            ui.pending_card(owner_file(getattr(fn, "__module__", "modules")), name, str(exc))
        return False, PENDING
    except ValueError as exc:          # contract: friendly, user-facing message
        ui.banner("error", error_title, str(exc))
    except Exception as exc:  # noqa: BLE001 - UI boundary: never leak a traceback
        ui.banner("error", error_title, "An unexpected error occurred. Check your inputs and try again.")
        with st.expander("Technical details"):
            st.caption(f"{type(exc).__name__}: {exc}")
    return False, None


call = safe_call  # short alias used by the views


def _model_id_of(name: str, args: tuple) -> str | None:
    if name == "train_model" and args:
        return args[0]
    if name == "predict_one" and args and isinstance(args[0], dict):
        return args[0].get("model_id")
    return None


def impl(name: str, model_id: str | None = None) -> Callable[..., Any] | None:
    """Resolve a stub function by name: ui/demo_data.py in DEMO_MODE, modules/ otherwise.
    A real algorithm (see is_real_model), or a name with no demo twin, always uses modules/."""
    if demo_mode() and hasattr(demo_data, name) and not (model_id and is_real_model(model_id)):
        return getattr(demo_data, name)
    module_name = STUB_FUNCTIONS[name]
    mod = real_module(module_name)
    if mod is None:
        return None
    fn = getattr(mod, name, None)
    if fn is None:
        ui.pending_card(owner_file(module_name), name,
                        "This function is missing from the file (renamed or deleted?).")
    return fn


def core(name: str, *args: Any, error_title: str = "Something went wrong",
         **kwargs: Any) -> tuple[bool, Any]:
    """Call a stub function by name, safely (see module docstring)."""
    fn = impl(name, _model_id_of(name, args))
    if fn is None:
        return False, None
    return safe_call(fn, *args, error_title=error_title, **kwargs)
