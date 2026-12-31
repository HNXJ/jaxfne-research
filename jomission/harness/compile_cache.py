"""Opt-in persistent XLA compilation cache helper for jomission (jaxfne>=0.5.20).

Wraps ``jaxfne.enable_compilation_cache`` with:
- default path ``~/.cache/jaxfne-xla`` created with mode ``0700`` (POSIX),
- directory override via ``JOMISSION_XLA_CACHE_DIR``,
- opt-out via ``JOMISSION_ENABLE_XLA_CACHE=0`` (also ``false``/``no``/``off``),
- idempotent re-entry for identical settings (avoids redundant JAX cache resets),
- graceful fallback when ``filelock`` is missing, the cache directory is unsafe
  or unwritable, or the installed runtime lacks compilation cache support.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import jaxfne

ENABLE_ENV = "JOMISSION_ENABLE_XLA_CACHE"
CACHE_DIR_ENV = "JOMISSION_XLA_CACHE_DIR"
_DEFAULT_CACHE_REL = Path(".cache") / "jaxfne-xla"
_DEFAULT_MAX_SIZE_BYTES = 2 * 1024**3
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

_ACTIVE_KEY: tuple[str, int, float] | None = None
_ACTIVE_RESULT: dict[str, Any] | None = None


def _is_opted_out(environ: dict[str, str] | os._Environ[str]) -> bool:
    raw = environ.get(ENABLE_ENV)
    if raw is None:
        return False
    return raw.strip().lower() in _FALSE_VALUES


def resolve_cache_dir(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> Path:
    """Resolve the XLA cache directory from argument, env override, or default."""
    env = os.environ if environ is None else environ
    if cache_dir is not None:
        return Path(cache_dir).expanduser().absolute()
    override = (env.get(CACHE_DIR_ENV) or "").strip()
    if override:
        return Path(override).expanduser().absolute()
    home = (env.get("HOME") or "").strip()
    base = Path(home) if home else Path.home()
    return (base / _DEFAULT_CACHE_REL).expanduser().absolute()


def reset_cache_state() -> None:
    """Clear the idempotency memo without modifying JAX global config."""
    global _ACTIVE_KEY, _ACTIVE_RESULT
    _ACTIVE_KEY = None
    _ACTIVE_RESULT = None


def enable_xla_cache(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
    min_compile_time_secs: float = 0.0,
    force: bool = False,
) -> dict[str, Any]:
    """Enable JAX's persistent compilation cache safely and idempotently.

    Returns a status dictionary containing at least ``enabled`` (bool),
    ``status`` (str), and ``cache_dir`` (str or None).
    """
    global _ACTIVE_KEY, _ACTIVE_RESULT

    if _is_opted_out(os.environ):
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "disabled",
            "reason": f"{ENABLE_ENV}={os.environ.get(ENABLE_ENV, '').strip()}",
            "cache_dir": None,
        }

    # Validate numeric arguments eagerly rather than swallowing caller bugs.
    if isinstance(max_size_bytes, bool) or not isinstance(max_size_bytes, int) or max_size_bytes <= 0:
        raise ValueError(f"max_size_bytes must be a positive integer, got {max_size_bytes!r}")
    if (
        isinstance(min_compile_time_secs, bool)
        or not isinstance(min_compile_time_secs, (int, float))
        or not min_compile_time_secs >= 0.0
        or min_compile_time_secs == float("inf")
    ):
        raise ValueError(
            f"min_compile_time_secs must be a finite number >= 0, got {min_compile_time_secs!r}"
        )

    target = resolve_cache_dir(cache_dir)
    key = (str(target), int(max_size_bytes), float(min_compile_time_secs))
    if not force and _ACTIVE_KEY == key and _ACTIVE_RESULT is not None:
        return {**_ACTIVE_RESULT, "already_enabled": True}

    if importlib.util.find_spec("filelock") is None:
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "filelock_unavailable",
            "cache_dir": str(target),
        }

    enable_fn = getattr(jaxfne, "enable_compilation_cache", None)
    if not callable(enable_fn):
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "runtime_unsupported",
            "cache_dir": str(target),
        }

    try:
        info = enable_fn(
            target,
            max_size_bytes=int(max_size_bytes),
            min_compile_time_secs=float(min_compile_time_secs),
        )
    except ImportError as exc:
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "filelock_unavailable",
            "cache_dir": str(target),
            "error": f"{type(exc).__name__}: {exc}",
        }
    except (PermissionError, NotADirectoryError, OSError) as exc:
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "cache_dir_unavailable",
            "cache_dir": str(target),
            "error": f"{type(exc).__name__}: {exc}",
        }
    except (AttributeError, RuntimeError) as exc:
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "runtime_unsupported",
            "cache_dir": str(target),
            "error": f"{type(exc).__name__}: {exc}",
        }

    result = {
        **dict(info),
        "enabled": True,
        "already_enabled": False,
        "status": str(info.get("status", "enabled")),
        "cache_dir": str(info.get("cache_dir", target)),
    }
    _ACTIVE_KEY = key
    _ACTIVE_RESULT = dict(result)
    return result


__all__ = [
    "CACHE_DIR_ENV",
    "ENABLE_ENV",
    "enable_xla_cache",
    "reset_cache_state",
    "resolve_cache_dir",
]
