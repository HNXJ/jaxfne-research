"""Persistent XLA compilation cache helper for jomission (jaxfne>=0.5.20).

Contract:
- Nothing is enabled on module import.
- Once a runner explicitly invokes ``enable_xla_cache()``, JAX's persistent
  compilation cache is activated by default unless ``JOMISSION_ENABLE_XLA_CACHE``
  is set to a falsy value (``0``/``false``/``no``/``off``).
- Setting ``JOMISSION_ENABLE_XLA_CACHE`` to a falsy value after activation (or
  calling ``disable_xla_cache()`` directly) clears the idempotency memo, updates
  global JAX config, resets JAX's compilation cache handle, and reports the
  actual live JAX runtime state via ``runtime_enabled`` / ``runtime_cache_dir``.
- Default path ``~/.cache/jaxfne-xla`` created with mode ``0700`` (POSIX),
  overridable via ``JOMISSION_XLA_CACHE_DIR``.
- Graceful fallback when ``filelock`` is missing, the cache directory is unsafe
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


def get_xla_cache_runtime_state() -> dict[str, Any]:
    """Read live JAX global compilation-cache configuration values."""
    import jax

    return {
        "jax_enable_compilation_cache": bool(
            getattr(jax.config, "jax_enable_compilation_cache", False)
        ),
        "jax_compilation_cache_dir": str(
            getattr(jax.config, "jax_compilation_cache_dir", "") or ""
        ),
        "jax_compilation_cache_max_size": getattr(
            jax.config, "jax_compilation_cache_max_size", None
        ),
        "jax_persistent_cache_min_compile_time_secs": getattr(
            jax.config, "jax_persistent_cache_min_compile_time_secs", None
        ),
    }


def _runtime_fields() -> dict[str, Any]:
    state = get_xla_cache_runtime_state()
    return {
        "runtime_enabled": state["jax_enable_compilation_cache"],
        "runtime_cache_dir": state["jax_compilation_cache_dir"],
    }


def disable_xla_cache(reason: str = "explicit_disable") -> dict[str, Any]:
    """Disable JAX's global persistent compilation cache and clear local memo."""
    global _ACTIVE_KEY, _ACTIVE_RESULT
    _ACTIVE_KEY = None
    _ACTIVE_RESULT = None

    import jax
    from jax.experimental.compilation_cache import compilation_cache as _jax_cache

    jax.config.update("jax_enable_compilation_cache", False)
    jax.config.update("jax_compilation_cache_dir", "")
    _jax_cache.reset_cache()

    return {
        "enabled": False,
        "already_enabled": False,
        "status": "disabled",
        "reason": reason,
        "cache_dir": None,
        **_runtime_fields(),
    }


def enable_xla_cache(
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    max_size_bytes: int = _DEFAULT_MAX_SIZE_BYTES,
    min_compile_time_secs: float = 0.0,
    force: bool = False,
) -> dict[str, Any]:
    """Enable JAX's persistent compilation cache safely and idempotently.

    Caching is never activated on import. Once invoked, this enables caching
    unless ``JOMISSION_ENABLE_XLA_CACHE`` is set to ``0``/``false``/``no``/``off``;
    if opted out after prior activation, the live global JAX cache is disabled.

    Returns a status dictionary containing ``enabled`` (bool), ``status`` (str),
    ``cache_dir`` (str or None), and live runtime state fields
    ``runtime_enabled`` (bool) and ``runtime_cache_dir`` (str).
    """
    global _ACTIVE_KEY, _ACTIVE_RESULT

    if _is_opted_out(os.environ):
        return disable_xla_cache(
            reason=f"{ENABLE_ENV}={os.environ.get(ENABLE_ENV, '').strip()}"
        )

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
        return {**_ACTIVE_RESULT, "already_enabled": True, **_runtime_fields()}

    if importlib.util.find_spec("filelock") is None:
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "filelock_unavailable",
            "cache_dir": str(target),
            **_runtime_fields(),
        }

    enable_fn = getattr(jaxfne, "enable_compilation_cache", None)
    if not callable(enable_fn):
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "runtime_unsupported",
            "cache_dir": str(target),
            **_runtime_fields(),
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
            **_runtime_fields(),
        }
    except (PermissionError, NotADirectoryError, OSError) as exc:
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "cache_dir_unavailable",
            "cache_dir": str(target),
            "error": f"{type(exc).__name__}: {exc}",
            **_runtime_fields(),
        }
    except (AttributeError, RuntimeError) as exc:
        return {
            "enabled": False,
            "already_enabled": False,
            "status": "skipped",
            "reason": "runtime_unsupported",
            "cache_dir": str(target),
            "error": f"{type(exc).__name__}: {exc}",
            **_runtime_fields(),
        }

    result = {
        **dict(info),
        "enabled": True,
        "already_enabled": False,
        "status": str(info.get("status", "enabled")),
        "cache_dir": str(info.get("cache_dir", target)),
        **_runtime_fields(),
    }
    _ACTIVE_KEY = key
    _ACTIVE_RESULT = dict(result)
    return result


__all__ = [
    "CACHE_DIR_ENV",
    "ENABLE_ENV",
    "disable_xla_cache",
    "enable_xla_cache",
    "get_xla_cache_runtime_state",
    "reset_cache_state",
    "resolve_cache_dir",
]
