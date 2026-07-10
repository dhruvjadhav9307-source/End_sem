"""Hierarchical YAML configuration with attribute-style access."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Mapping

import yaml


class Config(Mapping):
    """Recursive attribute-access wrapper around a dict.

    Supports both dotted attribute access (``cfg.optim.lr``) and dict-style
    lookup (``cfg["optim"]["lr"]``) so callers can pick whichever reads best.
    """

    def __init__(self, data: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_data", dict(data))

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(item)
        try:
            value = self._data[item]
        except KeyError as exc:
            raise AttributeError(item) from exc
        return Config(value) if isinstance(value, Mapping) else value

    def __getitem__(self, key: str) -> Any:
        value = self._data[key]
        return Config(value) if isinstance(value, Mapping) else value

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, item: object) -> bool:
        return item in self._data

    def get(self, key: str, default: Any = None) -> Any:
        value = self._data.get(key, default)
        return Config(value) if isinstance(value, Mapping) else value

    def to_dict(self) -> dict[str, Any]:
        """Return a deep copy as plain nested dicts (JSON/YAML serialisable)."""
        def _convert(v: Any) -> Any:
            if isinstance(v, Config):
                return v.to_dict()
            if isinstance(v, Mapping):
                return {k: _convert(x) for k, x in v.items()}
            if isinstance(v, list):
                return [_convert(x) for x in v]
            return v
        return {k: _convert(v) for k, v in self._data.items()}

    def merge(self, other: Mapping[str, Any]) -> "Config":
        """Return a new Config with ``other`` deep-merged on top of self."""
        merged = _deep_merge(self.to_dict(), dict(other))
        return Config(merged)


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    result = dict(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, Mapping)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> Config:
    """Load a YAML config, resolving any ``_inherit`` chain.

    ``_inherit`` may be a filename (looked up relative to the current file) or
    an absolute path. Inheritance is transitive and applied depth-first so the
    child always wins on conflicts.
    """
    path = Path(path).resolve()
    data = _load_with_inheritance(path)
    return Config(data)


def _load_with_inheritance(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    parent_spec = raw.pop("_inherit", None)
    if parent_spec is None:
        return raw
    parent_path = Path(parent_spec)
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    parent = _load_with_inheritance(parent_path.resolve())
    return _deep_merge(parent, raw)
