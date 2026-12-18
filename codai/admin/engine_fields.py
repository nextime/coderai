# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""The per-model engine settings the models page offers, read from the code.

A models.json entry may carry a block named after its engine (``"strata": {...}``,
``"llamampere": {...}``) that overrides that engine's install-wide settings for
this one model. Which keys a block may set is decided by the backend that applies
it (``_LLAMASRV_FIELDS``, ``managed_engine._FIELDS``); the type, the default and
the explanation come from the engine's config dataclass. Deriving the page's
fields from those same lists, rather than repeating them in the page, is what
keeps a new setting from being settable only by hand in models.json.
"""

from __future__ import annotations

import dataclasses
import inspect
import re
import typing
from typing import Dict, List, Optional, Tuple

from codai import config as C

#: Keys the models page already edits with a control of their own; the generic
#: panel leaves them out so two controls never write one key.
OWN_CONTROLS = {
    "llamampere": frozenset({"ram_tier", "ram_tier_headroom_mib", "ram_tier_reserve_mib"}),
    "llamasrv": frozenset({"ram_tier", "ram_tier_headroom_mib", "ram_tier_reserve_mib"}),
}


#: Explanations for settings every engine shares, where the dataclass has none.
COMMON_HELP = {
    "ctx": "Context window in tokens for this model (blank = the entry's n_ctx, else the engine's default).",
    "parallel": "How many requests the engine serves at once.",
    "extra_args": "Extra command-line arguments appended to the engine's launch, as on a shell line.",
    "extra_env": "Extra environment for the engine, whitespace-separated KEY=VALUE.",
    "ready_timeout_s": "Seconds to wait for the engine to load before giving up.",
}


def _engines() -> Dict[str, Tuple[type, tuple, str]]:
    from codai.backends.llamasrv import _LLAMASRV_FIELDS
    from codai.backends.managed_engine import _FIELDS as _MANAGED
    return {
        "llamampere": (C.LlamAmpereConfig, _LLAMASRV_FIELDS, "llamAmpere"),
        "llamasrv": (C.LlamaSrvConfig, _LLAMASRV_FIELDS, "llama-server"),
        "strata": (C.StrataConfig, _MANAGED, "Strata"),
        "qwenflash": (C.QwenFlashConfig, _MANAGED, "lean-qwenflash"),
        "magnitude": (C.MagnitudeConfig, _MANAGED, "Magnitude"),
        "maya": (C.MayaConfig, _MANAGED, "Project Maya"),
        "glmflashlite": (C.GlmFlashLiteConfig, _MANAGED, "glm-flash-lite"),
    }


def engine_keys() -> Tuple[str, ...]:
    return tuple(_engines())


_FIELD_LINE = re.compile(r"^\s{4}(\w+)\s*:\s*[^=]+?(?:=.*?)?(?:#\s*(.*))?$")


def _comments(cls: type) -> Dict[str, str]:
    """``field -> explanation`` from the dataclass source: the comment on the
    field's own line, else the comment lines right above it. The subclass wins
    over a base class that declares the same field."""
    out: Dict[str, str] = {}
    for klass in reversed(cls.__mro__):
        if not dataclasses.is_dataclass(klass) or klass is object:
            continue
        try:
            lines = inspect.getsource(klass).splitlines()
        except (OSError, TypeError):
            continue
        above: List[str] = []
        shared = ""          # a comment block above a run of fields explains each of them
        for line in lines[1:]:
            s = line.strip()
            if s.startswith("#") and line.startswith("    ") and not line.startswith("     "):
                above.append(s.lstrip("#").strip())
                continue
            m = _FIELD_LINE.match(line) if not s.startswith(('"', "'", "def ", "@")) else None
            if m and line.startswith("    ") and not line.startswith("     "):
                if above:
                    shared = " ".join(above).strip()
                text = (m.group(2) or "").strip() or shared
                if text:
                    out[m.group(1)] = text
                elif m.group(1) not in out:
                    out[m.group(1)] = ""
                if m.group(2):
                    shared = ""
            else:
                shared = ""
            above = []
    return out


def _kind(tp) -> Tuple[str, bool]:
    """``(bool|int|float|str, nullable)`` for a dataclass field's annotation."""
    nullable = False
    origin = typing.get_origin(tp)
    if origin is typing.Union:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        nullable = len(args) < len(typing.get_args(tp))
        tp = args[0] if len(args) == 1 else str
    for t in (bool, int, float):
        if tp is t:
            return t.__name__, nullable
    return "str", nullable


def fields_for(engine: str) -> List[dict]:
    """The settings a model's ``<engine>`` block may set, in the order the backend
    lists them: name, kind, the install's default and the explanation."""
    spec = _engines().get(engine)
    if spec is None:
        return []
    cls, allowed, _label = spec
    hints = typing.get_type_hints(cls)
    by_name = {f.name: f for f in dataclasses.fields(cls)}
    notes = _comments(cls)
    out = []
    for name in allowed:
        f = by_name.get(name)
        if f is None or name in OWN_CONTROLS.get(engine, ()):
            continue
        kind, nullable = _kind(hints.get(name, str))
        default = f.default if f.default is not dataclasses.MISSING else (
            f.default_factory() if f.default_factory is not dataclasses.MISSING else None)
        out.append({"name": name, "kind": kind, "nullable": nullable,
                    "default": default, "help": notes.get(name, "") or COMMON_HELP.get(name, "")})
    return out


def catalog() -> Dict[str, dict]:
    """Every engine's per-model settings, for the models page."""
    return {k: {"label": spec[2], "fields": fields_for(k)} for k, spec in _engines().items()}


def coerce(kind: str, value):
    """A value from the page as the type the engine setting has; None = unset."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    if kind == "bool":
        if isinstance(value, bool):
            return value
        v = str(value).strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"expected on/off, got {value!r}")
    if kind == "int":
        return int(float(value))
    if kind == "float":
        return float(value)
    return str(value).strip()


def merge_block(engine: str, previous: Optional[dict], sent: Optional[dict]) -> dict:
    """The ``<engine>`` block to store when the page sends ``sent``.

    The page owns the keys it shows: a value it sends is stored (as the
    setting's type), one it leaves empty is removed. Keys it does not show --
    a control of its own (the RAM tier), or a hand-written key no backend reads
    yet -- are kept as they were."""
    shown = {f["name"]: f["kind"] for f in fields_for(engine)}
    out = {k: v for k, v in (previous or {}).items() if k not in shown}
    for k, v in (sent or {}).items():
        if k not in shown:
            continue
        try:
            cv = coerce(shown[k], v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{engine}.{k}: {exc}") from None
        if cv is not None:
            out[k] = cv
    return out
