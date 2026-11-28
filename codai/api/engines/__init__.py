# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
# Licensed under the GNU GPL v3 or later; see codai/__init__.py.
"""Per-engine adapters for :mod:`codai.api.managed_engine_worker`."""


def adapter_for(key: str):
    key = (key or "").strip().lower()
    if key == "strata":
        from codai.api.engines.strata import StrataAdapter
        return StrataAdapter()
    if key in ("qwenflash", "lean-qwenflash", "lean_qwenflash"):
        from codai.api.engines.qwenflash import QwenFlashAdapter
        return QwenFlashAdapter()
    if key == "magnitude":
        from codai.api.engines.magnitude import MagnitudeAdapter
        return MagnitudeAdapter()
    if key in ("maya", "project-maya", "project_maya"):
        from codai.api.engines.maya import MayaAdapter
        return MayaAdapter()
    if key in ("glmflashlite", "glm-flash-lite", "glm_flash_lite"):
        from codai.api.engines.glmflashlite import GlmFlashLiteAdapter
        return GlmFlashLiteAdapter()
    raise KeyError(f"no engine adapter for {key!r}")
