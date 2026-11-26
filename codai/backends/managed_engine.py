# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""OpenAI proxy to a managed external engine: Strata, lean-qwenflash, Magnitude.

A subclass of the ``llama-server`` proxy, not a new one: the wire is the same
OpenAI shape and the hard parts of it -- structured tool calls, the separated
reasoning, a mid-stream error under HTTP 200, the per-launch bearer, and finding
the model's local GGUF -- were each a bug once and are fixed there. What differs
is only whose lifecycle it is (:mod:`codai.api.managed_engine_worker`) and, for
lean-qwenflash, that the model is an EXL3 directory rather than a GGUF.
"""

import os
from typing import Optional

from codai.backends.llamasrv import LlamaSrvBackend


#: What a model's own ``<engine>`` block in models.json may set. Install-level
#: fields (install_dir, auto_build, repo_url, git_ref, release_*, service_url,
#: api_key) are not here: one model must not be able to rebuild the engine for
#: every other model sharing it.
_FIELDS = (
    "ctx", "parallel", "extra_args", "extra_env", "ready_timeout_s",
    # strata
    "drafting", "data_dir",
    # qwenflash
    "store_path", "ram_gb", "chunk", "vram_limit_gb", "ram_limit_gb",
    # magnitude
    "model_store", "cache_root",
)


class ManagedEngineBackend(LlamaSrvBackend):
    """Proxy to one :class:`codai.config.ManagedEngineConfig` engine."""

    supports_vision = False      # each engine's vision path is off in this integration

    def __init__(self, cfg=None):
        if cfg is None:
            raise ValueError("ManagedEngineBackend needs the engine's config")
        super().__init__(cfg)
        from codai.api import managed_engine_worker as w
        self._engine = w.engine_key(cfg)
        self._model_id = getattr(cfg, "model_id", "") or self._engine

    def load_model(self, model_name: str, **kwargs) -> None:
        from codai.api import managed_engine_worker as w
        from codai.backends.overrides import apply, model_block

        if model_name:
            self._model_id = model_name
        ctx = kwargs.get("n_ctx", kwargs.get("ctx"))
        if isinstance(ctx, (list, tuple)):
            ctx = ctx[0] if ctx else None
        try:
            ctx = int(ctx) if ctx else 0
        except (TypeError, ValueError):
            ctx = 0

        blk = model_block(model_name, self._engine) or {}
        for old in getattr(type(self._cfg), "LEGACY_ENGINE_KEYS", ()) or ():
            if blk:
                break
            blk = model_block(model_name, old) or {}
        if blk:
            self._cfg = apply(self._cfg, blk, _FIELDS, self._engine)
        try:
            blk_ctx = int((blk or {}).get("ctx") or 0)
        except (TypeError, ValueError):
            blk_ctx = 0
        self._ctx = blk_ctx or ctx or int(getattr(self._cfg, "ctx", 0) or 0) or self._ctx

        model_path = self._resolve_model(model_name)
        self._served_name = model_name or self._model_id
        self._svc_key = w.service_key(self._cfg, model_path or "")
        self._url, self._bearer = w.ensure_service(
            self._cfg, model_path or "", ctx=self._ctx, model_name=self._served_name,
            entry=self._entry_for(model_name) or {})
        # Magnitude names a model by its own id; requests have to carry it.
        own = w.served_name(self._svc_key)
        if own:
            self._served_name = own

    def _resolve_model(self, model_name: str) -> Optional[str]:
        if self._engine != "qwenflash":
            return self._resolve_gguf(model_name)
        # lean-qwenflash serves an EXL3 checkpoint DIRECTORY and never downloads.
        for cand in (model_name, str((self._entry_for(model_name) or {}).get("path") or "")):
            p = os.path.expanduser((cand or "").strip())
            if p and os.path.isdir(p):
                return os.path.abspath(p)
        return None

    def cleanup(self) -> None:
        from codai.api import managed_engine_worker as w
        if getattr(self, "_svc_key", None):
            w.stop_service(self._svc_key)
        self._url = None
        self._bearer = ""

    def _base(self) -> str:
        if not self._url:
            raise RuntimeError(f"{self._engine} is not started")
        return self._url

    def context_length(self):
        """The window this engine was started with. None of the three reports it
        on a route the llama-server probe knows (``/props``), and they agree with
        their launch argument by construction, so that is the answer."""
        return int(self._ctx) if self._ctx else None
