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

"""OpenAI proxy to a managed external engine: Strata, lean-qwenflash, Magnitude,
Project Maya, glm-flash-lite.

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
    "drafting", "data_dir", "kv", "ram_keep_gb", "ram_self_gb", "prompt_direct", "ram_cgroup",
    "ram_cgroup_gb", "ram_cgroup_high_margin_gb",
    "draft_tokens", "vision", "custom_label",
    # qwenflash
    "store_path", "ram_gb", "chunk", "vram_limit_gb", "ram_limit_gb",
    # magnitude
    "model_store", "cache_root",
    # maya (kv is shared with strata)
    "expert_cache", "expert_profile", "dflash", "ram_headroom_gb",
    # glmflashlite (store_path, ram_gb shared with qwenflash)
    "mode", "ec_max_slots",
)


def _hub_shards(src: str) -> Optional[str]:
    """Fetch ``org/repo:PATTERN`` from the Hub; the first matching .gguf, else the folder.

    Into the shared HF cache, resumable, once: a second load finds the files and
    downloads nothing. None when ``src`` is not of that form.
    """
    import re
    m = re.fullmatch(r"([\w.-]+/[\w.-]+):(.+)", src or "")
    if not m or src.startswith(("/", "~", ".")):
        return None
    repo, pattern = m.group(1), m.group(2).strip()
    from huggingface_hub import snapshot_download
    print(f"[engine] fetching {repo} files {pattern!r} (resumable)", flush=True)
    root = snapshot_download(repo_id=repo, allow_patterns=[pattern])
    import glob
    files = sorted(f for f in glob.glob(os.path.join(root, pattern), recursive=True)
                   if os.path.isfile(f))
    if not files:
        raise RuntimeError(f"{repo}: no file matches {pattern!r}")
    ggufs = [f for f in files if f.lower().endswith(".gguf")]
    return ggufs[0] if ggufs else os.path.dirname(files[0])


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
        self._blk = blk or {}
        try:
            blk_ctx = int((blk or {}).get("ctx") or 0)
        except (TypeError, ValueError):
            blk_ctx = 0
        self._ctx = blk_ctx or ctx or int(getattr(self._cfg, "ctx", 0) or 0) or self._ctx

        model_path = self._resolve_model(model_name)
        from codai.models.launch_sig import launch_signature
        self._sig_name, self._sig_engine = model_name, self._engine
        self._launch_sig = launch_signature(self._entry_for(model_name), self._engine)
        self._served_name = model_name or self._model_id
        self._svc_key = w.service_key(self._cfg, model_path or "")
        self._url, self._bearer = w.ensure_service(
            self._cfg, model_path or "", ctx=self._ctx, model_name=self._served_name,
            entry=self._entry_for(model_name) or {})
        # Pictures reach the engine only when its adapter launched the model
        # with its picture reader; otherwise text.py refuses an image instead of
        # letting the model answer about a picture it never saw.
        try:
            from codai.api.engines import adapter_for
            _ad = adapter_for(self._engine)
            _vis = getattr(_ad, "vision_on", None)
            self.supports_vision = bool(_vis and _vis(self._cfg, self._entry_for(model_name) or {},
                                                      model_path or ""))
        except Exception:
            self.supports_vision = False
        # Magnitude names a model by its own id; requests have to carry it.
        own = w.served_name(self._svc_key)
        if own:
            self._served_name = own

    def _resolve_model(self, model_name: str) -> Optional[str]:
        # A split GGUF on the Hub, named as "org/repo:PATTERN" (e.g.
        # "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_S/*"): every file the
        # pattern matches is fetched, because these engines take the whole shard
        # set and a single-file fetch would hand them half a model.
        # Named in the engine's own block (`hf_files`), which reaches a pod exactly
        # as written, or as the entry's path.
        entry = self._entry_for(model_name) or {}
        for src in (str((getattr(self, "_blk", None) or {}).get("hf_files") or "").strip(),
                    str(entry.get("path") or "").strip()):
            got = _hub_shards(src)
            if got:
                return got
        if self._engine not in ("qwenflash", "glmflashlite"):
            return self._resolve_gguf(model_name)
        # lean-qwenflash and glm-flash-lite serve an EXL3 checkpoint DIRECTORY
        # and never download it.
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
