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

"""Pydantic models for audio generation API."""

from typing import Dict, List, Optional, Union
from pydantic import BaseModel, ConfigDict


class AudioGenerationRequest(BaseModel):
    #: The caller's own name for this request, so it can poll
    #: ``/v1/audio/progress?request_id=...`` for its OWN steps instead of a
    #: single global slot shared with everyone generating at the same time.
    #: An ``X-Request-Id`` header does the same; the body wins when both are
    #: given. Echoed back in the progress document.
    request_id: Optional[str] = None
    model: str
    prompt: str
    duration: Optional[float] = 10.0       # seconds
    top_k: Optional[int] = 250
    top_p: Optional[float] = 0.0
    temperature: Optional[float] = 1.0
    cfg_coef: Optional[float] = 3.0        # classifier-free guidance coefficient
    seed: Optional[int] = None
    # Diffusion models (Stable Audio, ACE-Step) count steps; the autoregressive
    # ones (MusicGen, AudioGen) ignore this. Both branches already read it off
    # the request -- undeclared it only arrived because `extra="allow"` let it
    # through, so it was absent from the schema and from the docs.
    steps: Optional[int] = None
    # Sung lyrics, for the models that take them separately from the style
    # prompt (ACE-Step). Supports its [verse]/[chorus] tags and the special
    # values the model documents, e.g. "[inst]" for an instrumental.
    lyrics: Optional[str] = None
    # Song-plan controls of the models that write a plan and a score before the
    # music (ACE-Music); the others ignore them. Left out, the model chooses.
    #: Write an ABC score before the music (upstream default: true).
    abc: Optional[bool] = None
    #: An ABC score to follow instead of writing one (a cover). Needs a K:
    #: header and one complete bar; its tempo, key and metre go into the plan.
    score: Optional[str] = None
    bpm: Optional[float] = None
    #: e.g. "A minor", "B♭ major".
    keyscale: Optional[str] = None
    #: Beats per bar, e.g. 4 or "3".
    timesignature: Optional[Union[int, str]] = None
    # Reference audio for melody conditioning (MusicGen Melody)
    melody: Optional[str] = None           # base64/URL
    # Voice profile for singing/speech conditioning
    voice_profile: Optional[str] = None    # saved voice profile name
    # Output
    response_format: Optional[str] = "url"  # url | b64_wav | b64_mp3
    user: Optional[str] = None
    model_config = ConfigDict(extra="allow")


class AudioGenerationResponse(BaseModel):
    created: int
    data: List[Dict]
    model_config = ConfigDict(extra="allow")