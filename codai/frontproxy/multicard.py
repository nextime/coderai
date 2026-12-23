# CoderAI - OpenAI-compatible API server
# Copyright (C) 2026 Stefy Lanza <stefy@nexlab.net>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

"""Models that hold VRAM on more than one card.

Every engine owns a card (or a card group, when several engines share one) and
evicts only what it loaded itself; engines on the SAME card make room for each
other through the swap gate and ``/internal/evict-vram``. A model that borrows
a second card -- a layer split onto it, or an engine-side cache living in its
VRAM -- holds memory there that the engine owning that card knows nothing about.
So the front applies two rules, configured per model in models.json (and on the
models page):

``uses_cards``
    The cards the model uses besides its own engine's, as card selectors
    ("radeon", "amd", "nvidia", a CUDA index, a GPU UUID). Unset = only its own
    engine's card: every single-card model keeps today's behaviour.

``evicted_by_cards``
    Which of its cards may evict it. A request for another model that has to
    load on one of these cards evicts it; a request that would load on one of
    its OTHER cards while it holds them is refused with HTTP 429 and
    ``Retry-After: 900``. Unset = every card it uses.

Rule 1: loading a multi-card model clears every card it borrows -- whatever an
engine on such a card holds is evicted first (its own card is made room on by
its engine, as for any model).

Rule 2: while it holds its cards, a request for another model that needs one of
them evicts it if that card is in ``evicted_by_cards``, and is refused
otherwise. A model already resident on its card needs nothing loaded and is
served either way.

This module is the decision only (pure, no I/O); the front carries it out.
"""

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

#: What a client sees when a card it needs is protected by a multi-card model.
BUSY_MESSAGE = "Server busy: queue busy, retry in 15 minutes."
#: Seconds sent as Retry-After with that answer.
RETRY_AFTER_S = 900


def parse_cards(value) -> List[str]:
    """A ``uses_cards`` / ``evicted_by_cards`` value as a clean list of selectors.

    Accepts a list or a comma/space separated string (what the models page
    sends); empty items are dropped, order kept, duplicates removed."""
    if value is None:
        return []
    if isinstance(value, str):
        items = value.replace(";", ",").replace(" ", ",").split(",")
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = [str(v) for v in value]
    else:
        return []
    out = []
    for it in items:
        s = str(it).strip()
        if s and s not in out:
            out.append(s)
    return out


@dataclass
class Holder:
    """A multi-card model that currently holds its cards (resident, answering,
    queued for its engine, or admitted a moment ago)."""
    key: str                         # canonical model key (lower-case id)
    engine: object                   # engine it runs on (owns ``own_cards``)
    own_cards: frozenset             # its engine's card(s)
    all_cards: frozenset             # own_cards | the cards it borrows
    evictable_by: frozenset          # cards whose requests may evict it
    loaded_key: Optional[str] = None  # the key its engine reports it under


@dataclass
class Plan:
    refuse: Optional[str] = None     # reason, when the request gets a 429
    evict_models: List[Tuple[object, Holder, str]] = field(default_factory=list)
    clear_engines: List[Tuple[object, str]] = field(default_factory=list)


def plan_admission(*, req_key: str, req_engine, req_cards: frozenset,
                   req_resident: bool, req_multicard: Optional[Holder],
                   holders: Iterable[Holder],
                   engines: Iterable[Tuple[object, frozenset, bool]]) -> Plan:
    """Decide what a GPU request needs before it may go to its engine.

    ``req_cards`` -- every card the request may load on (its engine's, plus
    the borrowed ones when the requested model is itself multi-card);
    ``req_multicard`` -- the requested model as a :class:`Holder` when it is
    multi-card (None otherwise); ``engines`` -- ``(engine, cards, holds_models)``
    for every local engine."""
    plan = Plan()
    req_cards = frozenset(req_cards or ())
    for h in holders:
        if h.key == req_key:
            continue
        overlap = req_cards & h.all_cards
        if not overlap:
            continue
        if req_resident:
            continue        # nothing to load: it fits beside the holder as it is
        allowed = overlap & h.evictable_by
        if not allowed:
            plan.refuse = (f"'{h.key}' holds card(s) {', '.join(sorted(overlap))} "
                           f"and its configuration lets only "
                           f"{', '.join(sorted(h.evictable_by)) or 'no card'} "
                           f"evict it")
            return plan
        if overlap & h.own_cards:
            # The request lands on the holder's own card: its engine (or the
            # swap gate of the engines sharing that card) makes room as for
            # any model, by need. Nothing for the front to do.
            continue
        plan.evict_models.append(
            (h.engine, h, f"a request for '{req_key}' needs card(s) "
                          f"{', '.join(sorted(allowed))}"))
    if req_multicard is not None:
        borrowed = req_multicard.all_cards - req_multicard.own_cards
        for eng, cards, holds in engines:
            if eng is req_engine or not holds:
                continue
            cards = frozenset(cards or ())
            if not cards or cards & req_multicard.own_cards:
                continue    # its own card group: handled by the swap gate / cosite
            if cards & borrowed:
                plan.clear_engines.append(
                    (eng, f"'{req_key}' uses card(s) "
                          f"{', '.join(sorted(cards & borrowed))} too"))
    return plan
