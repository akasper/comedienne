"""AudioSet reaction class aliases, presets, and per-class thresholds."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from comedienne.config import AnalyzeParams

# Maps comedienne event name -> AudioSet label names (max prob across group).
REACTION_LABELS: dict[str, tuple[str, ...]] = {
    "laughter": (
        "Laughter",
        "Chuckle, chortle",
        "Giggle",
        "Snicker",
        "Belly laugh",
        "Baby laughter",
    ),
    "applause": ("Applause", "Clapping"),
    "cheering": ("Cheering",),
    "booing": ("Booing",),
    "gasp": ("Gasp", "Gasping"),
    "groan": ("Groan",),
    "sigh": ("Sigh",),
    "screaming": ("Scream", "Screaming"),
    "music": ("Music",),
    "singing": ("Singing",),
}

# Default detection thresholds (sigmoid probability) per event for AudioSet AST.
DEFAULT_EVENT_THRESHOLDS: dict[str, float] = {
    "laughter": 0.10,
    "applause": 0.15,
    "cheering": 0.15,
    "booing": 0.12,
    "gasp": 0.10,
    "groan": 0.10,
    "sigh": 0.10,
    "screaming": 0.12,
    "music": 0.25,
    "singing": 0.20,
}

PRESETS: dict[str, tuple[str, ...]] = {
    "comedy": ("laughter", "applause"),
    "audience": ("laughter", "applause", "cheering", "booing", "gasp"),
    "speech": ("laughter", "applause", "gasp", "sigh", "groan"),
    "all-reactions": tuple(REACTION_LABELS.keys()),
}

DEFAULT_EVENTS: tuple[str, ...] = ("laughter", "applause")

# Reaction types suppressed when music_gate fires (not music/singing themselves).
MUSIC_GATE_AFFECTED: frozenset[str] = frozenset(
    name for name in REACTION_LABELS if name not in ("music", "singing")
)

INTENSITY_SCALE_DIVISORS: dict[str, float] = {
    "laughter": 0.32,
    "applause": 0.75,
    "cheering": 0.75,
    "booing": 0.50,
    "gasp": 0.40,
    "groan": 0.40,
    "sigh": 0.40,
    "screaming": 0.45,
    "music": 0.60,
    "singing": 0.55,
}


class ReactionConfigError(ValueError):
    """Invalid --events or --preset value."""


def supported_event_names() -> list[str]:
    return sorted(REACTION_LABELS.keys())


def resolve_active_events(
    *,
    events: str | None = None,
    preset: str | None = None,
) -> tuple[str, ...]:
    """Resolve ordered unique event names from --events and/or --preset."""
    if preset is not None and preset.strip():
        pname = preset.strip().lower()
        if pname not in PRESETS:
            known = ", ".join(sorted(PRESETS))
            raise ReactionConfigError(
                f"Unknown preset {preset!r}. Choose one of: {known}"
            )
        from_preset = PRESETS[pname]
    else:
        from_preset = ()

    if events is not None and events.strip():
        parts = [p.strip().lower() for p in events.split(",") if p.strip()]
        unknown = [p for p in parts if p not in REACTION_LABELS]
        if unknown:
            known = ", ".join(supported_event_names())
            raise ReactionConfigError(
                f"Unknown event(s): {', '.join(unknown)}. Supported: {known}"
            )
        from_events = tuple(parts)
    elif from_preset:
        from_events = ()
    else:
        from_events = DEFAULT_EVENTS

    seen: set[str] = set()
    ordered: list[str] = []
    for name in (*from_preset, *from_events):
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return tuple(ordered)


def thresholds_for_events(
    active: tuple[str, ...],
    *,
    min_confidence: float | None = None,
    min_applause_confidence: float | None = None,
    per_event_overrides: dict[str, float] | None = None,
) -> dict[str, float]:
    """Per-event thresholds honoring legacy min_confidence / min_applause_confidence."""
    out = {name: DEFAULT_EVENT_THRESHOLDS[name] for name in active}
    if min_confidence is not None and "laughter" in out:
        out["laughter"] = min_confidence
    if min_applause_confidence is not None and "applause" in out:
        out["applause"] = min_applause_confidence
    if per_event_overrides:
        for k, v in per_event_overrides.items():
            if k in out:
                out[k] = v
    return out


def scale_event_intensity(score: float, event_type: str) -> float:
    div = INTENSITY_SCALE_DIVISORS.get(event_type, 0.5)
    return float(min(1.0, score / div))


def configure_event_params(
    params: AnalyzeParams,
    *,
    events: str | None = None,
    preset: str | None = None,
) -> None:
    """Mutate AnalyzeParams with resolved active_events and preset name."""
    params.active_events = resolve_active_events(events=events, preset=preset)
    params.preset = preset.strip() if preset and preset.strip() else None