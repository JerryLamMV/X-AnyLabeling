"""Aircraft tiered auto-labeling pipeline package."""

from __future__ import annotations

AIRCRAFT_CLASSES: tuple[str, str] = ("FixedWing", "MultRotor")
AIRCRAFT_PROMPTS: dict[str, str] = {
    "FixedWing": "fixed-wing aircraft",
    "MultRotor": "multirotor drone",
}
