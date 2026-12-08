"""Gemeinsame Fixtures: die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BLINKER = {(1, 0), (1, 1), (1, 2)}
BLOCK = {(0, 0), (0, 1), (1, 0), (1, 1)}
GLEITER = {(0, 1), (1, 2), (2, 0), (2, 1), (2, 2)}
TOAD = {(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)}


@pytest.fixture
def blinker():
    """Blinker, waagerecht in der Mitte eines 3 × 3-Fensters; von Hand: Generation 1 senkrecht {(0,1), (1,1), (2,1)}, Generation 2 wieder waagerecht."""
    return set(BLINKER)


@pytest.fixture
def gleiter():
    """Gleiter: nach 4 Generationen um (1, 1) verschoben, immer 5 lebende Zellen."""
    return set(GLEITER)
