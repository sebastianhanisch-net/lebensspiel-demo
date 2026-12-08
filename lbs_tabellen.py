"""Eingefrorene Messreihen (Ordner data/): Zufallsstarts nach (N, p, Rand) und die Zustandsgraphen kleiner Gitter.

Erzeugt von tools/lbs_make_tables.py (`--check` rechnet nach und vergleicht). Die Zufallsstarts stehen als Rohwerte je Start (mu, lam, Zyklussumme), damit
jede Zahl der App und der README aus denselben Rohdaten folgt; die Auswertung steht in lbs_statistik.py und lbs_evaluation.py."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import lbs_statistik as S

DATA = Path(__file__).resolve().parent / "data"
DATEIEN_SUPPE = {
    (16, "torus"): "lbs_suppe_n016.json",
    (32, "torus"): "lbs_suppe_n032.json",
    (64, "torus"): "lbs_suppe_n064.json",
    (128, "torus"): "lbs_suppe_n128.json",
    (256, "torus"): "lbs_suppe_n256.json",
    (64, "tot"): "lbs_suppe_n064_tot.json",
}
DATEI_TORUS = "lbs_torus.json"
NS_EINGEFROREN = (16, 32, 64, 128, 256)


@dataclass(frozen=True)
class Zelle:
    """Eine eingefrorene Messzelle: Starts auf dem n x n-Gitter mit Anfangsdichte p und Rand."""

    n: int
    p: float
    rand: str
    starts: int
    grund: int
    zensiert: int
    mu: np.ndarray
    lam: np.ndarray
    zyklussumme: np.ndarray

    @property
    def zellen(self) -> int:
        return self.n * self.n

    @property
    def enddichte(self) -> np.ndarray:
        return self.zyklussumme / (self.lam * self.zellen)

    def dichte(self) -> tuple:
        """(Mittel, Standardfehler) der Enddichte über alle fertigen Läufe (leer endende zählen mit 0)."""
        return S.mittel_se(self.enddichte)

    @property
    def leer(self) -> int:
        return int((self.zyklussumme == 0).sum())

    def lam_haeufigkeit(self) -> tuple:
        """(Läufe mit lam = 1, lam = 2, lam > 2)."""
        return int((self.lam == 1).sum()), int((self.lam == 2).sum()), int((self.lam > 2).sum())

    def zeit(self) -> dict:
        """Zeit bis zum Endzyklus mu (Generationen): Mittel, Standardfehler, Median, Q90, Maximum."""
        m, se = S.mittel_se(self.mu)
        return dict(mittel=m, se=se, median=float(np.median(self.mu)), q90=float(np.quantile(self.mu, 0.9)), maximum=int(self.mu.max()))


def _lade(datei: str) -> dict:
    with open(DATA / datei, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def zellen_von(n: int, rand: str = "torus") -> dict:
    """{p: Zelle} für eine Gittergröße; leeres Wörterbuch, wenn es keine Datei gibt."""
    datei = DATEIEN_SUPPE.get((n, rand))
    if datei is None or not (DATA / datei).exists():
        return {}
    d = _lade(datei)
    aus = {}
    for z in d["zellen"]:
        aus[z["p"]] = Zelle(z["n"], z["p"], z["rand"], z["starts"], z["grund"], z["zensiert"], np.array(z["mu"], dtype=np.int64),
                            np.array(z["lam"], dtype=np.int64), np.array(z["zyklussumme"], dtype=np.int64))
    return aus


def zelle(n: int, p: float, rand: str = "torus") -> Zelle | None:
    return zellen_von(n, rand).get(p)


def p_werte(n: int, rand: str = "torus") -> list:
    return sorted(zellen_von(n, rand))


def p_naechster(n: int, p: float, rand: str = "torus"):
    """Der eingefrorene p-Wert, der p am nächsten liegt (None, wenn es für n keine Zellen gibt)."""
    ps = p_werte(n, rand)
    return min(ps, key=lambda q: abs(q - p)) if ps else None


@lru_cache(maxsize=None)
def torus_tabelle() -> dict:
    """{(H, W, rand): Auswertung als dict}; 'nur_gaerten' hat nur Zustände und Gärten."""
    d = _lade(DATEI_TORUS)
    return {(e["hoehe"], e["breite"], e["rand"]): e for e in d["tori"]}


def torus_eintrag(hoehe: int, breite: int, rand: str = "torus"):
    t = torus_tabelle()
    return t.get((hoehe, breite, rand)) or t.get((breite, hoehe, rand))
