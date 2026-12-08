"""Die Regel des Spiels des Lebens (Game of Life, B3/S23) auf einem endlichen Gitter: ein synchroner Schritt.

Regel (Conway): Eine tote Zelle mit genau 3 lebenden Nachbarn wird lebendig (B3, „birth“); eine lebende Zelle mit 2 oder 3 lebenden Nachbarn bleibt
lebendig (S23, „survival“); alle anderen Zellen sind danach tot. Nachbarn: die 8 umliegenden Zellen (Moore-Nachbarschaft). Alle Zellen ändern sich
gleichzeitig (synchron).

Rand (jede Aussage der Demo nennt ihn):
* `torus`: Gegenränder sind verbunden; H und W müssen mindestens 3 sein (bei 1 oder 2 zählte ein Nachbar doppelt).
* `tot`: Zellen außerhalb des Gitters gelten als tot („außerhalb tot“).

Gitter sind uint8-Felder der Form (B, H, W): B unabhängige Gitter, 1 = lebendig."""

import numpy as np

RAND_TORUS = "torus"
RAND_TOT = "tot"
RAENDER = (RAND_TORUS, RAND_TOT)
RAND_NAME = {RAND_TORUS: "Torus", RAND_TOT: "toter Rand"}

# Regeltafel: (Zustand der Zelle, Zahl lebender Nachbarn) -> lebendig im nächsten Schritt. 18 Fälle, davon genau diese drei lebendig.
REGELTAFEL = ((0, 3), (1, 2), (1, 3))


def regel_lebend(zustand: int, nachbarn: int) -> bool:
    """Eine einzelne Zelle: lebendig im nächsten Schritt? (die Regeltafel, Zelle für Zelle)"""
    return (zustand, nachbarn) in REGELTAFEL


def pruefe_rand(rand: str, hoehe: int, breite: int) -> None:
    if rand not in RAENDER:
        raise ValueError(f"Rand muss {RAENDER} sein, nicht {rand!r}")
    if rand == RAND_TORUS and (hoehe < 3 or breite < 3):
        raise ValueError("Auf dem Torus müssen Höhe und Breite mindestens 3 sein")
    if hoehe < 1 or breite < 1:
        raise ValueError("Höhe und Breite müssen positiv sein")


def summe_3x3(g: np.ndarray, rand: str) -> np.ndarray:
    """Summe über das 3x3-Fenster um jede Zelle (die Zelle selbst eingeschlossen), Form (B, H, W), uint8."""
    if rand == RAND_TORUS:
        h = g + np.roll(g, 1, axis=2) + np.roll(g, -1, axis=2)
        return h + np.roll(h, 1, axis=1) + np.roll(h, -1, axis=1)
    p = np.pad(g, ((0, 0), (1, 1), (1, 1)))
    h = p[:, :, :-2] + p[:, :, 1:-1] + p[:, :, 2:]
    return h[:, :-2] + h[:, 1:-1] + h[:, 2:]


def schritt(g: np.ndarray, rand: str = RAND_TORUS) -> np.ndarray:
    """Ein synchroner Schritt für B Gitter. Mit der Summe t über das 3x3-Fenster (Zelle selbst eingeschlossen) gilt:
    t = 3 (tot mit 3 Nachbarn oder lebend mit 2) oder t = 4 und lebend (lebend mit 3 Nachbarn)."""
    if g.ndim != 3:
        raise ValueError("g muss die Form (B, H, W) haben")
    pruefe_rand(rand, g.shape[1], g.shape[2])
    t = summe_3x3(g, rand)
    return ((t == 3) | ((t == 4) & (g == 1))).astype(np.uint8)


def schritt_einzeln(g2: np.ndarray, rand: str = RAND_TORUS) -> np.ndarray:
    """Ein Schritt für ein einzelnes Gitter (H, W)."""
    return schritt(g2[None], rand)[0]


def schritte(g2: np.ndarray, anzahl: int, rand: str = RAND_TORUS) -> np.ndarray:
    """`anzahl` Schritte für ein einzelnes Gitter (H, W)."""
    g = g2[None]
    for _ in range(anzahl):
        g = schritt(g, rand)
    return g[0]
