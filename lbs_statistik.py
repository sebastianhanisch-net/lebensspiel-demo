"""Kleine statistische Einheiten: Mittel mit Standardfehler, Wilson-Band, Abstand in Standardfehlern, Bootstrap, lokale Log-Log-Steigung."""

import math

import numpy as np

from lbs_bahn import uniform_feld


def mittel_se(x) -> tuple:
    """(Mittel, Standardfehler des Mittels) mit ddof = 1; bei weniger als 2 Werten ist der Standardfehler None."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return None, None
    if x.size < 2:
        return float(x.mean()), None
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    """Wilson-Band (95 %) für einen Anteil k von n; für n = 0 (0, 1)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    nenner = 1 + z * z / n
    mitte = (p + z * z / (2 * n)) / nenner
    halb = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / nenner
    return max(0.0, mitte - halb), min(1.0, mitte + halb)


def abstand_se(m1: float, s1: float, m2: float, s2: float) -> float:
    """Abstand (m1 - m2) in Standardfehlern der Differenz zweier unabhängiger Mittel: (m1 - m2) / Wurzel(s1^2 + s2^2)."""
    return (m1 - m2) / math.hypot(s1, s2)


def lokale_steigung(m_a: float, m_b: float, a: float, b: float) -> float:
    """Log-Log-Steigung ln(m_b / m_a) / ln(b / a) zwischen zwei Gittergrößen a < b."""
    return math.log(m_b / m_a) / math.log(b / a)


def bootstrap_mittel(x, wiederholungen: int, seed: int) -> np.ndarray:
    """Bootstrap-Mittel (Ziehen mit Zurücklegen) mit dem Zufall der Demo (SplitMix64): Feld der Länge `wiederholungen`."""
    x = np.asarray(x, dtype=float)
    n = x.size
    u = uniform_feld(seed, wiederholungen * n).reshape(wiederholungen, n)
    return x[(u * n).astype(np.int64)].mean(axis=1)


def steigungen_bootstrap(mu_je_n: dict, wiederholungen: int = 4000, seed: int = 20261208) -> dict:
    """Lokale Log-Log-Steigungen je Verdopplung von N mit 95-%-Bootstrap-Band.

    mu_je_n: {N: Feld der Zeiten bis zum Endzyklus aller Läufe}. Rückgabe: {"paare": [(a, b, steigung, lo, hi, verhaeltnis)], "anteil_fallend": Anteil der
    Bootstrap-Wiederholungen, in denen die Steigung des letzten Paares unter der des ersten liegt (None bei weniger als zwei Paaren)}."""
    ns = sorted(mu_je_n)
    boot = {n: bootstrap_mittel(mu_je_n[n], wiederholungen, seed + n) for n in ns}
    paare, sb = [], []
    for a, b in zip(ns[:-1], ns[1:]):
        ma, mb = float(np.mean(mu_je_n[a])), float(np.mean(mu_je_n[b]))
        s = np.log(boot[b] / boot[a]) / math.log(b / a)
        sb.append(s)
        paare.append((a, b, lokale_steigung(ma, mb, a, b), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)), mb / ma))
    anteil = float(np.mean(sb[-1] < sb[0])) if len(sb) >= 2 else None
    return dict(paare=paare, anteil_fallend=anteil)
