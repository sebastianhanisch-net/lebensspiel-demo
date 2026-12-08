"""Zufallsstarts und ihre Bahn bis zum Endzyklus (Zyklenerkennung, Zensur, Zähler der Zellaktualisierungen).

Zufallsstart: jede Zelle ist mit Wahrscheinlichkeit p lebendig (Bernoulli). Der Zufalls-Seed jedes Starts ergibt sich aus (Grundwert, p, Nummer) über
SplitMix64; ein Start hängt also nicht von der Zahl der anderen Starts und nicht von der Blockgröße ab.

Bahn: Das Gitter durchläuft Zustände x_0, x_1, ...; weil es nur endlich viele gibt, wiederholt sich einer. mu = erste Generation im Endzyklus
(„Einschwingzeit“), lam = Länge des Endzyklus (Periode). lam = 1 heißt: ein Fixpunkt (nur Stillleben, Still Lifes, oder leer). Die Enddichte ist das Mittel
der Lebendzellen über einen Endzyklus, geteilt durch die Zahl der Zellen.
Läufe, in denen bis zur Grenze (gmax Generationen oder Zähler) kein Zyklus gefunden wurde, sind **zensiert**, nie „Stillstand“."""

from dataclasses import dataclass

import numpy as np

import lbs_regel as R
from lbs_rng import MASK, SplitMix64

GAMMA = 0x9E3779B97F4A7C15


def uniform_feld(seed: int, n: int) -> np.ndarray:
    """Die ersten n Ausgaben von SplitMix64(seed).random() als Feld (Ausgabe i ist eine reine Funktion von seed + (i + 1) * GAMMA)."""
    with np.errstate(over="ignore"):
        idx = np.arange(1, n + 1, dtype=np.uint64)
        z = np.uint64(seed & MASK) + idx * np.uint64(GAMMA)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def start_seed(grund: int, p: float, nummer: int) -> int:
    """Zufalls-Seed eines einzelnen Starts aus (Grundwert, p, Nummer); p geht auf Promille gerundet ein."""
    return SplitMix64(grund * 1_000_003 + int(round(p * 1000)) * 1_009 + nummer).next_u64()


def start_gitter(hoehe: int, breite: int, p: float, grund: int, nummern) -> np.ndarray:
    """Bernoulli(p)-Startgitter (B, H, W) für die Start-Nummern `nummern`."""
    nummern = list(nummern)
    g = np.empty((len(nummern), hoehe, breite), dtype=np.uint8)
    for i, nr in enumerate(nummern):
        g[i] = (uniform_feld(start_seed(grund, p, nr), hoehe * breite) < p).reshape(hoehe, breite)
    return g


@dataclass(frozen=True)
class Bahnen:
    """Ergebnis eines Stapels. Je Start: mu, lam, Zyklussumme (Summe der Lebendzellen über einen Endzyklus), Anfangspopulation, Fertig-Flag."""

    hoehe: int
    breite: int
    rand: str
    mu: np.ndarray        # int64, -1 bei zensiert
    lam: np.ndarray       # int64, -1 bei zensiert
    zyklussumme: np.ndarray  # int64 (ganzzahlig, damit exakt vergleichbar), -1 bei zensiert
    pop0: np.ndarray      # int64
    fertig: np.ndarray    # bool
    aktualisierungen: int  # gezählte Zellaktualisierungen (Starts x Generationen x Zellen)
    grund_abbruch: str    # "" (alle fertig), "gmax" oder "zaehler"

    @property
    def zellen(self) -> int:
        return self.hoehe * self.breite

    @property
    def anzahl(self) -> int:
        return int(self.mu.size)

    @property
    def n_fertig(self) -> int:
        return int(self.fertig.sum())

    @property
    def n_zensiert(self) -> int:
        return self.anzahl - self.n_fertig

    def enddichte(self) -> np.ndarray:
        """Enddichte je fertigem Lauf (Mittel über den Endzyklus durch Zahl der Zellen); leere Läufe haben 0."""
        f = self.fertig
        return self.zyklussumme[f] / (self.lam[f] * self.zellen)

    def leer(self) -> np.ndarray:
        """Bool je fertigem Lauf: endet in der leeren Welt."""
        return self.zyklussumme[self.fertig] == 0


def lauf(g0: np.ndarray, rand: str = R.RAND_TORUS, gmax: int = 40000, zaehler_max: int | None = None, schluessel: str = "exakt") -> Bahnen:
    """Alle Starts g0 (B, H, W) gemeinsam Generation für Generation, bis jeder einen Zyklus gefunden hat oder die Grenze erreicht ist.

    Zyklenerkennung: ein Wörterbuch je Start von Zustand -> erste Generation. `schluessel="exakt"` nimmt den gepackten Zustand selbst (keine Kollision),
    `"hash"` einen 64-Bit-Hash (blake2b) davon (für große Gitter im Erzeuger; Kollisionswahrscheinlichkeit bei 10^4 Zuständen je Lauf rund 10^-11).
    Zähler: jede Generation zählt (aktive Starts x Zellen) Zellaktualisierungen; würde ein Schritt `zaehler_max` überschreiten, enden alle noch
    aktiven Starts als zensiert. Der Zähler hängt nur von den Daten ab, nicht von der Wanduhr (gleiche Eingabe, gleiche Zensur)."""
    if g0.ndim != 3:
        raise ValueError("g0 muss die Form (B, H, W) haben")
    B, H, W = g0.shape
    R.pruefe_rand(rand, H, W)
    if schluessel not in ("exakt", "hash"):
        raise ValueError("schluessel muss 'exakt' oder 'hash' sein")
    zellen = H * W
    if schluessel == "hash":
        from hashlib import blake2b

        def key(zeile):
            return blake2b(zeile.tobytes(), digest_size=8).digest()
    else:
        def key(zeile):
            return zeile.tobytes()

    g = g0.astype(np.uint8, copy=True)
    pop0 = g.reshape(B, -1).sum(axis=1, dtype=np.int64)
    mu = np.full(B, -1, dtype=np.int64)
    lam = np.full(B, -1, dtype=np.int64)
    summe = np.full(B, -1, dtype=np.int64)
    gesehen = [dict() for _ in range(B)]
    pops = [[] for _ in range(B)]
    aktiv = np.arange(B)
    t = 0
    aktual = 0
    grund_abbruch = ""
    while aktiv.size:
        flach = g.reshape(aktiv.size, -1)
        gepackt = np.packbits(flach, axis=1)
        pop = flach.sum(axis=1, dtype=np.int64)
        bleibt = np.ones(aktiv.size, dtype=bool)
        for k in range(aktiv.size):
            r = int(aktiv[k])
            pops[r].append(int(pop[k]))
            s = key(gepackt[k])
            d = gesehen[r]
            if s in d:
                mu[r] = d[s]
                lam[r] = t - d[s]
                summe[r] = sum(pops[r][d[s]:t])
                bleibt[k] = False
                gesehen[r] = None
                pops[r] = None
            else:
                d[s] = t
        if not bleibt.all():
            aktiv = aktiv[bleibt]
            g = g[bleibt]
        if aktiv.size == 0:
            break
        if t >= gmax:
            grund_abbruch = "gmax"
            break
        if zaehler_max is not None and aktual + aktiv.size * zellen > zaehler_max:
            grund_abbruch = "zaehler"
            break
        g = R.schritt(g, rand)
        aktual += aktiv.size * zellen
        t += 1
    fertig = mu >= 0
    return Bahnen(H, W, rand, mu, lam, summe, pop0, fertig, aktual, grund_abbruch)


def lauf_zufallsstart(n: int, p: float, anzahl: int, grund: int, rand: str = R.RAND_TORUS, gmax: int = 40000, zaehler_max: int | None = None,
                      nummer0: int = 0, schluessel: str = "exakt", block: int | None = None) -> Bahnen:
    """`anzahl` Zufallsstarts auf dem n x n-Gitter (Nummern nummer0 ...), in Blöcken von `block` Starts (ändert das Ergebnis nicht; spart Speicher).
    Mit Zähler: die Grenze gilt je Block, daher gibt es für `zaehler_max` keine Blöcke (block wird ignoriert)."""
    if zaehler_max is not None or block is None or block >= anzahl:
        return lauf(start_gitter(n, n, p, grund, range(nummer0, nummer0 + anzahl)), rand, gmax, zaehler_max, schluessel)
    teile = []
    for a in range(0, anzahl, block):
        m = min(block, anzahl - a)
        teile.append(lauf(start_gitter(n, n, p, grund, range(nummer0 + a, nummer0 + a + m)), rand, gmax, None, schluessel))
    return Bahnen(n, n, rand, *(np.concatenate([getattr(b, f) for b in teile]) for f in ("mu", "lam", "zyklussumme", "pop0", "fertig")),
                  sum(b.aktualisierungen for b in teile), "")


def zustand_nach(g2: np.ndarray, t: int, rand: str = R.RAND_TORUS) -> np.ndarray:
    """Das Gitter (H, W) nach t Generationen (zur Anzeige eines einzelnen Laufs)."""
    return R.schritte(g2, t, rand)
