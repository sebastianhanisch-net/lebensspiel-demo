"""Der vollständige Zustandsgraph kleiner Gitter: alle 2^k Zustände (k = H * W), beschriftet (nicht bis auf Symmetrie).

Ein Zustand ist ein Bitvektor der Länge k (Bit r * W + c = Zelle (r, c)); F bildet jeden Zustand auf seinen Nachfolger ab. Gezählt wird:
* Garten Eden (Garden of Eden): ein Zustand ohne Vorgänger. Auf dem endlichen Gitter gilt Gärten = 2^k - |Bild von F| = Summe über das Bild von (Vorgänger - 1).
* Fixpunkt: F(x) = x (Stillleben, Still Life, oder die leere Welt).
* Zyklus: Zustände x_0 -> x_1 -> ... -> x_0; Länge = Periode. Jeder Zustand läuft nach endlich vielen Schritten in genau einen Zyklus.
* Einschwingzeit eines Zustands: Schritte bis zum ersten Zustand auf einem Zyklus. Becken eines Zyklus: alle Zustände, die dort enden."""

from collections import Counter

import numpy as np

import lbs_regel as R


def nachfolger_bits(x: np.ndarray, hoehe: int, breite: int, rand: str = R.RAND_TORUS) -> np.ndarray:
    """Nachfolger für ein Feld x (uint64) von Zuständen, bitparallel (acht Nachbar-Ebenen, Volladdierer); gültig für H * W <= 64.

    Der Zähler der lebenden Nachbarn n wird in b0 (Bit 0), b1 (Bit 1) und b2 (klebrig: gesetzt ab n >= 4) geführt; lebendig im nächsten Schritt ist
    n = 3 oder (n = 2 und lebend)."""
    R.pruefe_rand(rand, hoehe, breite)
    H, W = hoehe, breite
    k = H * W
    if k > 64:
        raise ValueError("bitparallel nur bis 64 Zellen")
    u = np.uint64
    voll = (1 << k) - 1
    erste_spalte = sum(1 << (r * W) for r in range(H))
    letzte_spalte = sum(1 << (r * W + W - 1) for r in range(H))
    fullm, firstm, lastm = u(voll), u(erste_spalte), u(letzte_spalte)
    nicht_erste, nicht_letzte = u(voll & ~erste_spalte), u(voll & ~letzte_spalte)
    torus = rand == R.RAND_TORUS

    def spalten(y, dc):
        if dc == 0:
            return y
        if dc == 1:   # Bit (r, c) <- (r, c + 1)
            a = (y >> u(1)) & nicht_letzte
            return a | ((y << u(W - 1)) & lastm) if torus else a
        a = (y << u(1)) & nicht_erste   # dc == -1
        return a | ((y >> u(W - 1)) & firstm) if torus else a

    def zeilen(y, dr):
        if dr == 0:
            return y
        if dr == 1:   # Bit (r, c) <- (r + 1, c)
            a = y >> u(W)
            return (a | (y << u(W * (H - 1)))) & fullm if torus else a
        a = (y << u(W)) & fullm   # dr == -1
        return a | (y >> u(W * (H - 1))) if torus else a

    b0 = np.zeros_like(x)
    b1 = np.zeros_like(x)
    b2 = np.zeros_like(x)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            c = zeilen(spalten(x, dc), dr)
            t = b0 & c
            b0 = b0 ^ c
            c = t
            t = b1 & c
            b1 = b1 ^ c
            c = t
            b2 = b2 | c
    return (~b2) & b1 & (b0 | x) & fullm


def alle_nachfolger(hoehe: int, breite: int, rand: str = R.RAND_TORUS, block: int = 1 << 20) -> np.ndarray:
    """F als Feld: f[s] = Nachfolger des Zustands s, für alle s < 2^k (int32; k <= 30)."""
    k = hoehe * breite
    if k > 30:
        raise ValueError("Aufzählung nur bis 30 Zellen")
    n = 1 << k
    f = np.empty(n, dtype=np.int32)
    for a in range(0, n, block):
        x = np.arange(a, min(a + block, n), dtype=np.uint64)
        f[a:a + x.size] = nachfolger_bits(x, hoehe, breite, rand).astype(np.int32)
    return f


def gaerten_eden(hoehe: int, breite: int, rand: str = R.RAND_TORUS, block: int = 1 << 21) -> int:
    """Nur die Zahl der Gärten Eden = 2^k - |Bild|, ohne F zu speichern (Speicher 2^k Bytes; für 4 x 7 und 5 x 6 gedacht)."""
    k = hoehe * breite
    n = 1 << k
    bild = np.zeros(n, dtype=bool)
    for a in range(0, n, block):
        x = np.arange(a, min(a + block, n), dtype=np.uint64)
        bild[nachfolger_bits(x, hoehe, breite, rand).astype(np.int64)] = True
    return n - int(bild.sum())


def zustaende_auf_zyklen(f: np.ndarray) -> np.ndarray:
    """Alle Zustände, die auf einem Zyklus liegen: das Bild von F^m für großes m (das Bild schrumpft, bis es sich nicht mehr ändert)."""
    n = f.size
    aktuell = np.arange(n, dtype=f.dtype)
    while True:
        im_bild = np.zeros(n, dtype=bool)
        im_bild[f[aktuell]] = True
        neu = np.flatnonzero(im_bild).astype(f.dtype)
        if neu.size == aktuell.size:
            return neu
        aktuell = neu


def zyklen_zerlegen(f: np.ndarray, z: np.ndarray):
    """Zerlegt die Zyklenzustände z in Zyklen. Rückgabe: (zyklus_id je Eintrag von z als dict Zustand -> id, Längen je id)."""
    zyk_id = {}
    laengen = []
    for s in z.tolist():
        if s in zyk_id:
            continue
        i = len(laengen)
        x, m = s, 0
        while x not in zyk_id:
            zyk_id[x] = i
            x = int(f[x])
            m += 1
        laengen.append(m)
    return zyk_id, laengen


def analysiere(f: np.ndarray) -> dict:
    """Vollständige Auswertung des Zustandsgraphen von F (alle Zahlen exakt).

    Rückgabe: zustaende, gaerten, fixpunkte, zyklen (Periode -> Zahl der Zyklen), zyklen_gesamt, zustaende_auf_zyklen, einschwing_max,
    einschwing_hist (Einschwingzeit -> Zahl der Zustände), becken_leer (Zahl der Zustände, die in der leeren Welt enden), becken_groesse (je Zyklus,
    absteigend sortiert, als Liste von (Periode, Zahl Zustände))."""
    n = f.size
    bild = np.zeros(n, dtype=bool)
    bild[f] = True
    gaerten = n - int(bild.sum())
    del bild
    z = zustaende_auf_zyklen(f)
    zyk_id, laengen = zyklen_zerlegen(f, z)
    lab = np.full(n, -1, dtype=np.int32)
    lab[z] = np.array([zyk_id[s] for s in z.tolist()], dtype=np.int32)
    hist = Counter({0: int(z.size)})
    d = 0
    while True:
        offen = np.flatnonzero(lab < 0)
        if offen.size == 0:
            break
        d += 1
        neu = lab[f[offen]]
        gesetzt = neu >= 0
        lab[offen[gesetzt]] = neu[gesetzt]
        hist[d] = int(gesetzt.sum())
        if not gesetzt.any():   # kann nicht passieren (jeder Zustand erreicht einen Zyklus); Schutz gegen Endlosschleife
            raise RuntimeError("Zustand ohne Zyklus")
    groessen = np.bincount(lab, minlength=len(laengen))
    return dict(
        zustaende=int(n),
        gaerten=int(gaerten),
        fixpunkte=int(np.count_nonzero(f == np.arange(n, dtype=f.dtype))),
        zyklen={int(p): int(c) for p, c in sorted(Counter(laengen).items())},
        zyklen_gesamt=len(laengen),
        zustaende_auf_zyklen=int(z.size),
        einschwing_max=int(max(hist)),
        einschwing_hist={int(k): int(v) for k, v in sorted(hist.items())},
        becken_leer=int(groessen[lab[0]]),
        becken_groesse=sorted(((int(laengen[i]), int(groessen[i])) for i in range(len(laengen))), key=lambda t: (-t[1], t[0]))[:20],
    )


def analysiere_torus(hoehe: int, breite: int, rand: str = R.RAND_TORUS) -> dict:
    """Vollständige Auswertung eines hoehe x breite-Gitters (k = H * W <= 25 sinnvoll; live bis 20)."""
    r = analysiere(alle_nachfolger(hoehe, breite, rand))
    r.update(hoehe=hoehe, breite=breite, rand=rand, anteil_gaerten=r["gaerten"] / r["zustaende"])
    return r


def vorgaenger_anzahl(f: np.ndarray) -> np.ndarray:
    """Zahl der Vorgänger je Zustand (zum Prüfen der Schubfach-Identität)."""
    return np.bincount(f, minlength=f.size)


def wahrscheinlichkeit_nicht_leer_3x3(p: float) -> float:
    """3 x 3-Torus, Bernoulli(p)-Start: Wahrscheinlichkeit, dass der Lauf nicht leer endet = 126 p^4 (1 - p)^5.
    Auf dem 3 x 3-Torus ist jede Zelle Nachbar jeder anderen: der Nachfolger hängt nur von der Zahl k der lebenden Zellen ab
    (k = 3 -> alle 9 lebendig -> leer; k = 4 -> unverändert; sonst leer). Nicht leer endet also nur k = 4 (126 = C(9, 4) Zustände)."""
    return 126 * p ** 4 * (1 - p) ** 5
