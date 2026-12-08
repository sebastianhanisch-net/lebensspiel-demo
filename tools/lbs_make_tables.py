"""Erzeuger der eingefrorenen Messreihen (Ordner data/) und ihre Nachprüfung.

    lbs_make_tables.py suppe 16            # Zufallsstarts für N = 16 (Torus) rechnen und data/lbs_suppe_n016.json schreiben
    lbs_make_tables.py suppe 64 --rand tot # dasselbe für den toten Rand (nur die in PLAN_SUPPE genannten Zellen)
    lbs_make_tables.py torus               # Zustandsgraphen der kleinen Gitter (vollständig bis 25 Zellen, 4 x 7 und 5 x 6 nur Gärten)
    lbs_make_tables.py --check             # rechnet die schnellen Zellen nach und vergleicht Zelle für Zelle (exakt); prüft den Aufbau aller Dateien
    lbs_make_tables.py --check --voll      # rechnet ALLES nach (Stunden; 5 x 6 braucht rund 1 GB Arbeitsspeicher)

KRITERIEN (ein Nachweis, dass sie vor dem ersten Lauf dieser Datei feststanden, liegt nicht vor; Vormessungen: zellularautomaten-planung/PLAN-01-life.md, SplitMix64-Zufall):
K1 Plateau der Enddichte: Für N = 64, 128, 256 liegen die Mittel der Enddichte für p = 0,2 bis 0,5 innerhalb einer Spannweite < 0,0015.
K2 Ein „Maximum bei einem p“ gilt nur, wenn das größte Mittel (p = 0,15 bis 0,6, bei N = 256 p = 0,2; 0,3; 0,5) mehr als 3 Standardfehler (Wurzel
   aus der Summe der Quadrate der beiden Standardfehler) über dem kleinsten liegt; sonst „kein belegbares Maximum“.
K3 Zeit bis zum Endzyklus (p = 0,3, Mittel über alle Läufe): „etwa linear in N“ nur, wenn die lokalen Log-Log-Steigungen je Verdopplung (N = 32 -> 64
   -> 128 -> 256) alle im 95-%-Bootstrap-Band um 1 liegen; ein fallender Trend gilt, wenn die Steigung (128 -> 256) in mehr als 90 % der Bootstrap-
   Wiederholungen unter der Steigung (32 -> 64) liegt.
K4 Aussterben (p = 0,8): Der Anteil leer endender Läufe fällt mit N (N = 16, 32, 64, 128) monoton, wenn jeder Anteil unter dem des kleineren N liegt.
K5 Rand: Der tote Rand ändert die Enddichte bei N = 64, p = 0,3 gegen den Torus um mehr als 5 Standardfehler, sonst „kein Unterschied gemessen“.
Zähleinheit Zeit: Generationen. Zufalls-Seeds: ein Grundwert je Datei (GRUND), je Start abgeleitet aus (Grundwert, p, Nummer); getrennt vom Standardwert der App (35).
Zyklenerkennung: N < 128 exakt (gepackter Zustand als Schlüssel), N >= 128 mit 64-Bit-Hash (blake2b) und Brent-Gegenprobe an den ersten drei Starts."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import lbs_bahn as Bn  # noqa: E402
import lbs_graph as G  # noqa: E402
import lbs_regel as R  # noqa: E402
import lbs_tabellen as T  # noqa: E402

GRUND = 8101
GMAX = 100000
P_ALLE = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9)
P_PLATEAU = (0.15, 0.2, 0.3, 0.4, 0.5, 0.6)

# (N, Rand) -> [(p, Zahl der Starts)]
PLAN_SUPPE = {
    (16, "torus"): [(p, 2000) for p in P_ALLE],
    (32, "torus"): [(p, 2000) for p in P_ALLE],
    (64, "torus"): [(p, 400 if p <= 0.6 else 2000) for p in P_ALLE],
    (128, "torus"): [(p, 2000 if p == 0.8 else 400) for p in P_PLATEAU + (0.7, 0.75, 0.8, 0.85, 0.9)],
    (256, "torus"): [(p, 200) for p in (0.2, 0.3, 0.5)],
    (64, "tot"): [(p, 400) for p in (0.3, 0.5)],
}
# vollständig ausgewertete Gitter (H, W); nur die Gärten Eden für die letzten beiden (Torus)
TORI_VOLL = [(3, 3), (3, 4), (4, 4), (3, 5), (4, 5), (3, 6), (5, 5), (4, 6), (3, 7), (3, 8)]
TORI_GAERTEN = [(4, 7), (5, 6)]
SCHNELL_MAX_ZELLEN = 20


def schluessel_fuer(n: int) -> str:
    return "hash" if n >= 128 else "exakt"


def brent(g0: np.ndarray, rand: str):
    """Brents Verfahren (zweiter Weg, ohne Speicher der Zustände): (mu, lam) eines einzelnen Gitters."""
    def f(x):
        return R.schritt_einzeln(x, rand)

    leistung = lam = 1
    schildkroete, hase = g0, f(g0)
    while not np.array_equal(schildkroete, hase):
        if leistung == lam:
            schildkroete, leistung, lam = hase, leistung * 2, 0
        hase = f(hase)
        lam += 1
    mu = 0
    schildkroete = hase = g0
    for _ in range(lam):
        hase = f(hase)
    while not np.array_equal(schildkroete, hase):
        schildkroete, hase = f(schildkroete), f(hase)
        mu += 1
    return mu, lam


def rechne_zelle(n: int, p: float, rand: str, starts: int, grund: int = GRUND) -> dict:
    t0 = time.time()
    b = Bn.lauf_zufallsstart(n, p, starts, grund, rand, GMAX, None, 0, schluessel_fuer(n), block=250 if n >= 128 else 1000)
    ok = b.fertig
    return dict(n=n, p=p, rand=rand, starts=starts, grund=grund, zensiert=int((~ok).sum()), mu=b.mu[ok].tolist(), lam=b.lam[ok].tolist(),
                zyklussumme=b.zyklussumme[ok].tolist(), sekunden=round(time.time() - t0, 1))


def brent_probe(n: int, p: float, rand: str, grund: int, anzahl: int = 3) -> dict:
    g = Bn.start_gitter(n, n, p, grund, range(anzahl))
    b = Bn.lauf(g, rand, GMAX, None, "hash")
    gleich = 0
    for i in range(anzahl):
        if brent(g[i], rand) == (int(b.mu[i]), int(b.lam[i])):
            gleich += 1
    return dict(n=n, p=p, geprueft=anzahl, gleich=gleich)


def dateiname(n: int, rand: str) -> str:
    return T.DATEIEN_SUPPE[(n, rand)]


def schreibe_json(pfad: Path, obj) -> None:
    pfad.parent.mkdir(exist_ok=True)
    with open(pfad, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")


def cmd_suppe(n: int, rand: str) -> None:
    plan = PLAN_SUPPE[(n, rand)]
    pfad = T.DATA / dateiname(n, rand)
    zellen = []
    brent_ergebnis = []
    for p, starts in plan:
        z = rechne_zelle(n, p, rand, starts)
        zellen.append(z)
        dichte = np.array(z["zyklussumme"]) / (np.array(z["lam"]) * n * n)
        print(f"N={n} {rand} p={p} starts={starts}: dichte={dichte.mean():.5f} leer={int((np.array(z['zyklussumme']) == 0).sum())} "
              f"mu_mittel={np.mean(z['mu']):.0f} zensiert={z['zensiert']} sek={z['sekunden']}", flush=True)
        if schluessel_fuer(n) == "hash" and p == 0.3:
            brent_ergebnis.append(brent_probe(n, p, rand, GRUND))
            print("  Brent-Gegenprobe:", brent_ergebnis[-1], flush=True)
        schreibe_json(pfad, dict(version=1, erzeuger="tools/lbs_make_tables.py", n=n, rand=rand, schluessel=schluessel_fuer(n), gmax=GMAX,
                                 brent=brent_ergebnis, zellen=zellen))   # nach jeder Zelle: ein Abbruch verliert nichts
    print("fertig:", pfad)


def torus_eintrag(h: int, w: int, rand: str, nur_gaerten: bool = False) -> dict:
    t0 = time.time()
    if nur_gaerten:
        gaerten = G.gaerten_eden(h, w, rand)
        e = dict(hoehe=h, breite=w, rand=rand, zustaende=1 << (h * w), gaerten=gaerten, anteil_gaerten=gaerten / (1 << (h * w)), nur_gaerten=True)
    else:
        e = G.analysiere_torus(h, w, rand)
        e["becken_groesse"] = [list(t) for t in e["becken_groesse"]]
        e["zyklen"] = {str(k): v for k, v in e["zyklen"].items()}
        e["einschwing_hist"] = {str(k): v for k, v in e["einschwing_hist"].items()}
        e["nur_gaerten"] = False
    e["sekunden"] = round(time.time() - t0, 1)
    return e


def cmd_torus() -> None:
    pfad = T.DATA / T.DATEI_TORUS
    tori = []
    for rand in ("torus", "tot"):
        for h, w in TORI_VOLL:
            tori.append(torus_eintrag(h, w, rand))
            print(f"{h}x{w} {rand}: gärten={tori[-1]['gaerten']} anteil={tori[-1]['anteil_gaerten']:.4f} fix={tori[-1]['fixpunkte']} "
                  f"einschwing_max={tori[-1]['einschwing_max']} sek={tori[-1]['sekunden']}", flush=True)
            schreibe_json(pfad, dict(version=1, erzeuger="tools/lbs_make_tables.py", tori=tori))
    for h, w in TORI_GAERTEN:
        tori.append(torus_eintrag(h, w, "torus", nur_gaerten=True))
        print(f"{h}x{w} torus: gärten={tori[-1]['gaerten']} anteil={tori[-1]['anteil_gaerten']:.4f} sek={tori[-1]['sekunden']}", flush=True)
        schreibe_json(pfad, dict(version=1, erzeuger="tools/lbs_make_tables.py", tori=tori))
    print("fertig:", pfad)


def _ohne_sekunden(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "sekunden"}


def cmd_check(voll: bool) -> int:
    fehler = 0
    gesamt = 0

    def pruefe(bed, text):
        nonlocal fehler, gesamt
        gesamt += 1
        if not bed:
            fehler += 1
            print("FEHLER:", text, flush=True)

    # Aufbau aller Zufallsstart-Dateien
    for (n, rand), plan in PLAN_SUPPE.items():
        pfad = T.DATA / dateiname(n, rand)
        pruefe(pfad.exists(), f"{pfad.name} fehlt")
        if not pfad.exists():
            continue
        d = json.loads(pfad.read_text(encoding="utf-8"))
        pruefe([(z["p"], z["starts"]) for z in d["zellen"]] == plan, f"{pfad.name}: Zellen gleich Plan")
        for z in d["zellen"]:
            pruefe(z["zensiert"] == 0 and len(z["mu"]) == z["starts"] == len(z["lam"]) == len(z["zyklussumme"]), f"{pfad.name} p={z['p']}: Längen, keine zensierten Läufe")
            pruefe(all(m >= 0 for m in z["mu"]) and all(per >= 1 for per in z["lam"]), f"{pfad.name} p={z['p']}: mu >= 0, lam >= 1")
            pruefe(z["grund"] == GRUND, f"{pfad.name} p={z['p']}: Grundwert")
        for b in d.get("brent", []):
            pruefe(b["geprueft"] == b["gleich"], f"{pfad.name}: Brent-Gegenprobe {b}")
        # Nachrechnen
        for z in d["zellen"]:
            schnell = n <= 32 or (n == 64 and z["starts"] == 2000)
            if not (schnell or voll):
                continue
            neu = rechne_zelle(n, z["p"], rand, z["starts"], z["grund"])
            gleich = all(neu[k] == z[k] for k in ("mu", "lam", "zyklussumme", "zensiert"))
            pruefe(gleich, f"{pfad.name} p={z['p']}: Neu-Rechnen gleich eingefroren")
            print(f"  geprüft N={n} {rand} p={z['p']} ({'gleich' if gleich else 'ABWEICHUNG'})", flush=True)
        if voll and schluessel_fuer(n) == "hash":
            for b in d.get("brent", []):
                neu_b = brent_probe(b["n"], b["p"], rand, GRUND)
                pruefe(neu_b["geprueft"] == neu_b["gleich"], f"{pfad.name}: Brent neu {neu_b}")
    # Torus-Tabelle
    pfad = T.DATA / T.DATEI_TORUS
    pruefe(pfad.exists(), f"{pfad.name} fehlt")
    if pfad.exists():
        d = json.loads(pfad.read_text(encoding="utf-8"))
        erwartet = [(h, w, r) for r in ("torus", "tot") for h, w in TORI_VOLL] + [(h, w, "torus") for h, w in TORI_GAERTEN]
        pruefe([(e["hoehe"], e["breite"], e["rand"]) for e in d["tori"]] == erwartet, "Torus-Tabelle: Gitter gleich Plan")
        for e in d["tori"]:
            k = e["hoehe"] * e["breite"]
            if e["nur_gaerten"]:
                if not voll:
                    continue
                neu = torus_eintrag(e["hoehe"], e["breite"], e["rand"], True)
            else:
                if k > SCHNELL_MAX_ZELLEN and not voll:
                    continue
                neu = torus_eintrag(e["hoehe"], e["breite"], e["rand"])
            gleich = _ohne_sekunden(neu) == _ohne_sekunden(e)
            pruefe(gleich, f"Torus {e['hoehe']}x{e['breite']} {e['rand']}: Neu-Rechnen gleich eingefroren")
            print(f"  geprüft {e['hoehe']}x{e['breite']} {e['rand']} ({'gleich' if gleich else 'ABWEICHUNG'})", flush=True)
    print(f"GESAMT: {gesamt} Prüfungen, {fehler} Fehler")
    return 1 if fehler else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("befehl", nargs="?", choices=["suppe", "torus"])
    ap.add_argument("n", nargs="?", type=int)
    ap.add_argument("--rand", default="torus", choices=["torus", "tot"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--voll", action="store_true")
    a = ap.parse_args()
    if a.check:
        return cmd_check(a.voll)
    if a.befehl == "suppe":
        if (a.n, a.rand) not in PLAN_SUPPE:
            ap.error(f"keine Zellen für N={a.n}, Rand {a.rand}: {sorted(PLAN_SUPPE)}")
        cmd_suppe(a.n, a.rand)
    elif a.befehl == "torus":
        cmd_torus()
    else:
        ap.error("Befehl oder --check angeben")
    return 0


if __name__ == "__main__":
    sys.exit(main())
