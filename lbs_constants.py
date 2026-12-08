"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

import lbs_regel as R

# --- Zufallsstart (Experimente 1, 2, 5) ---------------------------------------------------------------------------------------------------------
N_MIN, N_MAX, N_STEP, DEFAULT_N = 16, 64, 8, 32          # Seitenlänge des quadratischen Gitters; Kosten je Generation O(N^2), insgesamt begrenzt durch ZAEHLER_MAX
P_MIN, P_MAX, P_STEP, DEFAULT_P = 0.05, 0.95, 0.05, 0.30  # Anfangsdichte (Anteil lebender Zellen)
STARTS_MIN, STARTS_MAX, STARTS_STEP, DEFAULT_STARTS = 10, 200, 10, 40
SEED_MAX, DEFAULT_SEED = 999999, 35
ZAEHLER_MAX = 300_000_000   # höchstens so viele Zellaktualisierungen (Starts x Generationen x N^2) je Klick; Live-Rechenzeit unter 10 s (Plan 1, Messung in der README)
GMAX = 40000                # Grenze der Generationen je Lauf (Läufe darüber sind zensiert)
DEFAULT_RAND = R.RAND_TORUS

# Höchstzahl der Starts je N, damit der Zähler im Regelfall (p = 0,3) nicht greift: N <= 32: 200, N <= 48: 100, darüber 40 (bei N = 64 und 50 Starts lag der Zähler mit bis zu 292 Mio zu nah an der Grenze von 300 Mio)
STARTS_GRENZE = ((32, 200), (48, 100), (64, 40))

# --- Kleine Tori (Experiment 3) und Muster (Experiment 4) ------------------------------------------------------------------------------------------
TORI = ("3x3", "3x4", "4x4", "3x5", "4x5", "3x6", "5x5", "4x6", "3x7", "3x8", "4x7", "5x6")   # Reihenfolge der Auswahl in der App
LIVE_MAX_ZELLEN = 20     # bis 4 x 5 (2^20 Zustände) wird live gerechnet, darüber ist es eingefroren (data/lbs_torus.json)
DEFAULT_TORUS = "4x4"
MUSTER = ("Block", "Blinker", "Bienenstock", "Toad (Kröte)", "Gleiter (Glider)", "Beacon (Leuchtfeuer)")
DEFAULT_MUSTER = "Gleiter (Glider)"
SEITE_MIN, SEITE_MAX, DEFAULT_SEITE = 3, 10, 4

# --- Eingefrorene Reihen (Experimente 1, 2, 5) --------------------------------------------------------------------------------------------------
PLATEAU_P = (0.2, 0.3, 0.4, 0.5)                 # Spanne des Plateaus (Kriterium K1)
PLATEAU_P_WEIT = (0.15, 0.2, 0.3, 0.4, 0.5, 0.6)  # weitere Spanne für die Maximumsprobe (K2)
ZEIT_P = 0.3                                      # Anfangsdichte der Zeitreihe über N
ZEIT_NS = (32, 64, 128, 256)
AUSSTERBEN_NS = (16, 32, 64, 128)
SCHWELLE_MAXIMUM_SE = 3.0                         # ein Maximum gilt erst über 3 Standardfehlern (K2)
BOOTSTRAP_WIEDERHOLUNGEN, BOOTSTRAP_SEED = 4000, 20261208

# --- Farben ----------------------------------------------------------------------------------------------------------------------------------
COLOR_ALIVE = "#2F6B65"
COLOR_DEAD = "#F2F2F2"
COLOR_LINE = "#4c78a8"
COLOR_LIVE = "#d62728"
COLORS_N = {16: "#9467bd", 32: "#4c78a8", 64: "#2F6B65", 128: "#e08a1e", 256: "#8c564b"}

# --- Presets ---------------------------------------------------------------------------------------------------------------------------------
_BASIS = dict(n=DEFAULT_N, p=DEFAULT_P, rand=DEFAULT_RAND, starts=DEFAULT_STARTS, seed=DEFAULT_SEED,
              torus=DEFAULT_TORUS, muster=DEFAULT_MUSTER, seite=DEFAULT_SEITE)
PRESETS = {
    "Standardfall: Zufallswelt, p = 0,3": dict(_BASIS),
    "Dichte Welt, N = 32 (p = 0,8)": dict(_BASIS, p=0.8),
    "Dichte Welt, N = 64 (p = 0,8)": dict(_BASIS, n=64, p=0.8, starts=40),
    "Kleines Gitter (N = 16, p = 0,3)": dict(_BASIS, n=16, starts=100),
    "Anderes p, gleiche Asche (p = 0,5)": dict(_BASIS, p=0.5),
    "Toter Rand statt Torus": dict(_BASIS, rand=R.RAND_TOT, torus="3x3", muster="Blinker", seite=3),
    "Kleinster Torus: 3 × 3 und Blinker": dict(_BASIS, torus="3x3", muster="Blinker", seite=3),
    "Torus groß genug: Block auf Seite 6": dict(_BASIS, muster="Block", seite=6),
}
PRESET_HELP = {
    "Standardfall: Zufallswelt, p = 0,3": "32 × 32-Torus, jede Zelle zu Anfang mit Wahrscheinlichkeit 0,3 lebendig, 40 Starts. Experiment 3 zeigt 4 × 4, Experiment 4 den Gleiter auf Seite 4.",
    "Dichte Welt, N = 32 (p = 0,8)": "Wie der Standardfall, aber Anfangsdichte 0,8. Zum Vergleich mit dem nächsten Preset (größeres Gitter) und mit den eingefrorenen Reihen in Experiment 5.",
    "Dichte Welt, N = 64 (p = 0,8)": "Anfangsdichte 0,8 auf dem 64 × 64-Torus, 40 Starts (so viele passen unter den Zähler der Zellaktualisierungen).",
    "Kleines Gitter (N = 16, p = 0,3)": "16 × 16-Torus mit 100 Starts: der Gegenfall zum Standardfall, was das Aussterben angeht (Experiment 5).",
    "Anderes p, gleiche Asche (p = 0,5)": "Standardfall mit Anfangsdichte 0,5. Ein Fall ohne erwarteten Unterschied: Experiment 1 vergleicht die Enddichte über p.",
    "Toter Rand statt Torus": "Alle Experimente mit „außerhalb tot“ statt Torus; Experiment 3 auf 3 × 3, Experiment 4 mit dem Blinker auf Seite 3.",
    "Kleinster Torus: 3 × 3 und Blinker": "Experiment 3 auf dem 3 × 3-Torus (512 Zustände) und Experiment 4 mit dem Blinker auf Seite 3.",
    "Torus groß genug: Block auf Seite 6": "Experiment 4 mit dem Block auf Seite 6: ein Fall ohne Unterschied zwischen Torus und Ebene.",
}
