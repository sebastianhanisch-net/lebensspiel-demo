# Game of Life – ein Gitter, eine Regel – Streamlit-Demo

Eine Demo im Portfolio von Sebastian Hanisch (Operations Research und Machine Learning). Repo: `github.com/sebastianhanisch-net/lebensspiel-demo`, App: [sebastianhanisch-lebensspiel-demo.streamlit.app](https://sebastianhanisch-lebensspiel-demo.streamlit.app/).

**Game of Life** (Conways „Spiel des Lebens“) ist ein Zellularautomat: Auf einem Gitter ist jede Zelle lebendig oder tot, und **eine einzige Regel** legt aus den acht Nachbarn fest, wer in der nächsten Generation lebt. Die Demo fragt, was auf **endlichen Gittern** aus **Zufallsstarts** wird, wie lange es dauert und wie stark die Antwort an **Größe und Rand** des Gitters hängt. Alles sind Messungen an diesem Modell mit Zufallsdaten, keine Beratung und keine Aussage über reale Lebewesen. Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden; die Prüfung ist automatisiert (Orakel-, Eigenschafts- und Claims-Tests), dazu Stichproben.

## Warum dieses Problem

Die Regel ist in einem Satz gesagt, das Verhalten nicht: Auf der unendlichen Ebene ist Life berechnungsuniversell, und „stirbt dieses endliche Muster je aus?“ ist dort unentscheidbar (aus der Literatur, Zusammenfassung gelesen). Auf einem **endlichen** Gitter ist alles entscheidbar, weil es nur 2^k Zustände gibt. Die Demo nutzt das: kleine Gitter werden **vollständig** ausgezählt (die ganze Wahrheit), große mit Zufallsstarts gemessen, und zwischen beiden steht die Frage, wann ein Gitter zu klein ist, um die Ebene zu zeigen. Die Kernfrage lautet: **Was bleibt übrig, wenn man die Welt sich selbst überlässt, und wie viel davon hängt am Gitter?**

## Modell

* **Regel:** B3/S23 (tote Zelle mit genau 3 lebenden Nachbarn wird lebendig, lebende Zelle mit 2 oder 3 bleibt), Moore-Nachbarschaft (8 Nachbarn), synchron.
* **Rand:** Torus H × W mit H, W ≥ 3 (bei 1 oder 2 zählten Nachbarn doppelt) oder **toter Rand** („außerhalb tot“). Jede Aussage nennt ihren Rand; der Rand ist ein Regler.
* **Zustandsgraph:** Zustand = Bitvektor der Länge k = H·W, F die Abbildung auf 2^k Zuständen. Ein **Garten Eden** (Garden of Eden) ist ein Zustand ohne Vorgänger; auf dem endlichen Gitter gilt Gärten = 2^k − |Bild| = Summe über das Bild von (Zahl der Vorgänger − 1). Zustände werden **beschriftet** gezählt, nicht bis auf Symmetrie.
* **Zufallsstart:** jede Zelle lebendig mit Wahrscheinlichkeit p (Bernoulli). Der Zufalls-Seed jedes Starts ergibt sich aus (Grundwert, p in Promille, Nummer) über SplitMix64; ein Start hängt nicht von der Zahl der anderen Starts ab.
* **Endzyklus:** μ = erste Generation im Endzyklus (Zeit bis zum Endzyklus), λ = seine Periode (λ = 1: Fixpunkt, also Stillleben oder leer), **Enddichte** = Mittel der lebenden Zellen über einen Endzyklus, geteilt durch die Zahl der Zellen. Zähleinheit Zeit: Generationen. Läufe ohne Zyklus bis zur Grenze sind **zensiert**, nie „Stillstand“. Alle Mittel und Anteile zählen alle Läufe; leer endende Läufe haben Enddichte 0.

## Methodik

* **Bahn:** Alle Starts eines Stapels werden gemeinsam Generation für Generation gerechnet (numpy); Zyklenerkennung mit einem Wörterbuch je Start (gepackter Zustand als Schlüssel, ohne Kollision). Für N ≥ 128 (nur im Erzeuger der eingefrorenen Reihen) steht ein 64-Bit-Hash (blake2b) als Schlüssel, geprüft mit Brents Verfahren an den ersten drei Starts je Datei (3 von 3 gleich).
* **Zähler statt Wanduhr:** Live werden höchstens 300 Mio Zellaktualisierungen (Starts × Generationen × N²) je Klick gerechnet. Der Zähler hängt nur von den Daten ab, nicht von der Rechnerlast: gleiche Eingabe, gleiche Zensur. Dazu höchstens 200 Starts bei N ≤ 32, 100 bei N ≤ 48, 40 darüber.
* **Zustandsgraph kleiner Gitter:** bitparalleler Nachfolger (Volladdierer-Trick auf uint64) für alle 2^k Zustände; Gärten über die Bildmenge, Zyklen als stabiles Bild von F^m, Einschwingzeit und Becken durch Fortpflanzen der Zyklus-Kennzeichnung. Bis 20 Zellen live, darüber eingefroren (Erzeuger `tools/lbs_make_tables.py`, `--check` rechnet nach).
* **Torus gegen Ebene:** die Ebene als Menge lebender Zellen mit einem Zähler, auf n × n gefaltet; der Torus verhält sich wie die Ebene, wenn er in jeder Generation genau die gefaltete Ebene zeigt und sich nie zwei Ebenen-Zellen überdecken. Beim toten Rand steht das Muster in der Fenstermitte und muss im Fenster bleiben.
* **Statistik:** Mittel ± Standardfehler (SE), Wilson-Band (95 %) für Anteile, Abstand zweier Mittel in Standardfehlern der Differenz, lokale Log-Log-Steigung der Zeit mit 95-%-Bootstrap-Band (4 000 Wiederholungen, Zufalls-Seed 20261208, derselbe SplitMix64).
* **Kriterien** (stehen im Kopf von `tools/lbs_make_tables.py`; ein Nachweis, dass sie vor dem ersten Lauf feststanden, liegt nicht vor): K1 Plateau (p = 0,2 bis 0,5, Spannweite < 0,0015 bei N = 64, 128, 256); K2 ein Maximum bei einem p nur bei mehr als 3 SE zwischen größtem und kleinstem Mittel (p = 0,15 bis 0,6, bei N = 256 nur 0,2; 0,3; 0,5); K3 die Zeit gilt als „fallend“, wenn die Steigung (128 → 256) in mehr als 90 % der Bootstrap-Wiederholungen unter der (32 → 64) liegt; K4 das Aussterben bei p = 0,8 fällt monoton in N; K5 der tote Rand wirkt, wenn er die Enddichte bei N = 64 um mehr als 5 SE ändert.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: Torus, Mittel über alle Läufe, keiner zensiert, Zufalls-Seeds aus dem Grundwert 8101 (die App hat ihren eigenen Standardwert 35). p = Anfangsdichte, SE = Standardfehler. „Test“ nennt die Funktion in `tests/test_claims.py`.

| Nr. | Befund | Bedingung | Test |
|---|---|---|---|
| B1 | **Plateau der Enddichte, kein belegbares Maximum.** Mittel für p = 0,15 bis 0,6: N = 64: 0,0288 bis 0,0296 (SE 0,00028 bis 0,00029); N = 128: 0,0286 bis 0,0288 (SE 0,00014 bis 0,00015); N = 256: 0,0287 bis 0,0288 (SE 0,00010 bis 0,00011). Das größte Mittel liegt 1,94 (N = 64), 1,13 (N = 128) und 0,41 (N = 256) SE über dem kleinsten, die Schwelle ist 3 SE. Zwischen größtem und kleinstem Mittel liegen höchstens 5,4 % (N = 64) des Mittels (beobachteter Abstand plus zwei SE der Differenz, ohne Korrektur für den Vergleich mehrerer p-Werte); deutlich größere Unterschiede zwischen diesen p-Werten sind damit unwahrscheinlich, kleinere nicht ausgeschlossen | 400 Starts je p bei N = 64 und 128, 200 bei N = 256; p = 0,15 bis 0,6 (bei N = 256 nur 0,2; 0,3; 0,5) | `test_b1_plateau_je_n`, `test_b1_kein_belegbares_maximum_...`, `test_b1_schranke_...` |
| B1 | **Das Plateau sinkt von N = 16 bis N = 128:** Enddichte bei p = 0,3: 0,0358 (N = 16), 0,0304 (32), 0,0296 (64), 0,0288 (128); zwischen N = 128 und 256 (0,0287) ist kein Unterschied belegt | p = 0,3; 2 000 Starts bei N = 16, 32, 400 bei 64, 128, 200 bei 256 | `test_b1_enddichte_sinkt_mit_n_...` |
| B1 | **Gegenfälle zum Plateau:** p = 0,05: 0,0053; 0,1: 0,0266; 0,7: 0,0255; 0,8: 0,0036 (N = 64, deutlich unter dem Plateau) | N = 64; 400 Starts (p ≤ 0,6), 2 000 (p ≥ 0,7) | `test_b1_gegenfaelle_...` |
| B2 | **Aussterben bei p = 0,8 hängt von N ab:** 1 772 von 2 000 = 88,6 % (N = 16), 1 260 = 63,0 % (N = 32), 356 = 17,8 % (N = 64), 1 = 0,05 % (N = 128). Die 95-%-Bänder der Nachbarn überlappen nicht. Bei p = 0,85: 98,15 %, 92,9 %, 73,25 %, 29,75 % (119 von 400); bei p = 0,75: 67,1 %, 20,9 %, 0,15 % (3 von 2 000), 0 von 400 | je 2 000 Starts (N = 128, p ≠ 0,8: 400) | `test_b2_leer_endende_laeufe`, `test_b2_anteile_bei_p_0_8_...` |
| B2 | **Gegenfall p = 0,3:** in den Stichproben endet für N ≥ 64 kein Lauf leer (0 von 400 bei N = 64 und 128, 0 von 200 bei N = 256; Obergrenze des 95-%-Bandes 0,95 bzw. 1,9 %), bei N = 32 enden 2 von 2 000 leer, bei **N = 16 aber 225 von 2 000 = 11,25 %** (Band 9,9 bis 12,7 %) | p = 0,3 | `test_b2_n_16_p_0_3_...` |
| B3 | **Zeit bis zum Endzyklus μ** (Mittel ± SE; Median): N = 16: 134 ± 2 (104); N = 32: 459 ± 7 (364,5); N = 64: 1 228 ± 42 (997,5); N = 128: 2 573 ± 78 (2 090); N = 256: 4 497 ± 129 (4 187,5). Der Tail hebt das Mittel über den Median um 26 % (N = 32), 23 % (64), 23 % (128), 7 % (256). Lokale Log-Log-Steigung je Verdopplung (linear wäre 1,00): 32 → 64: **1,42** (95-%-Band 1,32 bis 1,52), 64 → 128: **1,07** (0,94 bis 1,19), 128 → 256: **0,81** (0,69 bis 0,92); die Steigung der Stichprobenmittel fällt, die letzte liegt in allen 4 000 Bootstrap-Wiederholungen unter der ersten (Kriterium K3 erfüllt). Der Bootstrap beruht bei N = 256 auf nur 200 Läufen und einer Verteilung mit langem Tail; er kann nicht gezogene Tails nicht ergänzen, die Bänder sind deshalb eher zu schmal. Das Verhältnis der Mittel je Verdopplung ist 2,68; 2,10; 1,75 (linear: 2). Linear gegen logarithmisch ist mit vier Gittergrößen nicht entschieden, N > 256 ist nicht gemessen | p = 0,3; Starts wie oben | `test_b3_zeit_je_n`, `test_b3_steigungen_...` |
| B4 | **Endzyklus (λ = 1 / 2 / > 2 Läufe):** N = 16: 1 180 / 767 / 53 von 2 000; N = 32: 419 / 1 537 / 44 von 2 000; N = 64: 2 / 397 / 1 von 400; N = 128: 0 / 400 / 0 von 400; N = 256: 0 / 197 / 3 von 200. Bei N ≥ 64 hat der Endzyklus in über 98 % der Läufe Periode 2 | p = 0,3 | `test_b4_periode_1_2_mehr`, `test_b4_periode_2_als_band_...` |
| B5 | **Der Rand wirkt:** Torus 0,0296, toter Rand 0,0318 (5,6 SE höher; bei p = 0,5: 0,0288 gegen 0,0325); Zeit-Mittel 1 228 gegen 643; Periode > 2 in 1 gegen 34 von 400 Läufen. Die Ursache ist nicht untersucht | N = 64, p = 0,3, 400 Starts | `test_b5_...` |
| B6 | **Gärten Eden, Torus:** 4 × 4: 47 657 von 65 536 = 72,72 %; 3 × 5: 31 146 von 32 768 = 95,05 %; Spanne über zwölf Gitter 72,7 % (4 × 4) bis 98,9 % (3 × 8). **Nicht monoton in der Zellenzahl** (4 × 4 mit 16 Zellen hat weniger als 3 × 5 mit 15). **Toter Rand:** 3 × 3: 315 (61,5 %), 4 × 4: 53 877 (82,2 %), Spanne über zehn Gitter 61,5 % bis 90,0 % (5 × 5); mit totem Rand liegt der Anteil bei allen 3 × n niedriger, ab 4 × 4 höher als mit Torus | alle Zustände, beschriftet; Torus 3 × 3 bis 5 × 6, toter Rand 3 × 3 bis 4 × 6 und 3 × 8 | `test_b6_...`, `tests/test_graph.py` |
| B6 | 4 × 4, Torus: 53 Fixpunkte (die leere Welt mitgezählt), 345 Zyklen (53 der Länge 1, 180 der Länge 2, 16 der Länge 4, 96 der Länge 8), 1 245 Zustände auf Zyklen, größte Einschwingzeit 9, Becken der leeren Welt 49 116 (74,9 %); größte Einschwingzeit 4 × 5: 21, 4 × 6: 26 | Torus | `test_b6_fixpunkte_zyklen_...` |
| B7 | **3 × 3 geschlossen:** jede Zelle ist Nachbar jeder anderen; der Nachfolger hängt nur von der Zahl k lebender Zellen ab (k = 3: alle 9 lebendig, k = 4: unverändert, sonst leer). 384 Gärten, 127 Fixpunkte, Becken der leeren Welt 386, Einschwingzeit 2; **P(nicht leer) = 126·p⁴·(1 − p)⁵**, Maximum 0,2602 bei p = 4/9, bei p = ½ 63/256. Monte Carlo (20 000 Starts) stimmt innerhalb von 4 SE | Torus 3 × 3 | `test_b7_...` |
| B8 | **Wann ist ein Torus zu klein?** Kleinste Seite n, ab der das Muster in allen 8 Lagen 8 Generationen lang wie in der Ebene läuft: Block 3, Blinker 4, Bienenstock 5, Toad 5, Gleiter 5, Beacon 6, also die längere Kante **+ 1** (Block, Blinker, Bienenstock, Toad) bzw. **+ 2** (Gleiter, Beacon). Gegenfall: auf 3 × 3 wird jeder Blinker voll und stirbt, mit totem Rand schwingt er; beim toten Rand braucht der Gleiter Seite 7 | n × n-Torus bzw. toter Rand, diese sechs Muster; eine Beobachtung, kein Satz | `test_b8_...`, `tests/test_klein.py` |
| B9 | **Live-Zähler:** N = 64, p = 0,5, 40 Starts, Zufalls-Seeds 0 bis 9: keiner zensiert, größter Zähler 269,8 Mio (Grenze 300 Mio) | live | `test_live_zaehler_...` |

Messzeit am Entwicklungsrechner (ein Kern, Rechner mitbenutzt, drei Zufalls-Seeds, kein Test hängt daran): N = 32, 200 Starts 0,6 bis 0,8 s; N = 48, 100 Starts 1,1 bis 1,4 s; N = 64, 50 Starts 1,2 bis 1,9 s. Der Zähler (deterministisch, Test B9) lag bei N = 64, p = 0,3, 50 Starts und den Zufalls-Seeds 35 bis 37 bei höchstens 292 Mio, deshalb ist die Grenze bei N = 64 auf 40 Starts gesetzt. **Die Zeit auf der Streamlit Cloud ist nicht gemessen.**

## Befunde und Korrekturen

Gegenüber den Erwartungen des Plans (Vormessungen mit anderen Zufalls-Seeds) hat die Neumessung mit SplitMix64 und den Grundwerten dieser Demo Folgendes ergeben; nichts davon ändert die Kernbotschaft, einiges ändert Zahlen und Sätze:

* **Aussterben bei p = 0,3, N = 16:** 11,25 % (225 von 2 000) statt 12,0 % (241 von 2 000); bei p = 0,8: N = 32 63,0 % (statt 64,8 %), N = 64 17,8 % (statt 17,7 %), N = 128 0,05 % (statt 0,15 %). Die Abweichungen liegen im Rahmen der Binomialstreuung (bei 2 000 Starts etwa ± 1 Prozentpunkt), der Befund „fällt mit N“ bleibt.
* **Zeit bis zum Endzyklus (p = 0,3):** N = 32: 459 statt 505, N = 64: 1 228 (Plan 1 224), N = 128: 2 573 (2 521), N = 256: 4 497 (4 549). Die Zahlen des Plans waren Mittel aus anderen Zufalls-Seeds. **Die Steigungen ändern sich:** 1,42; 1,07; 0,81 statt 1,28; 1,04; 0,85, weil das kleinere Mittel bei N = 32 die erste Steigung hebt. Die Aussage „fällt von Verdopplung zu Verdopplung, langsamer als linear bei N = 256“ bleibt; das Band der ersten Steigung liegt über 1 (1,32 bis 1,52), das der letzten darunter (0,69 bis 0,92), das der mittleren enthält 1: „etwa linear“ gilt nicht durchgehend.
* **Plateau der Enddichte:** gleiche Aussage, andere Stellen: N = 64 0,0288 bis 0,0296 (Plan 0,0289 bis 0,0297), N = 128 0,0286 bis 0,0288 (Plan 0,0287 bis 0,0291).
* **Gärten mit totem Rand:** der Plan nannte „61,5 % (3 × 3) bis 82,2 % (4 × 4)“, gerechnet waren nur drei Gitter. Mit zehn Gittern reicht die Spanne bis 90,0 % (5 × 5). Die Richtung des Randeffekts hängt von der Form ab: 3 × n niedriger, ab 4 × 4 höher als mit Torus.
* **Gegenfall „weniger Zellen, größerer Anteil“ (4 × 4 gegen 3 × 5):** gilt für den Torus. Mit totem Rand ist es umgekehrt (3 × 5: 76,6 %, 4 × 4: 82,2 %); das Verdikt der App nennt deshalb die Richtung aus den Daten.
* **Zähler bei N = 64:** 50 Starts reichten im Plan; gemessen lag der Zähler mit 50 Starts bei bis zu 292 Mio, zu nah an der Grenze von 300 Mio. Die Obergrenze bei N = 64 ist daher 40 Starts.
* **Aussage über den Endzustand:** der Plan wollte „enthält fast immer einen Blinker oder Toad“ sagen (aus einem Zensus). Gemessen und belegt ist nur die Periode des Endzyklus: bei N ≥ 64 in über 98 % der Läufe 2.
* **Experiment 6 (Zensus der Objekte) entfällt:** der Plan nannte es Streichkandidat; die Seite hat fünf Experimente. Behauptungen über Blinker und Toad im Endzustand stehen deshalb nicht in der Demo.
* **Die Aussage „Unterschiede über etwa 3 % sind ausgeschlossen“ des Plans** stimmt für N = 64 nicht: mit zwei SE Spielraum sind es 5,4 %. Die App nennt die gerechnete Schranke.

## Ehrliche Grenzen

* **Nur Torus und toter Rand, nur Moore-Nachbarschaft, synchron, nur Bernoulli-Zufallsstarts.** Andere Anfangsverteilungen (Klumpen, Streifen) sind nicht gemessen.
* **Nur quadratische Gitter bis N = 256** für die Zufallsstarts; für N > 256 ist offen, ob die Zeit bis zum Endzyklus weiter langsamer als linear wächst. Linear gegen logarithmisch ist mit vier Gittergrößen nicht entschieden.
* **Der Rand ist nur bei N = 64 gemessen** (p = 0,3 und 0,5), die Ursache der höheren Enddichte mit totem Rand ist offen. Die Gärten-Anteile mit totem Rand fehlen für 4 × 7 und 5 × 6.
* **„Kein belegbares Maximum“ heißt nicht „kein Unterschied“:** Unterschiede bis etwa 5 % des Mittels (N = 64) zwischen zwei p-Werten sind nicht ausgeschlossen; der Grenzwert der Asche für N → ∞ ist nicht bestimmt.
* **Torus gegen Ebene:** Beobachtung an diesen sechs Mustern, 8 Generationen, n × n-Torus bzw. toter Rand; kein Satz über Life auf der unendlichen Ebene.
* **Nicht geprüft:** Rechenzeit und Speicher auf der Streamlit Cloud (nur der Entwicklungsrechner ist gemessen), Sichtprüfung der App im Browser (geprüft ist mit AppTest), Methusalems (Muster mit sehr langer Lebensdauer), HashLife, Life durch ein neuronales Netz lernen.
* **Zustände sind beschriftet gezählt**, nicht bis auf Symmetrie (Drehung, Spiegelung, Verschiebung).

## Verifikation

`pytest tests -q`: 274 Tests.

* **Kern gegen die Definition (Orakel):** `tests/test_oracle_lebensspiel.py`: die Regel Zelle für Zelle gegen die Regeltafel und gegen eine Mengen-Referenz ohne numpy (Torus und toter Rand); der bitparallele Nachfolger gegen die Mengenregel; Gärten gegen das Bild der Aufzählung und die Schubfach-Summe; Zyklen, Einschwingzeit und Becken gegen Brents Verfahren und das Verfolgen jedes Pfads; die Bahn der Zufallsstarts gegen Brent; **Vorgängersuche mit CP-SAT** (OR-Tools, nur im Test) auf 210 Zuständen von 3 × 3 bis 4 × 4 gegen die Bildmenge; der Torus gegen die Ebene (Ebene als Menge gegen Ebene als 41 × 41-Torus).
* **Mini-Instanzen von Hand** (`tests/test_algorithm.py`, `test_graph.py`, `test_klein.py`): Blinker, Block, Gleiter, 3 × 3 geschlossen, 4 × 4-Zyklen, bekannte Gärten und Fixpunkte.
* **Eigenschaften:** Translations-, Dreh- und Spiegelinvarianz, leer bleibt leer, Lichtkegel, Bild + Gärten = 2^k, Summe der Becken = 2^k, 3 × n gegen n × 3.
* **Literatur:** Block, Bienenstock als Stillleben, Blinker, Toad, Beacon mit Periode 2, Gleiter mit Periode 4 und Verschiebung um (1, 1).
* **Randfälle:** p = 0 und 1, 3 × 3, ein einziger Start, `gmax` zu klein (zensiert), Zähler (deterministisch), Blockgröße ohne Einfluss, Hash gegen exakten Schlüssel.
* **Verdikte** an von Hand gesetzten Werten (jede Schwelle inklusive, jede genannte Zahl), **Presets** (vollständig, gültig, Einrasten des Permalinks), **Claims** (jede Zahl der Tabelle oben), **eingefrorene Tabellen** (Aufbau, schnelle Zellen neu gerechnet, Zufallsgenerator gegen die Vorlage und den bekannten Wert).
* **Oberfläche:** AppTest-Rauchtest (jeder Button, jeder Regler am Minimum und Maximum, jedes Gitter und jedes Muster mit beiden Rändern, jedes Preset), Layout, Footer, Laufzeit-Importe.
* **Eingefrorene Reihen nachrechnen:** `tools/lbs_make_tables.py --check` rechnet die schnellen Zellen neu und vergleicht Zelle für Zelle, `--check --voll` alles (Stunden).

## Abgrenzung

* [`gleitkomma-chaos-demo`](https://sebastianhanisch-gleitkomma-chaos-demo.streamlit.app/): dasselbe Zählgerüst (Zyklen, Einschwingzeit, Brents Verfahren), aber eine andere Abbildung.
* [`schelling-demo`](https://sebastianhanisch-schelling-demo.streamlit.app/): asynchrone Dynamik; hier ist alles synchron.
* [`burnside-polya-demo`](https://sebastianhanisch-burnside-polya-demo.streamlit.app/): Zählen bis auf Symmetrie; hier werden Zustände beschriftet gezählt.
* Aus derselben Reihe zu Zellularautomaten (nur genannt, nicht verlinkt): `elementare-regeln-demo` (viele Regeln statt einer), `synchron-asynchron-demo` (synchron als Sonderfall), `still-life-demo` (Stillleben maximaler Dichte), `vorgaenger-demo` (Vorgängersuche und ihre Härte; hier nur die Zahl der Gärten).

## Quellen

Alle Quellen nur in der **Lesestufe K** (Kurzfassung bzw. Zusammenfassung der Seite, nicht am Original geprüft); Zahlen daraus sind als „aus der Literatur“ markiert und nicht von uns gemessen.

* Regel, Berechnungsuniversalität (Conway, Rendell), Unentscheidbarkeit: Wikipedia, „Conway's Game of Life“; LifeWiki, „Turing completeness“ (Spiegelung conwaylife.njohnston.ca).
* Aschedichte etwa 0,03 und „Rand des Aussterbens“: Reia, Kinouchi, arXiv 1407.1006 (Phys. Rev. E 89, 052123, 2014).
* Relaxation der Dichte auf Gittern mit periodischem Rand: Cornu, Hilhorst, arXiv 1809.03266 (2018).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: fester Kopf, Schnellstart, Primäransicht, fünf Experimente, Grenzen, Mathematik |
| `lbs_rng.py` | SplitMix64 (Kopie der Vorlage des Portfolios, Kopier-Test) |
| `lbs_regel.py` | Regeltafel, Schritt für Torus und toten Rand (numpy) |
| `lbs_bahn.py` | Zufallsstarts, Bahn, Zyklenerkennung, Zensur, Zähler |
| `lbs_graph.py` | Zustandsgraph kleiner Gitter: Nachfolger, Gärten, Zyklen, Einschwingzeit, Becken |
| `lbs_klein.py` | Torus gegen Ebene |
| `lbs_statistik.py` | Mittel ± SE, Wilson-Band, Abstand, Log-Log-Steigung, Bootstrap |
| `lbs_tabellen.py` | Lesen der eingefrorenen Tabellen |
| `lbs_evaluation.py` | Kennzahlen und Verdikte (reine Funktionen) |
| `lbs_constants.py` | Regler-Grenzen, Annahmen, Farben, Presets |
| `lbs_presets.py` | Permalink (Einrasten), Presets, Zufalls-Seed-Button |
| `lbs_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `lbs_layout.py` | Fester Kopf (Stylesheet) |
| `modul_frisch.py` | Neu laden der eigenen Module nach einem Update auf der Streamlit Cloud |
| `data/lbs_suppe_n*.json` | eingefrorene Zufallsstarts (Rohwerte je Start: μ, λ, Zyklussumme) |
| `data/lbs_torus.json` | eingefrorene Zustandsgraphen der kleinen Gitter |
| `tools/lbs_make_tables.py` | Erzeuger der eingefrorenen Tabellen, `--check` rechnet nach |
| `requirements.txt` | Laufzeit: streamlit, numpy, plotly (ungepinnt) |
| `requirements-dev.txt` | Laufzeit plus pytest und OR-Tools (nur Gegenprobe im Test) |
| `tests/` | Orakel, Mini-Instanzen, Eigenschaften, Literatur, Randfälle, Verdikte, Presets, Claims, Tabellen, AppTest, Layout, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

* **Zensus der Objekte nach einem Zufallsstart** (Blinker, Block, Stillleben je 10⁴ Zellen): gestrichen, die Seite hat fünf Experimente.
* **Life durch ein neuronales Netz lernen**, HashLife, Methusalems: nicht gemessen.
* **Andere Nachbarschaften, Regeln und asynchrone Aktualisierung:** gehören nicht in dieses Stück.
* **Vorgängersuche als Rechnung in der App:** hier steht nur die Zahl der Gärten; ein Löser läuft nur im Test.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
