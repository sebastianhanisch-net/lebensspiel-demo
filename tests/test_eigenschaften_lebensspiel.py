"""Eigenschaftstests der Regel (metamorphe Tests, ohne zweiten Rechenweg): Translation, Drehung, Spiegelung, leer bleibt leer, Lichtkegel."""

import numpy as np

import lbs_regel as R


def _zufallsgitter(rng, H, W, p=0.4):
    return (rng.random((H, W)) < p).astype(np.uint8)


def test_translation_drehung_spiegelung_leer_und_lichtkegel():
    rng = np.random.default_rng(7)
    for _ in range(25):
        n = int(rng.integers(5, 12))
        g = _zufallsgitter(rng, n, n)
        f = lambda x: R.schritt_einzeln(x, "torus")  # noqa: E731
        assert np.array_equal(f(np.roll(g, (2, 3), axis=(0, 1))), np.roll(f(g), (2, 3), axis=(0, 1)))      # Translation
        for sym in (np.rot90, np.fliplr, np.flipud, lambda a: np.rot90(np.fliplr(a))):
            assert np.array_equal(f(sym(g)), sym(f(g)))                                                  # Dreh- und Spiegelinvarianz
    assert not R.schritt_einzeln(np.zeros((6, 7), dtype=np.uint8), "torus").any()                          # leer bleibt leer
    assert not R.schritt_einzeln(np.zeros((6, 7), dtype=np.uint8), "tot").any()
    # Lichtkegel: eine gekippte Zelle ändert nach t Generationen höchstens Zellen im Tschebyschow-Abstand t
    n = 31
    for _ in range(20):
        g = _zufallsgitter(rng, n, n, 0.35)
        h = g.copy()
        h[15, 15] ^= 1
        a, b = g.copy(), h
        for t in range(1, 5):
            a, b = R.schritt_einzeln(a, "torus"), R.schritt_einzeln(b, "torus")
            ii, jj = np.nonzero(a != b)
            assert all(max(abs(int(i) - 15), abs(int(j) - 15)) <= t for i, j in zip(ii, jj))
