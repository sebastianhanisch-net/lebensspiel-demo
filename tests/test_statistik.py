"""Statistik-Einheiten gegen von Hand gerechnete Werte (Mittel, Standardfehler, Wilson-Band, Abstand, Steigung, Bootstrap)."""

import numpy as np
import pytest

import lbs_statistik as S


def test_statistik_gegen_von_hand_gerechnete_werte():
    assert S.mittel_se([1, 2, 3, 4]) == pytest.approx((2.5, (1.2909944487358056) / 2))
    assert S.mittel_se([5.0]) == (5.0, None)
    lo, hi = S.wilson(0, 10)                      # bekannter Wert: 0 von 10 -> (0, 0,2775)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    lo, hi = S.wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-4)
    assert S.wilson(0, 0) == (0.0, 1.0)
    assert S.abstand_se(3.0, 3.0, 0.0, 4.0) == pytest.approx(0.6)       # 3 / 5
    assert S.lokale_steigung(10.0, 40.0, 32, 64) == pytest.approx(2.0)
    a = S.bootstrap_mittel(list(range(100)), 50, 1)
    assert np.array_equal(a, S.bootstrap_mittel(list(range(100)), 50, 1)) and a.shape == (50,)
    assert abs(float(a.mean()) - 49.5) < 3
