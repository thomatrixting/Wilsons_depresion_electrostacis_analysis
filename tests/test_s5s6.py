"""Pruebas del estimador de S6: L' desde G(z) y el factor de curvatura general.

    python tests/test_s5s6.py
"""
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / 'analisis_s5s6'))

from src import autosimilar as au  # noqa: E402
import s5s6_hinode as s6  # noqa: E402


def test_L_prima_recupera_n():
    """Con G = -dB0/dz de la familia autosimilar en 3 alturas, L' = 1/n."""
    B0, L = 2500.0, 4.0  # G, Mm
    z = np.array([0.0, 0.08, 0.19])  # Mm, como los nodos de Hinode
    for n in (-1.0, -2.0, -0.5, 3.0, 1e6):
        G = -au.dB0_dz(z, B0, L, n)
        dlnG = np.polyfit(z * 1e3, np.log(G), 1)[0]  # por km
        L_z = B0 * (1 + z[1] / (n * L)) ** (-n) / G[1]  # L en el nodo central [Mm]
        Lp = s6.L_prima_desde_G(dlnG, L_z * 1e3)
        assert abs(Lp - 1 / n) < 0.02, (n, Lp)


def test_factor_g_coincide_con_la_familia():
    for n in (-1.0, -2.0, -0.5, 3.0):
        assert abs(s6.factor_g(1 / n) - au.factor_curvatura(n)) < 1e-12
    assert abs(s6.factor_g(0.0) - au.factor_curvatura(np.inf)) < 1e-12


if __name__ == '__main__':
    pruebas = [v for k, v in dict(globals()).items() if k.startswith('test_')]
    for t in pruebas:
        t()
        print('ok ', t.__name__)
    print(f'{len(pruebas)} pruebas pasaron')
