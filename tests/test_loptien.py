"""Pruebas de src/loptien.py con una mancha autosimilar sin divergencia. Correr con:

    python tests_simulacion/test_loptien.py

La mancha sintética se "observa" en tres superficies τ hundidas una depresión conocida:
B se evalúa en z = z_rel,k + z_W(x, y) con el campo exacto de `autosimilar.B`.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import autosimilar as au
from src import loptien as lp

N, DX = 160, 220.0                       # 160 px de 220 km (≈ 0.3")
B0, R, L = -2800.0, 6000.0, 3000.0       # km
y, x = np.mgrid[0:N, 0:N]
X, Y = (x - N / 2) * DX, (y - N / 2) * DX
r = np.hypot(X, Y)
QS = r > 16000
Z_REL = np.array([290.0, 110.0, 0.0])[:, None, None] * (1 - 0.3 * np.exp(-(r / R) ** 2))[None]


def observar(z_W):
    Bx, By, Bz = [], [], []
    for k in range(3):
        Br, bz = au.B(r, Z_REL[k] + z_W, B0, R, L)
        with np.errstate(invalid='ignore', divide='ignore'):
            Bx.append(np.where(r > 0, Br * X / r, 0.0))
            By.append(np.where(r > 0, Br * Y / r, 0.0))
        Bz.append(bz)
    return np.array(Bx), np.array(By), np.array(Bz)


def depresion(Rw, Z0=600.0):
    z = -Z0 * np.exp(-(r / Rw) ** 2)
    return z - z[QS].mean()


def test_derivada_lagrange_exacta_en_parabolas():
    z = np.array([290.0, 110.0, 0.0])
    F = 3.0 + 2.0 * z - 0.01 * z ** 2
    assert np.allclose(lp.derivada_z(F, z), 2.0 - 0.02 * z)


def test_divergencia_cero_con_la_depresion_correcta():
    zt = depresion(6000)
    B = observar(zt)
    dentro = r < 12000
    bien = lp.divergencia(*B, Z_REL, zt, DX, DX)
    mal = lp.divergencia(*B, Z_REL, 0 * zt, DX, DX)
    for k in range(3):
        assert np.sqrt(np.mean(bien[k][dentro] ** 2)) < 0.1 * np.sqrt(np.mean(mal[k][dentro] ** 2))


def test_recupera_depresion_sin_ruido():
    for Rw in (5000, 6000, 7000):
        zt = depresion(Rw)
        res = lp.ajustar(*observar(zt), Z_REL, DX, DX, K=3, mascara_qs=QS)
        um = r < 0.5 * Rw
        verdad = -zt[um].mean()
        assert abs(res['Z_W'][um].mean() - verdad) < 0.12 * verdad, (Rw, res['Z_W'][um].mean(), verdad)
        assert res['chi2'] < res['chi2_0']


def test_sin_depresion_da_cero():
    res = lp.ajustar(*observar(0 * r), Z_REL, DX, DX, K=3, mascara_qs=QS)
    assert np.abs(res['Z_W'][r < 8000]).max() < 30


if __name__ == '__main__':
    pruebas = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for nombre, f in pruebas:
        f()
        print('ok ', nombre)
    print(f'{len(pruebas)} pruebas pasaron')
