"""Pruebas de las piezas de analisis_s5s6/hinode_directo.py que no necesitan datos."""
import importlib.util
import pathlib

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hd', RAIZ / 'analisis_s5s6' / 'hinode_directo.py')
hd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hd)


def test_recta():
    x = np.array([0.0, 85.0, 210.0])
    m, em = hd.recta(x, 4000 + 0.5 * x, np.full(3, 100.0))
    assert abs(m - 0.5) < 1e-12
    assert abs(em - 100 / np.sqrt(np.sum((x - x.mean()) ** 2))) < 1e-12


def test_limpiar_descarta_atipicos():
    rng = np.random.default_rng(0)
    h = dict(B=np.full((3, 40, 40), 2500.0) + rng.normal(0, 20, (3, 40, 40)),
             gamma=np.full((3, 40, 40), 160.0), phi=np.zeros((3, 40, 40)), T=np.full((3, 40, 40), 4000.0))
    h['gamma'][0, 20, 20] = 95.0
    h['B'][2, 10, 10] = 500.0
    out = hd.limpiar(h)
    assert np.isnan(out['B'][0, 20, 20]) and np.isnan(out['B'][2, 10, 10])
    assert out['frac_descartada'][1] == 0.0


def test_convencion_radial():
    ny = nx = 61
    jj, ii = np.mgrid[0:ny, 0:nx]
    alfa = np.degrees(np.arctan2(jj - 30, ii - 30))
    phi = ((alfa + 90) % 180) - 90                    # campo radial, con la ambigüedad de 180°
    cont = np.full((ny, nx), 0.7)
    B = np.full((ny, nx), 1500.0)
    mejor = hd.convencion(B, np.full((ny, nx), 120.0), phi, cont, 30, 30, 1.0, 1.0)[0]
    assert mejor[1:] == (1, 0.0) and mejor[0] > 0.99


if __name__ == '__main__':
    for f in (test_recta, test_limpiar_descarta_atipicos, test_convencion_radial):
        f()
    print('ok')
