"""Pruebas de src/zrel.py (de τ a altura geométrica). Correr con:

    python tests_simulacion/test_zrel.py
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import atmosferas as at
from src import zrel


def _maltby(tab):
    lt = np.log10(tab[:, 1])
    o = np.argsort(lt)
    e = zrel.estratificar(None, T_perfil=tab[o, 2], logtau_perfil=lt[o])
    i0 = int(np.argmin(np.abs(e['logtau'])))
    return lt[o], tab[o], e, i0


def test_saha_limites():
    # Muy caliente y poco denso: H casi todo ionizado → P_e ≈ P_g/2.
    pe, phi, _ = zrel.presion_electrones(20000.0, 1e2)
    assert 0.45 < pe / 1e2 < 0.5
    # Fotosfera: P_e/P_g ~ 1e-4 (Gray: ~ 10-60 dyn/cm² a 6000 K, 1e5 dyn/cm²).
    pe, _, _ = zrel.presion_electrones(6000.0, 1e5)
    assert 5 < pe < 100


def test_sol_tranquilo_maltby():
    lt, tab, e, i0 = _maltby(at.SOL_TRANQUILO)
    assert abs(e['Pg'][i0] / tab[np.argmin(np.abs(lt)), 3] - 1) < 0.03
    for x in (-1.3, -0.8, -0.5):
        assert abs(np.interp(x, e['logtau'], e['z']) - np.interp(x, lt, tab[:, 0])) < 8


def test_umbra_maltby_con_H2():
    lt, tab, e, i0 = _maltby(at.UMBRA_M)
    assert abs(e['Pg'][i0] / tab[np.argmin(np.abs(lt)), 3] - 1) < 0.03
    assert abs(e['rho'][i0] / tab[np.argmin(np.abs(lt)), 4] - 1) < 0.03
    for x in (-1.3, -0.8, -0.5):
        assert abs(np.interp(x, e['logtau'], e['z']) - np.interp(x, lt, tab[:, 0])) < 12


def test_nodos_vectorizado():
    # Dos columnas (QS y umbra) a la vez: mismo resultado que de a una, y la umbra más comprimida.
    Tn = np.array([[4850.0, 3600.0], [5420.0, 3900.0], [6450.0, 4300.0]])
    z = zrel.z_rel_nodos(Tn)
    assert z.shape == (3, 2) and np.allclose(z[2], 0)
    for j in range(2):
        assert np.allclose(zrel.z_rel_nodos(Tn[:, j]), z[:, j], atol=1e-6)
    assert 260 < z[0, 0] < 320 and 90 < z[1, 0] < 125      # QS: log τ = −2 y −0.8
    assert z[0, 1] < z[0, 0] and z[1, 1] < z[1, 0]


if __name__ == '__main__':
    pruebas = [(k, v) for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for nombre, f in pruebas:
        f()
        print('ok ', nombre)
    print(f'{len(pruebas)} pruebas pasaron')
