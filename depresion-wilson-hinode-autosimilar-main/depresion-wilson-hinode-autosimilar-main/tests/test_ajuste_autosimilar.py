"""Pruebas de las piezas de analisis/ajuste_autosimilar.py que no necesitan datos."""
import importlib.util
import pathlib

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('aa', RAIZ / 'analisis' / 'ajuste_autosimilar.py')
aa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aa)


def mancha_sintetica(ny=120, nx=120, ic=60.0, jc=60.0, r_u=12, r_p=30, puente=False):
    jj, ii = np.mgrid[0:ny, 0:nx]
    r = np.hypot((ii - ic) * aa.XS, (jj - jc) * aa.YS) / aa.XS
    c = np.where(r < r_u, 0.2, np.where(r < r_p, 0.75, 1.0))
    if puente:                                       # puente de luz de 5 px que cruza la umbra
        c[(np.abs(jj - jc) < 2.5) & (r < r_u)] = 0.9
    return c


def test_recta():
    x = np.array([0.0, 85.0, 210.0])
    m, em = aa.recta(x, 4000 + 0.5 * x, np.full(3, 100.0))
    assert abs(m - 0.5) < 1e-12
    assert abs(em - 100 / np.sqrt(np.sum((x - x.mean()) ** 2))) < 1e-12


def test_puente_de_luz_no_parte_la_umbra():
    c = mancha_sintetica(puente=True)
    _, sin_cierre = aa.nucleos(c, cierre_px=0)
    _, con_cierre = aa.nucleos(c)
    assert len(sin_cierre) == 2 and len(con_cierre) == 1


def test_evaluar_campo_borde():
    c = mancha_sintetica()
    ic, jc = aa.centro_px(c)
    ev = aa.evaluar_campo(c, ic, jc)
    assert ev['n_nucleos'] == 1 and ev['frac_disco_fuera'] < 1e-3
    assert aa.veredicto(ev)[0] == 'usable'
    # la misma mancha con el borde oeste a 0.7 radios de penumbra: ~10 % del disco fuera
    corte = int(round(60 + 0.7 * 30))
    c2 = c[:, :corte]
    ev2 = aa.evaluar_campo(c2, *aa.centro_px(c2))
    assert 0.05 < ev2['frac_disco_fuera'] < 0.15
    assert aa.veredicto(ev2)[0] == 'usable con reservas'


def test_lado_centro():
    c = mancha_sintetica()
    ny, nx = c.shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    al = np.arctan2((jj - 60) * aa.YS, (ii - 60) * aa.XS)
    a0 = np.radians(-130.0)
    gamma = np.degrees(np.arccos(0.4 + 0.15 * np.cos(al - a0)))
    a, amp = aa.lado_centro(c, gamma, np.full_like(c, 1500.0), 60, 60)
    assert abs(a + 130.0) < 1.0 and abs(amp - 0.15) < 0.01


def test_angulo_campo():
    theta = 23.0
    psi = np.radians(45.0)
    Xc, Yc = aa._desde_r_y_angulo(theta, psi)
    offs = [(90.0, 10.0), (-80.0, -15.0)]
    med = [np.degrees(np.arctan2(-(Yc + dy), -(Xc + dx))) for dx, dy in offs]
    p, rms = aa.angulo_campo(theta, offs, med)
    assert abs(np.degrees(p) - 45.0) < 0.3 and rms < 0.3


def test_convencion_radial():
    ny = nx = 61
    jj, ii = np.mgrid[0:ny, 0:nx]
    alfa = np.degrees(np.arctan2((jj - 30) * aa.YS, (ii - 30) * aa.XS))
    phi = ((alfa + 90) % 180) - 90
    mejor = aa.convencion(np.full((ny, nx), 1500.0), np.full((ny, nx), 120.0), phi,
                          np.full((ny, nx), 0.7), 30, 30)[0]
    assert mejor[1:] == (1, 0.0) and mejor[0] > 0.99
