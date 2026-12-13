"""Sensibilidad del ajuste directo con Hinode a las decisiones sin HMI.

Repite `hinode_directo.procesar` (marco local) cambiando la limpieza de píxeles ruidosos y
la posición supuesta de la mancha (dirección de XCEN/YCEN girada ±30°). Escribe
resultados/s5s6/hinode_directo_sensibilidad.csv.

Uso: python analisis_s5s6/hinode_directo_sensibilidad.py --datos data/hinode_modest
"""
import argparse
import importlib.util
import pathlib

import numpy as np
import pandas as pd

AQUI = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hd', AQUI / 'hinode_directo.py')
hd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datos', default=str(hd.RAIZ / 'data' / 'hinode_modest'))
    datos = pathlib.Path(ap.parse_args().datos)
    filas = []
    limpiar0, barridos0 = hd.limpiar, dict(hd.BARRIDOS)
    casos = [('base', None, 0), ('limpieza estricta (10°, 300 G)', (10, 300), 0),
             ('limpieza laxa (40°, 1000 G)', (40, 1000), 0),
             ('posición girada +30°', None, 30), ('posición girada −30°', None, -30)]
    for spot in ('H11692_0412', 'H11692_0411'):
        d = datos / spot
        if not (d / 'inverted_atmos.fits').exists():
            continue
        for nombre, lim, ang in casos:
            hd.limpiar = limpiar0 if lim is None else (lambda h, l=lim: limpiar0(h, dgamma=l[0], dB=l[1]))
            hd.BARRIDOS = dict(barridos0)
            b = barridos0['H11692_0412']
            a = np.radians(ang)
            hd.BARRIDOS['H11692_0412'] = (b[0], b[1], b[2] * np.cos(a) - b[3] * np.sin(a),
                                          b[2] * np.sin(a) + b[3] * np.cos(a), b[4], b[5])
            t = hd.procesar(spot, d)
            t = t[t.variante == 'local'][['id', 'nodo', 'B0', 'R', 'L_inc']]
            t.insert(1, 'caso', nombre)
            filas.append(t)
    hd.limpiar, hd.BARRIDOS = limpiar0, barridos0
    out = pd.concat(filas, ignore_index=True)
    out.to_csv(hd.SALIDA / 'hinode_directo_sensibilidad.csv', index=False)
    print(out.round(2).to_string())
    print(out.groupby(['id', 'nodo'])[['B0', 'R', 'L_inc']].agg(['min', 'max']).round(2).to_string())


if __name__ == '__main__':
    main()
