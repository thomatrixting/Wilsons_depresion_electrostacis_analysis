"""Identifica cada archivo MODEST/Hinode que llega con nombre repetido.

Los nombres se repiten (inverted_atmos.fits, inverted_obs.1 3.fits, ...). Este script
lee la cabecera y la forma de cada FITS y dice a qué barrido pertenece:

* `inverted_atmos.fits` trae en la extensión INPUTFILE la línea OBINP con el cubo de
  nivel 1 invertido (fecha y hora del barrido) y THETA.
* `hinode4d.*.4d.fits` trae la fecha en el nombre y XCEN/YCEN en la cabecera.
* El resto (continuum, inverted_obs, inverted_lam, inverted_profs, masks_*.sav) se
  reconoce por la forma espacial (filas × columnas) del arreglo.

Uso:
    python analisis/identificar_archivos.py RUTA [RUTA ...]
(directorios o archivos). Imprime una tabla y, con --csv, la escribe.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re

import pandas as pd
from astropy.io import fits

#: forma espacial (filas, columnas) → barrido
FORMAS = {
    (165, 224): 'H11692_0412 (2013-03-14 21:00-21:35)',
    (166, 263): 'H11692_0411 (2013-03-14 12:01-12:36)',
    (157, 164): 'H11309_0215 (2011-10-07 02:31-03:18)',
    (208, 686): 'H20110506_0139 (2011-05-06 03:00-03:46)',
    (214, 685): 'H20110506_0140 (2011-05-06 09:01-09:44)',
}


def huella(f, n=1 << 20):
    """md5 del primer MiB y el tamaño: alcanza para detectar copias repetidas."""
    with open(f, 'rb') as fh:
        return hashlib.md5(fh.read(n)).hexdigest()[:10] + f'-{f.stat().st_size}'


def identificar(f):
    f = pathlib.Path(f)
    fila = dict(archivo=str(f), tipo='', forma='', barrido='', obinp='', theta='')
    if f.suffix == '.sav':
        from scipy.io import readsav
        d = readsav(str(f))
        k = next(iter(d))
        sh = d[k].shape[-2:]
        fila.update(tipo='masks_strongB_islands', forma='×'.join(map(str, sh)), barrido=FORMAS.get(tuple(sh), '?'))
        return fila
    with fits.open(f, memmap=True) as h:
        sh = h[0].shape
        nombre = f.name
        for t in ('inverted_atmos', 'inverted_obs', 'inverted_lam', 'inverted_profs', 'continuum', 'hinode4d'):
            if t in nombre:
                fila['tipo'] = t
        if fila['tipo'] == 'inverted_atmos':
            esp = sh[1:]
            for r in h[1].data:
                s = str(r[0])
                if 'OBINP' in s:
                    fila['obinp'] = re.search(r"'(hinode4d[^']*)'", s).group(1)
                if 'THETA' in s:
                    fila['theta'] = s.split()[1]
        else:
            esp = sh[:2]
        fila['forma'] = '×'.join(map(str, esp))
        fila['barrido'] = FORMAS.get(tuple(esp), '?')
    fila['huella'] = huella(f)
    return fila


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rutas', nargs='+')
    ap.add_argument('--csv')
    a = ap.parse_args()
    archivos = []
    for r in map(pathlib.Path, a.rutas):
        archivos += sorted(p for p in r.rglob('*') if p.suffix in ('.fits', '.sav')) if r.is_dir() else [r]
    tab = pd.DataFrame([identificar(f) for f in archivos])
    tab['repetido_de'] = ''
    if 'huella' in tab:
        primero = {}
        for i, hu in tab.huella.items():
            if isinstance(hu, str) and hu in primero:
                tab.loc[i, 'repetido_de'] = pathlib.Path(tab.archivo[primero[hu]]).name
            primero.setdefault(hu, i)
    pd.set_option('display.width', 250, 'display.max_colwidth', 60)
    print(tab.drop(columns=['huella'], errors='ignore').to_string(index=False))
    if a.csv:
        tab.to_csv(a.csv, index=False)


if __name__ == '__main__':
    main()
