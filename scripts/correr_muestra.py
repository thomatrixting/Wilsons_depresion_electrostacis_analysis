"""Corre la parte de SDO/HMI de punta a punta con la muestra de data_sample/.

La muestra son 10 frames (12 min de cadencia) de la mancha C12526 (NOAA 12526, HARP 6454)
tomados del centro de su ventana de 48 h, cuando está más cerca del centro del disco.
Con eso se puede repetir sin descargar nada lo que hacen los notebooks 02 → 03 → 04:

1. limpieza de los frames (02): Ic/Iqs, velocidad corregida, SHARP a la malla CEA;
2. detección de la mancha y máscaras de umbra/penumbra (03);
3. ajuste del modelo autosimilar en cada frame: B0, R, L (04);
4. Z_W de nivel 2 (Maltby + Modelo S) con presión sola y con curvatura n = -1 (04).

Uso:
    python scripts/correr_muestra.py

Todo se escribe dentro de data_sample/ (interim/, processed/ y salida/); no toca data/ ni
resultados/. Al final compara con la fila de C12526 de resultados/modelo_zw_nivel2.csv,
que se calculó con los 217 frames de la ventana completa.
"""
from __future__ import annotations

import os
import pathlib
import sys
import warnings

# Tiene que ir antes de importar src: config decide las rutas al importarse.
os.environ['WILSON_MUESTRA'] = '1'

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
warnings.filterwarnings('ignore')

import matplotlib  # noqa: E402

matplotlib.use('Agg')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import analysis, cleaning, config  # noqa: E402
from src import atmosferas as at  # noqa: E402
from src import figuras_simulacion as fs  # noqa: E402
from src import modelo_wilson as mw  # noqa: E402
from src import perfiles as pf  # noqa: E402

SALIDA = config.DATA_DIR / 'salida'


def main():
    assert config.MUESTRA and config.DATA_DIR.name == 'data_sample'
    (s,) = config.all_spots()
    sid = s['id']
    print(f'Muestra: {sid}, datos en {config.DATA_DIR.relative_to(RAIZ)}/')

    print('\n[1/4] Limpieza (02)')
    cleaning.clean_spot(s)

    print('\n[2/4] Detección y máscaras (03)')
    analysis.analyse_spot(s)
    analysis.summarise()

    print('\n[3/4] Ajuste autosimilar por frame (04)')
    df = pf.ajustar_serie(sid)
    if df.empty:
        raise SystemExit('ningún frame se pudo ajustar')
    print(df[['sello', 'B0', 'R', 'L_inc', 'L_div']].round(3).to_string(index=False))

    print('\n[4/4] Depresión de Wilson, nivel 2 (Maltby + Modelo S)')
    kw = dict(conversor=at.Z_W_maltby)
    zp = np.array([mw.Z_W(b, **kw) for b in df.B0])
    z1 = np.array([mw.Z_W(b, r, l, -1, **kw) for b, r, l in zip(df.B0, df.R, df.L_inc)])
    m = df.median(numeric_only=True)
    res = pd.DataFrame([{
        'id': sid, 'n_frames': len(df),
        'B0': m['B0'], 'B0_std': df.B0.std(), 'R': m['R'], 'L_inc': m['L_inc'],
        'R_sobre_L': m['R'] / m['L_inc'],
        'Z_presion': np.median(zp), 'Z_presion_std': zp.std(ddof=1),
        'Z[n=-1]': np.median(z1), 'Z[n=-1]_std': z1.std(ddof=1),
    }])

    SALIDA.mkdir(parents=True, exist_ok=True)
    df.to_csv(SALIDA / f'ajuste_{sid}.csv', index=False)
    res.to_csv(SALIDA / 'resumen.csv', index=False)
    fig, _ = fs.figura_mancha(sid, df)
    fig.savefig(SALIDA / f'perfiles_{sid}.png', dpi=130)

    ref = pd.read_csv(RAIZ / 'resultados' / 'modelo_zw_nivel2.csv').set_index('id')
    comp = pd.DataFrame({'muestra (10 frames)': res.set_index('id').loc[sid],
                         'ventana completa': ref.loc[sid]}).loc[
        ['B0', 'R_sobre_L', 'Z_presion', 'Z_presion_std', 'Z[n=-1]', 'Z[n=-1]_std']]
    print(comp.round(2).to_string())
    print(f'\nSalida en {SALIDA.relative_to(RAIZ)}/')


if __name__ == '__main__':
    main()
