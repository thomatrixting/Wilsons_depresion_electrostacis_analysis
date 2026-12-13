"""Paso 1 de la integración Hinode: baja HMI (recortes + SHARP) de cada barrido MODEST.

Mismas funciones que el notebook 01, así que el resultado queda en
`data/raw/<raw_id>/{continuum,magnetogram,dopplergram,sharp}/` y 02/03 lo leen sin cambios.
La ventana de cada mancha está en `config.HINODE_SPOTS` (barrido ± HINODE_MARGEN_MIN).

    python scripts/hinode/descargar_hmi.py            # las tres
    python scripts/hinode/descargar_hmi.py H11309_0215
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config, download  # noqa: E402


def descargar(s):
    raw = config.RAW_DIR / s['raw_id']
    print(f"\n=== {s['id']}  {s['t_start']} → {s['t_end']}  HARP {s['harpnum']}", flush=True)
    bl, tr, _, _ = download.locate_ar_window(s['noaa'], s['t_start'][:10], n_days=1)
    estado = []
    for series in config.series_for(s['noaa']):
        meta = download.SERIES_META[series]
        r = download.download_cutouts(bl, tr, raw / meta['label'], s['t_start'], s['t_end'],
                                      config.NOTIFY_EMAIL, series)
        estado.append(dict(id=s['id'], producto=series, **{k: v for k, v in r.items() if k != 'failed_urls'}))
    r = download.download_sharp(s['harpnum'], s['t_start'], s['t_end'], raw / 'sharp',
                                config.NOTIFY_EMAIL, series=config.SHARP_SERIES,
                                segments=config.SHARP_SEGMENTS)
    estado.append(dict(id=s['id'], producto=config.SHARP_SERIES, **r))
    return estado


if __name__ == '__main__':
    ids = sys.argv[1:] or [s['id'] for s in config.HINODE_SPOTS]
    filas = []
    for i in ids:
        filas += descargar(config.spot(i))
    tabla = pd.DataFrame(filas)
    print(tabla.to_string())
    tabla.to_csv(config.RAW_DIR / 'hinode' / 'descarga_hmi_estado.csv', index=False)
