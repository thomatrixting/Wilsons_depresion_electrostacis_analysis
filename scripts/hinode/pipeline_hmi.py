"""Paso 1 (cont.): los barridos Hinode por 02 → 03 → ajuste de perfiles, igual que el resto.

    python scripts/hinode/pipeline_hmi.py [ids...]

Escribe data/interim/<id>/, data/processed/<id>/ y resultados/hinode/series/ajuste_<id>.csv.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402

from src import analysis, cleaning, config, perfiles  # noqa: E402

warnings.filterwarnings('ignore')

if __name__ == '__main__':
    ids = sys.argv[1:] or [s['id'] for s in config.HINODE_SPOTS]
    out = ROOT / 'resultados' / 'hinode' / 'series'
    out.mkdir(parents=True, exist_ok=True)
    for i in ids:
        s = config.spot(i)
        cleaning.clean_spot(s)
        analysis.analyse_spot(s)
        serie = perfiles.ajustar_serie(i, cada=1, verbose=True)
        serie.to_csv(out / f'ajuste_{i}.csv', index=False)
        print(i, len(serie), 'frames ajustados')
        print(serie[['sello', 'B0', 'R', 'L_inc', 'L_div']].to_string())
