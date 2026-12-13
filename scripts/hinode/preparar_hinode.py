"""Paso 2: cada barrido MODEST → marco local, ambigüedad resuelta, z_rel y malla en km.

Escribe data/processed/hinode/<id>.npz y una figura de control en docs/figuras/hinode_prep_<id>.png.

    python scripts/hinode/preparar_hinode.py [ids...]
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config, hinode  # noqa: E402

warnings.filterwarnings('ignore')
SALIDA = config.PROCESSED_DIR / 'hinode'


def figura(s, p):
    ext = [p['x_km'][0] / 1e3, p['x_km'][-1] / 1e3, p['y_km'][0] / 1e3, p['y_km'][-1] / 1e3]
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    paneles = [(p['cont'], 'continuo + máscaras', 'gray', 0.2, 1.2),
               (p['Bz'][1], 'Bz Hinode log τ = −0.8 [G]', 'RdBu_r', -3000, 3000),
               (p['Bz_sharp'], 'Bz SHARP [G]', 'RdBu_r', -3000, 3000),
               (np.hypot(p['Bx'][1], p['By'][1]), '|B_h| Hinode −0.8 [G]', 'magma', 0, 2500),
               (np.degrees(np.arctan2(p['By'][1], p['Bx'][1])), 'azimut local Hinode −0.8', 'twilight', -180, 180),
               (p['z_rel'][0], 'z_rel(log τ = −2) [km]', 'viridis', 150, 330)]
    for a, (img, tit, cm, lo, hi) in zip(ax.ravel(), paneles):
        im = a.imshow(img, origin='lower', cmap=cm, vmin=lo, vmax=hi, extent=ext)
        a.set_title(tit, fontsize=10)
        fig.colorbar(im, ax=a, shrink=0.8)
    for m, col in ((p['umbra'], 'r'), (p['umbra'] | p['penumbra'], 'y'), (p['qs'], 'c')):
        ax[0, 0].contour(p['x_km'] / 1e3, p['y_km'] / 1e3, m.astype(float), [0.5], colors=col, linewidths=0.8)
    fig.suptitle(f"{s['id']}  (Mm; ángulo con SHARP {p['angulo_sharp']:.1f}°)")
    fig.tight_layout()
    fig.savefig(ROOT / 'docs' / 'figuras' / f"hinode_prep_{s['id']}.png", dpi=80)
    plt.close(fig)


if __name__ == '__main__':
    SALIDA.mkdir(parents=True, exist_ok=True)
    ids = sys.argv[1:] or [s['id'] for s in config.HINODE_SPOTS]
    for i in ids:
        s = config.spot(i)
        p = hinode.preparar(s)
        np.savez_compressed(SALIDA / f'{i}.npz', **p)
        figura(s, p)
