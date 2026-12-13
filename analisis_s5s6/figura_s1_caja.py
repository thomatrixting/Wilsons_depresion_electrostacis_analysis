"""Figura de S1: la caja delgada del eje hacia afuera y las fuerzas del tensor de Maxwell en sus caras.

    python analisis_s5s6/figura_s1_caja.py      → docs/figuras/s1_caja.png

Las líneas de campo son las del modelo autosimilar (src/autosimilar.lineas_de_campo) con R/L = 2 y
caída lineal (n = -1), la que da C > 0.
"""
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from src import autosimilar as au  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

tinta, tinta2 = '#191919', '#666666'
azul, naranja, aqua, amarillo = '#257de0', '#f47230', '#00b894', '#f2a600'
R, L, n = 2.0, 1.0, -1
z = np.linspace(-0.9, 0.6, 200)

fig, ax = plt.subplots(figsize=(8.5, 4.8))
for r0 in np.linspace(-1.8, 1.8, 13):
    rr = au.lineas_de_campo(abs(r0), z, 1.0, R, L, n) * np.sign(r0) if r0 else 0 * z
    ax.plot(rr, z, color=azul, lw=1.3, alpha=0.8)
ax.axvline(0, color=tinta2, lw=0.8, ls=':')
ax.text(0.03, 0.62, 'eje', color=tinta2, fontsize=9)
z0, h, x1 = -0.15, 0.12, 3.6
ax.add_patch(Rectangle((0, z0 - h / 2), x1, h, fill=False, ec=tinta, lw=1.6))
kw = dict(arrowstyle='-|>', mutation_scale=14, lw=2)
ax.add_patch(FancyArrowPatch((-0.55, z0), (0, z0), color=naranja, **kw))
ax.text(-1.55, z0 + 0.09, 'p_eje + B²/2μ₀', color=tinta, fontsize=10)
ax.add_patch(FancyArrowPatch((x1 + 0.55, z0), (x1, z0), color=naranja, **kw))
ax.text(x1 + 0.08, z0 + 0.09, 'p_ext', color=tinta, fontsize=10)
for xa in (1.0, 1.8):
    ax.add_patch(FancyArrowPatch((xa, z0 + h / 2), (xa + 0.35, z0 + h / 2 + 0.12), color=aqua, **kw))
    ax.add_patch(FancyArrowPatch((xa, z0 - h / 2), (xa - 0.25, z0 - h / 2 - 0.12), color=aqua, **kw))
ax.text(2.25, z0 + 0.2, 'tapa de arriba: T_rz = B_r B_z/μ₀', color=tinta, fontsize=9)
ax.text(2.25, z0 - 0.27, 'tapa de abajo: −T_rz', color=tinta, fontsize=9)
ax.text(0.3, -0.85, 'Diferencia entre las tapas  →  C = (1/μ₀) ∫ B_z ∂B_r/∂z dr', color=tinta, fontsize=10)
ax.set_xlim(-2.2, 5.3); ax.set_ylim(-0.95, 0.75)
ax.set_xlabel('r / R'); ax.set_ylabel('z / L')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.set_title('S1 · Balance de momento en una caja delgada del eje hacia afuera', color=tinta, fontsize=11)
fig.tight_layout()
(RAIZ / 'docs' / 'figuras').mkdir(parents=True, exist_ok=True)
fig.savefig(RAIZ / 'docs' / 'figuras' / 's1_caja.png', dpi=150)
