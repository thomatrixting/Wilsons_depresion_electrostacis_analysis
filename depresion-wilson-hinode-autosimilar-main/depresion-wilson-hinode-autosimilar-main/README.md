# Depresión de Wilson con Hinode: ajuste del modelo autosimilar

Este repositorio ajusta el modelo autosimilar de Schlüter–Temesváry a manchas solares
observadas con Hinode/SP. Usa las inversiones MODEST (SPINOR-2D) y calcula la depresión
de Wilson $Z_W$ que el modelo predice. Es el complemento con Hinode del proyecto principal
[Electrodinamica-Depresion-de-Wilson](https://github.com/dmorenomo/Electrodinamica-Depresion-de-Wilson),
que hace lo mismo con HMI. De allí vienen el modelo, la conversión de presión a altura y
el método de ajuste (`src/`).

## Datos y qué mancha se usa

Llegaron cinco barridos. Cada archivo se identificó por su cabecera (`OBINP`, θ) y por la
forma del arreglo (`analisis/identificar_archivos.py`, tabla en `data/hinode_modest/LEEME.md`).

| Barrido | Fecha (UT) | Mancha | Veredicto | Motivo |
|---|---|---|---|---|
| 0411 | 2013-03-14 12:01 | NOAA 11692 | usable | completa, un núcleo |
| 0412 | 2013-03-14 21:00 | NOAA 11692 | usable | completa, un núcleo |
| 0215 | 2011-10-07 02:31 | NOAA 11309 | usable | completa; el puente de luz no parte la umbra |
| 0139 | 2011-05-06 03:00 | oeste (NOAA 11203) | usable con reservas | borde oeste a 10.3″ del centro: 10 % del disco de la penumbra queda fuera |
| 0140 | 2011-05-06 09:01 | oeste (NOAA 11203) | usable con reservas | borde oeste a 12.3″: 5 % fuera |
| 0139 y 0140 | 2011-05-06 | este (NOAA sin confirmar) | **no usable** | 4 núcleos de umbra con puentes de luz anchos: no es un tubo único y redondo |

Los barridos del 2011-05-06 cubren 204″ × 67″ y traen dos manchas
(`docs/figuras/campo_0139.png`, `campo_0140.png`). La del este está completa dentro del
campo, pero es compleja y el modelo autosimilar no la describe. La del oeste (11203) es
redonda, de una sola umbra, y queda cortada por el borde oeste. El ajuste usa promedios
en anillos y tolera ese corte: si se recorta 0412 de la misma forma, $B_0$, $R$ y $L$
cambian menos del 1 % (fila `H11692_0412_recortada` en `resultados/ajustes.csv`). Antes
se había descartado 11203 porque no hay Sol tranquilo al oeste para medir $Z_W$ en forma
directa. Para el modelo autosimilar esa referencia no hace falta.

## Resultados (marco local, nodo $\log\tau=-0.8$)

| Mancha | $B_0$ [G] | $R$ [Mm] | $L$ [Mm] | $Z_W$ presión [km] | $Z_W$ con curvatura $n=-1$ [km] | HMI: $Z_W$ presión / $n=-1$ |
|---|---|---|---|---|---|---|
| 11692 (0411) | 2684 ± 31 | 9.82 | 4.14 ± 0.18 | 373 | 473 | 382 / 470 |
| 11692 (0412) | 2607 ± 42 | 9.94 | 4.07 ± 0.26 | 364 | 466 | 412 / 504 |
| 11309 (0215) | 2629 ± 33 | 6.50 | 3.49 ± 0.11 | 366 | 429 | 338 / 401 |
| 11203 (0139) | 2570 ± 37 | 6.75 | 3.46 ± 0.09 | 359 | 426 | — |
| 11203 (0140) | 2584 ± 31 | 6.66 | 3.33 ± 0.06 | 361 | 431 | — |

- **11203 es una mancha nueva para el proyecto, y sus dos barridos, tomados con 6 h de
  diferencia, dan lo mismo:** $B_0$, $R$ y $L$ coinciden en un 1–5 % y $Z_W$ dentro de 6 km.
- **Hinode reproduce a HMI** en 11692 y 11309: $Z_W$ con curvatura dentro de 3–38 km.
- **La curvatura suma 60–100 km** a la presión sola (C/P_mag = 0.4–0.75 con $n=-1$).
  Aun así, $Z_W$ queda por debajo del $z_{div}$ de Löptien et al. (2020) para el
  mismo $B_{av}$ (185–200 km), igual que con HMI.
- **$L$ casi no cambia con la altura.** Entre los nodos, $L' = dL/dz$ vale entre −0.2 y 1.0
  (±0.6–1.4) en las cinco manchas. El valor de Löptien (−4.09) queda excluido a 3–7 σ.
- Sin proyección al marco local (variante "cielo"), $B_0$ baja un 7–14 % y $L$ un 20–29 %.
  Por eso la proyección es necesaria a θ ≈ 20–24°.

Tablas completas en `resultados/`, figuras en `docs/figuras/`. El método está en
[docs/teoria_y_procedimiento.md](docs/teoria_y_procedimiento.md).

## Cómo correrlo

```bash
pip install -r requirements.txt
# copiar los FITS en data/hinode_modest/<barrido>/ (ver data/hinode_modest/LEEME.md)
python analisis/identificar_archivos.py <carpeta con los FITS recibidos>
python analisis/ajuste_autosimilar.py
python -m pytest -q tests
```

Los FITS no se suben a git: pesan entre 0.2 MB y 1.2 GB cada uno. Vienen de la carpeta
`descarga_gwdg` (tres zips en Google Drive); solo hacen falta `inverted_atmos.fits`,
`continuum.fits` y `hinode4d.*.4d.fits` de cada barrido.

## Estructura

| Ruta | Contenido |
|---|---|
| `analisis/identificar_archivos.py` | A qué barrido pertenece cada FITS, y cuáles son copias repetidas |
| `analisis/ajuste_autosimilar.py` | Evaluación de cada mancha, posición en el disco, marco local, ajuste, $Z_W$, $L'$, figuras |
| `src/autosimilar.py` | Modelo autosimilar e integral de curvatura |
| `src/perfiles.py`, `src/extrapolacion.py` | Perfiles radiales y ajuste de $B_0$, $R$ y $L$ |
| `src/modelo_wilson.py`, `src/atmosferas.py` | De presión a $Z_W$ (nivel 1 isotermo, nivel 2 Maltby + Modelo S) |
| `src/zrel.py` | Altura de cada nodo sobre τ = 1 (equilibrio hidrostático) |
| `src/hinode.py` | Marco local, remapeo al plano tangente y máscaras |
| `resultados/` | `evaluacion_manchas.csv`, `ajustes.csv`, `depresion_wilson.csv`, `variacion_L_con_altura.csv`, `comparacion_hmi_loptien.csv`, `identificacion_archivos.csv` |
| `tests/` | Pruebas sin datos (manchas sintéticas) |
