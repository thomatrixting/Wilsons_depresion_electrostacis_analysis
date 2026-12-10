# Inversiones MODEST (no se suben a GitHub)

`analisis/ajuste_autosimilar.py` espera una carpeta por barrido, con estos nombres:

```
data/hinode_modest/
├── H11692_0411/      inverted_atmos.fits, continuum.fits, hinode4d.20130314_1201-1236.4d.fits
├── H11692_0412/      inverted_atmos.fits, continuum.fits, hinode4d.20130314_2100-2135.4d.fits
├── H11309_0215/      inverted_atmos.fits, continuum.fits, hinode4d.20111007_0231-0318.4d.fits
├── H20110506_0139/   inverted_atmos.fits, continuum.fits, hinode4d.20110506_0300-0346.4d.fits
└── H20110506_0140/   inverted_atmos.fits, continuum.fits, hinode4d.20110506_0901-0944.4d.fits
```

`continuum.fits` puede faltar: entonces el continuo sale de `inverted_obs.1.fits`
(Stokes I, primeros 5 puntos espectrales, normalizado al Sol tranquilo).
`inverted_profs`, `inverted_lam` y `masks_strongB_islands.sav` no se usan en el ajuste.

## Cómo reconocer cada archivo

Los archivos llegan con nombres repetidos (`inverted_atmos.fits`, `inverted_obs.1 3.fits`…).
`python analisis/identificar_archivos.py <carpeta>` lo resuelve solo; la regla es:

| Barrido | Fecha (UT) | Forma (filas × columnas) | `OBINP` de `inverted_atmos` | θ |
|---|---|---|---|---|
| 0411 | 2013-03-14 12:01–12:36 | 166 × 263 | `hinode4d.20130314_1201-1236` | 22.75° |
| 0412 | 2013-03-14 21:00–21:35 | 165 × 224 | `hinode4d.20130314_2100-2135` | 19.77° |
| 0215 | 2011-10-07 02:31–03:18 | 157 × 164 | `hinode4d.20111007_0231-0318` | 21.99° |
| 0139 | 2011-05-06 03:00–03:46 | 208 × 686 | `hinode4d.20110506_0300-0346` | 23.07° |
| 0140 | 2011-05-06 09:01–09:44 | 214 × 685 | `hinode4d.20110506_0901-0944` | 23.93° |

`resultados/identificacion_archivos.csv` tiene la tabla de los archivos recibidos el
2026-12-09, con las copias repetidas marcadas (`repetido_de`: mismo contenido).

## Contenido de `descarga_gwdg` (los tres zips de Drive, revisados el 2026-12-10)

Solo trae los cinco barridos de arriba (carpetas 139, 140, 215, 411, 412). Por barrido:
`inverted_atmos.fits`, `continuum.fits`, `inverted_obs.1.fits`, `inverted_lam.1.fits`,
`inverted_profs.1.fits` (hasta 1.2 GB), `hinode4d.*.4d.fits`, `thumbnails/*.png` y, en 215
y 411, `masks_strongB_islands.sav`. Los `inverted_atmos` y `continuum` son idénticos (md5)
a los usados aquí; el `continuum.fits` de 140 se agregó con esa descarga (antes el continuo
de 0140 salía de `inverted_obs.1.fits`; B0, R y L cambiaron menos del 1.5 %).
