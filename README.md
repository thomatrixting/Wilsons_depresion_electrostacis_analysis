# Depresión de Wilson con Hinode y SDO/HMI

Ley de Gauss magnética y tensor de esfuerzos de Maxwell aplicados a manchas solares. Proyecto final de Electrodinámica II (2026-2).

La depresión de Wilson $Z_W$ es cuánto se hunde la superficie visible ($\tau=1$) en la umbra de una mancha. La fuerza de Lorentz es la divergencia del tensor de Maxwell y tiene dos partes, la presión magnética y la tensión de las líneas de campo (la curvatura). El proyecto pregunta cuánto de $Z_W$ viene de cada una. Para responder, medimos con SDO/HMI el radio $R$ de cada mancha y la escala $L$ con la que su campo cae con la altura, usando $\nabla\cdot\mathbf B=0$ en una sola capa. Luego usamos Hinode para validar esas medidas con otro instrumento y para ver cómo cambia el campo entre tres alturas.

## Resumen de resultados

La presión magnética sola, con una atmósfera realista (umbra y Sol tranquilo de Maltby et al. 1986, continuados con el Modelo S), da $Z_W$ = 280–370 km en las 10 ventanas de HMI. Eso reproduce el $z_{press}$ de Löptien et al. (2020) con una diferencia media de −15 km y sin parámetros libres. Pasar de una atmósfera isoterma a la de Maltby suma unos 190 km, porque la umbra fría es más transparente.

La ley de Gauss en una sola capa mide bien la escala vertical del campo: $L\approx R/2$ ($R/L$ = 1.8–2.2). Hinode lo confirma por su cuenta, ya que la divergencia horizontal de sus mapas da la misma $L$ que HMI dentro del 15 %. Ajustando el modelo autosimilar directamente sobre los mapas de Hinode de la mancha 11692, sin usar HMI, salen $B_0$ = 2.6–2.7 kG, $R$ = 9.3–9.9 Mm y $L$ = 3.9–4.1 Mm, a 3–13 % de HMI, y una $Z_W$ que difiere 10–50 km de la de HMI.

La curvatura es del mismo orden que la presión ($|C|\approx0.5\,P_{mag}$), pero su signo depende de cómo cambia $L$ con la altura ($L'$), y una sola capa no mide eso. Según la caída que se suponga, la curvatura suma o resta entre −115 y +90 km, y en el caso favorable explica solo el 11–25 % de la diferencia $z_{div}-z_{press}$ de Löptien. Los tres nodos de Hinode en 11692 dan $L'$ entre −1 y 3, lo que descarta el $L'\approx-4$ que haría falta para llegar al $z_{div}$ de Löptien.

Frente a las 24 observaciones de Hinode de Löptien et al. (2020), el modelo de presión sigue la misma dependencia con el campo que su $z_{div}$, pero queda 290 ± 38 km por debajo, y ese faltante casi no depende del campo. Por eso creemos que la diferencia viene de la penumbra o del método, y no de la curvatura de la umbra. El método de Löptien no se pudo repetir con las inversiones MODEST: el gradiente vertical entre nodos viola $\nabla\cdot\mathbf B=0$ por un factor de 3 a 25 en el centro de la umbra, y los ajustes de $z_{div}$ dan valores de miles de km que cambian con cada elección.

Los detalles, tablas y figuras están en el [borrador del informe](docs/informe_borrador.md).

## Instalación

```bash
conda create -n sun-spots python=3.13
conda activate sun-spots
pip install -r requirements.txt
```

## Correr la parte de SDO/HMI con la muestra

Los datos completos de HMI ocupan decenas de GB y se descargan de JSOC con el notebook 01, así que no están en el repositorio. Para poder correr esa parte sin descargar nada, `data_sample/raw/C12526/` trae 10 frames (17 MB) de la mancha NOAA 12526 (HARP 6454): continuo, magnetograma, dopplergrama y los segmentos SHARP CEA del 30 de marzo de 2016 entre las 08:00 y las 10:12 TAI. Son los frames del centro de su ventana de 48 h, cuando la mancha está más cerca del centro del disco.

```bash
python scripts/correr_muestra.py
```

El script hace lo mismo que los notebooks 02, 03 y 04, pero solo para esta mancha. Primero limpia los frames, luego detecta la mancha y separa umbra y penumbra, después ajusta $B_0$, $R$ y $L$ en cada frame y al final calcula $Z_W$ de nivel 2 con presión sola y con curvatura $n=-1$. Tarda unos segundos y escribe todo en `data_sample/interim/`, `data_sample/processed/` y `data_sample/salida/`, sin tocar `data/` ni `resultados/`. Al terminar imprime la comparación con la ventana completa (217 frames):

| | Muestra (10 frames) | Ventana completa |
|---|---|---|
| $B_0$ [G] | 2559 | 2568 |
| $R/L$ | 2.04 | 2.04 |
| $Z_W$ presión sola [km] | 358 | 359 |
| $Z_W$ con $n=-1$ [km] | 431 | 431 |

El cambio de carpeta lo hace la variable de entorno `WILSON_MUESTRA=1`, que el script activa. Con ella, `src/config.py` apunta `RAW_DIR`, `INTERIM_DIR` y `PROCESSED_DIR` a `data_sample/` y `config.all_spots()` devuelve solo C12526. Los notebooks 02 y 03 también funcionan así (`WILSON_MUESTRA=1 jupyter lab`). El 04 escribe en `resultados/` y `docs/figuras/`, así que conviene no correrlo en modo muestra.

## Pruebas y análisis con Hinode

```bash
python tests/test_s5s6.py && python tests/test_zrel.py && python tests/test_loptien.py && python tests/test_hinode_directo.py
python tests_simulacion/test_simulacion.py

python analisis_s5s6/s5s6_hinode.py           # descomposición de Z_W y L' medido con Hinode
python analisis_s5s6/figura_s1_caja.py
python analisis_s5s6/comparacion_loptien.py   # frente a la tabla 1 de Löptien 2020
python analisis_s5s6/revision_215.py          # necesita data/raw/hinode/descarga_gwdg/215/inverted_profs.1.fits
python analisis_s5s6/hinode_directo.py        # necesita data/hinode_modest/ (ver su LEEME.md)
python analisis_s5s6/hinode_directo_sensibilidad.py
```

Los tres primeros scripts corren con lo que ya está en `resultados/hinode/`. Los últimos necesitan las inversiones MODEST de Hinode, que tampoco se suben al repositorio.

## Documentos

| Archivo | Contenido |
|---|---|
| [`docs/informe_borrador.md`](docs/informe_borrador.md) | Borrador del informe con tablas y figuras |
| [`docs/procedimiento_s5s6.md`](docs/procedimiento_s5s6.md) | Datos disponibles y procedimiento paso a paso |
| [`docs/teoria_s1.md`](docs/teoria_s1.md) | Del tensor de Maxwell al balance con curvatura |
| [`docs/teoria_s5s6.md`](docs/teoria_s5s6.md) | Modelo autosimilar, $C$ en función de $L'$, cómo Hinode mide $L'$, atmósferas |
| [`docs/hinode.md`](docs/hinode.md) | Comparación Hinode–HMI y por qué el método de Löptien no da $z_{div}$ con estos datos |
| [`docs/simulacion.md`](docs/simulacion.md) | Deducciones y resultados con HMI para las 10 ventanas |
| [`docs/proyecto_hmi.md`](docs/proyecto_hmi.md) | La pipeline de SDO/HMI: las 10 ventanas y los notebooks 01–04 |

## Estructura

```
src/                 módulos: pipeline de HMI (download, cleaning, analysis, segmentation, ...),
                     modelo (autosimilar, perfiles, atmosferas, modelo_wilson) y Hinode (hinode, zrel, loptien)
src/datos/           Modelo S para el Sol tranquilo profundo
notebooks/           01 descarga → 02 limpieza → 03 análisis → 04 simulación (HMI)
scripts/correr_muestra.py   la parte de HMI con data_sample/
scripts/hinode/      descargar_hmi → pipeline_hmi → preparar_hinode → comparar (necesitan datos crudos)
analisis_s5s6/       descomposición de Z_W, ajuste directo con Hinode, comparación con Löptien, revisión del 215
tests/, tests_simulacion/   pruebas
data_sample/raw/     10 frames de HMI de C12526 (lo único de datos crudos que está en el repositorio)
data/catalog/        SRS de NOAA de las manchas del catálogo propio
data/loptien/        tabla 1 de Löptien et al. (2020) transcrita
data/hinode_modest/  dónde van las inversiones MODEST para hinode_directo.py (no se versionan)
resultados/          Z_W y ajustes de las 10 ventanas HMI, comparación Hinode–HMI (hinode/) y análisis S5/S6 (s5s6/)
docs/                teoría, procedimiento, informe y figuras
```

## Referencias

- B. Löptien et al., *A&A* **619**, A42 (2018), <https://doi.org/10.1051/0004-6361/201833571>; *A&A* **635**, A202 (2020), <https://doi.org/10.1051/0004-6361/201936975>.
- S. K. Solanki, "Sunspots: An overview", *A&ARv* **11**, 153 (2003), <https://doi.org/10.1007/s00159-003-0018-4>.
- P. Maltby et al., *ApJ* **306**, 284 (1986), <https://doi.org/10.1086/164342>.
- J. D. Jackson, *Classical Electrodynamics*, 1.ª ed. (Wiley, 1962), cap. 10.
- M. G. Bobra et al., *Solar Phys.* **289**, 3549 (2014), <https://doi.org/10.1007/s11207-014-0529-3>.
