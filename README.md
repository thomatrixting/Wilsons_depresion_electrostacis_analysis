# Depresión de Wilson con Hinode y SDO/HMI: teoría y procedimiento

**Ley de Gauss magnética y tensor de esfuerzos de Maxwell aplicados a manchas solares.**
Proyecto final de Electrodinámica II (2026-2). Este repositorio reúne la teoría (del tensor de esfuerzos de Maxwell a la depresión de Wilson, en [`docs/teoria_s1.md`](docs/teoria_s1.md) y [`docs/teoria_s5s6.md`](docs/teoria_s5s6.md)) y el procedimiento para aplicarla a los datos de Hinode y SDO/HMI, paso a paso, en [`docs/procedimiento_s5s6.md`](docs/procedimiento_s5s6.md).

## Objetivo del análisis con Hinode

Hinode es una validación independiente: HMI da la muestra y Hinode da la prueba. Sirve para tres cosas:

1. **Comprobar que el resultado no depende del instrumento.** Hinode/SP tiene unas 3 veces más resolución que HMI, y en la mancha 11692 los dos dan los mismos $B_0$, $R$, $L$ y $Z_W$.
2. **Medir cómo cambia el campo con la altura.** Los tres nodos en $\log\tau$ de la inversión permiten medir $L'$ con $\nabla\cdot\mathbf B=0$, algo que HMI no permite. Eso pone a prueba la contribución de la curvatura.
3. **Compararse en igualdad de condiciones con Löptien et al.**, que usan el mismo telescopio. Así, la diferencia con su $z_{div}$ no se puede atribuir al instrumento.

## Qué hay aquí

- La integración Hinode–HMI del proyecto original (rama `integracion-hinode`): lectura de las inversiones MODEST, alineación con HMI, alturas de los nodos ($z_{rel}$) y método de Löptien.
- Sus resultados ya calculados (`resultados/hinode/`), con los que el análisis corre **sin descargar nada**.
- `analisis_s5s6/revision_215.py`: revisión del barrido 215 con los perfiles invertidos (campo por centro de gravedad, ajuste de $B_0$ y $R$).
- `analisis_s5s6/comparacion_loptien.py`: ubica nuestros resultados frente a las 24 observaciones de Hinode de Löptien et al. (2020) (`data/loptien/loptien2020_tabla1.csv`).
- La parte escrita: la teoría, el procedimiento y un borrador del informe.
- `analisis_s5s6/s5s6_hinode.py`. Descompone $Z_W$ en presión magnética y curvatura y **mide** cuánto cambia la escala de altura del campo, $L'=dL/dz$ (o sea $n=1/L'$), con la divergencia horizontal de Hinode en tres alturas, en lugar de calibrarla con Löptien.

## Empezar

```bash
conda create -n sun-spots python=3.13
conda activate sun-spots
pip install -r requirements.txt

python tests/test_s5s6.py && python tests/test_zrel.py && python tests/test_loptien.py && python tests/test_hinode_directo.py
python analisis_s5s6/s5s6_hinode.py
python analisis_s5s6/figura_s1_caja.py
python analisis_s5s6/comparacion_loptien.py   # nuestros resultados frente a la tabla 1 de Löptien 2020
python analisis_s5s6/revision_215.py   # necesita data/raw/hinode/descarga_gwdg/215/inverted_profs.1.fits
python analisis_s5s6/hinode_directo.py # ajuste autosimilar con Hinode; necesita data/hinode_modest/ (ver su LEEME.md)
python analisis_s5s6/hinode_directo_sensibilidad.py
```

## Documentos

| Archivo | Contenido |
|---|---|
| [`docs/procedimiento_s5s6.md`](docs/procedimiento_s5s6.md) | **Procedimiento. Empezar aquí.** Datos disponibles, propuesta de trabajo, resultados preliminares y procedimiento paso a paso |
| [`docs/informe_borrador.md`](docs/informe_borrador.md) | Borrador del informe completo con tablas y figuras |
| [`docs/teoria_s1.md`](docs/teoria_s1.md) | Teoría: del tensor de Maxwell al balance con curvatura, la caja y las cifras |
| [`docs/teoria_s5s6.md`](docs/teoria_s5s6.md) | Teoría: tensor de Maxwell, modelo autosimilar, $C$ en función de $L'$, cómo Hinode mide $L'$, atmósferas |
| [`docs/hinode.md`](docs/hinode.md) | La comparación Hinode–HMI y por qué el método de Löptien no da $z_{div}$ con estos datos |
| [`docs/proyecto_hmi.md`](docs/proyecto_hmi.md) | README del proyecto original con SDO/HMI (las 10 ventanas y los notebooks 01–04) |
| [`docs/simulacion.md`](docs/simulacion.md) | Deducciones y resultados con HMI para las 10 ventanas del proyecto |

## Resultado en una línea

La presión magnética sola da $Z_W$ = 340–410 km en las tres manchas; la curvatura suma o resta ~100 km según cómo caiga el campo con la altura. Con el ajuste directo en 11692, Hinode descarta la caída que haría falta para llegar a los valores de Löptien. Frente a las 24 observaciones de Löptien, el modelo de presión sigue la misma dependencia con el campo que su $z_{div}$, pero queda ~290 km por debajo. Para el barrido 215 (11309) la inversión no está disponible en los datos recibidos; una revisión aproximada con sus perfiles invertidos confirma la geometría de HMI ($R$ = 6.8 contra 6.75 Mm).

**Ajuste directo con Hinode (11692, sin HMI):** $B_0$ = 2.6–2.7 kG, $R$ = 9.3–9.9 Mm, $L$ = 3.9–4.1 Mm, a 3–13 % de HMI; $Z_W$ = 364–379 km con presión sola y 464–476 km con $n=-1$ (HMI: 382–412 y 470–503). $L$ casi no cambia en tres alturas ($L'$ entre −1 y 3), lejos del −4 que pediría Löptien. Es la comparación directa Hinode–HMI del proyecto.

## Estructura

```
src/                 módulos del proyecto (hinode, zrel, loptien, autosimilar, atmosferas, modelo_wilson,
                     perfiles y la pipeline de HMI: download, cleaning, analysis, segmentation, ...)
src/datos/           Modelo S para el Sol tranquilo profundo
scripts/hinode/      descargar_hmi → pipeline_hmi → preparar_hinode → comparar (necesitan datos crudos)
analisis_s5s6/       s5s6_hinode.py (descomposición y $L'$), comparacion_loptien.py, revision_215.py, figura_s1_caja.py
data/loptien/        tabla 1 de Löptien et al. (2020) transcrita
tests/               test_s5s6, test_zrel, test_loptien
resultados/hinode/   tablas de la comparación Hinode–HMI (entrada del análisis)
resultados/s5s6/     salida del análisis y de la revisión del 215
data/hmi/            estado de la descarga de HMI de los 3 barridos
resultados/modelo_zw_nivel2.csv   Z_W y n calibrado de las 10 ventanas HMI (referencia Löptien)
docs/                teoría, procedimiento, documentos del proyecto y figuras
data/raw/hinode/descarga_gwdg/    aquí van las inversiones MODEST (no se versionan)
```

## Referencias

- B. Löptien et al., *A&A* **619**, A42 (2018), <https://doi.org/10.1051/0004-6361/201833571>; *A&A* **635**, A202 (2020), <https://doi.org/10.1051/0004-6361/201936975>.
- S. K. Solanki, "Sunspots: An overview", *A&ARv* **11**, 153 (2003), <https://doi.org/10.1007/s00159-003-0018-4>.
- P. Maltby et al., *ApJ* **306**, 284 (1986), <https://doi.org/10.1086/164342>.
- J. D. Jackson, *Classical Electrodynamics*, 1.ª ed. (Wiley, 1962), cap. 10.
- M. G. Bobra et al., *Solar Phys.* **289**, 3549 (2014), <https://doi.org/10.1007/s11207-014-0529-3>.
