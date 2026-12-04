# Hinode (MODEST) contra HMI y el método de Löptien

Rama `integracion-hinode`. Fecha: 2026-12-04.

Se tomaron tres barridos de Hinode/SP invertidos con SPINOR-2D (catálogo MODEST, Castellanos Durán et al. 2024), se pasaron al mismo marco que HMI y se compararon con la pipeline de HMI de este proyecto (01 → 02 → 03 → `perfiles`). Sobre los mismos datos se implementó el método de $\nabla\cdot\mathbf B=0$ de Löptien et al. (2018) para medir la depresión de Wilson ($z_{div}$).

## Resumen

1. **El campo de Hinode y el de HMI coinciden.** En $\log\tau=-0.8$, degradado a 1″, $|B_z|$ de Hinode y el de SHARP difieren en un 1–6 % píxel a píxel (umbra y penumbra). La única excepción es el núcleo umbral de 11692, donde Hinode da un 15–30 % menos.
2. **La divergencia horizontal de Hinode confirma la $L$ de HMI.** Con $\nabla\cdot\mathbf B=0$, $\nabla_h\cdot\mathbf B_h$ de Hinode (0.3″) predice que $|B_z|$ cae 490–650 G/Mm en el centro de la umbra. El modelo autosimilar ajustado a HMI (1″) da 570–630 G/Mm. Son dos instrumentos, dos resoluciones y dos métodos distintos, y es la primera validación externa de la $L$ que usa el proyecto.
3. **El gradiente vertical que da la inversión no cumple $\nabla\cdot\mathbf B=0$.** Entre nodos, $-\partial_zB_z$ vale entre −1 800 y +11 000 G/Mm en el centro de la umbra, es decir, de 3 a 25 veces lo que pide la divergencia, y en 0412 tiene el signo al revés. En la penumbra el error aparece **solo del lado del limbo** (−2 200 a −2 800 G/Mm, contra ≈ 0 del lado del centro) en los tres barridos.
4. **Por eso el método de Löptien no da una $z_{div}$ física con estos datos.** Para cerrar $\nabla\cdot\mathbf B=0$, la penumbra tendría que tener una pendiente $\partial_rz_W\approx-1$: entre 18 y 31 veces la de una depresión de 400–500 km y con el signo contrario, o sea, una umbra *elevada*. Los ajustes dan $Z_W$ de −20 000 a +1 000 km y cambian por miles de km según $K$ y los nodos usados. El código sí recupera la depresión en una mancha sintética (±12 %, `tests_simulacion/test_loptien.py`), así que el límite está en los gradientes de la inversión y no en la implementación.
5. **$Z_W$ de HMI para estas manchas (nivel 2, Maltby + Modelo S):** 340–410 km con presión sola y 400–500 km con curvatura $n=-1$, con un error por frame de 1–3 km. No hay $z_{div}$ de Hinode con qué compararlo.

## Archivos

| Archivo | Qué hace |
|---|---|
| `src/config.py` | `HINODE_SPOTS` (3 barridos, ventana HMI = barrido ± 30 min) y `HINODE_DESCARTADAS` |
| `src/hinode.py` | Lee MODEST, coalinea con HMI, pasa al marco local, resuelve la ambigüedad con SHARP, remapea al plano tangente y arma las máscaras |
| `src/zrel.py` | Altura de cada nodo sobre $\tau=1$ de su columna ($z_{rel}$) por equilibrio hidrostático |
| `src/loptien.py` | Método de Löptien linealizado: $z_W(x,y)$ en modos de Fourier $\le K$ que minimiza $\lvert\mathcal F[\nabla\cdot\mathbf B]\rvert^2$ |
| `scripts/hinode/descargar_hmi.py` | Descarga los cutouts y SHARP de HMI |
| `scripts/hinode/preparar_hinode.py` | Escribe `data/processed/hinode/<id>.npz` y `docs/figuras/hinode_prep_<id>.png` |
| `scripts/hinode/pipeline_hmi.py` | HMI por 02 → 03 → `perfiles.ajustar_serie`; escribe `resultados/hinode/series/` |
| `scripts/hinode/comparar.py` | Todo lo de este documento: tablas en `resultados/hinode/` y figuras `docs/figuras/hinode_*.png` |
| `tests_simulacion/test_zrel.py`, `test_loptien.py` | 4 + 4 pruebas |

## 1. Datos

| Barrido | NOAA | Barrido (UT) | $\mu$ | Frames HMI | $r_{umbra}$ / $r_{penumbra}$ [Mm] |
|---|---|---|---|---|---|
| 0411 | 11692 | 2013-03-14 12:01–12:36 | 0.92 | 8 | 6.9 / 17.3 |
| 0412 | 11692 | 2013-03-14 21:00–21:35 | 0.94 | 8 | 6.9 / 16.6 |
| 0215 | 11309 | 2011-10-07 02:31–03:18 | 0.93 | 9 | 4.7 / 11.5 |

Los tiempos salen del nombre del archivo `hinode4d.*` y no de la tabla del catálogo: 0139, por ejemplo, empieza a las 03:00 y no a la 01:26. Los radios son de círculos con la misma área que la máscara.

**11203 (0139 y 0140) quedó fuera.** El centro de la umbra está a 10–13″ del borde del campo de visión, ~15 % de la penumbra queda afuera y no hay Sol tranquilo al oeste para fijar la referencia de $z_W$.

**Qué trae MODEST y qué no.** Trae $T$, $|\mathbf B|$, $\gamma$, $\varphi$ y $v_{LOS}$ en tres nodos ($\log\tau=-2,-0.8,0$) en el marco de la línea de visión, en modo *fast map* (0.297″ × 0.32″). No trae la presión ni la altura geométrica de los nodos, y el azimut está en ±90°, así que la ambigüedad de 180° está sin resolver.

## 2. Preparación

- **Coalineación:** el continuo de Hinode, suavizado a ~1″, contra el continuo de HMI del frame más cercano. Correlación 0.987–0.990.
- **Ambigüedad y convención de $\varphi$:** se probaron las convenciones posibles y se eligió el azimut más cercano al de SHARP en $\log\tau=-0.8$. Los otros dos nodos se alinean con el de −0.8. La convención ganadora es la misma en los tres barridos (desde el oeste, antihorario), con un ángulo mediano a SHARP de 9–10°; la segunda mejor queda en 38–42°.
- **Marco local y malla:** $(B_x,B_y,B_z)$ heliográficos, remapeados a un plano tangente en el centro de la mancha con píxeles de 200 km. En esa malla $+x$ es el oeste y $+y$ el norte.
- **$z_{rel}$:** integración hidrostática de cada columna con la $T$ invertida (Saha para H y metales, H₂, opacidad de H⁻). Validada con Maltby: $p$ en $\tau=1$ dentro del 2 %, $z$ dentro de 4–9 km. En el Sol tranquilo da $z(-2)\approx290$ km y $z(-0.8)\approx105$ km; en la umbra, ≈ 190–240 km y ≈ 75–100 km.
- **Máscaras:** umbra $I<0.5$; penumbra con el continuo suavizado ($\sigma=1.1$ Mm) $<0.9$; Sol tranquilo a ≥ 7 Mm de la penumbra con $|B|<500$ G.

## 3. HMI por la misma pipeline

Mediana entre frames (`resultados/hinode/series/ajuste_<id>.csv`). $Z_W$ con el nivel 2, igual que en `docs/simulacion.md` §8.

| Barrido | $\lvert B_0\rvert$ [G] | $R$ [Mm] | $L_{inc}$ [Mm] | $L_{div}$ [Mm] | $R/L$ | $Z_W$ presión [km] | $Z_W$ con $n=-1$ [km] |
|---|---|---|---|---|---|---|---|
| 0411 | 2757 ± 15 | 9.42 | 4.32 | 4.27 | 2.18 | 382 ± 2 | 470 ± 2 |
| 0412 | 3007 ± 27 | 8.97 | 4.29 | 4.46 | 2.09 | 412 ± 3 | 503 ± 3 |
| 0215 | 2392 ± 9 | 6.75 | 3.43 | 3.34 | 1.97 | 338 ± 1 | 401 ± 2 |

Los errores son la dispersión entre frames. Todos los frames sirvieron y el seguimiento no saltó a otra mancha. Igual que en las manchas de Löptien, $L_{inc}\approx L_{div}$ y $L\approx R/2$.

## 4. Resultado 1: $B_z$ de Hinode coincide con HMI

![B_z de Hinode en los tres nodos contra SHARP y el ajuste de HMI](figuras/hinode_B_vs_hmi.png)

*Promedios en anillos alrededor del centro de la umbra. Cuadrados: SHARP ($B_r$) remapeado a la misma malla. Línea azul fina: la gaussiana ajustada a HMI.*

| | 0411 | 0412 | 0215 |
|---|---|---|---|
| $\lvert B_z\rvert$ Hinode $-0.8$, $r<3$ Mm [G] | 2488 | 2551 | 2072 |
| $\lvert B_z\rvert$ SHARP, $r<3$ Mm [G] | 2604 | 2829 | 2023 |
| Pendiente Hinode(1″)/SHARP, píxel a píxel | 1.01 | 0.98 | 1.06 |

- Fuera del núcleo umbral, Hinode en −0.8 y SHARP son la misma curva. HMI (Fe I 6173) forma su señal cerca de $\log\tau\approx-1$, así que es lo esperado.
- **Lo que no cuadra está en los nodos extremos.** En el núcleo umbral de 0411, $|B_z|$ en $\log\tau=-2$ baja a ~500 G mientras en −0.8 vale 2 300 G. En 0412, en cambio, el nodo 0 es el que queda por debajo. Ese salto de 1 800 G en ~190 km de altura es lo que produce los gradientes enormes de la sección 6.

## 5. Resultado 2: la divergencia horizontal de Hinode confirma la $L$ de HMI

Para comparar gradientes se define la **caída de $|B_z|$ con la altura**, $G$ [G/Mm], positiva si el campo se debilita hacia arriba. Con $s$ el signo de la polaridad, hay tres maneras de medirla:

| Símbolo | Cómo se obtiene | Qué usa |
|---|---|---|
| $G_{div}=s\,\nabla_h\cdot\mathbf B_h$ | Derivadas **horizontales** de Hinode en un nodo. Por $\nabla\cdot\mathbf B=0$ es igual a $-s\,\partial_zB_z$ | Hinode, 0.3″ |
| $G_{inv}=-s\,\partial_zB_z$ | Diferencia de $B_z$ **entre nodos** de la misma columna, dividida por la separación $z_{rel}$ | Hinode + $z_{rel}$ |
| $G_{HMI}=\frac{\lvert B_0\rvert}{L}e^{-\zeta^2}(1-\zeta^2)$, $\zeta=r/R$ | Modelo autosimilar ($\S$1 de `simulacion.md`) con $B_0,R,L_{inc}$ de HMI | HMI, 1″ |

Si la inversión y el modelo fueran consistentes, las tres curvas coincidirían.

![Las tres estimaciones de G(r)](figuras/hinode_perfiles_G.png)

*Negro: $G_{div}$ en $\log\tau=-0.8$. Azul: $G_{HMI}$. Rojo: $G_{inv}$ entre los nodos −2 y −0.8 (continua) y entre −0.8 y 0 (a trazos). Gris: la umbra.*

Promedio de área en $r<3$ Mm [G/Mm]:

| | 0411 | 0412 | 0215 |
|---|---|---|---|
| $G_{div}$ en $-2$ / $-0.8$ / $0$ | 437 / 494 / 425 | 471 / 646 / 579 | 477 / 612 / 642 |
| $G_{HMI}$ | 577 | 627 | 573 |
| $L$ implícita, $\lvert B_z\rvert/G_{div}$ en $-0.8$ [Mm] | 5.0 | 3.9 | 3.4 |
| $L_{inc}$ de HMI [Mm] | 4.3 | 4.3 | 3.4 |

$G_{div}$ y $G_{HMI}$ coinciden dentro de un 15 % en los tres barridos y en todo el perfil radial (curvas negra y azul). Las dos caen a ≈ 0 cerca de $r\approx R$, donde el modelo pone el cambio de signo de $1-\zeta^2$. Esto no se había podido comprobar antes. En HMI, $L_{div}$ y $L_{inc}$ salen de la misma capa y por eso no son independientes. Aquí la divergencia viene de otro instrumento, con 3 veces más resolución, y no usa el modelo.

## 6. Resultado 3: el gradiente vertical de la inversión no cumple $\nabla\cdot\mathbf B=0$

En $r<3$ Mm [G/Mm]:

| | 0411 | 0412 | 0215 |
|---|---|---|---|
| $G_{inv}$ nodos $-2\leftrightarrow-0.8$ | 7 850 | 3 460 | 2 330 |
| $G_{inv}$ nodos $-0.8\leftrightarrow0$ | 2 290 | **−5 390** | 2 130 |
| $G_{inv}$ en $-0.8$ (parábola de Lagrange por los 3 nodos) | 4 550 | **−1 790** | 2 220 |
| $G_{div}$ en $-0.8$ | 494 | 646 | 612 |
| $L$ implícita, $\lvert B_z\rvert/G_{inv}$ en $-0.8$ [Mm] | 0.55 | −1.4 | 0.93 |

Una $L$ de 0.5–0.9 Mm querría decir que el campo de la umbra se reduce a la mitad en unos 400 km. Una $L$ negativa, que crece hacia arriba. Ninguna de las dos es compatible con la divergencia medida en los mismos mapas ni con HMI.

![Mapas de G_div y G_inv](figuras/hinode_mapas_gradientes.png)

*Columnas 3 y 4 con la misma escala de colores (±3 000 G/Mm). Contorno verde: la umbra. En los tres casos, el centro del disco queda abajo a la derecha y el limbo arriba a la izquierda.*

Los mapas muestran que el error **no es ruido aleatorio**. $G_{div}$ es suave, positivo en la umbra y ≈ 0 en el resto. $G_{inv}$ tiene estructuras grandes, y la más grande, muy negativa, está en la penumbra del lado del limbo, en los tres barridos. Partiendo la penumbra por la recta perpendicular a la dirección del centro del disco [G/Mm]:

| | 0411 | 0412 | 0215 |
|---|---|---|---|
| $G_{inv}$ ($-0.8\leftrightarrow0$), lado del **limbo** | −2 770 | −2 580 | −2 200 |
| $G_{inv}$ ($-0.8\leftrightarrow0$), lado del **centro** | −260 | −150 | +270 |
| $G_{inv}$ ($-2\leftrightarrow-0.8$), limbo / centro | −400 / −470 | −360 / −540 | −390 / −410 |
| $G_{div}$, limbo / centro | −13 / −7 | −2 / −8 | −14 / +14 |

$\nabla\cdot\mathbf B$ no distingue entre los dos lados de la penumbra. Una asimetría de un factor ~10 que depende de desde dónde se mira la mancha apunta a un efecto de la observación o de la inversión, no a la física del campo.

## 7. Consecuencia para $z_{div}$ (Löptien)

Sobre superficies de $\tau$ constante, la regla de la cadena da (ver `src/loptien.py`)

$$\nabla\cdot\mathbf B = \underbrace{\nabla_h\cdot\mathbf B_h\big|_\tau+\partial_zB_z-\nabla z_{rel}\cdot\partial_z\mathbf B_h}_{d}\;-\;\nabla z_W\cdot\partial_z\mathbf B_h .$$

El método busca la $z_W$ cuyo último término cancela $d$. Si la depresión es radial, eso pide $\partial_rz_W=d/\partial_zB_r$, y con los datos se puede calcular anillo por anillo **sin ajustar nada**.

![Pendiente requerida y mapas de Löptien](figuras/hinode_loptien.png)

*Izquierda: la pendiente $\partial_rz_W$ que cerraría $\nabla\cdot\mathbf B=0$ en la penumbra. En la umbra el cociente es solo ruido, porque $\partial_zB_r\to0$ en el eje. Línea verde: la pendiente de una depresión $Z_W^{HMI}(n=-1)$ que se apaga a lo largo de la penumbra. Derecha: $Z_W$ del ajuste completo con $K=3$, saturado en ±5 000 km.*

| | 0411 | 0412 | 0215 |
|---|---|---|---|
| $\partial_rz_W$ requerida, mediana en la penumbra | −1.15 | −0.96 | −1.83 |
| $\partial_rz_W$ de una depresión de $Z_W^{HMI}$ | +0.045 | +0.052 | +0.059 |

Los datos piden una pendiente entre 18 y 31 veces mayor y con el signo contrario: $z_W$ tendría que *bajar* hacia afuera alrededor de 1 km por cada km, lo que equivale a una umbra elevada varios Mm. El origen es el término $\partial_zB_z$ de la inversión (sección 6), que es 3–25 veces mayor que el $\nabla_h\cdot\mathbf B_h$ que debería equilibrar.

El ajuste completo (`resultados/hinode/loptien_ajustes.csv`) hace lo mismo con modos de Fourier:

| Barrido | $Z_W$ umbra, $K=3$, todos los nodos [km] | Rango con $K=2,3,4$ y nodos {todos, −0.8} [km] |
|---|---|---|
| 0411 | −14 400 | −20 300 a −6 000 |
| 0412 | −10 300 | −10 300 a +1 000 |
| 0215 | −6 700 | −15 700 a −4 700 |

El ajuste baja $\chi^2$ entre un 44 y un 99 %, así que encuentra un mínimo. Pero ese mínimo es una elevación de varios Mm que cambia con $K$, mientras que la $Z_W$ de HMI es de 400–500 km. **No se reporta una $z_{div}$ de Hinode.**

Para descartar que el problema sea del código: con una mancha autosimilar sintética, muestreada en tres superficies $\tau$ hundidas una depresión conocida, `loptien.ajustar` recupera la profundidad dentro del 12 % y da $Z_W\approx0$ cuando no hay depresión (`tests_simulacion/test_loptien.py`). Con ruido de 30 G por nodo la dispersión ya es de ±375 km, así que incluso con gradientes sanos el método pediría datos muy limpios.

## 8. Repetibilidad: 0411 contra 0412

La misma mancha con 9 h de diferencia.

| | 0411 | 0412 | Diferencia |
|---|---|---|---|
| $\lvert B_0\rvert$ HMI [G] | 2757 | 3007 | +9 % |
| $R$ / $L_{inc}$ HMI [Mm] | 9.42 / 4.32 | 8.97 / 4.29 | −5 % / −1 % |
| $Z_W$ HMI, $n=-1$ [km] | 470 | 503 | +33 km |
| $G_{div}$ en $-0.8$, $r<3$ Mm [G/Mm] | 494 | 646 | +31 % |
| $G_{inv}$ en $-0.8$, $r<3$ Mm [G/Mm] | +4 550 | −1 790 | cambia de signo |
| $Z_W$ Löptien en la umbra, $K=3$ [km] | −14 400 | −10 300 | 4 100 km |

Lo que viene de derivadas horizontales (HMI y $G_{div}$) cambia poco y en la misma dirección: más campo y un perfil más compacto en 0412. Lo que depende de la diferencia entre nodos cambia de signo en el centro de la umbra. En cambio, la asimetría limbo/centro de la penumbra (sección 6) se repite casi igual en los dos barridos.

## 9. Interpretación

Lo que está medido:

- **Los valores de $\mathbf B$ en cada nodo son buenos**, al menos en −0.8: coinciden con HMI y su divergencia horizontal es la que predice HMI.
- **Las diferencias entre nodos no representan un gradiente vertical del campo.** No cumplen $\nabla\cdot\mathbf B=0$, son asimétricas entre limbo y centro y en el núcleo umbral cambian de signo entre barridos.

Hipótesis sobre la causa, **sin comprobar**:

1. **Respuesta de las líneas.** Fe I 6301/6302 Å tienen poca sensibilidad en $\log\tau=-2$ y en el continuo de una umbra fría. Los nodos extremos pueden estar poco restringidos, y la inversión puede repartir libremente el campo entre ellos. Eso cuadraría con el colapso de $|B_z|$ en −2 dentro del núcleo umbral de 0411.
2. **Geometría de la línea de visión.** Con $\mu\approx0.92$ los nodos están a lo largo de una línea inclinada ~23°. En la penumbra del lado del limbo el campo es casi perpendicular a la línea de visión, y pasar $(\gamma,\varphi)$ al marco local amplifica los errores de $\gamma$ en $B_z$. Además, la línea de visión atraviesa la estructura de filamentos de la penumbra de manera distinta en cada lado. Esto explicaría la asimetría de la sección 6.
3. **Modo fast map.** Löptien et al. usaron barridos en modo normal (0.16″), donde la deconvolución espacial de SPINOR-2D tiene más información. Los tres barridos de aquí son fast map (0.3″).

Con estos datos se puede comprobar 2: invertir el caso con la misma mancha más cerca del limbo debería aumentar la asimetría. La hipótesis 3 se comprobaría con un barrido en modo normal de MODEST.

## 10. Supuestos y limitaciones

- $z_{rel}$ es nuestro, porque MODEST no guarda la presión: equilibrio hidrostático con la $T$ invertida, interpolada linealmente entre nodos. Cambiar la interpolación a spline mueve $z(-2)$ menos de 6 km. Ni un error de 50 % en $z_{rel}$ arreglaría un factor 3–25 en el gradiente.
- La ambigüedad se resolvió con SHARP, que es de otro instrumento. En la umbra la elección casi no importa, porque $B_h$ es pequeño. En la penumbra, la mediana a SHARP es de 9–10°.
- El centro de la mancha es el centroide de $|B_z|$ en la umbra. Los anillos suponen simetría circular; 0215 tiene un puente de luz y una umbra partida.
- "Penumbra del lado del limbo" se define con la dirección desde la mancha al centro del disco, calculada con la longitud y latitud de la mancha. No se corrigió por el ángulo $B_0$ ($\le7°$).
- Los $Z_W$ de HMI usan el nivel 2 con la curvatura de caída lineal, $n=-1$. Según `docs/simulacion.md` §8, ese modelo explica solo el 11–25 % de $z_{div}-z_{press}$ de Löptien, así que se reporta como referencia y no como predicción de $z_{div}$.

## 11. Cómo regenerar

```bash
PY=/home/thomas/miniconda3/envs/sun-spots/bin/python
$PY scripts/hinode/descargar_hmi.py          # HMI (solo una vez)
$PY scripts/hinode/pipeline_hmi.py           # 02 → 03 → ajustes por frame
$PY scripts/hinode/preparar_hinode.py        # MODEST → data/processed/hinode/*.npz
$PY scripts/hinode/comparar.py               # tablas y figuras de este documento
$PY tests_simulacion/test_zrel.py && $PY tests_simulacion/test_loptien.py
```

| Tabla (`resultados/hinode/`) | Contenido |
|---|---|
| `resumen.csv` | Una fila por barrido: alineación, $B_z$ Hinode/SHARP, $G$ en $r<3$ Mm, HMI, $Z_W$ HMI, pendiente requerida, limbo/centro y rango de Löptien |
| `perfiles_<id>.csv` | Anillos de 0.5 Mm: $G_{div}$ y $G_{inv}$ por nodo, $G_{HMI}$, $B_z$ por nodo y SHARP, $z_{rel}$, $d$, $\partial_zB_r$ y pendiente requerida |
| `loptien_ajustes.csv` | $Z_{max}$, $Z_{umbra}$, $Z_{penumbra}$ y $\chi^2/\chi^2_0$ para $K=2,3,4$ y nodos {todos, −0.8} |
| `series/ajuste_<id>.csv` | Ajuste de HMI frame por frame |

Unidades: $B$ en G, $G$ en G/Mm, $r$, $R$ y $L$ en Mm, alturas en km.
