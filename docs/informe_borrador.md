# Depresión de Wilson con SDO/HMI y Hinode: ley de Gauss magnética y tensor de esfuerzos de Maxwell

*Borrador del informe final de Electrodinámica II (2026-2). Las cifras salen de las tablas de `resultados/`; cada sección dice de cuál.*

## Resumen

La depresión de Wilson $Z_W$ es el hundimiento de la superficie visible ($\tau=1$) en la umbra de una mancha. La fuerza de Lorentz es la divergencia del tensor de Maxwell y se separa en presión magnética y tensión de las líneas. Medimos con SDO/HMI el radio $R$ de cada mancha y la escala $L$ con que su campo cae con la altura, usando $\nabla\cdot\mathbf B=0$ en una sola capa. Con un modelo autosimilar de Schlüter–Temesváry calculamos la integral de curvatura $C$, y con atmósferas de Maltby convertimos presión en altura.

- **Presión sola:** $Z_W=280$–$370$ km en 10 ventanas de HMI. Reproduce el $z_{press}$ de Löptien et al. (2020) con una diferencia media de $-15$ km, sin parámetros libres.
- **Curvatura:** con $R/L\approx1.8$–$2.2$ medido, aporta entre $-115$ y $+90$ km según cómo caiga el campo con la altura. Explica solo el 11–25 % de la diferencia $z_{div}-z_{press}$ de Löptien.
- **Hinode:** en tres barridos, la divergencia horizontal de Hinode confirma la $L$ de HMI dentro del 15 %. La comparación directa Hinode–HMI se hace en NOAA 11692 (barridos 0411 y 0412), la única mancha con inversión completa en los datos recibidos. Para NOAA 11309 (barrido 215) la inversión no está disponible en los datos recibidos y queda solo una revisión aproximada con los perfiles invertidos.
- **Ajuste directo con Hinode (11692):** sin datos de HMI, con posición y ambigüedad resueltas desde los propios mapas, Hinode da $B_0=2.6$–$2.7$ kG, $R=9.3$–$9.9$ Mm y $L=3.9$–$4.1$ Mm, dentro del 3–13 % de HMI, y $Z_W$ a 10–50 km del de HMI. $L$ casi no cambia en tres alturas ($L'\approx0.5\pm1$), lo que descarta la caída que haría falta para llegar a Löptien.
- **Frente a las 24 observaciones de Löptien (2020):** el modelo de presión tiene la misma dependencia con $B$ que su $z_{div}$, pero queda $290\pm38$ km por debajo; ese faltante casi no depende del campo.

## 1. Introducción

Con presión magnética sola ("tubo delgado") se obtienen $Z_W\approx200$–$350$ km. Löptien et al. (2018, 2020) midieron con Hinode $500$–$690$ km usando $\nabla\cdot\mathbf B=0$ y atribuyeron la diferencia a la curvatura del campo. La pregunta del proyecto es: **¿cuánto de la depresión de Wilson viene de cada parte del tensor de Maxwell, la presión y la tensión?**

HMI invierte una sola línea con Milne–Eddington y da un solo $\mathbf B$ por píxel. No permite repetir el método de Löptien, pero $\partial_zB_z=-\nabla_h\cdot\mathbf B_h$ en una capa da cuánto cae el campo con la altura. A cambio, HMI cubre todo el disco cada 12 min desde 2010.

## 2. Teoría (S1 y S2)

**Balance horizontal (S1).** Ver [`teoria_s1.md`](teoria_s1.md). Con simetría cilíndrica, sin torsión y en equilibrio magnetohidrostático:

$$
p_{ext}(z)=p_{eje}(z)+\frac{B_{eje}^2}{2\mu_0}+C(z),\qquad C=\frac1{\mu_0}\int_0^\infty B_z\,\partial_zB_r\,dr .
$$

![Caja](figuras/s1_caja.png)

**Modelo autosimilar (S2).** Ver [`simulacion.md`](simulacion.md) §1 y [`teoria_s5s6.md`](teoria_s5s6.md) §2–3. $B_z=B_0(z)e^{-r^2/R(z)^2}$ con flujo constante. La ley de Gauss fija $B_r=-\tfrac r2B_0'f$, y de ahí

$$
\tan\gamma=\frac{r}{2L},\qquad \frac{C}{B_0^2/2\mu_0}=-\left(\frac RL\right)^2\frac{1+2L'}{8},\qquad L=-\frac{B_0}{B_0'},\ L'=\frac{dL}{dz}.
$$

Una capa da $L$ pero no $L'$. Para la familia $B_0\propto(1+z/nL)^{-n}$, $L'=1/n$: caída lineal ($n=-1$) da $C>0$, exponencial ($n=\infty$) da $C<0$. Imponer $\nabla\cdot\mathbf B=0$ al extender el mapa a 3D no fija $C$: según la clausura sale $0$, $-P_{mag}$ (campo potencial) o $\pm0.25$–$0.55\,P_{mag}$ (`resultados/extension_3d.csv` del repositorio principal).

## 3. Atmósfera y profundidad óptica (S3)

- **Nivel 1:** isoterma, $Z_W=H_p\ln(1+\Delta p/p_0)$ con $H_p=150$ km, $p_0=1.2\times10^4$ Pa.
- **Nivel 2:** núcleos umbrales E, M y L de Maltby et al. (1986) y Sol tranquilo de Maltby continuado con el Modelo S: $p_{qs}(-Z_W)=p_u(\tau=1)+B_0^2/2\mu_0+C$. Sin $\Delta p$ ya da 167 km, porque la umbra fría es más transparente. La prueba `test_tablas_hidrostaticas` comprueba $dP/dh=-\rho g$ dentro del 0.1 %.

## 4. Datos (S4)

**HMI.** 10 ventanas: 5 fechas de Löptien (11106, 11117 ×2, 11363, 11536) y 5 manchas de un catálogo propio (12526, 12574, 12600, 12664, 12670). Producto `hmi.sharp_cea_720s`, 1674 frames limpios. Perfiles radiales y ajustes en `simulacion.md` §7.1: $L_{inc}/L_{div}=0.99$ (mediana), $\tan\gamma$ lineal en la umbra (exponente 1.05), $B_z(r)$ casi gaussiano (exponente 2.2), y $R/L=1.8$–$2.0$ en casi todas.

**Hinode.** Tres barridos SP *fast map* invertidos con SPINOR-2D (catálogo MODEST): 11692 (2013-03-14, dos barridos) y 11309 (2011-10-07). HMI de las mismas ventanas descargado completo (`data/hmi/descarga_hmi_estado.csv`: 8–10 frames y 64–80 archivos SHARP por barrido). Resultados en [`hinode.md`](hinode.md):

- $B_z$ de Hinode en $\log\tau=-0.8$ coincide con SHARP dentro del 1–6 %.
- $\nabla_h\cdot\mathbf B_h$ de Hinode da $G=490$–$650$ G/Mm en el centro de la umbra; el modelo ajustado a HMI, $570$–$630$ G/Mm.
- La diferencia de $B_z$ entre nodos de la inversión no cumple $\nabla\cdot\mathbf B=0$, y el método de Löptien no da un $z_{div}$ físico con estos barridos.

**Revisión aproximada del barrido 215 con los perfiles invertidos** (la inversión de este barrido no está disponible en los datos recibidos). De este barrido se dispone también de `inverted_profs.1.fits` (perfiles de Stokes ajustados por la inversión). Sin invertir nada, el continuo y el campo por centro de gravedad en las dos líneas de Fe I dan (`analisis_s5s6/revision_215.py`, `resultados/s5s6/revision_215.csv`):

![Revisión 215](figuras/revision_215.png)

| | Perfiles invertidos (6302.5 / 6301.5) | HMI | Tabla de Hinode ($-0.8$) |
|---|---|---|---|
| $R$ [Mm] | 6.80 / 6.78 | 6.75 | — |
| Radio de la umbra [Mm] | 4.58 | — | 4.71 |
| Radio de la penumbra [Mm] | 11.50 | — | 11.52 |
| $B_0$ ajustado [G] | 1869 / 1757 | 2392 | — |
| $B_z$ en $r<3$ Mm [G] | 1517 / 1431 | 2023 (SHARP) | 2072 |

La geometría coincide dentro del 3 %. El campo por centro de gravedad es 22–27 % menor. Ese método pesa el núcleo de la línea, que se forma más alto (cerca de $\log\tau\approx-2$, donde la inversión da 1760 G), y la línea de 6301.5 Å, que se forma aún más arriba, da menos que la de 6302.5 Å. Es coherente con un campo que cae con la altura, pero no es una medida de $L$.

## 5. Modelos de $Z_W$ (S5)

**HMI, 10 ventanas** (`simulacion.md` §8.2, nivel 2): presión sola 280–370 km; con curvatura lineal 320–440 km; con caída exponencial 235–280 km. La curvatura aporta 25–72 km (8–17 % del total).

**Barridos de Hinode** (con $B_0$, $R$, $L$ de HMI; `resultados/s5s6/s5_descomposicion.csv`):

| Barrido | $R/L$ | Nivel 1 | Nivel 2 | Atmósfera (2−1) | $n=-1$ | $n=\infty$ | Umbra E–L |
|---|---|---|---|---|---|---|---|
| 11692 (12:01) | 2.18 | 189 | 382 | +193 | 470 | 268 | 364–402 |
| 11692 (21:00) | 2.09 | 208 | 412 | +204 | 502 | 297 | 396–431 |
| 11309 | 1.97 | 160 | 338 | +179 | 401 | 265 | 319–361 |

Alturas en km. Con el $B_0$ de los perfiles invertidos de 11309 (1869 G, más alto en la atmósfera) la presión sola da 280 km y con $n=-1$, 326 km.

![S5](figuras/s5_descomposicion.png)

**Jerarquía:** la atmósfera real pesa ~190 km; la curvatura, de $-115$ a $+90$ km según la clausura; el modelo de umbra (E–L), ±20 km; la dispersión entre frames, 1–3 km.

## 6. Validación con Löptien y predicción (S6)

**Presión sola contra $z_{press}$** (`simulacion.md` §8.1). En las 5 fechas comunes el nivel 2 da 304–334 km contra 291–381 km de Löptien: diferencia media de $-15$ km, máxima de 47 km. La atmósfera queda validada.

**Curvatura requerida.** Para llegar a $z_{div}$ haría falta $C=1.9$–$4.2\,P_{mag}$. Con el $R/L$ de HMI eso pide $n\approx-0.24$ ($L'\approx-4.2$): el campo del eje se anularía a ~0.7 Mm sobre la fotosfera, lo que no es físico. Con caída lineal el modelo explica el 11–25 %.

**Medida de $L'$ con Hinode.** En lugar de calibrar $n$, se mide con $L'=-1-L\,d\ln G/dz$, donde $G=\nabla_h\cdot\mathbf B_h$ se toma en los tres nodos ([`teoria_s5s6.md`](teoria_s5s6.md) §4). Cambio de $G$ en 100 km hacia arriba, rango intercuartil de 9 variantes (3 radios × 3 pares de nodos):

| Barrido | Medido | Exponencial | Lineal | Löptien |
|---|---|---|---|---|
| 11692 (12:01) | −6.5 a +8.2 % | −2.3 % | 0 % | +7.6 % |
| 11692 (21:00) | −12.4 a +10.1 % | −2.3 % | 0 % | +7.7 % |
| 11309 | −15.6 a −4.4 % | −2.9 % | 0 % | +9.7 % |

![S6](figuras/s6_G_vs_altura.png)

- En 11692 la dispersión entre variantes es mayor que la diferencia entre hipótesis: no se decide.
- En 11309, 8 de 9 variantes dan $G$ cayendo hacia arriba y ninguna llega al +9.7 % que pide Löptien: el $n$ calibrado queda descartado en esa mancha, y se favorece $C<0$.
- $G$ es sistemáticamente máximo en el nodo $-0.8$, el de mejor respuesta de las líneas. Puede ser un efecto de la inversión más que del campo.

**Predicción para el catálogo propio** (`simulacion.md` §8.2): $Z_W=302$–$366$ km con presión sola y 348–436 km con curvatura lineal. No se usa el $n$ calibrado (daría 455–734 km) porque no es físico.

### 6.1 Comparación con la tabla completa de Löptien et al. (2020)

Como no hay datos crudos de Hinode para medir $z_{div}$ nosotros, la tabla 1 de Löptien et al. (2020) se usa como punto de comparación: 24 barridos de Hinode/SP de 12 manchas (2006–2012) con su campo umbral medio en $\log\tau=-0.9$ ($\langle B\rangle$), $z_{div}$ y $z_{press}$. Está transcrita en `data/loptien/loptien2020_tabla1.csv`; la comparación la hace `analisis_s5s6/comparacion_loptien.py` (`resultados/s5s6/comparacion_loptien.csv`).

![Comparación con Löptien](figuras/comparacion_loptien.png)

| | Rango [km] | Media [km] | Pendiente con $B$ [km/kG] |
|---|---|---|---|
| $z_{div}$ de Löptien | 524–685 | 616 | 128 |
| $z_{press}$ de Löptien | 273–555 | 357 | 338 |
| Nuestro modelo, presión sola, con su $\langle B\rangle$ | 301–390 | 327 | 117 |
| Nuestro modelo, $n=-1$, $R/L=1.9$ | 349–461 | 382 | 146 |

1. **Presión sola contra $z_{press}$.** Con el $\langle B\rangle$ de cada observación, nuestro nivel 2 queda a $-30$ km en promedio del $z_{press}$ de Löptien, y dentro de ±50 km en 18 de 24 casos. La mayor diferencia es la mancha más intensa, 10923 (2827 G, $-165$ km): su $z_{press}$ crece con $B$ casi tres veces más rápido que el nuestro (338 contra 117 km/kG), probablemente porque su método usa la presión del gas de la inversión, que baja en umbras más frías y oscuras.
2. **La dependencia con $B$ es la misma que la de $z_{div}$.** La pendiente de $z_{div}$ (128 km/kG) es casi la de nuestro modelo (117–146 km/kG). Lo que separa a $z_{div}$ del modelo de presión es un corrimiento casi constante de $290\pm38$ km (198 a 363 km), que no crece con el campo.
3. **Curvatura requerida en las 24 observaciones.** Para llegar a $z_{div}$ con nuestra atmósfera hace falta $C=1.9$–$4.5\,P_{mag}$ (media 3.2). Con $R/L=1.9$ eso pide $L'=-2.6$ a $-5.5$ ($n=-0.18$ a $-0.38$): en todos los casos un campo del eje que se anularía a $|n|L\approx0.5$–$1.5$ Mm de altura para $L=3$–$4$ Mm. La curvatura con caída lineal explica solo el 14–28 % (media 19 %) de la diferencia.
4. **Nuestros 13 puntos** (10 ventanas de HMI y 3 barridos de Hinode, presión sola) caen sobre la curva del modelo y en la nube de $z_{press}$, todos por debajo de cualquier $z_{div}$.

**Lectura.** Que el faltante sea casi constante y no proporcional a $B^2$ es una pista: una curvatura del modelo autosimilar escala con $P_{mag}$ y daría un faltante creciente con $B$. Un faltante constante apunta más a algo que no depende del campo de la umbra, como la geometría de la penumbra, la referencia de Sol tranquilo o un sesgo propio del método de divergencia. Löptien (2020) llega a una conclusión parecida por otro camino: la curvatura importa más en manchas de campo débil.

### 6.2 Ajuste autosimilar directo con Hinode (NOAA 11692, barridos 0411 y 0412)

Con las inversiones MODEST de los barridos 0411 y 0412 (`inverted_atmos.fits`, continuo y perfiles observados) se ajustó el modelo autosimilar en los propios mapas de Hinode, en cada uno de los tres nodos ($\log\tau=-2,-0.8,0$). Lo hace `analisis_s5s6/hinode_directo.py` (`resultados/s5s6/hinode_directo_*.csv`). Para el barrido 215 (NOAA 11309) la inversión no está disponible en los datos recibidos (la carpeta trae perfiles, miniaturas y el cubo de nivel 1, sin `inverted_atmos.fits`): esa mancha se queda con la revisión aproximada de la sección 4, y la comparación directa Hinode–HMI es la de 11692.

**Sin datos crudos de HMI.** El pipeline original alineaba Hinode con el continuo de HMI y resolvía la ambigüedad de 180° con SHARP. Sin esos archivos:

1. *Posición:* el centro de la mancha se puso a $r=R_\odot\sin\theta$ (con el $\theta$ de la inversión) en la dirección de XCEN/YCEN; para 0411, que no trae cubo de nivel 1, a la misma latitud que 0412. Los radios que salen (umbra 6.83–6.88 Mm, penumbra 16.6–17.3 Mm) son los mismos que daba el pipeline alineado con HMI (6.89–6.92 y 16.6–17.3 Mm).
2. *Ambigüedad:* método radial. Se eligió la convención de $\varphi$ que deja más radial el campo de la penumbra (mediana de $|\cos|$ = 0.97, contra 0.72 de la siguiente), luego en cada píxel el vector que apunta hacia adentro (polaridad negativa), y a menos de 3 Mm del centro el más vertical.
3. *Limpieza:* en el núcleo oscuro de la umbra los nodos $-2$ y $0$ tienen píxeles ruidosos que bajan $B_z$ a la mitad. Se descartan los que se apartan más de 20° o 500 G del mediano de su vecindario de 5×5 (20 % de los píxeles en $-2$ y $-0.8$, 45–50 % en $0$).

![Hinode directo frente a HMI y Löptien](figuras/hinode_directo.png)

| | $B_0$ [G] | $R$ [Mm] | $L$ [Mm] | $R/L$ | $Z_W$ presión [km] | $Z_W$, $n=-1$ [km] |
|---|---|---|---|---|---|---|
| 0411, HMI (pipeline original) | 2757 | 9.42 | 4.32 | 2.18 | 382 | 470 |
| 0411, Hinode $\log\tau=-0.8$ | 2678 ± 31 | 9.84 | 4.12 ± 0.19 | 2.39 | 372 | 473 |
| 0411, Hinode $\log\tau=0$ | 2619 ± 52 | 9.34 | 3.91 ± 0.19 | 2.39 | 365 | 464 |
| 0412, HMI (pipeline original) | 3007 | 8.97 | 4.29 | 2.09 | 412 | 503 |
| 0412, Hinode $\log\tau=-0.8$ | 2609 ± 42 | 9.94 | 4.07 ± 0.26 | 2.44 | 364 | 466 |
| 0412, Hinode $\log\tau=0$ | 2731 ± 78 | 9.38 | 4.06 ± 0.33 | 2.31 | 379 | 476 |
| Löptien (2020), recta en $\langle B\rangle$ = 2.62 kG | | | | | $z_{press}$ = 470 | $z_{div}$ = 659 |

$Z_W$ con atmósfera de Maltby (nivel 2). $L$ es $L_{inc}$, de la inclinación en la umbra.

1. **S4/S5: Hinode reproduce a HMI.** $B_0$ queda 3–13 % por debajo, $R$ y $L$ dentro del 10 %, y $Z_W$ a 10–50 km, con y sin curvatura. La sensibilidad a la limpieza y a girar ±30° la posición supuesta (`hinode_directo_sensibilidad.py`) mueve $B_0$ unos ±150 G en $-0.8$ y hasta ±300 G en $0$, y $L$ ±0.3 Mm: el nodo $-0.8$ es el más estable, como en Löptien.
2. **Frente a Löptien.** Con el $\langle B\rangle$ umbral de Hinode en $\log\tau=-0.8$ (2.62 kG, la cantidad que tabula Löptien), su recta da $z_{press}=470$ km y $z_{div}=659$ km. La presión sola de Hinode queda ~100 km por debajo de esa recta y el modelo con $n=-1$ ~190 km por debajo de $z_{div}$: el mismo faltante de la sección 6.1, ahora con $B_0$, $R$ y $L$ medidos con Hinode y no con HMI.
3. **S6 con tres alturas.** $L$ casi no cambia entre nodos: $L'=0.7\pm0.9$ (0411) y $0.3\pm1.4$ (0412) con el error estadístico, y entre $-0.9$ y $2.9$ en todas las variantes de limpieza y posición. Lo que haría falta para llegar a $z_{div}$ ($L'\approx-4$) queda a 5.2σ y 3.0σ y fuera de todas las variantes. $n=-1$ ($L'=-1$) queda a 1.9σ y 0.9σ. Tampoco $B_0$ cae con la altura como pide el modelo ($dB_0/dz=-B_0/L\approx-0.65$ G/km): se mide $+0.24\pm0.21$ y $-0.06\pm0.29$ G/km, con variantes entre $-1.9$ y $+1.1$. Entre $z=0$ y $z\approx210$ km, el campo del eje de la umbra es más uniforme en altura de lo que dice su inclinación.
4. **$L_{div}$ con Hinode no sirve en estos mapas.** La divergencia del campo horizontal en el centro amplifica el ruido de los nodos: $L_{div}$ da 3–5 Mm en $-0.8$, pero con errores de 1–3 Mm, y no tiene sentido en $-2$ y $0$. Por eso aquí se usa $L_{inc}$.

## 7. Discusión

1. **¿Qué tan grande es la curvatura frente a la presión?** Con el modelo autosimilar y el $R/L$ medido, $|C|\approx0.5\,P_{mag}$: el mismo orden que la presión, como dice Löptien (2018), pero el signo depende de la clausura y en el caso favorable solo suma 60–90 km.
2. **¿Por qué no alcanza?** Candidatos: (a) la curvatura fuerte está en la penumbra, donde el campo se inclina 2–3 veces más que el modelo gaussiano; (b) $z_{div}$ tiene su propio sesgo (error de ~100 km según Löptien); (c) derivadas tomadas sobre $\tau=1$ y no sobre un plano.
3. **¿Qué suposición pesa más?** La clausura vertical ($n$ o $L'$), seguida de la atmósfera. El perfil gaussiano y la simetría cilíndrica describen bien la umbra (exponentes 1.05 y 2.2), no la penumbra.

## 8. Conclusiones

- La presión magnética más una atmósfera realista explica $Z_W\approx300$–$400$ km y reproduce el $z_{press}$ de Löptien sin parámetros libres.
- La ley de Gauss en una capa mide bien $L$ ($L\approx R/2$), y Hinode lo confirma independientemente. El ajuste autosimilar hecho directamente en los mapas de Hinode da los mismos $B_0$, $R$, $L$ y $Z_W$ que HMI en 11692.
- La curvatura depende de $L'$, que una capa no mide. Con tres nodos de Hinode en 11692, $L'$ sale entre $-1$ y $3$ y descarta el $L'\approx-4$ que haría falta para alcanzar el $z_{div}$ de Löptien. La tabla de $G$ del pipeline original apunta a lo mismo en 11309, pero esa mancha no se pudo ajustar directamente.
- El modelo autosimilar de la umbra no explica $z_{div}-z_{press}$. Frente a las 24 observaciones de Löptien, el faltante es de ~290 km y casi no depende del campo, lo que apunta a la penumbra o al método más que a la curvatura de la umbra.

## Pendientes

- Repetir el ajuste directo de 11692 con el alineado y la ambigüedad de SHARP, si se consiguen los recortes de HMI (`data/raw/H11692_0411`, `H11692_0412`), para cerrar el error sistemático de la sección 6.2.
- Error de $G$ por nodo con bootstrap sobre píxeles (también necesita los datos crudos).
- Decidir qué $B$ entra en la presión: $B_0$ del eje (lo que pide la deducción) o el promedio umbral (lo que tabula Löptien).

## Referencias

Jackson (1962) cap. 10; Solanki (2003) §2.5, §3.7, §4.4; Löptien et al. (2018) A&A 619, A42; Löptien et al. (2020) A&A 635, A202; Maltby et al. (1986) ApJ 306, 284; Bobra et al. (2014) Sol. Phys. 289, 3549; Rees & Semel (1979) A&A 74, 1 (centro de gravedad); Castellanos Durán et al. (2024), catálogo MODEST.
