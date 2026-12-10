# Teoría y procedimiento

## Teoría

**Modelo autosimilar (Schlüter–Temesváry).** El campo de la mancha es un tubo con simetría
axial cuyo perfil radial conserva la forma con la altura:

$$B_z(r,z)=B_0(z)\,e^{-r^2/R(z)^2},\qquad B_0(z)\,R(z)^2=\text{cte}.$$

Con $\nabla\cdot\mathbf B=0$, cerca del eje la inclinación crece linealmente con $r$:

$$\tan\gamma=\frac{B_r}{B_z}=\frac{r}{2L},\qquad L=-\frac{B_0}{\partial_zB_0},$$

así que un mapa vectorial a una sola altura da tres números: $B_0$ y $R$ (gaussiana de
$B_z$) y $L$, la escala de altura del campo, que se obtiene por dos caminos:
$L_{inc}$ (pendiente de $\tan\gamma$ en la umbra) y $L_{div}$ (ley de Gauss en el centro,
$\nabla_h\cdot\mathbf B_h=B_z/L$).

**Balance horizontal y depresión de Wilson.** A una misma altura, la presión de afuera
equilibra la del eje más la magnética y la tensión de las líneas curvadas:

$$p_{ext}=p_{eje}+\frac{B_0^2}{2\mu_0}+C(B_0,R,L,n).$$

$C$ es la integral de curvatura del modelo y depende de cómo varía $B_0$ con la altura
(familia $n$; $n=-1$ es la usada por Löptien et al. 2018). El déficit de presión
$\Delta p$ se convierte en una diferencia de altura de la superficie τ = 1, $Z_W$, con
atmósferas de umbra (Maltby et al. 1986, modelo M) y de Sol tranquilo (Modelo S): es el
"nivel 2" del proyecto principal. Con $C=0$ se obtiene la depresión por presión sola, el
análogo de $z_{press}$ de Löptien et al. (2020); con $n=-1$, el análogo de $z_{div}$.

**Variación de L con la altura.** Si $B_0(z)$ sigue la familia $n$,
$L(z)=L_0+z/n$ y $L'=dL/dz=1/n$. Con los tres nodos de la inversión (log τ = −2, −0.8, 0)
a alturas distintas, $L'$ se mide directamente. Löptien et al. (2020) implican
$L'\approx-4.09$.

## Procedimiento

1. **Identificar los archivos** (`analisis/identificar_archivos.py`): `OBINP` y θ de
   `inverted_atmos.fits`, forma del arreglo del resto, y huella de contenido para marcar
   copias repetidas.
2. **Evaluar cada mancha** (`evaluar_campo`, `veredicto`):
   - umbra: continuo < 0.5 suavizado 2 px, con un cierre morfológico de 1″ para que un
     puente de luz angosto no parta la umbra;
   - penumbra: continuo suavizado < 0.9; radio equivalente de su área;
   - fracción de un disco de ese radio, centrado en la umbra, que cae fuera del campo;
   - **no usable** si hay más de 2 núcleos, o si el 2.º supera el 25 % del 1.º, o si más
     del 20 % del disco queda fuera; **usable con reservas** si queda fuera más del 2 %.
   En los barridos del 2011-05-06 se analiza cada mitad del campo por separado.
3. **Orientación y posición en el disco** (no hay coalineado con HMI para estos barridos):
   - columnas hacia el oeste (0.297″), filas hacia el norte (0.320″);
   - comprobación con la asimetría de la penumbra (`lado_centro`): el lado que mira al
     centro del disco tiene $|\cos\gamma|$ mayor. La dirección medida coincide con la del
     apuntado dentro de 15–25° en 0139, 0215 y 0412, lo que confirma la orientación;
   - distancia al centro del disco: θ de la inversión ($r=R_\odot\sin\theta$);
   - dirección: XCEN/YCEN en 0412 y 0215; en 0411, la latitud de 0412. En 0139/0140 el
     XCEN de 0140 no concuerda con el de 0139 (difieren en 151″ con las manchas en los
     mismos píxeles), así que la dirección del centro del campo se ajusta para que las dos
     manchas tengan el lado-centro medido. Residuo: 1.4° (0139) y 0.1° (0140). 11203 queda
     en N13–14°, W22–24° (μ = 0.87–0.88).
4. **Marco local** (`procesar`): limpieza de píxeles ruidosos (γ o B a más de 20° o
   500 G del mediano 5×5), convención de φ que deja más radial la penumbra, ambigüedad de
   180° por el método radial (y el vector más vertical a menos de 3 Mm del centro),
   $(B_x,B_y,B_z)$ heliográficos y remapeo a un plano tangente con píxeles de 200 km.
5. **Ajuste** (`src/perfiles.ajustar_mancha`): promedios en anillos de $B_z$ y $B_r$
   hasta el radio de la penumbra, gaussiana → $B_0$, $R$; $\tan\gamma$ en la umbra →
   $L_{inc}$; divergencia horizontal en el centro → $L_{div}$. Los píxeles fuera del campo
   son NaN y no entran en los anillos.
6. **Prueba de recorte:** 0412 (completa) se corta al oeste a la misma distancia relativa
   que 11203 en 0139 (0.70 radios de penumbra, ~10 % del disco fuera) y se ajusta de nuevo.
7. **$Z_W$ y $L'$** (`profundidad_y_gradiente`): $Z_W$ en cada nodo con presión sola y con
   curvatura ($n=-1$ y exponencial), y $L'$ por mínimos cuadrados de $L$ contra la altura
   de cada nodo sobre τ = 1 ($z_{rel}$, integración hidrostática con la $T$ invertida).
8. **Comparación:** con el ajuste de HMI del proyecto principal (0411, 0412, 0215) y con la
   recta $z(B_{av})$ de la tabla 1 de Löptien et al. (2020).

## Limitaciones

- θ es un único valor por barrido. En el campo de 204″ del 2011-05-06 se asigna al centro
  del campo; un error de 1° en θ cambia μ en ~0.007.
- La variante "cielo" (sin proyección) es la cota del error de geometría: $B_0$ baja
  7–14 % y $L$ 20–29 %.
- $L_{div}$ en los nodos −2 y 0 tiene errores grandes (el núcleo de la umbra es ruidoso en
  esos nodos); para $L'$ se usa $L_{inc}$.
- El NOAA de la mancha del este del 2011-05-06 no está confirmado (sin acceso al catálogo
  SRS desde este entorno). La del oeste se identifica como 11203 por el catálogo del
  proyecto principal.
