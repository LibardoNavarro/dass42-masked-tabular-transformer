# Guion de exposición — Parte 3: Tabular Transformer y preentrenamiento

Guion de apoyo para la parte del Integrante 3 en la exposición del proyecto. Acompaña a las diapositivas de `docs/presentacion/integrante3_diapositivas.md`, con la misma numeración. Todas las cifras provienen del cuaderno `notebooks/03_integrante3_transformer_preentrenamiento.ipynb`, calculadas en `val`. El conjunto `test` no se ha usado.

Duración sugerida: 7 a 8 minutos, 8 diapositivas. Si el tiempo es menor, las diapositivas 7 y 8 pueden resumirse en una frase cada una; la 4 y la 6 (entrenamiento, generalización y sobreajuste) no deben omitirse. Ajustar al tiempo que asigne el equipo.

## Diapositiva 1. Qué problema resuelve esta parte

**Mensaje:** el modelo aprende a completar un cuestionario incompleto, y con eso se estima el puntaje.

- Una persona respondió solo una parte de las 42 preguntas del DASS-42. Se quiere estimar su puntaje de Depresión, Ansiedad y Estrés.
- El modelo no predice el puntaje directamente: reconstruye las respuestas que faltan. El puntaje se arma con las respuestas observadas más el valor esperado de las ocultas.
- Referencia: el prorrateo clínico (promediar los ítems respondidos de la subescala).

**Conexión con el curso:** ninguna todavía; es el planteamiento.

## Diapositiva 2. Cada pregunta es una ficha

**Mensaje:** el cuestionario se trata como una secuencia de fichas, igual que los parches de una imagen en el ViT.

- 59 fichas: 42 ítems DASS, 10 ítems de personalidad (TIPI) y 7 variables demográficas.
- Cada ficha = embedding de identidad (qué pregunta es) + embedding de valor (qué se respondió). Es la tabla de embeddings de la Sesión 6: cada respuesta posible es una fila de la tabla.
- Una pregunta oculta entra con el valor especial `[MASK]`: el modelo sabe qué pregunta falta, pero no su respuesta.
- **Sin codificación posicional.** En la Sesión 5 se añade porque el orden de las palabras importa. Aquí las columnas de una tabla no tienen orden; la identidad de cada pregunta ya la distingue.

**Conexión con el curso:** ficha y tabla de embeddings (Sesión 6); codificación posicional (Sesión 5).

## Diapositiva 3. Autoatención y preentrenamiento por enmascaramiento

**Mensaje:** la atención permite que una pregunta oculta "consulte" a las que sí se respondieron.

- Autoatención con consultas, claves y valores, misma notación del curso:
  Atención(Q, K, V) = softmax(QKᵀ / √d_k) · V. Cuatro cabezas, tres capas.
- Bloque del codificador: normalización → atención → suma residual, y lo mismo con la red *feed-forward*. Es el orden del bloque del ViT visto en la Sesión 6 (*Pre-Norm*).
- **Lo que el curso no cubrió y hay que explicar:** el preentrenamiento por enmascaramiento. En cada lote se ocultan respuestas al azar y el modelo se entrena para reconstruirlas. No necesita etiquetas externas: las propias respuestas son el objetivo. Es la misma idea con la que se entrena BERT en texto.
- La pérdida es la entropía cruzada calculada solo en las celdas ocultas.

**Conexión con el curso:** atención Q, K, V y multi-cabeza (Sesión 5); bloque del ViT (Sesión 6).

## Diapositiva 4. Cómo se entrenó

**Mensaje:** decisiones estándar del curso, fijadas antes de entrenar; el entrenamiento es corto, estable y se informa con media y dispersión entre semillas.

- Optimizador AdamW, tasa de aprendizaje 5·10⁻⁴ constante, decaimiento de pesos 0,01, *dropout* 0,1, recorte de gradiente a 1,0, lotes de 256 (Sesión 1).
- En cada lote se sortean máscaras nuevas: el modelo nunca ve dos veces a la misma persona con las mismas respuestas ocultas. Actúa como regularización.
- Parada temprana con paciencia de 12 épocas y un máximo de 150. Criterio fijado de antemano: entropía cruzada en celdas ocultas sobre las 12 máscaras congeladas de validación.
- Curvas (figura, semilla 42): la pérdida de entrenamiento y la de validación bajan juntas en las diez primeras épocas y después muy despacio. El círculo marca la mejor época (la 63) y la franja gris, las 12 épocas de paciencia que se descartan. La mejor época está entre la 36 y la 90 según la semilla, lejos del máximo.
- Cinco semillas: entropía cruzada 0,9877 ± 0,0014. El modelo acierta la respuesta exacta en el 56 % de las celdas ocultas (hay cuatro opciones de respuesta).
- Modelo pequeño: 135 336 parámetros. Cada modelo base tardó entre 147 y 313 segundos (de 2,5 a 5 minutos) en una GPU L4 de Colab, contando la validación de cada época; solo el entrenamiento, entre 97 y 206 segundos.
- Figura: `figures/07_curvas_semilla_42.png`. De respaldo (diapositiva 4b): `figures/07_curvas_preentrenamiento.png`, con la validación de las cinco semillas superpuestas; todas recorren la misma trayectoria y difieren en cuándo se detuvo cada una. El cuaderno tiene además una figura por semilla (`figures/07_curvas_semilla_43.png` a `_46.png`).

**Conexión con el curso:** AdamW, regularización, parada temprana y uso de varias semillas (Sesión 1).

## Diapositiva 5. Resultado principal

**Mensaje:** el modelo mejora al prorrateo en todos los escenarios; la ventaja crece cuanto más falta, pero no alcanza el umbral clínico cuando falta una subescala entera.

Figura: `figures/16_mae_por_familia.png` (barras por familia de escenarios, con la reducción en porcentaje sobre cada pareja). De respaldo (diapositiva 5b): `figures/15_mae_mapa_escenario_subescala.png`, con el detalle por escenario y subescala; el detalle con la dispersión entre semillas está en `figures/08_mae_por_escenario.png`. Cifras para decir en voz alta (error absoluto medio en puntos, escala 0–42, media de 5 semillas):

| Situación | Modelo | Prorrateo |
|---|---|---|
| Falta el 20 % al azar | 0,8 a 1,0 | 0,9 a 1,2 |
| Falta el 75 % al azar | 2,90 a 3,15 | 4,0 a 4,8 |
| Solo se respondieron 10 preguntas | 3,4 a 3,7 | 4,5 a 5,1 |
| Falta toda la subescala de Depresión | 5,6 | 10,5 |
| Falta toda la subescala de Ansiedad | 4,1 | 8,3 |
| Falta toda la subescala de Estrés | 3,7 | 8,7 |

- El umbral clínico es de 2 puntos. El modelo queda por debajo cuando falta hasta el 40 % al azar; no cuando falta una subescala completa.
- Honestidad en la comparación: frente a una referencia más exigente (prorrateo global), cuando falta toda la subescala de Depresión el modelo tiene menor error medio (5,58 frente a 6,45), pero deja dentro del umbral al mismo porcentaje de personas (24,1 % en ambos casos).

## Diapositiva 6. Generalización y sobreajuste

**Mensaje:** el modelo rinde casi igual en personas nuevas que en las de entrenamiento, y no hay señal de sobreajuste en el punto en que se detuvo.

Cuatro comprobaciones, todas con los modelos ya guardados salvo la última:

- **Brecha entre entrenamiento y validación.** El mismo modelo se evalúa en personas de `train` y de `val` con máscaras del mismo tipo. La entropía cruzada es 0,0083 ± 0,0007 mayor en `val` (0,8 %) y el error del puntaje, 0,021 ± 0,002 puntos mayor (0,9 %). La ventaja sobre el prorrateo es de 1,0 punto: unas 50 veces esa brecha.
- **Después de la mejor época.** En las 12 épocas siguientes la pérdida de entrenamiento sigue bajando y la de validación no sube de forma apreciable en ninguna semilla. La parada temprana se activó porque las mejoras eran menores que las oscilaciones, no porque el modelo memorizara.
- **Capacidad.** El modelo ancho (467 112 parámetros) ajusta mejor `train` y su brecha es un tercio mayor (0,0111 frente a 0,0083), sin reducir el error en `val`. La capacidad extra se gasta en las personas ya vistas.
- **Cantidad de datos.** Se entrenaron 9 modelos adicionales con el 12,5 %, el 25 % y el 50 % de `train`. Con 3 022, 6 044, 12 088 y 24 176 personas el error en `val` es 2,458, 2,431, 2,409 y 2,397 puntos. Cada duplicación aporta menos que la anterior; con la octava parte de los datos se conserva una reducción del 28 % frente al prorrateo.

Figuras: `figures/12_brecha_generalizacion.png` y `figures/13_curva_aprendizaje_datos.png`.

**Límite que debe decirse:** la época de parada se eligió con `val`, así que la brecha frente a datos nunca usados puede ser algo mayor; solo la evaluación final en `test` la mide.

**Conexión con el curso:** sobreajuste, capacidad del modelo, regularización y parada temprana (Sesión 1).

## Diapositiva 7. De dónde viene la mejora

**Mensaje:** la ventaja procede de cómo el modelo aprovecha los 42 ítems, no del tamaño del modelo ni de la información adicional.

Figura: `figures/19_aporte_auxiliares.png` (prorrateo, modelo solo con los 42 ítems y modelo base, por familia). De respaldo (diapositiva 7b): `figures/20_variantes_diferencias.png`, con la diferencia de cada variante frente a la base y la franja de ruido de época.

Comparaciones con 3 semillas cada una:

- Viendo solo los 42 ítems, igual que el prorrateo, el modelo sigue ganando: 2,50 frente a 3,41 puntos de error medio. Conserva el 90 % de la ventaja: la mayor parte de la mejora no se debe a la información adicional.
- Un modelo cuatro veces más grande no reduce el error (2,40 en todos los tamaños). Se conserva el pequeño por parsimonia.
- Dar al modelo la posición en que se presentó cada pregunta ayuda solo en el escenario de abandono, y poco (0,045 puntos, menos del 2 %).
- Ocultar subescalas completas durante el entrenamiento y añadir un término ordinal a la pérdida no producen una mejora distinguible del ruido.
- Por género, lengua materna y edad, la reducción frente al prorrateo es del 28 % al 30 % en todos los grupos.

**Conexión con el curso:** comparación honesta con media y dispersión entre semillas (Sesión 1).

## Diapositiva 8. Qué mira el modelo, límites y siguiente paso

**Mensaje:** la atención es coherente con la estructura del cuestionario, pero no es una explicación causal.

- Figuras: `figures/10_mapa_atencion_capa1.png` y `figures/11_mapa_atencion_capa3.png`. De respaldo (diapositiva 8b): `figures/25_sesgo_por_severidad.png`, para la pregunta sobre el límite principal; y `figures/27_atencion_por_capa.png`, con la preferencia por la propia subescala capa a capa.
- En la primera capa, cada pregunta atiende entre 3,3 y 4,2 veces más a las de su propia subescala; los pesos más altos unen pares de preguntas de enunciado casi equivalente. En la última capa esa preferencia se atenúa (entre 1,1 y 1,5 veces), pero no desaparece.
- **Advertencia que debe decirse literalmente:** mayor atención significa mayor peso en esa operación, no una prueba de importancia causal.

**Límites que conviene decir antes de que los pregunten:**

- **El más importante para un uso clínico: sesgo hacia el centro de la escala.** El modelo sobreestima los puntajes bajos y subestima los altos. En el nivel extremadamente severo subestima 1,0 punto cuando quedan ítems de la subescala y 4,2 puntos cuando falta completa. Afecta justo a las personas de mayor interés clínico.
- Todas las cifras son de validación; `test` se evalúa una sola vez al final.
- Las máscaras son simuladas. En un cuestionario real, omitir una pregunta puede depender de lo que la persona habría respondido.
- La dispersión entre semillas mide la estabilidad del entrenamiento, no la incertidumbre por persona; los intervalos de confianza son parte de la evaluación final.

**Siguiente paso:** la Fase 2 ajusta estos cinco modelos con una pérdida sobre el puntaje, y la ablación compara con un modelo idéntico sin preentrenar y con el mismo presupuesto de cómputo.

## Preguntas probables y respuesta breve

| Pregunta | Respuesta |
|---|---|
| ¿Por qué no hay codificación posicional? | Las columnas de una tabla no tienen orden. La identidad de cada pregunta se aprende con un embedding propio. |
| ¿Por qué *Pre-Norm*? | Es el orden del bloque del ViT del curso. En la literatura se asocia a un entrenamiento más estable (Xiong et al., 2020). En este proyecto no se comparó con la variante que normaliza después. |
| ¿Por qué entropía cruzada si las respuestas son ordinales? | Cada respuesta se trata como una de 4 categorías. El orden se recupera al calcular el valor esperado. Se probó añadir un término ordinal a la pérdida y el error del puntaje no cambió (2,40 en ambos casos). |
| ¿El modelo ve la respuesta que debe predecir? | No. La celda oculta entra como `[MASK]`. Hay una prueba automática: cambiar el valor real de una celda oculta no cambia la salida. |
| ¿Se usó `test`? | No. Toda decisión se tomó con `val`. `test` se evalúa una sola vez al final. |
| ¿La comparación con el prorrateo es justa? | El prorrateo solo usa los ítems DASS; el modelo base usa además TIPI y demografía. Por eso se entrenó una variante que ve solo los 42 ítems: su error es 2,50 frente a 3,41 del prorrateo. Unas nueve décimas partes de la ventaja se conservan. |
| ¿Por qué el error es tan alto cuando falta una subescala? | Hay que predecir 14 respuestas sin ninguna de ese constructo. El modelo usa las otras dos subescalas, que están correlacionadas pero miden cosas distintas. |
| ¿Los mapas de atención explican el modelo? | No. Indican de dónde toma información cada ficha en una capa. No prueban que esa información determine la predicción. |
| ¿Cuánto costó entrenar? | Cada modelo base tardó entre 2,5 y 5 minutos en una GPU L4 de Colab, contando la validación de cada época. Las 26 corridas del estudio suman 114 minutos de entrenamiento (182 con la validación); las 9 corridas de la curva por tamaño de datos, 32,5 minutos en una GPU T4 (83 con la validación). |
| ¿Por qué no un modelo más grande? | Se probaron cuatro tamaños, hasta 599 592 parámetros, con tres semillas cada uno. Los modelos mayores no reducen el error del puntaje en `val` (2,40 puntos en todos). El más ancho amplía la brecha entre `train` y `val` un tercio sin reducir ese error. Se conserva el de 135 336 parámetros por parsimonia. |
| ¿Hay sobreajuste? | No en el punto de parada. El error del puntaje es solo 0,021 puntos mayor en `val` que en `train` (0,9 %), y la pérdida de `val` no sube de forma apreciable en las 12 épocas posteriores a la mejor en ninguna semilla. |
| ¿Mejoraría con más datos? | Poco. Con la octava parte de los datos el error es 2,458 puntos y con todos, 2,397; cada duplicación aporta menos que la anterior. |
| ¿Funciona igual en todos los grupos de personas? | Por género, lengua materna y edad la reducción frente al prorrateo es del 28 % al 30 %. Pero el modelo subestima los puntajes más altos: 1,0 punto en el nivel extremadamente severo, y 4,2 cuando falta la subescala completa. |

## Referencias para citar

- Vaswani, A., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems, 30*. (Autoatención; Sesión 5 del curso.)
- Devlin, J., Chang, M.-W., Lee, K., y Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*. (Preentrenamiento por enmascaramiento.)
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*. (ViT; Sesión 6 del curso.)
- Xiong, R., et al. (2020). On layer normalization in the Transformer architecture. *Proceedings of ICML 2020*. (*Pre-Norm* frente a *Post-Norm*.)
- Lovibond, S. H., y Lovibond, P. F. (1995). *Manual for the Depression Anxiety Stress Scales* (2.ª ed.). Psychology Foundation of Australia. (Cuestionario DASS-42.)

Antes de la exposición conviene comprobar los datos de cada referencia contra la fuente original.
