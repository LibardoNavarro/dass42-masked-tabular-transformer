# Guion de exposición — Parte 3: Tabular Transformer y preentrenamiento

Guion de apoyo para la parte del Integrante 3 en la exposición del proyecto. Todas las cifras provienen del cuaderno `notebooks/03_integrante3_transformer_preentrenamiento.ipynb`, calculadas en `val`. El conjunto `test` no se ha usado.

Duración sugerida: 4 a 5 minutos, 6 diapositivas. Ajustar al tiempo que asigne el equipo.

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

## Diapositiva 4. Cómo se entrenó y cómo se sabe que es estable

**Mensaje:** decisiones estándar del curso, fijadas antes de entrenar, y resultados informados como media y dispersión entre semillas.

- AdamW, *dropout* 0,1, decaimiento de pesos, recorte de gradiente y parada temprana (Sesión 1).
- Criterio de parada fijado de antemano: entropía cruzada en celdas ocultas sobre las 12 máscaras congeladas de validación.
- Modelo pequeño: 135 336 parámetros. Cada corrida tarda entre 2 y 4 minutos en una GPU L4 de Colab.
- Cinco semillas: entropía cruzada 0,9877 ± 0,0014. Se informa la media y la dispersión, no el mejor caso.
- Figura: `figures/07_curvas_preentrenamiento.png`.

**Conexión con el curso:** regularización y parada temprana, y uso de varias semillas (Sesión 1).

## Diapositiva 5. Resultado principal

**Mensaje:** el modelo mejora al prorrateo en todos los escenarios; la ventaja crece cuanto más falta, pero no alcanza el umbral clínico cuando falta una subescala entera.

Figura: `figures/08_mae_por_escenario.png`. Cifras para decir en voz alta (error absoluto medio en puntos, escala 0–42, media de 5 semillas):

| Situación | Modelo | Prorrateo |
|---|---|---|
| Falta el 20 % al azar | 0,8 a 1,0 | 0,9 a 1,2 |
| Falta el 75 % al azar | 2,9 a 3,2 | 4,0 a 4,8 |
| Solo se respondieron 10 preguntas | 3,4 a 3,7 | 4,5 a 5,1 |
| Falta toda la subescala de Depresión | 5,6 | 10,5 |
| Falta toda la subescala de Ansiedad | 4,1 | 8,3 |
| Falta toda la subescala de Estrés | 3,7 | 8,7 |

- El umbral clínico es de 2 puntos. El modelo queda por debajo cuando falta hasta el 40 % al azar; no cuando falta una subescala completa.
- Honestidad en la comparación: frente a una referencia más exigente (prorrateo global), cuando falta toda la subescala de Depresión el modelo tiene menor error medio (5,6 frente a 6,5), pero deja dentro del umbral al mismo porcentaje de personas (23 % frente a 24 %).

**Tres comprobaciones que se pueden mencionar si hay tiempo** (3 semillas cada una):

- Viendo solo los 42 ítems, igual que el prorrateo, el modelo sigue ganando: 2,50 frente a 3,41 puntos de error medio. La mejora no se debe a que tenga más información.
- Un modelo cuatro veces más grande no reduce el error (2,40 en todos los tamaños). Se conserva el pequeño.
- Dar al modelo la posición en que se presentó cada pregunta ayuda solo en el escenario de abandono, y poco (0,05 puntos).

## Diapositiva 6. Qué mira el modelo, límites y siguiente paso

**Mensaje:** la atención es coherente con la estructura del cuestionario, pero no es una explicación causal.

- Figuras: `figures/10_mapa_atencion_capa1.png` y `figures/11_mapa_atencion_capa3.png`.
- En la primera capa, cada pregunta atiende entre 3 y 4 veces más a las de su propia subescala; los pesos más altos unen pares de preguntas de enunciado casi equivalente. En la última capa la atención es casi uniforme.
- **Advertencia que debe decirse literalmente:** mayor atención significa mayor peso en esa operación, no una prueba de importancia causal.

**Límites que conviene decir antes de que los pregunten:**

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
| ¿Cuánto costó entrenar? | Cada modelo base tarda entre 2 y 4 minutos en una GPU L4 de Colab. Las 26 corridas del estudio suman 114 minutos de entrenamiento. |
| ¿Por qué no un modelo más grande? | Se probaron cuatro tamaños con tres semillas cada uno. El error del puntaje fue el mismo (2,40 puntos); la regla fijada de antemano era conservar el más pequeño si la ventaja no superaba el ruido entre semillas. |

## Referencias para citar

- Vaswani, A., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems, 30*. (Autoatención; Sesión 5 del curso.)
- Devlin, J., Chang, M.-W., Lee, K., y Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*. (Preentrenamiento por enmascaramiento.)
- Dosovitskiy, A., et al. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. *ICLR 2021*. (ViT; Sesión 6 del curso.)
- Xiong, R., et al. (2020). On layer normalization in the Transformer architecture. *Proceedings of ICML 2020*. (*Pre-Norm* frente a *Post-Norm*.)
- Lovibond, S. H., y Lovibond, P. F. (1995). *Manual for the Depression Anxiety Stress Scales* (2.ª ed.). Psychology Foundation of Australia. (Cuestionario DASS-42.)

Antes de la exposición conviene comprobar los datos de cada referencia contra la fuente original.
