# Guion de exposición — Parte 3: Tabular Transformer y preentrenamiento

Guion de la parte del Integrante 3 en la exposición del proyecto. Acompaña a las diapositivas de `docs/presentacion/integrante3_diapositivas.md`, en el mismo orden. Todas las cifras provienen del cuaderno `notebooks/03_integrante3_transformer_preentrenamiento.ipynb`, calculadas en `val`. El conjunto `test` no se ha usado.

## Cómo usar este guion

- Cada diapositiva tiene un bloque **Texto para decir**. Está escrito para decirse en voz alta tal como está: leído de corrido cubre la parte completa, de principio a fin.
- **Señalar** indica qué mostrar en la figura mientras se habla.
- Las cifras del texto están redondeadas para decirlas en voz alta; las exactas están en la diapositiva.
- Duración: unos 9 minutos a ritmo normal (unas 1 330 palabras). El tiempo de cada diapositiva es orientativo. Con las versiones de una frase de la sección «Si el tiempo es menor» baja a unos 6 minutos.
- Las diapositivas no llevan número en el título ni en la página, porque las partes del equipo se unen después en una sola presentación. La numeración de este guion es el orden dentro de la parte; cada sección indica el **título en pantalla** de su diapositiva.
- Las diapositivas de respaldo están al final, después de la separadora «Diapositivas de respaldo». No se presentan; se abren solo si hay una pregunta. Se identifican por su título («Respaldo: …»).

## Diapositiva 1. Presentación de la parte (55 s)

**Título en pantalla:** «Tabular Transformer y preentrenamiento autosupervisado»

**Idea que debe quedar:** qué pregunta responde esta parte y qué se va a mostrar; el modelo aprende a completar un cuestionario incompleto, y con eso se estima el puntaje.

**Texto para decir:**

> Mi parte es la tercera: el modelo principal del proyecto, un Tabular Transformer, y su preentrenamiento.
>
> La pregunta es si un modelo que solo aprende a completar un cuestionario incompleto estima los puntajes mejor que el prorrateo clínico.
>
> El problema es este. Una persona respondió solo una parte de las 42 preguntas del DASS-42 y queremos estimar sus puntajes de Depresión, Ansiedad y Estrés. El modelo no predice el puntaje directamente: estima la respuesta de cada pregunta que falta, y el puntaje se calcula con las respuestas que sí están más las estimadas.
>
> La referencia es el prorrateo clínico, que rellena lo que falta con el promedio de las preguntas respondidas de la misma subescala.
>
> Voy a mostrar cuatro cosas: cómo es el modelo, cómo se entrenó, qué resultado obtiene frente al prorrateo y cuáles son sus límites.

**Señalar:** la pregunta y, al final, la línea del recorrido.

## Diapositiva 2. Cada pregunta es una ficha (55 s)

**Título en pantalla:** «Cada pregunta es una ficha»

**Idea que debe quedar:** el cuestionario se trata como una secuencia de fichas, igual que las palabras de una frase en un modelo de lenguaje.

**Texto para decir:**

> Para que un Transformer lea una tabla, cada columna se convierte en una ficha, del mismo modo que cada palabra de una frase es una ficha para un modelo de lenguaje.
>
> Son 59 fichas: las 42 preguntas del DASS, 10 preguntas de personalidad y 7 datos demográficos. Cada ficha es la suma de dos vectores aprendidos: uno indica qué pregunta es y el otro qué se respondió.
>
> Si una respuesta falta, en lugar de su valor entra un símbolo especial, MASK. El modelo sabe cuál pregunta falta, pero no qué se respondió. A la salida entrega, para esa pregunta, la probabilidad de cada una de las cuatro respuestas posibles.
>
> No se usa codificación posicional: en texto el orden de las palabras importa, pero las columnas de una tabla no tienen orden, y el vector de identidad ya distingue cada pregunta.

**Señalar:** en el esquema, la ficha `P2 = [MASK]` a la entrada y su salida.

## Diapositiva 3. Autoatención y preentrenamiento por enmascaramiento (55 s)

**Título en pantalla:** «Autoatención y preentrenamiento por enmascaramiento»

**Idea que debe quedar:** la atención permite que una pregunta oculta consulte a las que sí se respondieron; el modelo se entrena ocultando respuestas y reconstruyéndolas.

**Texto para decir:**

> Las fichas pasan por un codificador con autoatención: cada ficha hace una consulta, la compara con las claves de las demás y combina sus valores según ese parecido. Así, una pregunta oculta puede consultar a las preguntas que sí se respondieron.
>
> El codificador es pequeño: tres capas y cuatro cabezas de atención.
>
> Lo distinto es cómo se entrena. Es un preentrenamiento por enmascaramiento, la misma idea con la que se entrena BERT, un modelo de lenguaje que aprende adivinando palabras ocultas de una frase. Aquí, en cada lote se ocultan respuestas al azar y el modelo debe reconstruirlas. No hacen falta etiquetas externas: las propias respuestas son el objetivo. La pérdida es la entropía cruzada, calculada solo en las celdas ocultas.

## Diapositiva 4. Cómo se entrenó (60 s)

**Título en pantalla:** «Entrenamiento corto y estable»

**Idea que debe quedar:** decisiones estándar, fijadas antes de entrenar; entrenamiento corto y estable entre semillas.

**Texto para decir:**

> El entrenamiento usa decisiones estándar, fijadas antes de entrenar: AdamW, dropout, decaimiento de pesos y recorte de gradiente. En cada lote se sortean máscaras nuevas, lo que también regulariza. Y hay parada temprana: si la pérdida de validación no mejora en 12 épocas, el entrenamiento se detiene y se conserva el mejor modelo.
>
> En la figura, la curva azul es entrenamiento y la naranja es validación. Bajan juntas en las primeras diez épocas y después muy despacio. El círculo marca la mejor época y la franja gris son las 12 épocas de paciencia, que se descartan.
>
> Con cinco semillas el resultado casi no cambia: la pérdida de validación es 0,988 en promedio y varía alrededor de una milésima entre semillas. Es un modelo pequeño, de unos 135 mil parámetros, y cada entrenamiento tarda entre dos minutos y medio y cinco minutos en una GPU L4.

**Señalar:** el círculo de la mejor época (época 63 en la semilla 42) y la franja gris.

## Diapositiva 5. Resultado principal (75 s)

**Título en pantalla:** «El modelo mejora al prorrateo en los 12 escenarios»

**Idea que debe quedar:** el modelo mejora al prorrateo en los 12 escenarios; la ventaja crece cuanto más falta, pero no alcanza el umbral clínico cuando falta una subescala entera.

**Texto para decir:**

> Este es el resultado principal. Se mide cuántos puntos se aleja, en promedio, el puntaje estimado del real, en una escala de 0 a 42. Se evalúa en los 12 escenarios de validación del proyecto, que la figura agrupa según el tipo de omisión: al azar, por abandono o por bloques. En azul está el modelo y en naranja el prorrateo.
>
> En promedio, el modelo se equivoca en 2,4 puntos y el prorrateo en 3,4: un 30 % menos. Y el error es menor en los 12 escenarios, no solo en el promedio.
>
> La ventaja crece cuanto más información falta. Cuando quedan preguntas de cada subescala, la reducción media ronda el 20 %. Cuando falta una subescala completa, el error baja a la mitad: de 9,2 a 4,4 puntos.
>
> Pero 4,4 puntos sigue por encima del umbral clínico de 2 puntos que fijó el proyecto, la línea punteada. El modelo queda por debajo de ese umbral solo con omisión moderada, por ejemplo cuando falta hasta el 40 % de las respuestas al azar.

**Señalar:** la pareja de barras «Todos» (2,40 frente a 3,41), después «Bloque completo» (4,44 frente a 9,18) y la línea punteada del umbral.

## Diapositiva 6. Generalización y sobreajuste (75 s)

**Título en pantalla:** «Generaliza a personas nuevas, sin señal de sobreajuste»

**Idea que debe quedar:** el modelo rinde casi igual en personas nuevas que en las de entrenamiento, y no hay señal de sobreajuste en el punto en que se detuvo.

**Texto para decir:**

> ¿Ese resultado se sostiene con personas nuevas, o el modelo memorizó? Se hicieron cuatro comprobaciones.
>
> Primera: el mismo modelo se evaluó en personas de entrenamiento y de validación. Es la figura: en naranja validación y en azul entrenamiento, para cada semilla. La diferencia entre ambos, la brecha, es de 0,02 puntos de error, menos del 1 %, frente a un punto de ventaja sobre el prorrateo.
>
> Segunda: después de la mejor época, la pérdida de validación no sube. La parada se activó porque las mejoras ya eran menores que las oscilaciones, no por memorización.
>
> Tercera: un modelo más ancho tiene una brecha un tercio mayor y el mismo error en validación; la capacidad extra solo le sirve para ajustar mejor a las personas ya vistas.
>
> Cuarta: con más datos la mejora es pequeña. Con la octava parte de las personas el error es 2,46 y con todas, 2,40.
>
> Un matiz: la época de parada se eligió con validación, así que la brecha real puede ser algo mayor. Eso solo lo mide la evaluación final en test, que no se ha usado.

**Señalar:** en el panel derecho, la distancia entre los cuadrados naranjas y los puntos azules.

## Diapositiva 7. De dónde viene la mejora (55 s)

**Título en pantalla:** «La ventaja viene de los 42 ítems, no de la información extra»

**Idea que debe quedar:** la ventaja procede de cómo el modelo aprovecha los 42 ítems, no del tamaño del modelo ni de la información adicional.

**Texto para decir:**

> ¿De dónde viene la mejora? Una objeción razonable es que la comparación no es justa, porque el prorrateo solo usa las 42 preguntas y el modelo ve además personalidad y demografía. Por eso se entrenó una variante que ve solo las 42 preguntas: es la barra azul clara. Su error es 2,5 frente a 3,4 del prorrateo. Conserva el 90 % de la ventaja.
>
> Tampoco viene del tamaño: un modelo cuatro veces más grande tiene el mismo error, así que se conserva el pequeño.
>
> Se probaron tres variantes más. Solo una se distingue del ruido: darle al modelo la posición en que se presentó cada pregunta ayuda en el escenario de abandono, y muy poco, menos del 2 %.
>
> En resumen, la ventaja viene de cómo el modelo combina las 42 respuestas entre sí.

**Señalar:** en el grupo «Todos», las tres barras: prorrateo 3,41, solo 42 ítems 2,50 y modelo base 2,40.

## Diapositiva 8. Qué mira el modelo (40 s)

**Título en pantalla:** «La atención sigue la estructura del cuestionario»

**Idea que debe quedar:** la atención es coherente con la estructura del cuestionario, pero no es una explicación causal.

**Texto para decir:**

> Para ver qué usa el modelo se miran los pesos de atención: cuánto peso le da cada pregunta a cada una de las demás. El mapa cruza las 42 preguntas con las 42 preguntas, ordenadas por subescala.
>
> Se ven tres bloques sobre la diagonal: en la primera capa, cada pregunta atiende entre tres y cuatro veces más a las preguntas de su propia subescala. Al modelo nunca se le indicó a qué subescala pertenece cada pregunta; esa estructura la aprendió de las respuestas.
>
> Con una advertencia: mayor atención significa mayor peso en esa operación, no una prueba de importancia causal.

**Señalar:** los tres bloques oscuros sobre la diagonal (Depresión, Ansiedad, Estrés).

## Diapositiva 9. Límite principal y siguiente paso (75 s)

**Título en pantalla:** «Límite principal: subestima los puntajes más altos»

**Idea que debe quedar:** el modelo subestima los puntajes más altos; ese es el límite que más importa para un uso clínico. Cierre de la parte.

**Texto para decir:**

> Cierro con los límites. El más importante para un uso clínico es que el modelo acerca sus estimaciones al centro de la escala: sobreestima los puntajes bajos y subestima los altos.
>
> En la fila de arriba, las barras azules pasan de positivas a negativas al aumentar la severidad. En el nivel extremadamente severo, el modelo subestima un punto cuando quedan preguntas de la subescala, y unos cuatro puntos cuando falta completa. Afecta justo a las personas de mayor interés clínico. Y cuando quedan preguntas de la subescala, el prorrateo casi no tiene este sesgo, aunque su error total sea mayor.
>
> Además, todas las cifras son de validación, las omisiones son simuladas y todavía no hay intervalos de confianza por persona.
>
> El siguiente paso es la Fase 2: estos modelos se ajustan con una pérdida directa sobre el puntaje y se comparan con uno idéntico sin preentrenar.
>
> En una frase: un modelo pequeño, que solo aprendió a completar el cuestionario, reduce en un 30 % el error del prorrateo y generaliza a personas nuevas; su límite es que subestima los puntajes más altos.

**Señalar:** en la fila superior, las barras azules del nivel «Extremadamente severo»: −1,0 a la izquierda y −4,2 a la derecha.

## Si el tiempo es menor

Las diapositivas 4, 5, 6 y 9 no se recortan. En las demás puede decirse solo esto:

| Diapositiva | Versión de una frase |
|---|---|
| 2 | Cada pregunta es una ficha con dos vectores, uno de identidad y otro de valor; una respuesta que falta entra como MASK, y no hay codificación posicional porque las columnas no tienen orden. |
| 3 | El modelo es un codificador con autoatención de tres capas, entrenado como BERT: se ocultan respuestas al azar y debe reconstruirlas. |
| 7 | Con solo las 42 preguntas el modelo conserva el 90 % de la ventaja, y un modelo cuatro veces más grande no la aumenta. |
| 8 | La atención de la primera capa se concentra en la propia subescala, aunque mayor atención no prueba importancia causal. |

## Términos, por si los preguntan

| Término | Qué es, en una frase |
|---|---|
| Ficha (*token*) | La unidad que lee el modelo. Aquí, cada pregunta o dato de la persona. |
| *Embedding* | Vector de números que el modelo aprende para representar algo: una pregunta o una respuesta. |
| Autoatención | Operación con la que cada ficha decide cuánto peso darle a cada una de las demás para actualizar su representación. |
| Cabeza de atención | Una de las atenciones que se calculan en paralelo; cada una puede fijarse en relaciones distintas. Aquí son 4. |
| Codificador | La pila de capas de atención. Aquí son 3. |
| *Pre-Norm* | La normalización se aplica antes de la atención, no después. |
| `[MASK]` | Símbolo que ocupa el lugar de una respuesta que falta. |
| Preentrenamiento por enmascaramiento | Entrenar al modelo ocultándole parte de la entrada para que la reconstruya. Es la idea con la que se entrena BERT, un modelo de lenguaje, ocultando palabras. |
| Entropía cruzada | La pérdida: mide qué tan lejos queda la probabilidad que da el modelo de la respuesta correcta. Menor es mejor. |
| Prorrateo | Rellenar lo que falta con el promedio de las preguntas respondidas de la misma subescala. |
| MAE | Error absoluto medio: cuántos puntos se aleja, en promedio, el puntaje estimado del real. |
| Semilla | Número que fija el azar del entrenamiento; repetir con varias muestra si el resultado es estable. |
| Parada temprana | Detener el entrenamiento cuando la validación deja de mejorar. |
| Brecha | Diferencia entre el error en validación y en entrenamiento; si es grande, hay sobreajuste. |

## Preguntas probables y respuesta breve

| Pregunta | Respuesta | Respaldo |
|---|---|---|
| ¿Por qué no hay codificación posicional? | Las columnas de una tabla no tienen orden. La identidad de cada pregunta se aprende con un embedding propio. | — |
| ¿Por qué *Pre-Norm*? | Significa normalizar antes de la atención y no después. En la literatura se asocia a un entrenamiento más estable (Xiong et al., 2020). En este proyecto no se comparó con la variante que normaliza después. | — |
| ¿Por qué entropía cruzada si las respuestas son ordinales? | Cada respuesta se trata como una de 4 categorías. El orden se recupera al calcular el valor esperado. Se probó añadir un término ordinal a la pérdida y el error del puntaje no cambió (2,40 en ambos casos). | Respaldo «variantes» |
| ¿El modelo ve la respuesta que debe predecir? | No. La celda oculta entra como `[MASK]`. Hay una prueba automática: cambiar el valor real de una celda oculta no cambia la salida. | — |
| ¿Se usó `test`? | No. Toda decisión se tomó con `val`. `test` se evalúa una sola vez al final. | — |
| ¿La comparación con el prorrateo es justa? | El prorrateo solo usa los ítems DASS; el modelo base usa además TIPI y demografía. Por eso se entrenó una variante que ve solo los 42 ítems: su error es 2,50 frente a 3,41 del prorrateo. Unas nueve décimas partes de la ventaja se conservan. | Diapositiva 7 |
| ¿Y frente a una referencia más exigente? | Frente al prorrateo global, cuando falta toda la subescala de Depresión el modelo tiene menor error medio (5,58 frente a 6,45), pero deja dentro del umbral al mismo porcentaje de personas (24,1 % en ambos casos). | — |
| ¿Por qué el error es tan alto cuando falta una subescala? | Hay que predecir 14 respuestas sin ninguna de ese constructo. El modelo usa las otras dos subescalas, que están correlacionadas pero miden cosas distintas. | Respaldo «detalle por escenario» |
| ¿Los mapas de atención explican el modelo? | No. Indican de dónde toma información cada ficha en una capa. No prueban que esa información determine la predicción. En la última capa la preferencia por la propia subescala baja a entre 1,1 y 1,5 veces. | Diapositiva 8 |
| ¿Cuánto costó entrenar? | Cada modelo base tardó entre 2,5 y 5 minutos en una GPU L4 de Colab, contando la validación de cada época. Las 26 corridas del estudio suman 114 minutos de entrenamiento (182 con la validación); las 9 corridas de la curva por tamaño de datos, 32,5 minutos en una GPU T4 (83 con la validación). | — |
| ¿Por qué no un modelo más grande? | Se probaron cuatro tamaños, hasta 599 592 parámetros, con tres semillas cada uno. Los modelos mayores no reducen el error del puntaje en `val` (2,40 puntos en todos). El más ancho amplía la brecha entre `train` y `val` un tercio sin reducir ese error. Se conserva el de 135 336 parámetros por parsimonia. | — |
| ¿Hay sobreajuste? | No en el punto de parada. El error del puntaje es solo 0,021 puntos mayor en `val` que en `train` (0,9 %), y la pérdida de `val` no sube de forma apreciable en las 12 épocas posteriores a la mejor en ninguna semilla. | Respaldo «cinco semillas» |
| ¿Mejoraría con más datos? | Poco. Con la octava parte de los datos el error es 2,458 puntos y con todos, 2,397; cada duplicación aporta menos que la anterior. | Respaldo «curva por datos» |
| ¿Funciona igual en todos los grupos de personas? | Por género, lengua materna y edad la reducción frente al prorrateo es del 28 % al 30 %. Pero el modelo subestima los puntajes más altos: 1,0 punto en el nivel extremadamente severo, y 4,2 cuando falta la subescala completa. | Respaldo «variantes» y diapositiva 9 |
| ¿El sesgo hacia el centro es peor que el del prorrateo? | Depende. Cuando quedan ítems de la subescala, sí: el prorrateo casi no tiene sesgo en el nivel más alto (−0,1 frente a −1,0), aunque su error absoluto es mayor (2,7 frente a 2,3). Cuando falta la subescala completa, el prorrateo es mucho peor (−13,5 frente a −4,2). | Diapositiva 9 |

Orden de las diapositivas de respaldo, después de la separadora:

1. Respaldo «cinco semillas»: validación de las cinco semillas.
2. Respaldo «detalle por escenario»: detalle por escenario y subescala.
3. Respaldo «curva por datos»: curva de aprendizaje por cantidad de datos.
4. Respaldo «variantes»: variantes frente a la base.

## Figuras de cada diapositiva

| Diapositiva | Figura |
|---|---|
| 4 | `figures/07_curvas_semilla_42.png` |
| 5 | `figures/16_mae_por_familia.png` |
| 6 | `figures/12_brecha_generalizacion.png` |
| 7 | `figures/19_aporte_auxiliares.png` |
| 8 | `figures/10_mapa_atencion_capa1.png` |
| 9 | `figures/25_sesgo_por_severidad.png` |
| Respaldo «cinco semillas» | `figures/07_curvas_preentrenamiento.png` |
| Respaldo «detalle por escenario» | `figures/15_mae_mapa_escenario_subescala.png` |
| Respaldo «curva por datos» | `figures/13_curva_aprendizaje_datos.png` |
| Respaldo «variantes» | `figures/20_variantes_diferencias.png` |

## Referencias para citar

- Vaswani, A., et al. (2017). Attention is all you need. *Advances in Neural Information Processing Systems, 30*. (Autoatención.)
- Devlin, J., Chang, M.-W., Lee, K., y Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. *Proceedings of NAACL-HLT 2019*. (Preentrenamiento por enmascaramiento.)
- Xiong, R., et al. (2020). On layer normalization in the Transformer architecture. *Proceedings of ICML 2020*. (*Pre-Norm* frente a *Post-Norm*.)
- Lovibond, S. H., y Lovibond, P. F. (1995). *Manual for the Depression Anxiety Stress Scales* (2.ª ed.). Psychology Foundation of Australia. (Cuestionario DASS-42.)

Antes de la exposición conviene comprobar los datos de cada referencia contra la fuente original.
