# Guion corto de exposición — Parte 3: Tabular Transformer y preentrenamiento

Versión corta del guion de la parte 3, para cuando el tiempo de exposición es reducido. Acompaña a las diapositivas de `docs/presentacion/integrante3_diapositivas_corta.md`, en el mismo orden. La versión completa (9 diapositivas, unos 9 minutos) está en `integrante3_guion.md`. Todas las cifras provienen del cuaderno `notebooks/03_integrante3_transformer_preentrenamiento.ipynb`, calculadas en `val`. El conjunto `test` no se ha usado.

## Cómo usar este guion

- Cada diapositiva tiene un bloque **Texto para decir**. Está escrito para decirse en voz alta tal como está: leído de corrido cubre la parte completa, de principio a fin.
- **Señalar** indica qué mostrar en la figura mientras se habla.
- Las cifras del texto están redondeadas para decirlas en voz alta; las exactas están en la diapositiva.
- Duración: unos 5 minutos a ritmo normal (cerca de 730 palabras), en 6 diapositivas. El tiempo de cada diapositiva es orientativo.
- Las diapositivas no llevan número en el título ni en la página, porque las partes del equipo se unen después en una sola presentación. La numeración de este guion es el orden dentro de la parte; cada sección indica el **título en pantalla** de su diapositiva.
- Las diapositivas de respaldo están al final, después de la separadora «Diapositivas de respaldo». No se presentan; se abren solo si hay una pregunta. Se identifican por su título («Respaldo: …»).

## Qué se conserva y qué pasa a respaldo

| Contenido | En la versión corta | En la versión completa |
|---|---|---|
| Presentación de la parte: pregunta, entrada, salida y referencia | Diapositiva 1 | Diapositiva 1 |
| Fichas, autoatención y preentrenamiento | Diapositiva 2 | Diapositivas 2 y 3 |
| Entrenamiento y generalización | Diapositiva 3; el detalle pasa a los respaldos «cinco semillas», «brecha» y «curva por datos» | Diapositivas 4 y 6 |
| Resultado frente al prorrateo | Diapositiva 4 | Diapositiva 5 |
| Detalle por escenario y subescala | Diapositiva 5, con una sola frase | Respaldo |
| De dónde viene la mejora | Una viñeta y una frase en la diapositiva 4; respaldos «42 ítems» y «variantes» | Diapositiva 7 |
| Mapa de atención | Respaldo «atención» | Diapositiva 8 |
| Límite principal y siguiente paso | Diapositiva 6 | Diapositiva 9 |

## Diapositiva 1. Presentación de la parte (40 s)

**Título en pantalla:** «Tabular Transformer y preentrenamiento autosupervisado»

**Idea que debe quedar:** qué pregunta responde esta parte y qué se va a mostrar.

**Texto para decir:**

> Mi parte es la tercera: el modelo principal del proyecto, un Tabular Transformer, y su preentrenamiento.
>
> La pregunta es si un modelo que solo aprende a completar un cuestionario incompleto estima los puntajes mejor que el prorrateo clínico. Una persona respondió solo una parte de las 42 preguntas del DASS-42. El modelo no predice el puntaje directamente: completa el cuestionario, y el puntaje se calcula con las respuestas que sí están más las estimadas. La referencia, el prorrateo, rellena lo que falta con el promedio de las preguntas respondidas de la misma subescala.
>
> Voy a mostrar el modelo, su entrenamiento, el resultado frente al prorrateo y sus límites.

**Señalar:** la pregunta y, al final, la línea del recorrido.

## Diapositiva 2. El modelo (40 s)

**Título en pantalla:** «Cada pregunta es una ficha; el modelo reconstruye las respuestas ocultas»

**Idea que debe quedar:** el cuestionario se trata como una secuencia de fichas, y el modelo se entrena ocultando respuestas y reconstruyéndolas.

**Texto para decir:**

> Cada pregunta entra como una ficha, como cada palabra de una frase en un modelo de lenguaje: un vector indica qué pregunta es y otro qué se respondió. Si la respuesta falta, entra el símbolo MASK. Las fichas pasan por un codificador con autoatención, de modo que una pregunta oculta puede consultar a las que sí se respondieron. No hay codificación posicional, porque las columnas de una tabla no tienen orden.
>
> Se entrena como BERT, un modelo de lenguaje que aprende adivinando palabras ocultas: aquí, en cada lote se ocultan respuestas al azar y el modelo debe reconstruirlas, sin etiquetas externas.

**Señalar:** en el esquema, la ficha `P2 = [MASK]` a la entrada y su salida.

## Diapositiva 3. Entrenamiento y generalización (50 s)

**Título en pantalla:** «Entrenamiento corto y estable, sin señal de sobreajuste»

**Idea que debe quedar:** el entrenamiento es corto y estable entre semillas, y el modelo rinde casi igual en personas nuevas.

**Texto para decir:**

> El entrenamiento usa decisiones estándar, fijadas antes de entrenar: AdamW, dropout, máscaras nuevas en cada lote y parada temprana con paciencia de 12 épocas.
>
> En la figura, la curva azul es entrenamiento y la naranja es validación. Bajan juntas y, después de la mejor época, que es el círculo, la validación no sube: no hay señal de sobreajuste.
>
> Con cinco semillas el resultado casi no cambia: la pérdida de validación es 0,988 en promedio y varía alrededor de una milésima entre semillas. Y el modelo generaliza: evaluado en personas de entrenamiento y de validación, el error del puntaje difiere en 0,02 puntos, menos del 1 %. Es un modelo pequeño, de unos 135 mil parámetros, y cada entrenamiento tarda entre dos minutos y medio y cinco minutos.

**Señalar:** el círculo de la mejor época y la franja gris de las 12 épocas de paciencia.

## Diapositiva 4. Resultado principal (80 s)

**Título en pantalla:** «El modelo mejora al prorrateo en los 12 escenarios»

**Idea que debe quedar:** el modelo mejora al prorrateo en los 12 escenarios; la ventaja viene de las 42 respuestas, pero no alcanza el umbral clínico cuando falta una subescala entera.

**Texto para decir:**

> Este es el resultado principal. Se mide cuántos puntos se aleja, en promedio, el puntaje estimado del real, en una escala de 0 a 42. Se evalúa en los 12 escenarios de validación del proyecto, que la figura agrupa según el tipo de omisión: al azar, por abandono o por bloques. En azul está el modelo y en naranja el prorrateo.
>
> En promedio, el modelo se equivoca en 2,4 puntos y el prorrateo en 3,4: un 30 % menos. Y el error es menor en los 12 escenarios.
>
> La ventaja crece cuanto más falta. Cuando falta una subescala completa, el error baja a la mitad, de 9,2 a 4,4 puntos; pero sigue por encima del umbral clínico de 2 puntos que fijó el proyecto, la línea punteada. El modelo queda por debajo de ese umbral solo con omisión moderada.
>
> ¿Es justa la comparación? El prorrateo solo usa las 42 preguntas y el modelo ve además personalidad y demografía. Por eso se entrenó una variante que ve solo las 42 preguntas: conserva el 90 % de la ventaja. Y un modelo cuatro veces más grande tiene el mismo error. La mejora viene de cómo el modelo combina las respuestas entre sí.

**Señalar:** la pareja de barras «Todos» (2,40 frente a 3,41), después «Bloque completo» (4,44 frente a 9,18) y la línea punteada del umbral.

## Diapositiva 5. Detalle por escenario y subescala (25 s)

**Título en pantalla:** «Menor error en las 30 combinaciones de escenario y subescala»

**Idea que debe quedar:** la mejora no es un efecto del promedio: aparece en cada escenario y en cada subescala.

**Texto para decir:**

> Este es el mismo resultado en detalle. Cada fila es un escenario y cada columna, una subescala: a la izquierda el error del modelo, en el centro el del prorrateo y, en verde, la reducción en porcentaje. El modelo tiene menor error en las 30 combinaciones. La reducción va del 9 al 58 % y es mayor en las filas donde falta más información.

**Señalar:** el panel verde completo y, abajo, las tres filas de subescala completa (47 %, 51 % y 58 %).

## Diapositiva 6. Límite principal y siguiente paso (55 s)

**Título en pantalla:** «Límite principal: subestima los puntajes más altos»

**Idea que debe quedar:** el modelo subestima los puntajes más altos; ese es el límite que más importa para un uso clínico. Cierre de la parte.

**Texto para decir:**

> Cierro con el límite más importante para un uso clínico: el modelo acerca sus estimaciones al centro de la escala. Sobreestima los puntajes bajos y subestima los altos. En el nivel extremadamente severo subestima un punto cuando quedan preguntas de la subescala, y unos cuatro puntos cuando falta completa. Afecta justo a las personas de mayor interés clínico.
>
> Además, todas las cifras son de validación, las omisiones son simuladas y todavía no hay intervalos de confianza por persona.
>
> El siguiente paso es la Fase 2: estos modelos se ajustan con una pérdida directa sobre el puntaje y se comparan con uno idéntico sin preentrenar.
>
> En una frase: un modelo pequeño, que solo aprendió a completar el cuestionario, reduce en un 30 % el error del prorrateo y generaliza a personas nuevas; su límite es que subestima los puntajes más altos.

**Señalar:** en la fila superior, las barras azules del nivel «Extremadamente severo»: −1,0 a la izquierda y −4,2 a la derecha.

## Si el tiempo es todavía menor

Con unos 3 minutos, se muestran solo las diapositivas 1, 4 y 6. Después del texto de la diapositiva 1 se añade esta frase, que sustituye a las diapositivas 2 y 3:

> El modelo es un Transformer pequeño que trata cada pregunta como una ficha y se entrena ocultando respuestas al azar para reconstruirlas; su entrenamiento es estable entre semillas y no muestra sobreajuste.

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
| ¿La comparación con el prorrateo es justa? | El prorrateo solo usa los ítems DASS; el modelo base usa además TIPI y demografía. Por eso se entrenó una variante que ve solo los 42 ítems: su error es 2,50 frente a 3,41 del prorrateo. Unas nueve décimas partes de la ventaja se conservan. | Respaldo «42 ítems» |
| ¿Y frente a una referencia más exigente? | Frente al prorrateo global, cuando falta toda la subescala de Depresión el modelo tiene menor error medio (5,58 frente a 6,45), pero deja dentro del umbral al mismo porcentaje de personas (24,1 % en ambos casos). | — |
| ¿Por qué el error es tan alto cuando falta una subescala? | Hay que predecir 14 respuestas sin ninguna de ese constructo. El modelo usa las otras dos subescalas, que están correlacionadas pero miden cosas distintas. | Diapositiva 5 |
| ¿Los mapas de atención explican el modelo? | No. Indican de dónde toma información cada ficha en una capa. No prueban que esa información determine la predicción. En la última capa la preferencia por la propia subescala baja a entre 1,1 y 1,5 veces. | Respaldo «atención» |
| ¿Cuánto costó entrenar? | Cada modelo base tardó entre 2,5 y 5 minutos en una GPU L4 de Colab, contando la validación de cada época. Las 26 corridas del estudio suman 114 minutos de entrenamiento (182 con la validación); las 9 corridas de la curva por tamaño de datos, 32,5 minutos en una GPU T4 (83 con la validación). | — |
| ¿Por qué no un modelo más grande? | Se probaron cuatro tamaños, hasta 599 592 parámetros, con tres semillas cada uno. Los modelos mayores no reducen el error del puntaje en `val` (2,40 puntos en todos). El más ancho amplía la brecha entre `train` y `val` un tercio sin reducir ese error. Se conserva el de 135 336 parámetros por parsimonia. | Respaldo «42 ítems» |
| ¿Hay sobreajuste? | No en el punto de parada. El error del puntaje es solo 0,021 puntos mayor en `val` que en `train` (0,9 %), y la pérdida de `val` no sube de forma apreciable en las 12 épocas posteriores a la mejor en ninguna semilla. | Respaldo «brecha» |
| ¿Mejoraría con más datos? | Poco. Con la octava parte de los datos el error es 2,458 puntos y con todos, 2,397; cada duplicación aporta menos que la anterior. | Respaldo «curva por datos» |
| ¿Funciona igual en todos los grupos de personas? | Por género, lengua materna y edad la reducción frente al prorrateo es del 28 % al 30 %. Pero el modelo subestima los puntajes más altos: 1,0 punto en el nivel extremadamente severo, y 4,2 cuando falta la subescala completa. | Respaldo «variantes» y diapositiva 6 |
| ¿El sesgo hacia el centro es peor que el del prorrateo? | Depende. Cuando quedan ítems de la subescala, sí: el prorrateo casi no tiene sesgo en el nivel más alto (−0,1 frente a −1,0), aunque su error absoluto es mayor (2,7 frente a 2,3). Cuando falta la subescala completa, el prorrateo es mucho peor (−13,5 frente a −4,2). | Diapositiva 6 |
| ¿Las cinco semillas se comportan igual? | Sí. Recorren la misma trayectoria y difieren en cuándo se detuvo cada una: la mejor época está entre la 36 y la 90. La entropía cruzada es 0,9877 ± 0,0014. | Respaldo «cinco semillas» |

Orden de las diapositivas de respaldo, después de la separadora:

1. Respaldo «cinco semillas»: validación de las cinco semillas.
2. Respaldo «brecha»: brecha entre entrenamiento y validación.
3. Respaldo «curva por datos»: curva de aprendizaje por cantidad de datos.
4. Respaldo «42 ítems»: la ventaja viene de los 42 ítems.
5. Respaldo «variantes»: variantes frente a la base.
6. Respaldo «atención»: la atención sigue la estructura del cuestionario.

## Figuras de cada diapositiva

| Diapositiva | Figura |
|---|---|
| 3 | `figures/07_curvas_semilla_42.png` |
| 4 | `figures/16_mae_por_familia.png` |
| 5 | `figures/15_mae_mapa_escenario_subescala.png` |
| 6 | `figures/25_sesgo_por_severidad.png` |
| Respaldo «cinco semillas» | `figures/07_curvas_preentrenamiento.png` |
| Respaldo «brecha» | `figures/12_brecha_generalizacion.png` |
| Respaldo «curva por datos» | `figures/13_curva_aprendizaje_datos.png` |
| Respaldo «42 ítems» | `figures/19_aporte_auxiliares.png` |
| Respaldo «variantes» | `figures/20_variantes_diferencias.png` |
| Respaldo «atención» | `figures/10_mapa_atencion_capa1.png` |

Las referencias para citar están en `integrante3_guion.md`.
