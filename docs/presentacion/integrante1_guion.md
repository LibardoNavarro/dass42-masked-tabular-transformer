# Guion de exposición — Parte 1: Datos, limpieza, particiones y motor de enmascaramiento

Guion completo de la parte 1. Acompaña a las diapositivas de `docs/presentacion/integrante1_diapositivas.md`, en el mismo orden. La versión corta (5 diapositivas, unos 4 minutos) está en `integrante1_guion_corto.md`. Todas las cifras provienen de `notebooks/01_integrante1_eda_limpieza_y_mascaramiento.ipynb` y `data/processed/dataset_metadata.json`. Ninguna métrica proviene de `test`.

## Cómo usar este guion

- Cada diapositiva incluye un bloque **Texto para decir**, escrito para leerse o decirse en voz alta tal cual.
- **Señalar** indica qué parte de la figura conviene mostrar mientras se habla.
- Duración estimada: unos 7 minutos a ritmo normal (alrededor de 1 000 palabras) en 7 diapositivas principales.
- Las 3 diapositivas de respaldo están al final y solo se abren si surgen preguntas.

---

## Diapositiva 1. Presentación de la parte (45 s)

**Título en pantalla:** «Datos, limpieza, particiones y motor de enmascaramiento»

**Idea que debe quedar:** qué problema experimental resuelve la Parte 1 y qué contrato entrega al resto del equipo.

**Texto para decir:**

> Mi parte es la primera: los datos, su limpieza, las particiones sin fuga y el motor de enmascaramiento sobre el que trabajan los demás integrantes.
>
> La pregunta que responde esta parte es cómo construir una base experimental justa y reproducible para medir cuántas preguntas del cuestionario DASS-42 pueden faltar antes de que la estimación de Depresión, Ansiedad y Estrés se desvíe más de dos puntos de MAE por subescala.
>
> Partimos de casi cuarenta mil encuestas reales de OpenPsychometrics y entregamos al equipo particiones congeladas de entrenamiento, validación y prueba, doce máscaras fijas de evaluación y una rejilla densa para la curva de tolerancia. Todo se contrasta contra la escala clínica oficial de 0 a 42 y contra el prorrateo clínico medido en validación.
>
> Voy a recorrer el planteamiento de los datos, la limpieza, las correlaciones, las particiones, los mecanismos de enmascaramiento y los límites de la muestra.

**Señalar:** la pregunta y la línea final del recorrido.

---

## Diapositiva 2. Planteamiento y umbral clínico (55 s)

**Título en pantalla:** «Evaluar encuestas incompletas exige datos reales y un umbral clínico claro»

**Idea que debe quedar:** cómo se califica el DASS-42, por qué no hay tautología y por qué fijamos el umbral en 2 puntos.

**Texto para decir:**

> El DASS-42 tiene 42 afirmaciones divididas en tres subescalas de 14 ítems: Depresión, Ansiedad y Estrés. En los datos crudos las respuestas vienen de 1 a 4; nosotros les restamos 1 para llevarlas a la escala clínica oficial de 0 a 3, de modo que cada subescala suma un total entre 0 y 42.
>
> Un error frecuente en este conjunto de datos es entregar las 42 respuestas completas para predecir la severidad: como el puntaje es la suma exacta de 14 columnas, eso sería trivial. En nuestro proyecto siempre ocultamos respuestas, y todos los modelos construyen el puntaje con la misma regla justa: conservan exactamente las respuestas que la persona sí contestó y suman solo la predicción esperada para las preguntas ocultas.
>
> Fijamos la referencia clínica en dos puntos de error medio absoluto porque casi todas las categorías de severidad del DASS-42 abarcan cuatro puntos o más, con la única excepción de ansiedad leve, que abarca dos puntos. Así, dos puntos equivalen a lo sumo a media categoría clínica en casi toda la escala.

**Señalar:** la tercera viñeta (regla justa compartida) y la cuarta (umbral de 2 puntos).

---

## Diapositiva 3. Limpieza y faltantes reales (65 s)

**Título en pantalla:** «La limpieza conserva el 86,8 % de los registros y preserva faltantes reales»

**Idea que debe quedar:** cada filtro tiene una justificación objetiva y no se inventan ceros donde hubo datos faltantes.

**Texto para decir:**

> Antes de modelar auditamos los 39 775 registros crudos. Aplicamos tres filtros objetivos de calidad que se ven a la izquierda.
>
> Primero, la encuesta incluía tres palabras inventadas como control de lectura; descartamos a las 5 192 personas que dijeron conocer alguna de ellas. Segundo, quitamos 8 edades imposibles, como años de nacimiento escritos en el campo de edad. Tercero, descartamos 38 personas que terminaron las 42 preguntas en menos de 42 segundos, menos de un segundo por ítem. Conservamos 34 537 respuestas válidas, el 86,8 %. Dejamos intactos los 161 casos con respuestas idénticas tras pasar los filtros de lectura —151 de ellos todo cero o todo tres—, porque representan extremos clínicamente plausibles.
>
> A la derecha están las variables auxiliares: los diez ítems de personalidad TIPI y la demografía. En el archivo original, cuando alguien dejaba una pregunta en blanco se guardaba un cero. Convertimos esos ceros a faltante real, NaN, para que ningún modelo los confunda con un valor numérico bajo.

**Señalar:** en el panel A las barras de 39 775 a 34 537; en el panel B el eje horizontal de faltantes reales (0,14 % a 2,76 %).

---

## Diapositiva 4. Correlaciones en entrenamiento (60 s)

**Título en pantalla:** «Las 42 preguntas muestran estructura real y sin duplicados triviales»

**Idea que debe quedar:** el EDA en entrenamiento demuestra que sí existe estructura genuina para reconstruir ítems ocultos.

**Texto para decir:**

> Esta matriz muestra la correlación entre las 42 preguntas, calculada exclusivamente sobre entrenamiento para no tocar validación ni prueba, y ordenada por subescala: Depresión arriba a la izquierda, Ansiedad en el centro y Estrés abajo a la derecha.
>
> El 93,4 % de los pares tiene correlación de al menos 0,30, con mediana de 0,42. Se distinguen tres bloques diagonales claros —especialmente Depresión con media 0,60, Estrés con 0,47 y Ansiedad con 0,43—, pero la correlación fuera de la diagonal no es cero: promedia 0,38 entre subescalas.
>
> Esto es clave por dos motivos: primero, confirma que cuando faltan ítems sí hay señal real para reconstruirlos, incluso si falta una subescala completa; segundo, casi ningún par supera 0,80, así que no hay preguntas duplicadas que hagan trivial la tarea.

**Señalar:** los tres bloques diagonales delimitados por las líneas negras y luego la zona fuera de la diagonal.

---

## Diapositiva 5. Partición sin fuga y escenarios congelados (60 s)

**Título en pantalla:** «Particiones estratificadas 70 / 15 / 15 y 12 escenarios congelados»

**Idea que debe quedar:** `train`, `val` y `test` son gemelos estadísticos disjuntos, y todos los modelos compiten sobre las mismas máscaras congeladas.

**Texto para decir:**

> Dividimos las 34 537 personas en 70 % entrenamiento, 15 % validación y 15 % prueba con semilla fija 42, estratificando por el perfil conjunto de riesgo alto y severidad. Como se ve a la izquierda, la proporción de riesgo alto queda prácticamente idéntica en los tres conjuntos: 49,9 % en Depresión, 50,3 % en Ansiedad y 35,4 % en Estrés, sin una sola persona repetida entre particiones.
>
> Todos los estadísticos de referencia —medias, desviaciones y modas— se calculan solo en entrenamiento y se guardan en metadatos. El conjunto de prueba permanece bloqueado hasta la evaluación final.
>
> A la derecha están los 12 escenarios de enmascaramiento congelados en `eval_masks.npz` para validación y prueba, usando una única convención: `True` significa ítem oculto. Además generamos una rejilla densa aparte de 4 a 36 ítems ocultos para trazar la curva exacta de tolerancia sin alterar las huellas de los modelos ya entrenados.

**Señalar:** las tres barras iguales por subescala en el panel A y los tres colores de familias de escenarios en el panel B.

---

## Diapositiva 6. Los tres mecanismos de enmascaramiento (55 s)

**Título en pantalla:** «Tres mecanismos de omisión simulan encuestas incompletas realistas»

**Idea que debe quedar:** no solo ocultamos celdas al azar; simulamos abandono real usando el orden `Q#I` y omisión de bloques completos donde el prorrateo falla.

**Texto para decir:**

> Aquí vemos cómo lucen cuatro de esas máscaras sobre los primeros 30 participantes de validación: cada celda azul es una pregunta oculta y cada celda blanca es una pregunta visible.
>
> Cubrimos tres mecanismos: primero, omisión aleatoria, de 8 a 32 preguntas ocultas; segundo, abandono temprano realista, aprovechando que el dataset registra el orden exacto `Q#I` en que cada usuario vio las preguntas, de modo que cortamos como si hubiera cerrado la encuesta tras 30, 20, 14 o 10 preguntas; y tercero, bloques completos o mixtos por subescala.
>
> Al probar el prorrateo clínico en validación confirmamos que los escenarios están bien calibrados alrededor del umbral: cruza los dos puntos en MCAR al 40 %, con 2,05 en Ansiedad, y colapsa entre 8,3 y 10,5 puntos cuando falta una subescala completa porque no tiene ningún ítem visible de esa escala.

**Señalar:** el contraste entre el patrón disperso de MCAR/Abandono y la banda azul sólida de «Bloque Depresión 100 %».

---

## Diapositiva 7. Sesgos, límites y cierre (55 s)

**Título en pantalla:** «Límites del conjunto de datos y siguiente paso»

**Idea que debe quedar:** la muestra tiene sesgos demográficos y de autoselección claros, y las omisiones son simuladas.

**Texto para decir:**

> Cierro con el aporte de las variables auxiliares y los límites reales del conjunto de datos. En el panel izquierdo se ve que la personalidad TIPI sí aporta señal genuina: sentirse ansioso correlaciona +0,59 con Estrés y sentirse tranquilo −0,53.
>
> Sin embargo, los paneles de la derecha muestran límites importantes que debemos declarar desde el inicio: más de la mitad de la muestra proviene de Malasia, el 77 % son mujeres, la mediana de edad es de 21 años y existe un fuerte sesgo de autoselección porque los participantes buscaron el test por iniciativa propia. Por eso casi la mitad cae en riesgo alto. Además, nuestras máscaras se simulan sobre encuestas completadas, lo que no equivale a omisiones selectivas por estigma.
>
> Por tanto, este estudio evalúa un método para encuestas incompletas, no una herramienta clínica generalizable sin recalibración. Con los datos, las particiones y las máscaras verificadas mediante nueve pruebas automáticas, damos paso a la Parte 2: las líneas base clínicas y de aprendizaje clásico.

**Señalar:** `TIPI4` y `TIPI9` en el panel A; luego la barra de Malasia (57,2 %) y la mediana de 21 años en los paneles B y C.

---

## Preguntas probables y respuestas cortas

1. **¿Por qué descartaron un dataset de burnout que miraron al inicio?**
   Porque al hacerle EDA comprobamos que era sintético: 22 de 39 columnas tenían correlación ~0,00 y las restantes eran copias lineales casi exactas (`Ansiedad + Estabilidad ≈ 100`). En DASS-42 hay casi 40 000 personas reales con correlaciones genuinas y sin duplicados triviales.
2. **¿Por qué `Q#I` (el orden de las preguntas) no entra como entrada al modelo base?**
   Porque en la práctica general de una encuesta incompleta no queremos que el modelo dependa del orden aleatorio de una interfaz web específica; por contrato queda fuera del modelo base y solo se evalúa como variante declarada.
3. **¿Por qué no borraron a las personas que respondieron lo mismo en las 42 preguntas (*straight-liners*)?**
   Tras filtrar por palabras falsas (`VCL`) y tiempo mínimo (≥ 42 s), solo quedan 161 casos (0,47 %), de los cuales 151 son todo `0` (sano) o todo `3` (extremo severo). Eliminarlos recortaría artificialmente los extremos reales de la escala.
4. **¿Cómo garantizan que ningún compañero cometió fuga de datos?**
   Todos cargan los mismos archivos congelados con `load_processed_splits` y `load_eval_masks`, las medias de escalado vienen calculadas solo en `train`, nuestras 9 pruebas en `verify_integrante1.py` verifican que los splits sean disjuntos y cada corrida de entrenamiento registra la huella SHA-256 de los archivos.
