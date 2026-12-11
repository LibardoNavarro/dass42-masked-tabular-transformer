# Guion corto de exposición — Parte 1: Datos, limpieza, particiones y motor de enmascaramiento

Versión corta del guion de la parte 1, para cuando el tiempo de exposición es reducido. Acompaña a `docs/presentacion/integrante1_diapositivas_corta.md`, en el mismo orden. La versión completa (7 diapositivas, unos 7 minutos) está en `integrante1_guion.md`. Todas las cifras provienen de `notebooks/01_integrante1_eda_limpieza_y_mascaramiento.ipynb` y `data/processed/dataset_metadata.json`. Ninguna cifra proviene de `test`.

## Cómo usar este guion

- Cada diapositiva tiene un bloque **Texto para decir** listo para leerse en voz alta.
- Duración: unos 4 minutos a ritmo normal (alrededor de 600 palabras) en 5 diapositivas principales.
- Las 4 diapositivas de respaldo están al final y solo se abren si surgen preguntas.

## Qué se conserva y qué pasa a respaldo

| Contenido | En la versión corta | En la versión completa |
|---|---|---|
| Presentación de la parte y objetivo | Diapositiva 1 | Diapositiva 1 |
| Regla justa de puntaje y umbral de 2 puntos | Integrado en Diapositiva 1 y 4 | Diapositiva 2 |
| Limpieza de datos y faltantes reales | Diapositiva 2 | Diapositiva 3 |
| Estructura de correlaciones (42×42) | Diapositiva 3 | Diapositiva 4 |
| Particiones estratificadas y 12 máscaras | Diapositiva 4 | Diapositivas 5 y 6 |
| Patrón visual de las máscaras | Respaldo «patrones visuales» | Diapositiva 6 |
| Sesgos demográficos, límites y siguiente paso | Diapositiva 5 | Diapositiva 7 |

---

## Diapositiva 1. Presentación de la parte (35 s)

**Título en pantalla:** «Datos, limpieza, particiones y motor de enmascaramiento»

**Texto para decir:**

> Mi parte es la primera: los datos, su limpieza, las particiones sin fuga y el motor de enmascaramiento que comparte todo el equipo.
>
> La pregunta del proyecto es cuántas respuestas pueden faltar en el cuestionario DASS-42 antes de que la estimación de Depresión, Ansiedad y Estrés se desvíe más de dos puntos de MAE —que equivale como máximo a media categoría clínica en casi toda la escala—. Para evaluarlo sin trampas, todos los modelos conservan las respuestas observadas exactas y predicen solo las ocultas.
>
> Voy a mostrar la limpieza, las correlaciones reales del cuestionario, las particiones con las 12 máscaras congeladas y los límites de los datos.

**Señalar:** la pregunta y la línea del recorrido.

---

## Diapositiva 2. Limpieza y faltantes reales (45 s)

**Título en pantalla:** «La limpieza conserva 34 537 respuestas reales (86,8 %) y preserva faltantes»

**Texto para decir:**

> Partimos de 39 775 encuestas reales de OpenPsychometrics y aplicamos tres filtros objetivos de calidad: descartamos 5 192 personas que marcaron palabras inventadas en el control de lectura, 8 edades imposibles y 38 personas que respondieron en menos de 42 segundos. Quedamos con 34 537 participantes válidos, el 86,8 %.
>
> Llevamos las 42 respuestas a la escala clínica oficial de 0 a 3, de modo que cada subescala suma entre 0 y 42. En las variables auxiliares —personalidad TIPI y demografía— convertimos el código cero de pregunta omitida en faltante real, NaN, para no distorsionar los valores.

**Señalar:** el paso de 39 775 a 34 537 en el panel A y las barras naranjas de faltantes reales en el panel B.

---

## Diapositiva 3. Estructura de correlaciones (45 s)

**Título en pantalla:** «Las 42 preguntas tienen estructura real para reconstruir faltantes»

**Texto para decir:**

> Al analizar las correlaciones exclusivamente sobre entrenamiento, vemos por qué este conjunto de datos sí sirve para el proyecto: el 93,4 % de los pares tiene correlación de al menos 0,30, con mediana de 0,42.
>
> Se distinguen claramente los tres bloques de Depresión, Ansiedad y Estrés, con correlaciones internas entre 0,43 y 0,60, pero también una correlación de 0,38 entre escalas distintas y correlaciones reales con la personalidad TIPI de hasta 0,59. Además casi ningún par supera 0,80: hay señal genuina para reconstruir respuestas faltantes, sin preguntas duplicadas triviales.

**Señalar:** los tres bloques diagonales y el color amarillo fuera de la diagonal.

---

## Diapositiva 4. Particiones y 12 máscaras congeladas (55 s)

**Título en pantalla:** «Particiones balanceadas sin fuga y 12 escenarios congelados»

**Texto para decir:**

> Partimos los datos en 70 % entrenamiento, 15 % validación y 15 % prueba de forma estratificada y con semilla fija 42. Como muestra el panel izquierdo, las tasas de riesgo alto son prácticamente idénticas en los tres conjuntos, sin filas repetidas, y `test` queda bloqueado hasta el cierre.
>
> A la derecha están los 12 escenarios de enmascaramiento congelados para evaluar a todos los modelos en igualdad de condiciones: omisión aleatoria del 20 al 75 %, abandono temprano usando el orden real `Q#I` en que cada persona vio las preguntas, y omisión de bloques completos por subescala.
>
> Al calibrar el prorrateo clínico en validación vemos que cruza los dos puntos en MCAR al 40 % y colapsa entre 8,3 y 10,5 puntos cuando falta una subescala completa.

**Señalar:** el balance del panel A y las tres familias de barras del panel B.

---

## Diapositiva 5. Límites y siguiente paso (50 s)

**Título en pantalla:** «Límites del conjunto de datos y siguiente paso»

**Texto para decir:**

> Para cerrar, destacamos los límites reales de la muestra: el 57 % proviene de Malasia, el 77 % son mujeres, la mediana de edad es de 21 años y existe un sesgo fuerte de autoselección hacia casos severos porque los usuarios buscaron el test en internet. Además, las omisiones son simuladas sobre encuestas terminadas y no capturan omisión selectiva por estigma.
>
> Por eso el proyecto evalúa una metodología para cuestionarios incompletos y no un diagnóstico clínico listo para población general. Todo el contrato de datos quedó verificado con nueve pruebas automáticas, listo para que la Parte 2 evalúe las líneas base clásicas sobre estas mismas máscaras.

**Señalar:** Malasia (57,2 %) en el panel B y la mediana de 21 años en el panel C.

---

## Preguntas probables y respuestas cortas

1. **¿Por qué descartaron un dataset de burnout inicial?**
   Al revisarlo comprobamos que era sintético: 22 de 39 columnas tenían correlación ~0,00 y las restantes eran copias lineales casi idénticas. DASS-42 aporta casi 40 000 respuestas reales con estructura genuina.
2. **¿Por qué `Q#I` no entra al modelo base?**
   Para no depender del orden aleatorio de una interfaz web particular; queda fuera del modelo base por contrato y solo se admite como variante declarada.
3. **¿Por qué conservar los *straight-liners*?**
   Tras filtrar por palabras falsas (`VCL`) y tiempo mínimo (≥ 42 s), quedan 161 casos (0,47 %), de los cuales 151 son los extremos todo `0` o todo `3`; borrarlos sesgaría los extremos reales de la escala.
4. **¿Cómo aseguran cero fuga de datos?**
   Todos cargan los mismos archivos congelados con `load_processed_splits` y `load_eval_masks`, los estadísticos se calculan solo en `train`, las 9 pruebas de `verify_integrante1.py` verifican splits disjuntos y las corridas registran la huella SHA-256 de los datos.
