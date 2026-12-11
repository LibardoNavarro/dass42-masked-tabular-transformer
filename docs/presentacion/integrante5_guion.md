# Guion de exposición — Parte 5: Evaluación estadística, atención e interpretación

Guion completo de la parte 5. Acompaña a `docs/presentacion/integrante5_diapositivas.md`, en el mismo orden. La versión corta (5 diapositivas, unos 4 minutos) está en `integrante5_guion_corto.md`. Todas las cifras provienen de `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb` y `runs/eval/val_summary.json`, medidas en `val` ($n = 5\,183$). El conjunto `test` permanece bloqueado hasta integrar las Partes 2 y 4.

## Cómo usar este guion

- Cada diapositiva tiene un bloque **Texto para decir** listo para leerse o decirse en voz alta.
- Duración estimada: unos 7 minutos a ritmo normal en 7 diapositivas principales.
- Las 3 diapositivas de respaldo están al final y solo se abren si surgen preguntas.

---

## Diapositiva 1. Presentación de la parte (45 s)

**Título en pantalla:** «Evaluación estadística, atención e interpretación»

**Texto para decir:**

> Mi parte es la quinta: el evaluador unificado, las pruebas estadísticas para separar mejoras reales de ruido, el análisis de atención y el cierre del proyecto.
>
> La pregunta central que responde esta parte es cuántas preguntas extra puede perder un cuestionario DASS-42 antes de cruzar los dos puntos de MAE, si las diferencias entre modelos son estadísticamente reales y qué patrones internos muestran las capas de atención.
>
> El evaluador consume el formato común `.npz` de cualquier modelo del equipo. Como las Partes 2 y 4 siguen en desarrollo, todas las cifras que muestro hoy corresponden a validación (`val`) comparando los baselines de prorrateo contra el comité de cinco semillas del Transformer Fase 1; `test` sigue estrictamente bloqueado hasta que todos los modelos estén congelados.

**Señalar:** la pregunta y la línea del recorrido.

---

## Diapositiva 2. Curva de tolerancia al umbral de 2 puntos (65 s)

**Título en pantalla:** «El comité Transformer tolera de 3 a 4 preguntas ocultas más antes de 2 pts»

**Texto para decir:**

> Esta figura responde directamente la primera mitad de nuestra pregunta de investigación usando la rejilla densa de 4 a 36 preguntas ocultas en validación. La línea roja punteada marca el umbral clínico de dos puntos de MAE.
>
> Arriba tenemos omisión aleatoria, MCAR: el prorrateo por subescala, en naranja, cruza los dos puntos alrededor de las 18 preguntas faltantes en promedio —y en Ansiedad cae antes, a las 16,4—. El comité de cinco semillas del Transformer, en azul, tolera hasta 22,6 preguntas faltantes en promedio, es decir, más de la mitad del cuestionario y más de cuatro preguntas extra frente al prorrateo.
>
> Abajo vemos abandono temprano real siguiendo el orden `Q#I` en que cada persona vio las preguntas: el prorrateo cruza a las 16,4 preguntas ocultas y el Transformer aguanta hasta 19,3, unas tres preguntas adicionales. Además la franja azul de dispersión entre las cinco semillas casi ni se distingue, lo que confirma gran estabilidad.

**Señalar:** la línea roja en 2,0 y los recuadros de cruce en Ansiedad (MCAR: 16,4 vs 21,6) y en abandono.

---

## Diapositiva 3. Bootstrap pareado y Holm-Bonferroni (65 s)

**Título en pantalla:** «La mejora es real y significativa en los 12 escenarios tras Holm-Bonferroni»

**Texto para decir:**

> En la asignatura insistimos en comprobar si una diferencia es real o es ruido. Para eso aplicamos bootstrap pareado con mil réplicas sobre los mismos participantes de validación, reportando el intervalo de confianza al 95 % de la diferencia entre modelos, y ajustamos los valores p por comparaciones múltiples con Holm-Bonferroni.
>
> Todo punto a la izquierda de la línea punteada vertical en cero indica que el Transformer tiene menor error. En el promedio de las 30 combinaciones activas —excluyendo las seis celdas donde no hay ítems ocultos— el comité reduce el MAE en 1,02 puntos frente al prorrateo por subescala, con intervalo de −1,04 a −1,00, y en 0,82 puntos frente al prorrateo global.
>
> Como muestra el asterisco en todas las filas, las doce diferencias son estadísticamente significativas en los dos paneles: desde −0,13 en MCAR al 20 % hasta −5,09 puntos cuando falta la subescala completa de Estrés.

**Señalar:** la línea vertical en cero, los intervalos estrechos y los tres bloques completos en el panel A (−4,97, −4,27 y −5,09).

---

## Diapositiva 4. Métricas clínicas co-primarias (55 s)

**Título en pantalla:** «Menor cambio de categoría clínica y mayor discriminación de riesgo alto»

**Texto para decir:**

> Más allá del MAE en puntos, medimos el impacto clínico usando la regla única de redondeo del equipo para clasificar severidad y riesgo alto.
>
> A la izquierda vemos la métrica co-primaria más intuitiva: qué porcentaje de personas cambia de categoría clínica por culpa de las preguntas faltantes. El prorrateo por subescala cambia de categoría a un tercio de los participantes, 33,4 %; el comité Transformer lo baja a 26,6 %, una reducción pareada de 6,85 puntos porcentuales que en subescala completa llega hasta 40 puntos porcentuales menos en Ansiedad.
>
> En el centro, el Macro-F1 de las cinco categorías clínicas sube de 0,591 a 0,683, y a la derecha el PR-AUC para detectar riesgo clínico alto sube de 0,898 a 0,964.

**Señalar:** las tres barras azules más oscuras (comité 5 semillas): 26,6 %, 0,683 y 0,964.

---

## Diapositiva 5. Subgrupos demográficos y sesgo por severidad (55 s)

**Título en pantalla:** «Mejora uniforme por subgrupos, pero subestima casos extremadamente severos»

**Texto para decir:**

> Verificamos si la mejora dependía de algún grupo demográfico dominante, como Malasia o mujeres jóvenes. En el panel izquierdo vemos que la reducción del error frente al prorrateo es muy estable en todos los cortes: entre 27,8 % y 31,6 % por país, género y grupos de edad.
>
> Sin embargo, el panel derecho evidencia el límite clínico más importante del modelo actual: al estimar el valor esperado de respuestas ocultas, el Transformer tiende a comprimir los puntajes hacia el centro de la escala. Sobreestima en promedio un punto los casos normales y subestima un punto los extremadamente severos cuando la omisión es parcial —y hasta 4,2 puntos cuando falta la subescala completa—.

**Señalar:** las reducciones verdes consistentes (~30 %) en el panel A y las barras rojas en los extremos *Normal* (+3,3) y *Extremely Severe* (−4,2) del panel B.

---

## Diapositiva 6. Análisis responsable de mapas de atención (60 s)

**Título en pantalla:** «La atención en Capa 1 agrupa subescalas y consulta ítems observados»

**Texto para decir:**

> Promediamos los mapas de atención de las cinco semillas en `mcar_40` sobre validación para inspeccionar cómo circula la información dentro del Transformer.
>
> En la Capa 1, panel izquierdo, aparecen nítidamente los tres bloques diagonales de Depresión, Ansiedad y Estrés, aunque el modelo nunca recibió etiquetas de subescala durante el preentrenamiento autosupervisado. Cuantitativamente, en la Capa 1 las preguntas ocultas dirigen el 62,5 % de su atención a preguntas DASS observadas y ponderan entre 2,8 y 4,9 veces más a su propia subescala que a las otras dos. En la Capa 3, panel central, los pesos se distribuyen de forma más uniforme entre todas las preguntas.
>
> Cerramos esta gráfica con una advertencia metodológica explícita: un mayor peso de atención indica qué entradas pesaron más en esa operación lineal de la red, pero no prueba causalidad clínica ni constituye una explicación completa del diagnóstico.

**Señalar:** los tres cuadrados brillantes en la diagonal de la Capa 1 (panel A) y la caída de las barras de Capa 1 a Capa 3 (panel C).

---

## Diapositiva 7. Límites y cierre hacia la evaluación única en prueba (45 s)

**Título en pantalla:** «Límites actuales y plan para la evaluación única en prueba»

**Texto para decir:**

> En resumen, el evaluador unificado ya está operativo y verificado con ocho pruebas automáticas, pero los resultados de hoy son deliberadamente provisionales sobre validación.
>
> Quedan dos pasos antes de emitir el veredicto final del proyecto: primero, integrar en el registro de `src/evaluate.py` los modelos congelados de la Parte 2 —Ridge y LightGBM— y de la Parte 4 —MLP con máscara, Transformer ajustado en Fase 2 y la ablación sin preentrenar— para comprobar si la Fase 2 corrige el sesgo en casos extremadamente severos y cuánto aporta frente a LightGBM; segundo, desbloquear una única vez el conjunto de prueba con la bandera explícita `--split test --allow-test` y reportar los intervalos finales definitivos.

**Señalar:** la primera y última viñeta.

---

## Preguntas probables y respuestas cortas

1. **¿Por qué usar bootstrap pareado en lugar de comparar simplemente las medias?**
   Porque al evaluar dos modelos exactamente sobre las mismas 5 183 personas, el bootstrap pareado cancela la variabilidad entre individuos y mide si la diferencia modelo A − modelo B es real o ruido muestral, generando un IC 95 % riguroso.
2. **¿Por qué aplicar Holm-Bonferroni?**
   Al probar 12 escenarios a la vez aumenta la probabilidad de falsos positivos por azar; Holm-Bonferroni controla la tasa de error familiar manteniendo potencia estadística.
3. **¿Por qué excluyen 6 celdas de las 36 (12 escenarios × 3 subescalas)?**
   Porque en `block_dep_100`, `block_anx_100` y `block_str_100` las dos subescalas no ocultas tienen error exactamente 0 por construcción; incluirlas diluiría artificialmente el MAE de todos los modelos.
4. **¿Qué pasa si al correr finalmente en `test` LightGBM empata con el Transformer?**
   Nuestra pregunta de investigación está diseñada para defender honestamente cualquier resultado: cuantificamos el número exacto de ítems tolerados antes de 2 puntos y el costo computacional frente a la ganancia real con intervalos de confianza.
