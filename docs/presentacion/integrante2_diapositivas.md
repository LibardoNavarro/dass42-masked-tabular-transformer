# Líneas base clásicas: ¿qué podemos recuperar de un DASS-42 incompleto?

**Proyecto DASS-42 — Parte 2: referencia para evaluar el Transformer**

- **Entrada:** 42 preguntas con respuestas de 0 a 3; algunas están ocultas.
- **Proceso:** estimar los valores faltantes sin modificar los observados.
- **Salida:** reconstrucción de ítems y puntajes de depresión, ansiedad y estrés (0–42 por subescala).
- **Referencia clínica:** prorrateo, que estima directamente los puntajes.

**Recorrido:** métodos → entrenamiento y validación → resultados.

---

## Siete métodos: de la imputación simple a la predicción supervisada

| Método | ¿Cómo estima lo que falta? |
|---|---|
| Prorrateo | Extrapola el promedio observado de cada subescala. |
| Moda / Mediana | Usa el valor más frecuente / central de cada pregunta. |
| KNN | Usa las respuestas de participantes similares (30 vecinos). |
| MICE | Estima iterativamente cada pregunta a partir de las demás. |
| Ridge / LightGBM | Predice cada pregunta con regresión regularizada / árboles de decisión combinados. |

**Ridge y LightGBM:** MICE + máscara + TIPI (personalidad) + demografía → 42 regresores por método.

---

## Entrenamos con los mismos datos y comparamos con las mismas máscaras

- **Entrenamiento:** 24 176 participantes; ajuste de modelos y preprocesadores.
- **Validación:** 5 183 participantes; 12 escenarios fijos: omisión aleatoria, abandono y bloques por subescala.
- **Optimización:** 11 configuraciones de KNN, MICE, Ridge y LightGBM; selección por menor MAE global.
- **Métricas:** error de reconstrucción de ítems y error de los tres puntajes; MAE = error absoluto medio (menor es mejor).

**7 métodos × 12 escenarios = 84 evaluaciones.** El conjunto `test` se reserva para la comparación final.

---

## LightGBM gana en los 12 escenarios de validación

![w:1080](../../figures/integrante2_resumen_validacion.jpeg)

- **MAE global:** 2,04 vs. 2,84 del prorrateo (**−28,2 %**).
- **Omisión aleatoria:** 17 preguntas ocultas con MAE ≤ 2 en cada subescala; prorrateo: 8 (niveles evaluados).
- **Límite y siguiente paso:** máscaras simuladas; comparar en `test` con el Transformer.

*Fuente: notebook del integrante 2, paso 9 (validación).* 
