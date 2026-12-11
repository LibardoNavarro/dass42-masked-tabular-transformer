---
marp: true
paginate: true
size: 16:9
---

<!-- Diapositivas de la parte 3. El texto que se dice está en integrante3_guion.md, con la misma numeración.
     Todas las cifras provienen de notebooks/03_integrante3_transformer_preentrenamiento.ipynb y se midieron en val. -->

# Tabular Transformer y preentrenamiento autosupervisado

**Proyecto DASS-42 — Parte 3**
Jonatan Estiven Sanchez Vargas

El modelo aprende a completar un cuestionario incompleto; con eso se estima el puntaje.

- Entrada: una parte de las 42 respuestas del DASS-42
- Salida: las respuestas que faltan → puntaje de Depresión, Ansiedad y Estrés
- Referencia: el prorrateo clínico

---

## 2. Cada pregunta es una ficha

- **59 fichas:** 42 ítems DASS, 10 ítems TIPI, 7 variables demográficas
- Ficha = embedding de identidad (qué pregunta) + embedding de valor (qué se respondió)
- Una respuesta oculta entra como `[MASK]`
- Sin codificación posicional: las columnas de una tabla no tienen orden

---

## 3. Autoatención y preentrenamiento por enmascaramiento

Atención(Q, K, V) = softmax(QKᵀ / √d_k) · V

- Codificador *Pre-Norm*: 3 capas, 4 cabezas, `d_model = 64`
- En cada lote se ocultan respuestas al azar y el modelo las reconstruye
- No necesita etiquetas: las propias respuestas son el objetivo (la idea de BERT)
- Pérdida: entropía cruzada solo en las celdas ocultas

---

## 4. Entrenamiento corto y estable

![w:820](../../figures/07_curvas_semilla_42.png)

- AdamW, tasa 5·10⁻⁴, *dropout* 0,1, decaimiento de pesos, recorte de gradiente
- Máscaras nuevas en cada lote; parada temprana (paciencia 12) sobre `val`
- 5 semillas: entropía cruzada 0,9877 ± 0,0014 · 135 336 parámetros · 2,5 a 5 min por modelo en una GPU L4

---

## 4b. Respaldo: validación de las cinco semillas

![w:860](../../figures/07_curvas_preentrenamiento.png)

- Las cinco semillas recorren la misma trayectoria
- Difieren en cuándo se detuvo cada una: mejor época entre la 36 y la 90

---

## 5. El modelo mejora al prorrateo en los 12 escenarios

![w:900](../../figures/16_mae_por_familia.png)

- Error medio: **2,40 frente a 3,41 puntos**, un 30 % menos (5 semillas)
- Cuando falta una subescala entera el error baja a la mitad, pero queda en 4,4 puntos
- Por debajo del umbral clínico de 2 puntos solo con omisión moderada

---

## 5b. Respaldo: detalle por escenario y subescala

![w:860](../../figures/15_mae_mapa_escenario_subescala.png)

El modelo tiene menor error en las 30 combinaciones; la reducción va del 9 % al 58 % y crece con la información faltante.

---

## 6. Generaliza a personas nuevas y no hay señal de sobreajuste

![w:760](../../figures/12_brecha_generalizacion.png)

- **Brecha `val` − `train`:** +0,021 ± 0,002 puntos de error (0,9 %)
- **Tras la mejor época:** la pérdida de `val` no sube; la parada se activó por oscilaciones
- **Modelo más ancho:** brecha un tercio mayor, mismo error en `val`
- **Más datos:** 2,46 → 2,43 → 2,41 → 2,40 puntos al duplicar; rendimientos decrecientes

---

## 6b. Respaldo: curva de aprendizaje por cantidad de datos

![w:860](../../figures/13_curva_aprendizaje_datos.png)

Con la octava parte de los datos (3 022 personas) se conserva una reducción del 28 % frente al prorrateo.

---

## 7. La mejora viene de los 42 ítems, no del tamaño ni de la información extra

![w:780](../../figures/19_aporte_auxiliares.png)

- Solo con los 42 ítems conserva el **90 % de la ventaja** (2,50 frente a 3,41)
- Un modelo 4 veces mayor tiene el mismo error (2,40)
- La posición de presentación solo ayuda en abandono (−0,045 puntos); las otras variantes no se distinguen del ruido

---

## 7b. Respaldo: variantes frente a la base

![w:960](../../figures/20_variantes_diferencias.png)

Solo la variante con posición sale de la franja de ruido, y solo en abandono. Por género, lengua materna y edad la reducción frente al prorrateo es del 28 % al 30 %.

---

## 8. Qué mira el modelo, límites y siguiente paso

![w:520](../../figures/10_mapa_atencion_capa1.png)

- La primera capa atiende 3,3 a 4,2 veces más a la propia subescala. **Mayor atención no prueba importancia causal**
- **Límite principal:** subestima los puntajes más altos (1,0 punto; 4,2 si falta la subescala)
- Solo validación; máscaras simuladas; sin intervalos por persona
- **Siguiente paso:** ajuste fino sobre el puntaje y ablación sin preentrenamiento

---

## 8b. Respaldo: sesgo por nivel de severidad

![w:760](../../figures/25_sesgo_por_severidad.png)

El modelo acerca sus estimaciones al centro de la escala: sobreestima los puntajes bajos y subestima los altos, sobre todo cuando falta la subescala completa.
