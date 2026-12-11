---
marp: true
paginate: false
size: 16:9
style: |
  section { font-size: 25px; padding: 44px 60px; place-content: start; }
  section.portada, section.separador { place-content: safe center; }
  h1 { font-size: 46px; }
  h2 { font-size: 33px; margin-bottom: 0.4em; }
  p > img { display: block; margin: 0 auto; }
  section.texto { font-size: 29px; }
  section.texto h2 { font-size: 36px; }
  section.texto pre { font-size: 23px; margin-bottom: 1em; }
  li { margin-bottom: 0.15em; }
---

<!-- Versión corta de las diapositivas de la parte 3 (unos 5 minutos, 6 diapositivas).
     La versión completa está en integrante3_diapositivas.md. El texto que se dice está en integrante3_guion_corto.md, en el mismo orden.
     Todas las cifras provienen de notebooks/03_integrante3_transformer_preentrenamiento.ipynb y se midieron en val.
     Sin números en los títulos ni en las páginas: las partes se unen después en una sola presentación.
     Las diapositivas de respaldo van al final y solo se muestran si hay preguntas. -->

<!-- _class: portada -->

# Tabular Transformer y preentrenamiento autosupervisado

**Proyecto DASS-42 — Parte 3: el modelo principal**

**Pregunta:** ¿un modelo que solo aprende a completar un cuestionario incompleto estima los puntajes mejor que el prorrateo clínico?

- **Entrada:** una parte de las 42 respuestas del DASS-42
- **Salida:** las respuestas que faltan → puntaje de Depresión, Ansiedad y Estrés
- **Referencia:** el prorrateo clínico

**Recorrido:** modelo → entrenamiento → resultado frente al prorrateo → límites

---

<!-- _class: texto -->

## Cada pregunta es una ficha; el modelo reconstruye las respuestas ocultas

```text
Entrada:  P1 = 2   P2 = [MASK]   ...   P42 = 0   TIPI1 = 5   ...   edad = 23
Salida:   P2 -> probabilidad de responder 0, 1, 2 o 3
```

- **Fichas:** 59 (42 ítems DASS, 10 TIPI, 7 demográficas); identidad + valor, sin codificación posicional
- **Modelo:** codificador con autoatención, 3 capas y 4 cabezas
- **Preentrenamiento:** se ocultan respuestas al azar y el modelo las reconstruye (la idea de BERT)

---

## Entrenamiento corto y estable, sin señal de sobreajuste

![w:1040](../../figures/07_curvas_semilla_42.png)

- AdamW, *dropout*, máscaras nuevas en cada lote y parada temprana (paciencia 12) sobre `val`
- 5 semillas: entropía cruzada 0,9877 ± 0,0014 · 135 336 parámetros · 2,5 a 5 min por modelo (GPU L4)
- **Brecha `val` − `train`:** +0,021 ± 0,002 puntos de error (0,9 %)

---

## El modelo mejora al prorrateo en los 12 escenarios

![w:880](../../figures/16_mae_por_familia.png)

- Error medio: **2,40 frente a 3,41 puntos**, un 30 % menos (5 semillas, `val`)
- Si falta una subescala entera baja a la mitad (4,4), aún sobre el umbral clínico de 2 puntos
- Solo con los 42 ítems conserva el **90 % de la ventaja**; un modelo 4 veces mayor no la mejora

---

## Menor error en las 30 combinaciones de escenario y subescala

![w:880](../../figures/15_mae_mapa_escenario_subescala.png)

La reducción va del 9 % al 58 % y crece con la información faltante (panel verde).

---

![bg right:60% fit](../../figures/25_sesgo_por_severidad.png)

## Límite principal: subestima los puntajes más altos

- Nivel extremadamente severo: **−1,0 punto**; **−4,2** si falta la subescala completa
- Además: solo validación, máscaras simuladas, sin intervalos por persona
- **Siguiente paso:** ajuste fino sobre el puntaje y ablación sin preentrenamiento

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: validación de las cinco semillas

![w:1040](../../figures/07_curvas_preentrenamiento.png)

- Las cinco semillas recorren la misma trayectoria
- Difieren en cuándo se detuvo cada una: mejor época entre la 36 y la 90

---

## Respaldo: brecha entre entrenamiento y validación

![w:900](../../figures/12_brecha_generalizacion.png)

- **Brecha `val` − `train`:** +0,021 ± 0,002 puntos de error (0,9 %)
- **Tras la mejor época:** la pérdida de `val` no sube; la parada se activó por oscilaciones
- **Modelo más ancho:** brecha un tercio mayor, mismo error en `val`

---

## Respaldo: curva de aprendizaje por cantidad de datos

![w:1040](../../figures/13_curva_aprendizaje_datos.png)

Al duplicar los datos: 2,46 → 2,43 → 2,41 → 2,40 puntos. Con la octava parte (3 022 personas) se conserva una reducción del 28 % frente al prorrateo.

---

## Respaldo: la ventaja viene de los 42 ítems

![w:940](../../figures/19_aporte_auxiliares.png)

- Solo con los 42 ítems conserva el **90 % de la ventaja** (2,50 frente a 3,41)
- Un modelo 4 veces mayor tiene el mismo error (2,40)

---

## Respaldo: variantes frente a la base

![w:1100](../../figures/20_variantes_diferencias.png)

- Solo la variante con posición sale de la franja de ruido, y solo en abandono (−0,045 puntos)
- Por género, lengua materna y edad la reducción frente al prorrateo es del 28 % al 30 %

---

![bg right:50% fit](../../figures/10_mapa_atencion_capa1.png)

## Respaldo: la atención sigue la estructura del cuestionario

- Pesos de atención entre las 42 preguntas, primera capa
- Cada pregunta atiende **3,3 a 4,2 veces más** a las de su propia subescala
- En la última capa la preferencia se atenúa: 1,1 a 1,5 veces
- **Mayor atención no prueba importancia causal**
