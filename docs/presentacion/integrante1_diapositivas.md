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
  section.texto { font-size: 30px; }
  section.texto h2 { font-size: 36px; }
  section.texto pre { font-size: 23px; margin-bottom: 1em; }
  li { margin-bottom: 0.15em; }
---

<!-- Versión completa de las diapositivas de la parte 1 (7 diapositivas principales y 3 de respaldo, unos 7 minutos).
     La versión corta está en integrante1_diapositivas_corta.md. El texto que se dice está en integrante1_guion.md.
     Todas las cifras provienen de notebooks/01_integrante1_eda_limpieza_y_mascaramiento.ipynb y data/processed/dataset_metadata.json.
     Sin números en los títulos ni en las páginas: las partes se unen después en una sola presentación.
     Las diapositivas de respaldo van al final y solo se muestran si hay preguntas. -->

<!-- _class: portada -->

# Datos, limpieza, particiones y motor de enmascaramiento

**Proyecto DASS-42 — Parte 1: la base experimental del proyecto**

**Pregunta:** ¿qué datos reales, particiones sin fuga y escenarios de enmascaramiento permiten evaluar de forma justa cuántos ítems pueden faltar antes de superar 2 puntos de MAE?

- **Entrada:** encuesta real DASS-42 (OpenPsychometrics, 39 775 personas × 172 columnas)
- **Salida:** particiones congeladas (`train`/`val`/`test`), 12 máscaras fijas y rejilla densa
- **Referencia:** escala clínica oficial DASS-42 (0–42) y prorrateo clínico en `val`

**Recorrido:** problema y datos → limpieza → correlaciones → partición sin fuga → máscaras → límites

---

<!-- _class: texto -->

## Evaluar encuestas incompletas exige datos reales y un umbral clínico claro

- **DASS-42 real:** 42 preguntas en escala clínica 0–3 → suma de 14 ítems por subescala (Depresión, Ansiedad y Estrés, 0–42)
- **Por qué no usar las 42 completas:** sumar 14 columnas observadas sería trivial; todos los modelos predicen solo las respuestas ocultas
- **Regla justa compartida:** puntaje estimado = suma exacta de ítems observados + suma esperada de ítems ocultos
- **Umbral de 2 puntos de MAE:** casi todas las bandas clínicas abarcan 4 puntos o más (salvo *Mild* en Ansiedad, que mide 2)

---

## La limpieza conserva el 86,8 % de los registros y preserva faltantes reales

![w:1020](../../figures/01_limpieza_y_calidad.png)

39 775 crudos → **34 537 válidos** (control de palabras falsas `VCL6/9/12`, edad `[13, 90]` y tiempo ≥ 42 s); el código `0` en `TIPI` y demografía pasa a `NaN`.

---

![bg right:54% fit](../../figures/03_matriz_correlacion_dass42.png)

## Las 42 preguntas muestran estructura real y sin duplicados triviales

- **93,4 %** de los 861 pares tiene $r \ge 0{,}30$ en `train` (mediana $0{,}419$)
- Tres bloques diagonales claros: Depresión ($0{,}60$), Estrés ($0{,}47$) y Ansiedad ($0{,}43$)
- Correlación entre subescalas ($0{,}38$): permite transferir señal cuando falta un bloque
- Sin columnas de ruido ni copias triviales (solo 1 par $\ge 0{,}80$)

---

## Particiones estratificadas 70 / 15 / 15 y 12 escenarios congelados

![w:1040](../../figures/05_validacion_particiones_y_mascaras.png)

`train` (24 176), `val` (5 183) y `test` (5 178) son disjuntos y balanceados (`SEED = 42`); todos los modelos compiten sobre exactamente las mismas máscaras (`True = oculto`).

---

## Tres mecanismos de omisión simulan encuestas incompletas realistas

![w:1040](../../figures/06_patrones_visuales_mascaras.png)

- **MCAR** (8 a 32 ítems ocultos), **abandono real** según el orden `Q#I` (`k = 30` a `10`) y **bloques por subescala**
- En `val`, el prorrateo cruza 2 puntos de MAE en `mcar_40` (Ansiedad 2,05) y colapsa en bloques completos (8,3 a 10,5 puntos)

---

## Límites del conjunto de datos y siguiente paso

![w:1020](../../figures/04_tipi_y_sesgos_demograficos.png)

- **Sesgo muestral:** 57,2 % de Malasia, 77,2 % mujeres, mediana 21 años y alta autoselección hacia casos severos
- **Omisión simulada:** las máscaras se aplican sobre encuestas completadas (no capturan omisión selectiva por estigma)
- **Siguiente paso:** líneas base clínicas y de ML clásico (Parte 2) sobre estas mismas particiones y máscaras congeladas

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: distribución clínica oficial en entrenamiento

![w:1020](../../figures/02_distribucion_subescalas_y_severidad.png)

Riesgo clínico alto (*Severe* o *Extremely Severe*) en `train`: 49,9 % en Depresión, 50,3 % en Ansiedad y 35,4 % en Estrés.

---

## Respaldo: prorrateo clínico en los 12 escenarios congelados (`val`)

| Familia de escenarios | Ítems ocultos | Prorrateo MAE (Dep / Anx / Str) |
|---|---|---|
| MCAR 20 % y 40 % | 8 y 17 / 42 | 0,93–1,20 y 1,66–**2,05** |
| MCAR 60 % y 75 % | 25 y 32 / 42 | **2,51–3,12** y **3,96–4,82** |
| Abandono `k = 30` y `k = 20` | 12 y 22 / 42 | 1,39–1,67 y **2,52–2,85** |
| Abandono `k = 14` y `k = 10` | 28 y 32 / 42 | **3,45–3,95** y **4,52–5,10** |
| Bloque completo (`Dep`/`Anx`/`Str`) | 14 / 42 | **10,51** / **8,31** / **8,74** (0 ítems visibles) |

Fuente: `notebooks/01_integrante1_eda_limpieza_y_mascaramiento.ipynb`, conjunto `val` ($n = 5\,183$).

---

<!-- _class: texto -->

## Respaldo: contrato compartido y verificaciones automáticas

- **Artefactos congelados (`SEED = 42`):** `dass42_splits.npz`, `eval_masks.npz`, `dataset_metadata.json` y `eval_masks_curve.npz` (rejilla densa de 4 a 36 ítems)
- **Reglas anti-fuga:** estadísticos calculados solo en `train`; `Q#I` queda fuera del modelo base; `test` bloqueado hasta el cierre
- **Funciones árbitro:** `reconstruct_subscale_scores`, `prorate_subscale_scores` y `classify_predicted_scores` (`np.rint` en `[0, 42]`)
- **Integridad verificada:** 9 pruebas automáticas en `tests/verify_integrante1.py` y huellas SHA-256 verificadas en cada corrida
