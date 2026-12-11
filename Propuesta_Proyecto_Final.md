# Propuesta de Proyecto Final — Deep Learning

## 1. Título del Proyecto
**Estimación de Depresión, Ansiedad y Estrés en Encuestas Incompletas (DASS-42) mediante Aprendizaje Autosupervisado por Enmascaramiento y Transformers Tabulares**

---

## 2. Planteamiento del Problema y Motivación

En aplicaciones reales de tamizaje psicológico y salud mental digital, los cuestionarios extensos como la escala **DASS-42** (*Depression, Anxiety and Stress Scales*, 42 ítems) presentan un problema recurrente: **las personas omiten preguntas sensibles o abandonan la encuesta antes de terminarla**.

En la práctica clínica habitual, las encuestas incompletas suelen resolverse mediante **prorrateo** (multiplicar el promedio de los ítems respondidos de cada subescala por 14) o mediante imputación simple seguida de un modelo supervisado. Sin embargo, cuando falta una proporción alta del cuestionario —o cuando se omite un bloque completo de preguntas de una misma subescala— el prorrateo pierde precisión o queda indefinido ($0$ ítems observados en la subescala), mientras que modelos multivariados pueden aprovechar las correlaciones entre síntomas y rasgos de personalidad (`TIPI`).

### Pregunta de investigación
> **En cuestionarios DASS-42 incompletos, donde las personas omiten preguntas o abandonan antes de terminar, ¿cuántas respuestas pueden faltar antes de que la estimación de los niveles de Depresión, Ansiedad y Estrés se desvíe más de 2 puntos de MAE por subescala, y logra un Tabular Transformer entrenado con enmascaramiento autosupervisado (*Masked Feature Modeling*) reducir esa degradación frente al prorrateo, la imputación con LightGBM y un MLP con máscara?**

### Justificación del umbral clínico de 2 puntos
En la escala oficial DASS-42 (0–42 por subescala), casi todas las bandas de severidad clínica abarcan **4 puntos o más** (*Mild* en Depresión: 10–13; *Mild* en Estrés: 15–18; *Moderate* y *Severe*: 5–7 puntos), con la única excepción de *Mild* en Ansiedad, que abarca 2 puntos (8–9). Por ello, un **MAE de 2 puntos** representa un límite práctico interpretable equivalente, como máximo, a media categoría clínica en casi todo el rango de la escala.

Además, esta formulación permite **defender cualquier resultado honestamente**: tanto si el Transformer supera a las líneas base en escenarios exigentes (abandono alto u omisión por bloques), como si empata con LightGBM o prorrateo en tasas bajas de faltantes (cuantificando con precisión a partir de qué punto se justifica o no un modelo de Deep Learning).

### Integración coherente entre reconstrucción y estimación del puntaje (sin tautologías)
Dado que en DASS-42 el puntaje de cada subescala $c \in \{\text{Dep}, \text{Anx}, \text{Str}\}$ es la suma exacta de sus 14 ítems, **reconstruir los ítems faltantes y estimar el puntaje total forman parte del mismo mecanismo**. Jamás se predice el puntaje desde las 42 respuestas completas (lo cual sería una suma trivial / fuga de objetivo). En todos los modelos evaluados sobre cuestionarios incompletos, la estimación final del puntaje conserva los ítems observados exactos y suma la contribución predicha solo para los ítems enmascarados:

$$\hat{S}_c = \sum_{j \in c \cap \text{obs}} q_j + \sum_{j \in c \cap \text{mask}} \mathbb{E}[\hat{q}_j]$$

De esta forma, la **métrica principal** responde directamente a la pregunta clínica (MAE del puntaje total por subescala respecto al umbral de 2 puntos y % de cambio de categoría clínica), mientras que la **calidad de reconstrucción ítem a ítem** (MAE ordinal, Macro-F1 y QWK sobre celdas ocultas) actúa como análisis mecanístico para explicar *por qué* cada modelo degrada más o menos.

---

## 3. Dataset y Preprocesamiento

Usaremos el dataset real **Depression Anxiety Stress Scales Responses (DASS-42)** de OpenPsychometrics (`lucasgreenwell/depression-anxiety-stress-scales-responses`, 2017–2019), disponible localmente en `data/dass42/data.csv`.

* **Tamaño crudo:** 39,775 participantes reales × 172 columnas.
* **Variables principales:**
  * **42 ítems DASS (`Q1A`–`Q42A`):** respuestas en escala Likert (1–4, reescaladas a 0–3 según Lovibond & Lovibond, 1995; 14 ítems por subescala). El EDA en `train` limpio ($n = 24{,}176$) confirmó correlaciones reales y estructuradas (**93.4%** de los 861 pares tienen $r \ge 0.30$, mediana **$0.419$**, rango $[0.243, 0.812]$, sin columnas de ruido puro ni duplicados triviales).
  * **Metadatos de aplicación:** orden aleatorio real en que cada usuario vio cada pregunta (`Q1I`–`Q42I`) y tiempos por pregunta (`Q1E`–`Q42E`).
  * **Personalidad Big-Five (`TIPI1`–`TIPI10`):** 10 ítems en escala 1–7 con correlaciones reales frente a DASS (hasta $r = +0.59$ y $-0.53$).
  * **Demografía auxiliar:** `age`, `familysize`, `gender`, `education`, `urban`, `engnat`, `married`.
  * **Control de validez (`VCL6`, `VCL9`, `VCL12`):** 3 palabras ficticias (*cuivocal*, *florted*, *verdid*) para detectar respuestas sin lectura.

### Limpieza y partición sin fuga de datos (ya ejecutada y congelada con `SEED = 42`)
1. **Control de calidad:** filtrado por validez (`VCL6 = VCL9 = VCL12 = 0`), edad plausible `[13, 90]`, tiempo mínimo `testelapse >= 42 s` (≥ 1 s/ítem) y deduplicación exacta → **34,537 participantes válidos (86.83%)**.
2. **Faltantes reales preservados:** el valor `0` (pregunta omitida) en `TIPI` y demografía, así como `familysize` fuera de `[1, 20]`, se convierten explícitamente a `NaN`.
3. **Partición estratificada fija (70% / 15% / 15%):** `train` (`24,176`), `val` (`5,183`) y `test` (`5,178`), estrictamente disjuntas y con balance idéntico de riesgo alto en las tres subescalas. Todo ajuste (escaladores, imputadores y preentrenamiento autosupervisado) se realiza exclusivamente sobre `train`; `test` se evalúa una única vez al final.

---

## 4. Escenarios de Enmascaramiento (12 Escenarios Congelados)

Todos los modelos se evalúan sobre exactamente las **mismas máscaras congeladas** (`data/processed/eval_masks.npz`, convención `True = oculto`, `False = observado`) en tres familias de escenarios:

1. **Omisión aleatoria (MCAR):** `mcar_20` (8/42), `mcar_40` (17/42), `mcar_60` (25/42) y `mcar_75` (32/42) ítems ocultos por persona.
2. **Abandono temprano realista (*Survey Dropout*):** usando el orden real `Q#I` en que cada usuario vio el test, conservar solo las primeras $k \in \{30, 20, 14, 10\}$ preguntas (`dropout_k30`, `dropout_k20`, `dropout_k14`, `dropout_k10`).
3. **Omisión por bloque / subescala:** `block_dep_100`, `block_anx_100`, `block_str_100` (14/14 ítems de una subescala ocultos — donde el prorrateo queda indefinido) y `block_mixed_70` (10/14 de una subescala + 8/28 del resto).

> *Verificación preliminar en `val`:* el **prorrateo** cruza el umbral de 2 puntos de MAE justo en `mcar_40` (Ansiedad = 2.05) y entre `dropout_k30` (1.55) y `dropout_k20` (2.69), y colapsa en `block_*_100` (MAE de 8.3 a 10.5 puntos), confirmando que los 12 escenarios están perfectamente calibrados alrededor de nuestra pregunta de investigación.
>
> *Rejilla densa complementaria:* adicionalmente, `data/processed/eval_masks_curve.npz` (archivo aparte, sin modificar `eval_masks.npz`) congela **18 escenarios** de 4 a 36 preguntas ocultas en pasos de 4 (9 niveles MCAR y 9 niveles de abandono real por `Q#I`) para trazar con precisión exacta la curva de tolerancia frente al umbral de 2 puntos. Para convertir puntajes continuos estimados a severidad y riesgo alto, todos los modelos usan la regla única `classify_predicted_scores` (`np.rint` acotado a `[0, 42]`).

---

## 5. Arquitectura Propuesta: Tabular Transformer con Masked Feature Modeling

Se implementará un **Tabular Transformer** (inspirado en *FT-Transformer* y preentrenamiento tipo *BERT* para encuestas):

* **Feature Tokenizer:** cada una de las 42 preguntas DASS, 10 ítems `TIPI` y 7 variables demográficas se representa como un token en $\mathbb{R}^d$ ($d = 64$ o $128$):
  $$\mathbf{h}_j = \mathbf{e}^{\text{item}}_j + \mathbf{e}^{\text{val}}_j(x_j)$$
* **Token `[MASK]`:** cuando una pregunta está oculta o ausente, $\mathbf{e}^{\text{val}}_j(x_j)$ se reemplaza por un vector aprendible $\mathbf{e}_{\text{MASK}}$, conservando $\mathbf{e}^{\text{item}}_j$ para identificar *qué pregunta* falta (sin *positional encoding* secuencial, pues el orden de columnas es arbitrario).
* **Encoder Transformer:** $L \in \{3, 4\}$ capas *Pre-Norm* con *Multi-Head Self-Attention* ($H = 4$ cabezas), *Feed-Forward*, *Dropout* y sumas residuales.
* **Entrenamiento en dos etapas (y ablación):**
  1. **Preentrenamiento autosupervisado (*Masked Survey Modeling*):** en cada lote se muestrean máscaras dinámicas mezclando MCAR ($p \sim \mathcal{U}(0.15, 0.75)$), abandono real (`Q#I`) y bloques. Una cabeza por token predice la distribución sobre las 4 respuestas ordinales `{0, 1, 2, 3}`, optimizando *Cross-Entropy* (más término ordinal/esperado) **exclusivamente sobre las celdas enmascaradas**. A partir de las probabilidades predichas se obtiene $\mathbb{E}[\hat{q}_j] = \sum_{k=0}^{3} k \cdot p_{j,k}$ y el puntaje total $\hat{S}_c$.
  2. **Ajuste conjunto / *Fine-Tuning* orientado al puntaje:** se añade una pérdida directa sobre el error del puntaje reconstruido $\hat{S}_c$ (MAE / Huber loss por subescala) manteniendo el enmascaramiento dinámico y parada temprana en `val`. Además, se evaluará en ablación la diferencia frente al mismo Transformer entrenado sin preentrenamiento autosupervisado.

---

## 6. Diseño Experimental y Comparación Honesta

Compararemos **6 enfoques** sobre exactamente las mismas particiones y las mismas 12 máscaras:

| # | Modelo | Rol en la comparación |
|---|---|---|
| 1 | **Prorrateo por subescala** (promedio respondido × 14; media de `train` si $m=0$) | **Estándar clínico habitual** en encuestas psicológicas. |
| 2 | **Imputación (Moda/Mediana o MICE/KNN) + Ridge** | Línea base lineal multivariada (aprovecha correlaciones entre ítems y `TIPI`). |
| 3 | **Imputación / predicción por ítem con LightGBM** | Línea base fuerte de ML clásico para datos tabulares. |
| 4 | **MLP con vector de máscara binaria (`[x, mask]`)** | Línea base de Deep Learning *sin* mecanismo de atención. |
| 5a | **Tabular Transformer (sin preentrenamiento autosupervisado)** | Ablación para aislar cuánto aporta la arquitectura Transformer sola. |
| 5b | **Tabular Transformer + Masked Pretraining (propuesto)** | Modelo completo: arquitectura + aprendizaje autosupervisado. |

### Métricas y rigor estadístico ("¿es real o es ruido?")
* **Métrica principal (responde la pregunta):** **MAE del puntaje total (0–42)** por subescala frente al **umbral de 2 puntos**, y curva de **máximo número de respuestas faltantes tolerables** antes de superar 2 puntos de MAE.
* **Métricas clínicas secundarias:** porcentaje de participantes que cambian de categoría clínica de severidad, Macro-F1 de severidad y PR-AUC para detección de riesgo alto (`Severe` / `Extremely Severe`).
* **Métricas mecanísticas (reconstrucción por ítem en celdas ocultas):** MAE ordinal (0–3), Macro-F1 y *Quadratic Weighted Kappa* (QWK).
* **Control de ruido:** **5 semillas independientes** en los modelos neuronales (media ± desviación estándar + comité) e **intervalos de confianza *bootstrap* al 95% (1,000 réplicas)** sobre la diferencia de MAE en `test` contra el mejor baseline.
* **Análisis de atención responsable:** mapas de atención promedio entre las 42 preguntas para observar si las cabezas agrupan espontáneamente Depresión, Ansiedad y Estrés, dejando explícito que **mayor peso de atención ≠ causalidad clínica**.

---

## 7. División de Trabajo para 5 Integrantes

| Integrante | Rol Principal | Entregables Concretos |
|---|---|---|
| **Integrante 1** | **Datos, EDA y Motor de Enmascaramiento** *(completado)* | Limpieza (`VCL`, outliers, `0 → NaN`), partición fija `70/15/15` sin fuga, EDA con 6 figuras, módulo reproducible de las 12 máscaras congeladas y muestreador dinámico de entrenamiento (`src/`, `data/processed/`, `tests/verify_integrante1.py`). |
| **Integrante 2** | **Líneas Base Clínicas y de ML Clásico** | Implementación y evaluación completa del **Prorrateo clínico**, **Imputación (MICE/KNN) + Ridge** y **LightGBM** sobre las 12 máscaras congeladas (validación de hiperparámetros en `val` y predicciones guardadas para `test`). |
| **Integrante 3** | **Tabular Transformer y Preentrenamiento Autosupervisado (Fase 1)** | Implementación en PyTorch del *Feature Tokenizer*, token `[MASK]` y *Transformer Encoder*; preentrenamiento autosupervisado (*Masked Survey Modeling*) con pérdida solo en ítems enmascarados, reconstrucción esperada $\mathbb{E}[\hat{q}_j]$ y curvas de aprendizaje. |
| **Integrante 4** | **Baseline MLP con Máscara, Ajuste Orientado al Puntaje (Fase 2) y Ablaciones** | Implementación del **MLP con máscara binaria**, ajuste de Fase 2 del Transformer orientado al puntaje reconstruido $\hat{S}_c$, ablación con vs. sin preentrenamiento autosupervisado y corridas reproducibles con **5 semillas**. |
| **Integrante 5** | **Evaluación Estadística, Análisis de Atención y Exposición** | Pipeline unificado de evaluación única en `test` (curvas de MAE vs. # de ítems faltantes con línea de referencia en **2 puntos**, *bootstrap* IC 95%, % cambio de categoría clínica), mapas de atención entre las 42 preguntas, análisis de subgrupos/limitaciones y coordinación de la presentación final. |

---

## 8. Cronograma Tentativo (4 Semanas / Hitos)

1. **Hito 1 — Datos y contratos congelados (Semana 1 — listo):** EDA, limpieza, splits fijos `train/val/test`, 12 máscaras compartidas y pruebas automáticas.
2. **Hito 2 — Líneas base y prototipo Transformer (Semana 2):** Prorrateo, Ridge, LightGBM y MLP con máscara evaluados en `val`; primera corrida funcional del Tabular Transformer (Fase 1, 1 semilla).
3. **Hito 3 — Entrenamiento completo y ablaciones (Semana 3):** Corridas con 5 semillas (MLP, Transformer sin preentrenamiento y Transformer preentrenado) + barrido completo de los 12 escenarios.
4. **Hito 4 — Evaluación única en `test`, análisis y exposición (Semana 4):** Curvas frente al umbral de 2 puntos, intervalos *bootstrap* 95%, mapas de atención, verificación de reproducibilidad y ensayo de exposición.

---

## 9. Limitaciones Honestas Anticipadas

* **Sesgo muestral:** concentración geográfica en Malasia (57.2% tras limpieza) y EE.UU. (18.4%), mayoría femenina (77.2%), población joven (mediana 21 años) y sesgo de autoselección hacia severidad alta; no generalizable directamente como herramienta de diagnóstico clínico poblacional.
* **Enmascaramiento simulado vs. omisión por estigma (MNAR):** aunque `dropout_k*` usa el orden real de presentación `Q#I`, las omisiones se simulan sobre encuestas que originalmente se completaron.
* **Relación ganancia vs. costo computacional:** un Transformer con 5 semillas es más costoso que el prorrateo o LightGBM; nuestras conclusiones contrastarán explícitamente si la reducción en MAE justifica esa complejidad en cada régimen de datos faltantes.
