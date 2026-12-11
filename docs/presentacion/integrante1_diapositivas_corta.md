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

<!-- Versión corta de las diapositivas de la parte 1 (5 diapositivas principales y 4 de respaldo, unos 4 minutos).
     La versión completa está en integrante1_diapositivas.md. El texto que se dice está en integrante1_guion_corto.md.
     Todas las cifras provienen de notebooks/01_integrante1_eda_limpieza_y_mascaramiento.ipynb y data/processed/dataset_metadata.json.
     Sin números en los títulos ni en las páginas: las partes se unen después en una sola presentación.
     Las diapositivas de respaldo van al final y solo se muestran si hay preguntas. -->

<!-- _class: portada -->

# Datos, limpieza, particiones y motor de enmascaramiento

**Proyecto DASS-42 — Parte 1: la base experimental del proyecto**

**Pregunta:** ¿qué datos reales, particiones sin fuga y escenarios de enmascaramiento permiten evaluar de forma justa el umbral de 2 puntos de MAE?

- **Entrada:** encuesta real DASS-42 (OpenPsychometrics, 39 775 personas × 172 columnas)
- **Salida:** splits congelados (`train`/`val`/`test`), 12 máscaras fijas y rejilla densa
- **Referencia:** escala clínica oficial DASS-42 (0–42) y prorrateo clínico en `val`

**Recorrido:** limpieza → correlaciones → particiones y máscaras → sesgos y límites

---

## La limpieza conserva 34 537 respuestas reales (86,8 %) y preserva faltantes

![w:1020](../../figures/01_limpieza_y_calidad.png)

- Filtros auditables: palabras falsas `VCL6/9/12 = 0` (−5 192), edad `[13, 90]` (−8) y tiempo ≥ 42 s (−38)
- Escala clínica oficial `0..3` (puntajes 0–42); el código `0` en `TIPI` y demografía se convierte a `NaN`

---

![bg right:54% fit](../../figures/03_matriz_correlacion_dass42.png)

## Las 42 preguntas tienen estructura real para reconstruir faltantes

- **93,4 %** de los 861 pares tiene $r \ge 0{,}30$ en `train` (mediana $0{,}419$)
- Bloques diagonales fuertes: Depresión ($0{,}60$), Estrés ($0{,}47$) y Ansiedad ($0{,}43$)
- Interacción entre subescalas ($0{,}38$) y señal en `TIPI` (hasta $r = +0{,}59$ y $-0{,}53$)
- Sin columnas de ruido puro ni duplicados triviales

---

## Particiones balanceadas sin fuga y 12 escenarios congelados

![w:1040](../../figures/05_validacion_particiones_y_mascaras.png)

- Partición estratificada 70 / 15 / 15 (`SEED = 42`): riesgo alto idéntico en `train`, `val` y `test`
- Tres mecanismos (`True = oculto`): MCAR (20–75 %), abandono real por `Q#I` (`k = 30..10`) y bloques por subescala
- En `val`, el prorrateo cruza 2 puntos de MAE en `mcar_40` (Ansiedad 2,05) y colapsa en bloques completos (8,3–10,5)

---

## Límites del conjunto de datos y siguiente paso

![w:1020](../../figures/04_tipi_y_sesgos_demograficos.png)

- **Sesgo muestral:** 57,2 % Malasia, 77,2 % mujeres, mediana 21 años y fuerte autoselección hacia casos severos
- **Omisión simulada:** las máscaras se aplican sobre encuestas completas (no capturan omisión selectiva por estigma)
- **Siguiente paso:** evaluar líneas base clínicas y de ML clásico (Parte 2) sobre exactamente las mismas máscaras

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: patrones visuales de los mecanismos de enmascaramiento

![w:1040](../../figures/06_patrones_visuales_mascaras.png)

Azul = ítem oculto (`True`); blanco = observado (`False`). El escenario `dropout_k20` respeta el orden real `Q#I` de cada persona.

---

## Respaldo: distribución clínica oficial en entrenamiento

![w:1020](../../figures/02_distribucion_subescalas_y_severidad.png)

Riesgo clínico alto (*Severe* o *Extremely Severe*) en `train`: 49,9 % en Depresión, 50,3 % en Ansiedad y 35,4 % en Estrés.

---

## Respaldo: calibración del prorrateo en `val` frente al umbral de 2 puntos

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

- **Por qué descartamos un dataset sintético previo:** 22 de 39 columnas tenían correlación ~0,00 y las restantes eran copias lineales
- **Reglas anti-fuga:** estadísticos solo en `train`; `Q#I` fuera del modelo base; `test` reservado para el cierre
- **Funciones árbitro:** `reconstruct_subscale_scores`, `prorate_subscale_scores`, `classify_predicted_scores` y rejilla densa `eval_masks_curve.npz`
- **Verificación:** 9 pruebas automáticas en `tests/verify_integrante1.py` y huellas SHA-256 intactas
