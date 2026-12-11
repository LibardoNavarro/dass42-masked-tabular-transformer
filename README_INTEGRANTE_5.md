# Entregable de Integrante 5: Evaluación Final, Rigor Estadístico y Atención

Este documento recoge el **cierre definitivo del proyecto** tras integrar todas las partes (**Parte 1**: datos y máscaras congeladas; **Parte 2**: 6 baselines clásicos + prorrateo; **Parte 3**: Tabular Transformer Fase 1; **Parte 4**: MLP con máscara y Tabular Transformer Fase 2) y ejecutar la **evaluación única final en `test`** (`python3 -m src.evaluate --split test --allow-test`, $n = 5\,178$).

---

## 1. Qué contiene

| Archivo | Contenido |
|---|---|
| `src/evaluate.py` | Evaluador unificado (`run_full_evaluation`), bootstrap pareado (`paired_bootstrap_diff`), Holm-Bonferroni (`holm_bonferroni`), curva densa (`evaluate_tolerance_curve`), subgrupos (`evaluate_subgroups`) y atención en 5 semillas (`analyze_attention_5seeds`). Mantiene `test` bloqueado por defecto (`allow_test=False`) |
| `src/eval_plots.py` | Generación de las figuras finales `31` a `36` en `figures/` a partir de `runs/eval/test_summary.json` |
| `runs/eval/val_summary.json` | Resumen completo de los 12 modelos congelados en validación (`val`, $n = 5\,183$) |
| `runs/eval/test_summary.json` y `attention_test.npz` | Evaluación única definitiva en prueba (`test`, $n = 5\,178$) |
| `figures/31_…` a `figures/36_…` | Figuras finales en `test`: curva de tolerancia (2 pts), bootstrap pareado (3 paneles), métricas clínicas, QWK/mecanísticas, subgrupos/sesgo y mapas de atención |
| `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb` | Cuaderno final de cierre (comparativa `val` vs `test`, 1 salida por celda, portada Grupo 4) |
| `docs/presentacion/integrante5_diapositivas.md` y `_guion.md` | Diapositivas y guion definitivos (con versión corta `_corta.md` / `_guion_corto.md`) |
| `tests/verify_integrante5.py` | Batería de 9 pruebas automáticas (bloqueo de `test`, 30 celdas, los 12 modelos en `val` y `test`, bootstrap, Holm-Bonferroni, atención y SHA-256) |

---

## 2. Resultados finales en `test` ($n = 5\,178$, 30 combinaciones activas)

*Todas las cifras provienen de `runs/eval/test_summary.json`. Ningún modelo ni hiperparámetro se modificó después de abrir `test`.*

| Modelo | MAE-30 (comité / semillas) | ≤ 2 pts | Cambio cat. | Macro-F1 sev. | PR-AUC alto riesgo |
|---|---|---:|---:|---:|---:|
| Moda (Parte 2) | 6,132 | 31,8 % | 56,7 % | 0,361 | 0,880 |
| Mediana (Parte 2) | 5,426 | 32,7 % | 54,5 % | 0,384 | 0,894 |
| Prorrateo (subescala) | 3,418 | 52,1 % | 33,6 % | 0,587 | 0,900 |
| Prorrateo (global) | 3,177 | 48,8 % | 32,3 % | 0,616 | 0,949 |
| KNN k=30 (Parte 2) | 2,557 | 55,2 % | 28,1 % | 0,664 | 0,961 |
| MICE BayesianRidge (Parte 2) | 2,530 | 55,5 % | 27,8 % | 0,667 | 0,963 |
| Transformer Fase 1 solo-DASS (3 sem., P3) | 2,485 (2,494 ± 0,002) | 56,4 % | 27,4 % | 0,672 | 0,963 |
| MICE + Ridge (Parte 2) | 2,465 | 56,2 % | 27,3 % | 0,672 | 0,965 |
| MICE + LightGBM (Parte 2) | 2,444 | 56,7 % | 27,1 % | 0,675 | 0,965 |
| MLP con máscara (comité 5 sem., P4) | 2,387 (2,407 ± 0,007) | 57,4 % | 26,6 % | 0,679 | 0,967 |
| Transformer Fase 1 (comité 5 sem., P3) | 2,384 (2,398 ± 0,006) | 57,7 % | 26,6 % | 0,679 | 0,967 |
| **Transformer Fase 2 (comité 3 sem., P4)** | **2,371** (2,382 ± 0,001) | **58,1 %** | **26,5 %** | **0,680** | **0,967** |

### Conclusiones estadísticas definitivas en `test` (bootstrap pareado 1 000 réplicas + Holm-Bonferroni)

1. **Respuesta a la curva de tolerancia (umbral de 2,0 pts en `eval_masks_curve.npz`, `test`):**
   * **MCAR (promedio / peor subescala):** Prorrateo **18,3 / 16,5** → LightGBM **22,4 / 21,3** → MLP **22,6 / 21,5** → **Transformer Fase 2: 22,7 / 21,5** (**+4,4 ítems** sobre prorrateo; supera la mitad del cuestionario).
   * **Abandono real `Q#I` (promedio / peor subescala):** Prorrateo **16,4 / 15,2** → LightGBM **19,0 / 18,8** → MLP **19,3 / 18,9** → **Transformer Fase 2: 19,5 / 19,3** (**+3,2 ítems** sobre prorrateo; **+0,6** sobre LightGBM).
2. **Dónde ocurre la ganancia (lectura honesta sin exagerar):**
   * **Mayor salto = univariado → multivariado:** `MICE + LightGBM` ahorra **−0,974 pts** (`[−0,994, −0,954]`, Holm 12/12) frente a prorrateo.
   * **Redes neuronales con máscara vs LightGBM:** tanto el `MLP con máscara` (`−0,057`, Holm 7/12) como el `Transformer Fase 1` (`−0,060`, Holm 12/12) y el `Transformer Fase 2` (**−0,073** `[−0,080, −0,067]`, Holm 12/12) superan a LightGBM, con ventajas concentradas en abandono severo (`dropout_k10`: **−0,169**) y bloque completo de Depresión (`block_dep_100`: **−0,474**).
   * **Transformer vs MLP con máscara:** en Fase 1 (5 semillas, misma pérdida CE), `Transformer Fase 1` (`2,384`) y `MLP` (`2,387`) **empatan estadísticamente a nivel global** (`−0,0035`, IC `[−0,0083, +0,0014]`). El **ajuste fino Fase 2** (CE + Huber `delta=2,0`) rompe el empate: **`−0,017` pts** frente al MLP (Holm **9/12**, ganando en todos los escenarios parciales) y **`−0,013` pts** frente a Fase 1 (Holm **10/12**, destacando `−0,081` en `block_dep_100`).
3. **Impacto del ajuste fino Fase 2 en la compresión de extremos clínicos:** en subescala completa, Fase 2 reduce la compresión frente a Fase 1 y LightGBM (*Normal*: `+3,74` LightGBM → `+3,18` Fase 1 → **`+2,51` Fase 2**; *Extremely Severe*: `−4,43` LightGBM → `−4,17` Fase 1 → **`−3,93` Fase 2**), aunque la subestimación en casos extremos sigue siendo un límite clínico que impide uso diagnóstico autónomo.
4. **Atención en 5 semillas (`mcar_40`, `test`):** Capa 1 concentra **62,4 %** en ítems DASS observados y **2,8×–4,9×** en la propia subescala sin etiquetas previas (**mayor atención no implica causalidad clínica**).

---

## 3. Verificación reproducible

```bash
python3 tests/verify_integrante1.py
python3 tests/verify_integrante3.py
python3 tests/verify_integrante5.py
```
