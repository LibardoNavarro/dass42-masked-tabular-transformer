# Índice de corridas (generado automáticamente; no editar a mano)

Fase 1: preentrenamiento por enmascaramiento. Métricas calculadas solo en `val`.

| Corrida | Estado | Épocas | Mejor época | CE val (oculto) | MAE val medio | MAE prorrateo | Parámetros | Tiempo (s) | Equipo |
|---|---|---|---|---|---|---|---|---|---|
| `d64_L3_H4_aux1_pos0_blk0_ord0_seed42` | completed | 75 | 63 | 0.9880 | 2.006 | 2.838 | 135336 | 151 | NVIDIA L4 |
| `d64_L3_H4_aux1_pos0_blk0_ord0_seed42_cfg62d48a_circuito` | completed | 3 | 3 | 1.0254 | 2.118 | 2.838 | 135336 | 205 | cpu |

- CE val (oculto): entropía cruzada en las celdas ocultas, promediada sobre los 12 escenarios congelados de `val` (criterio de parada).
- MAE val medio: error absoluto medio del puntaje por subescala, promediado sobre los 12 escenarios y las 3 subescalas.
- MAE prorrateo: la misma cantidad para el prorrateo clínico por subescala (referencia).
