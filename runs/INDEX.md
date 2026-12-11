# Índice de corridas (generado automáticamente; no editar a mano)

Fase 1: preentrenamiento por enmascaramiento. Métricas calculadas solo en `val`.

| Corrida | Estado | Épocas | Mejor época | CE val (oculto) | MAE val medio | MAE prorrateo | Parámetros | Tiempo (s) | Equipo |
|---|---|---|---|---|---|---|---|---|---|
| `d128_L3_H4_aux1_pos0_blk0_ord0_seed42` | completed | 75 | 63 | 0.9867 | 2.002 | 2.838 | 467112 | 172 | NVIDIA L4 |
| `d128_L4_H4_aux1_pos0_blk0_ord0_seed42` | completed | 84 | 72 | 0.9862 | 1.991 | 2.838 | 599592 | 233 | NVIDIA L4 |
| `d64_L3_H4_aux1_pos0_blk0_ord0_seed42` | completed | 75 | 63 | 0.9880 | 2.006 | 2.838 | 135336 | 151 | NVIDIA L4 |
| `d64_L3_H4_aux1_pos0_blk0_ord0_seed42_cfg62d48a_circuito` | completed | 3 | 3 | 1.0254 | 2.118 | 2.838 | 135336 | 205 | cpu |
| `d64_L3_H4_aux1_pos0_blk0_ord0_seed43` | completed | 72 | 60 | 0.9871 | 1.996 | 2.838 | 135336 | 146 | NVIDIA L4 |
| `d64_L3_H4_aux1_pos0_blk0_ord0_seed44` | completed | 75 | 63 | 0.9875 | 1.991 | 2.838 | 135336 | 152 | NVIDIA L4 |
| `d64_L3_H4_aux1_pos0_blk0_ord0_seed45` | completed | 48 | 36 | 0.9898 | 2.003 | 2.838 | 135336 | 97 | NVIDIA L4 |
| `d64_L3_H4_aux1_pos0_blk0_ord0_seed46` | completed | 102 | 90 | 0.9859 | 1.999 | 2.838 | 135336 | 206 | NVIDIA L4 |
| `d64_L4_H4_aux1_pos0_blk0_ord0_seed42` | completed | 75 | 63 | 0.9872 | 1.998 | 2.838 | 168808 | 176 | NVIDIA L4 |

- CE val (oculto): entropía cruzada en las celdas ocultas, promediada sobre los 12 escenarios congelados de `val` (criterio de parada).
- MAE val medio: error absoluto medio del puntaje por subescala, promediado sobre los 12 escenarios y las 3 subescalas.
- MAE prorrateo: la misma cantidad para el prorrateo clínico por subescala (referencia).
