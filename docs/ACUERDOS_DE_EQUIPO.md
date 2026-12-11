# Acuerdos de trabajo del equipo — Proyecto final de Deep Learning (DASS-42)

> Propuesta inicial del Integrante 3. Rige desde ya para su parte y queda abierta a ajuste por acuerdo de los cinco integrantes.

Reunimos aquí lo que necesitamos tener en común para que las cinco partes del proyecto se puedan comparar e integrar sin rehacer trabajo. El detalle técnico de cada parte está en su `README_INTEGRANTE_<n>.md`.

## 1. Datos y contratos

- Todos usamos los mismos artefactos congelados de `data/processed/` (`SEED = 42`). Los cargamos con `load_processed_splits` y `load_eval_masks`; nadie los regenera ni los modifica.
- Hay una sola convención de máscaras: `True` significa oculto.
- El puntaje por subescala se ensambla siempre con `reconstruct_subscale_scores`.
- `test` se evalúa una sola vez, al final del proyecto. Los hiperparámetros, las épocas de parada y los modelos se eligen con `val` y sus 12 máscaras congeladas.
- Los imputadores y escaladores se ajustan solo con `train`.
- `Q#I`, `Q#E` y `meta_*` no entran al modelo base. Quien los use lo declara como un experimento aparte, con su propio identificador de corrida.
- Cada integrante publica la interfaz de su parte en un `README_INTEGRANTE_<n>.md` con la misma estructura que `README_INTEGRANTE_1.md`.

## 2. Repositorio

- GitHub es el único almacén compartido del proyecto.
- Cada integrante trabaja en su propia rama; `main` solo recibe trabajo revisado.
- Nadie modifica el trabajo de otro sin hablarlo antes. Los cambios a archivos compartidos (`README.md`, `.gitignore`, `requirements.txt`, módulos comunes de `src/`) se proponen en una rama y los revisa su responsable.
- Versionamos el código, los cuadernos, los documentos, `data/processed/`, `experiments/` y `runs/` (configuración, historiales, métricas, predicciones y los checkpoints `last.pt` y `best.pt`).
- No versionamos datos crudos, cachés, entornos virtuales, credenciales, tokens ni datos personales.
- Los mensajes de commit dicen qué cambió y por qué.
- Antes de subir cambios corremos `python3 tests/verify_integrante1.py` y las verificaciones de la parte propia.

## 3. Experimentos

- La métrica de selección y el criterio de parada se fijan antes de entrenar y se calculan en `val`.
- Los modelos se comparan con las mismas particiones, las mismas máscaras de evaluación y presupuestos de cómputo comparables.
- La referencia clínica es el MAE por subescala frente al umbral de 2 puntos, y la línea base mínima es el prorrateo.
- Informamos la media y la desviación entre semillas, no la mejor corrida.
- Una corrida terminada no se cambia. Cualquier cambio de condiciones es una corrida nueva, con otro identificador.

## 4. Corridas y persistencia

- Cada corrida se guarda en `runs/<fase>/<run_id>/` con su configuración, el historial por época, las métricas en `val`, las predicciones y dos checkpoints: `last.pt` para reanudar y `best.pt` para inferencia.
- No reentrenamos lo que ya está hecho: una corrida completa se carga y una incompleta se reanuda desde `last.pt`.
- Repetir una corrida completa exige `--force-retrain` y avisar al equipo. La corrida anterior se mueve a `runs/_archive/`; no se borra.
- La configuración de cada corrida guarda la huella de los archivos de `data/processed/`, como constancia de que todas usaron los mismos datos.
- Cada corrida se sube a GitHub apenas termina.
- Los cuadernos de resultados leen de `runs/` y no entrenan.

## 5. Ejecución en Google Colab

- Entrenamos en Colab con la GPU más potente disponible (G4, A100, L4 y T4, en ese orden). El código también corre en CPU para pruebas cortas.
- Los entornos de Colab son efímeros; por eso el respaldo en GitHub se hace al terminar cada corrida y el entorno se cierra al acabar el bloque de trabajo.
- El tipo de GPU no cambia el experimento: se mantienen el tamaño de lote, la precisión numérica y los hiperparámetros.
- No corremos a la vez dos procesos que escriban sobre la misma corrida.
- Cada corrida registra el hardware y las versiones en `environment.json`.

## 6. Cuadernos, informe y exposición

- Cada cuaderno abre con la portada institucional: universidad, asignatura, título, grupo, integrantes y fecha.
- Cada celda de código produce una sola salida (una tabla o una figura), seguida de su lectura. Las secciones con varias salidas cierran con un análisis conjunto.
- Las figuras se guardan en `figures/`, con ejes, unidades y leyendas legibles.
- Cada integrante responde por el análisis y las conclusiones de su parte. Las cifras del informe y de las diapositivas deben coincidir con lo guardado en `runs/`.
- El informe y la exposición se arman como un solo trabajo, con una plantilla común de diapositivas.
- Citamos la fuente de los datos y la bibliografía, y declaramos el uso de herramientas de inteligencia artificial en la forma que pida la asignatura.

## 7. Antes de dar algo por terminado

- Pasan las verificaciones automáticas.
- El cuaderno se ejecuta completo, de principio a fin, sin reentrenar.
- Nada se evaluó en `test`.
- Lo que no se pudo comprobar (por ejemplo, por no tener una GPU a mano) se dice.
- La versión entregada corresponde a un commit identificado de `main`.

## 8. Seguimiento

- Los pendientes entre partes se anotan en la tabla "Decisiones y pendientes por integrante" de `README.md`.
- Al avisar un avance, cada integrante dice qué quedó hecho, qué falta y qué necesita de los demás.
