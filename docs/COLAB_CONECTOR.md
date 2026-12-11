# Ejecución de entrenamientos en Google Colab

Este documento describe cómo se ejecutaron los entrenamientos del Integrante 3 en Google Colab, qué se verificó y qué límites tiene el procedimiento. No contiene credenciales, correos ni identificadores de proyectos en la nube; esos datos no deben escribirse en el repositorio.

## 1. Dos formas de ejecutar la misma cola

| Vía | Cuándo usarla | Qué requiere |
|---|---|---|
| **Conector de Colab** controlado por un asistente de IA | Es la vía que se usó para las corridas guardadas en `runs/` | Una cuenta de Colab con el conector oficial (servidor MCP de Colab) enlazado al asistente |
| **Cuaderno manual** `notebooks/00_colab_ejecucion_manual.ipynb` | Cualquier integrante, sin conector | Abrir el cuaderno en Colab con un entorno de GPU |

Ambas ejecutan el mismo comando (`python3 -m src.run_queue`), por lo que producen los mismos artefactos. Una corrida completa no se repite: se carga.

## 2. Cómo funciona la vía con conector

1. **Crear el entorno.** GPU L4 de forma estándar (alternativas: T4, A100). El conector devuelve la dirección del entorno y un token temporal.
2. **Entrada de código y datos.** `python3 tools/colab_sync.py push` empaqueta los archivos versionados y `runs/`, y los sube al entorno por su interfaz HTTP. Así el entorno recibe también las corridas ya completas y no las repite.
3. **Verificación dentro del entorno.** `tests/verify_integrante1.py` y `tests/verify_integrante3.py` antes de entrenar.
4. **Entrenamiento.** Una ejecución en el núcleo lanza `python3 -m src.run_queue --stage <etapa>` con la salida redirigida a un archivo de registro. El núcleo permanece ocupado mientras dura la cola.
5. **Supervisión.** El registro se lee por HTTP (`GET {url}/files/content/<registro>`), sin interrumpir el entrenamiento. Cada época imprime `Época i/N | pérdida … | val CE … | val MAE … | tiempo`.
6. **Salida de resultados.** Al terminar cada etapa, el entorno empaqueta las corridas nuevas y `python3 tools/colab_sync.py pull-runs` las baja y las extrae en `runs/`. Después se confirman en git.
7. **Cierre.** Se elimina el entorno para no consumir unidades de cómputo.

Las credenciales temporales se pasan a `tools/colab_sync.py` por las variables de entorno `COLAB_RUNTIME_URL` y `COLAB_RUNTIME_TOKEN`.

## 3. Qué se verificó

| Comprobación | Resultado |
|---|---|
| Las dos baterías de pruebas dentro de Colab | Pasan en un entorno de CPU y en uno con GPU L4 |
| Circuito completo: entrenar en Colab, bajar artefactos y relanzar | La corrida de prueba (3 épocas) entrenada en un entorno de CPU se reconoció como completa en un entorno L4 nuevo y en la máquina de control: se cargó sin reentrenar |
| Reproducibilidad entre máquinas en CPU | La misma configuración y semilla produjo la misma pérdida y la misma métrica de validación (4 decimales) en dos máquinas distintas |
| Velocidad en L4 | Alrededor de 2 s de entrenamiento por época para el modelo base (24 176 filas, lote 256), más unos 2 s de validación sobre las 12 máscaras; en una CPU de 2 núcleos de Colab, unos 68 s por época |

## 4. Límites conocidos

- **El entorno es efímero.** Sus archivos se pierden al eliminarlo o si Colab lo recupera por inactividad. Por eso cada etapa se baja y se confirma en git antes de lanzar la siguiente.
- **Cada entorno tiene una dirección distinta.** Si la máquina de control restringe la red, hay que autorizar la dirección de cada entorno nuevo.
- **El token del entorno caduca** en una hora aproximadamente y se renueva pidiendo de nuevo los datos del entorno.
- **Las llamadas de ejecución tienen tiempo límite** (60 s en el cliente usado), aunque el código sigue corriendo en el entorno. Por eso el progreso se lee del archivo de registro y no de la respuesta de la llamada.
- **El conector no informa el saldo** de unidades de cómputo: solo el nivel de suscripción y los aceleradores disponibles. El saldo se consulta en Colab.
- **La ejecución en GPU no es bit a bit reproducible** entre equipos. La reanudación exacta se comprueba en CPU (`tests/verify_integrante3.py`).
- **Montar Google Drive** en un entorno creado por API exige una aprobación manual en el navegador; el proyecto no lo usa: el único almacén es GitHub.

## 5. Seguridad

- No se escriben en el repositorio tokens, direcciones de entornos, correos ni identificadores de proyectos.
- En el cuaderno manual, el token de GitHub se lee de los Secretos de Colab y nunca se pega en una celda.
- Solo se eliminan los entornos creados para esta campaña.
