# Ejecución de entrenamientos en Google Colab

Este documento describe cómo se ejecutaron los entrenamientos del Integrante 3 en Google Colab, qué se verificó y qué límites tiene el procedimiento. No contiene credenciales, correos ni identificadores de proyectos en la nube; esos datos no deben escribirse en el repositorio.

## 1. Dos formas de ejecutar la misma cola

| Vía | Cuándo usarla | Qué requiere |
|---|---|---|
| **Conector de Colab** controlado por un asistente de IA | Es la vía que se usó para las corridas guardadas en `runs/` | Una cuenta de Colab con el conector oficial (servidor MCP de Colab) enlazado al asistente |
| **Cuaderno manual** `notebooks/00_colab_ejecucion_manual.ipynb` | Cualquier integrante, sin conector | Abrir el cuaderno en Colab con un entorno de GPU |

Ambas ejecutan el mismo comando (`python3 -m src.run_queue`), por lo que producen los mismos artefactos. Una corrida completa no se repite: se carga.

## 2. Cómo funciona la vía con conector

1. **Crear el entorno.** Se prioriza la GPU más potente disponible en la suscripción (G4; si no hay capacidad, A100, después L4 y por último T4). Las 27 corridas principales guardadas en `runs/` se entrenaron en L4, antes de adoptar esta preferencia. Las 9 corridas de la curva de aprendizaje por tamaño de datos se entrenaron en T4: en ese momento el conector rechazó la creación de entornos G4, A100 y L4 ("Precondition check failed"), tanto con otro entorno activo como sin ninguno, de modo que la causa no fue el límite de entornos simultáneos; las causas posibles que documenta el conector son la falta de capacidad del acelerador o la cuota de uso. La GPU usada queda registrada en `environment.json` de cada corrida. El conector devuelve la dirección del entorno y un token temporal.
2. **Entrada de código y datos.** `python3 tools/colab_sync.py push` empaqueta los archivos versionados y `runs/`, y los sube al entorno por su interfaz HTTP. Así el entorno recibe también las corridas ya completas y no las repite.
3. **Verificación dentro del entorno.** `tests/verify_integrante1.py` y `tests/verify_integrante3.py` antes de entrenar.
4. **Entrenamiento.** Una ejecución en el núcleo lanza, como procesos independientes, una o varias colas (`python3 -m src.run_queue --only <entradas>`) con la salida redirigida a archivos de registro. El núcleo queda libre para las llamadas breves que mantienen activo el entorno.
5. **Supervisión.** El registro se lee por HTTP (`GET {url}/files/content/<registro>`), sin interrumpir el entrenamiento. Cada época imprime `Época i/N | pérdida … | val CE … | val MAE … | tiempo`.
6. **Salida de resultados (copia en vivo).** Mientras la cola corre, `python3 tools/colab_sync.py pull-live` se ejecuta cada 45 s desde la máquina de control. Baja cada corrida en cuanto termina y, de las que están en curso, `last.pt`, `best.pt` y los textos. Una corrida solo se instala en `runs/` si lo bajado es coherente (`best.pt` corresponde a la mejor época que registra `last.pt`). Las corridas completas se confirman en git; las incompletas quedan en el árbol de trabajo y se suben al siguiente entorno para reanudarlas.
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

- **El entorno es efímero y Colab lo recupera si el conector deja de usarse.** Durante la campaña se perdieron dos entornos L4 con colas en ejecución. En los dos casos el entorno desapareció entre 29 y 31 minutos después de la última llamada hecha a través del conector, aunque el entrenamiento seguía corriendo y los archivos se seguían leyendo por HTTP. La explicación más consistente con ambos casos es un límite de inactividad de unos 30 minutos medido sobre las llamadas del conector; no está confirmada con documentación oficial. Medidas adoptadas: (a) hacer una llamada breve al conector cada 10 a 15 minutos mientras la cola corre; (b) copia en vivo de los checkpoints (paso 6), que limitó la segunda pérdida a pocas épocas de dos corridas; (c) las corridas interrumpidas se reanudan desde `last.pt` en un entorno nuevo. En la primera pérdida aún no existía la copia en vivo y hubo que repetir las corridas de esa tanda.
- **Varias colas en paralelo en la misma GPU casi no aceleran.** Con tres procesos en una L4, cada época tardó unas dos veces más que con uno solo. Durante esa ejecución la GPU marcaba 100 % de uso y la CPU estaba holgada (carga 3,3 sobre 12 núcleos): el recurso compartido es la GPU. No se midió cuánto mejora una GPU más potente.
- **Cada entorno tiene una dirección distinta.** Si la máquina de control restringe la red, hay que autorizar la dirección de cada entorno nuevo.
- **El token del entorno caduca** en una hora aproximadamente y se renueva pidiendo de nuevo los datos del entorno.
- **Las llamadas de ejecución tienen tiempo límite** (60 s en el cliente usado), aunque el código sigue corriendo en el entorno. Por eso el progreso se lee del archivo de registro y no de la respuesta de la llamada.
- **El conector no informa el saldo** de unidades de cómputo: solo el nivel de suscripción y los aceleradores disponibles. El saldo se consulta en Colab.
- **La ejecución en GPU no es bit a bit reproducible** entre equipos. La reanudación exacta (pesos idénticos) se comprueba en CPU; en GPU, `tests/verify_integrante3.py` comprueba que la reanudación funciona y termina, sin exigir identidad numérica.
- **Montar Google Drive** en un entorno creado por API exige una aprobación manual en el navegador; el proyecto no lo usa: el único almacén es GitHub.

## 5. Seguridad

- No se escriben en el repositorio tokens, direcciones de entornos, correos ni identificadores de proyectos.
- En el cuaderno manual, el token de GitHub se lee de los Secretos de Colab y nunca se pega en una celda.
- Solo se eliminan los entornos creados para esta campaña.
