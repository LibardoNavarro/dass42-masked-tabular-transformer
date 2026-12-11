# Instrucciones para asistentes de código en este repositorio

Proyecto final de Deep Learning (DASS-42, equipo de 5 integrantes). Alcance del asistente: apoyo de programación, es decir, implementar y depurar los módulos de `src/`, escribir pruebas, mantener la persistencia de las corridas y ejecutar entrenamientos y verificaciones. Responde en español; los comentarios, las cadenas de documentación y los mensajes de commit también van en español.

## Contratos de código que debes leer

- `README_INTEGRANTE_1.md`: contrato de datos, máscaras y reglas anti-fuga.
- `README_INTEGRANTE_3.md`, cuando exista: contrato del modelo y del formato de predicciones.

## Reglas

- No reentrenes si existe una corrida compatible en `runs/`: cárgala o reanúdala desde `last.pt`. Reentrenar exige `--force-retrain` y autorización explícita.
- No uses `test` para seleccionar modelos, hiperparámetros ni épocas de parada; solo se evalúa una vez al final.
- No modifiques `data/processed/`; cárgalo solo con `load_processed_splits` y `load_eval_masks`.
- Convención de máscaras: `True` = oculto. Ensambla puntajes solo con `reconstruct_subscale_scores`.
- No modifiques el código de otro integrante; los cambios a archivos compartidos van como propuesta en una rama.
- No escribas credenciales, tokens, identificadores de proyectos en la nube, correos ni otros datos personales en el repositorio.
- Informa solo las pruebas y corridas que realmente ejecutaste, con su salida.

## Verificación

```bash
python3 tests/verify_integrante1.py
python3 tests/verify_integrante3.py
```
