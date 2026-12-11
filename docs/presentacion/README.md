# Presentación del proyecto

Material de la exposición final, en Markdown. Cada integrante mantiene dos archivos:

| Archivo | Contenido |
|---|---|
| `integranteN_diapositivas.md` | Lo que se proyecta: una diapositiva por bloque, separadas por `---` |
| `integranteN_guion.md` | Lo que se dice: mensaje de cada diapositiva, cifras, límites y preguntas probables |

`plantilla_diapositivas.md` es la plantilla común para crear las diapositivas de una parte nueva.

## Convenciones

- **Una idea por diapositiva.** El título es la conclusión, no el tema ("El modelo mejora al prorrateo en los 12 escenarios", no "Resultados").
- **Poco texto.** Como máximo cinco viñetas cortas o una figura con una frase. El detalle va en el guion.
- **Cifras trazables.** Toda cifra proviene de un cuaderno ejecutado y se indica de cuál. Se informa media y dispersión entre semillas, nunca el mejor caso.
- **Solo validación.** Ninguna cifra proviene de `test` hasta la evaluación final.
- **Figuras.** Se enlazan desde `figures/` con ruta relativa (`../../figures/...`); no se duplican.
- **Límites a la vista.** Cada parte cierra con sus límites y el siguiente paso.
- **Sobriedad.** Sin emojis ni adornos; mismo vocabulario que los cuadernos.

## Cómo ver o exportar las diapositivas

Los archivos se leen directamente en GitHub. Tienen además el encabezado de [Marp](https://marp.app/), de modo que pueden exportarse a PDF o PowerPoint:

```bash
npx @marp-team/marp-cli docs/presentacion/integrante3_diapositivas.md --pdf --allow-local-files
```

También pueden copiarse a la herramienta que elija el equipo (PowerPoint, Google Slides, Canva): cada bloque entre `---` es una diapositiva.

## Estado

| Parte | Diapositivas | Guion |
|---|---|---|
| 1. Datos, particiones y máscaras | pendiente | pendiente |
| 2. Líneas base | pendiente | pendiente |
| 3. Tabular Transformer y preentrenamiento | `integrante3_diapositivas.md` | `integrante3_guion.md` |
| 4. Ajuste fino y ablación | pendiente | pendiente |
| 5. Evaluación final e interpretación | pendiente | pendiente |
