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
  section.texto { font-size: 31px; }
  section.texto h2 { font-size: 36px; }
  section.texto pre { font-size: 23px; margin-bottom: 1em; }
  li { margin-bottom: 0.15em; }
---

<!-- Plantilla común. Copiar como integranteN_diapositivas.md y sustituir los textos entre corchetes.
     Clases por diapositiva: portada (centrada), texto (letra mayor, sin figura), separador.
     Sin números en los títulos ni en las páginas: la numeración se activa al unir las partes (paginate: true). -->

<!-- _class: portada -->

# [Título de la parte]

**Proyecto DASS-42 — Parte [N]: [qué es esta parte]**

**Pregunta:** [qué pregunta responde esta parte]

- **Entrada:** [con qué se trabaja]
- **Salida:** [qué se obtiene]
- **Referencia:** [contra qué se compara]

**Recorrido:** [paso 1] → [paso 2] → [paso 3]

---

<!-- _class: texto -->

## [Conclusión de la diapositiva, en una frase]

- [Idea 1, corta]
- [Idea 2, corta]
- [Idea 3, corta]

<!-- Notas del orador: lo que se dice va en integranteN_guion.md -->

---

## [Diapositiva con figura: el título es lo que la figura muestra]

![w:900]([../../figures/NN_nombre.png])

[Una frase con la cifra principal, con media ± dispersión y el conjunto en que se midió.]

---

## [Diapositiva con tabla: máximo 5 filas y 3 columnas]

| [Situación] | [Modelo] | [Referencia] |
|---|---|---|
| [...] | [...] | [...] |

[Fuente: cuaderno `notebooks/NN_...ipynb`, conjunto `val`.]

---

## Límites y siguiente paso

- **[Límite 1]:** [una frase]
- **[Límite 2]:** [una frase]
- **Siguiente paso:** [una comprobación medible]

---

![bg right:55% fit]([../../figures/NN_nombre.png])

## [Figura alta o cuadrada: imagen a la derecha y texto a la izquierda]

- [Idea 1, corta]
- [Idea 2, corta]

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## [Respaldo: qué muestra]

![w:1000]([../../figures/NN_nombre.png])

[Una frase con la cifra que responde la pregunta.]
