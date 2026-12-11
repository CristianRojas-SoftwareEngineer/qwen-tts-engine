# ADR-010: Acotación del diseño, la medición y la documentación a español e inglés

> El producto está diseñado, testeado y medido únicamente en español e inglés por una decisión deliberada de acotación: concentrar el tiempo de medición y evolución del núcleo funcional en dos idiomas en lugar de arrastrar la evaluación de diez en cada iteración. El contrato acepta diez idiomas y el modelo sintetiza bien los ocho restantes con una voz clonada en español —comprobado a la escucha con la voz `default` el 2026-12-11—, así que extender el producto a los diez no es un rediseño: faltan solo las mediciones y ampliar la documentación.

## Decisión

1. **Ámbito acotado a español e inglés.** El corpus del baseline, las mediciones de calidad, identidad y ASR, los hashes de referencia y las pruebas de síntesis activa cubren solo el español y el inglés. El español es el idioma nativo del propietario del proyecto y el inglés es el idioma universal y el más requerido en los trabajos internacionales: entre ambos cubren el caso de uso real.

2. **El contrato acepta diez idiomas sin acotarlos.** `lookup_language` (`crates/qwen-core/src/config.rs`) mapea los diez nombres del modelo —`english`, `german`, `spanish`, `chinese`, `japanese`, `french`, `korean`, `russian`, `italian`, `portuguese`— y esa es la capacidad contratada del `-l` de la CLI y del campo `language` del HTTP. No es un olvido: el mapa de idiomas es el del checkpoint y no depende del ámbito de medición. Las variantes `sichuan_dialect` y `beijing_dialect` no existen en este checkpoint —su `config.json` no las lista en `codec_language_id` y deja `spk_is_dialect` vacío—: pertenecían a los presets del modelo anterior eliminado al especializar el motor en el Base, y el mapa las rechaza (guardado por `test_language_lookup_without_dialects`).

3. **La voz clonada es ortogonal al idioma de la síntesis.** El x-vector fija el timbre y el `language_id` fija el idioma, y son independientes: una voz clonada desde una referencia en español sintetiza en cualquiera de los diez idiomas cambiando solo el idioma pedido. La voz `default` (español) se verificó a la escucha en los diez el 2026-12-11: «bastante bien» en todos, con una prosodia mejorable, como esperable al clonar desde otro idioma con un modelo de 0,6B. La infraestructura técnica está completa para los diez sin haber sido diseñada para los ocho restantes.

## Justificación por valor

- **Coste de medición viable.** Medir y comparar voces en español e inglés ya toma un par de horas por ciclo con el sistema de mediciones definido en `BASELINE.md`. Hacerlo en diez idiomas multiplicaría ese coste al menos por cinco por cada iteración o versión y dejaría de ser viable: el tiempo iría a evaluar idiomas en vez de a evolucionar el núcleo funcional.
- **La acotación no limita el producto.** El motor ya demuestra efectividad y una calidad aceptable en los diez idiomas. Cuando se quiera certificar un idioma nuevo, la ingeniería ya construida para español e inglés —protocolo de medición, corpus, hashes, pruebas— se extiende con el mismo procedimiento: faltan las mediciones y ampliar la documentación, no rediseño.

## Límites vigentes

- Los ocho idiomas distintos de español e inglés no tienen calidad medida ni certificada en este repositorio: su foto del baseline no existe y sus frases no tienen hashes de referencia. La narrativa del producto no debe presentarlos como medidos.
- La prosodia al sintetizar un idioma distinto al de la referencia de clonación es la esperable de una transferencia de timbre, no la de un locutor nativo de ese idioma.
