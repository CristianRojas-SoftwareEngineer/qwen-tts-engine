# ADR-005: Generación alineada con la oficial: texto por pasos y Talker INT8

> El texto entra al Talker paso a paso (su modo de entrenamiento) y su decodificado corre en INT8: pausas internas cortas, entonación natural y audio determinista, a cambio de ~185 MiB más de RAM del Talker.

## Decisión

1. **Texto por pasos, solo para el x-vector.** El prompt lleva el prefijo de rol, la sección del locutor y una sola posición (el primer token del texto más `codec_bos`, 10 posiciones); los demás tokens y `tts_eos` se suman a la entrada de los pasos 0, 1, 2…, uno por paso, sobre el `tts_pad` ya presente. Es el modo por defecto de la implementación oficial (`non_streaming_mode=False`).
2. **Talker en INT8 en el decodificado paso a paso.** `wq`, `wk`, `wv`, `wo`, `gate_up` y `down` en INT8 con una escala por fila; el prefill sigue en BF16. El coste es ~185 MiB más de RAM (el Talker ocupa ~422 MiB en INT8 frente a ~236 MiB en Q4_0).
3. **Refuerzo del EOS vigente** para acotar los textos muy cortos, donde el modelo apenas propone terminar; el final que el refuerzo adelanta lo completa la retención de frames del [ADR-006](006-synthesis-edges.md). El tope de una síntesis que no termina es `min(DEFAULT_MAX_FRAMES, ROPE_MAX_POS − prefill_len)`.
4. **Clonación solo por x-vector.** No hay clonación con transcripción (ICL): el x-vector clona mejor y suena más natural, sin el ruido grave inicial del ICL. Tampoco hay reescalado del x-vector: la condición histórica que lo gobernaba era código muerto (siempre `scale = 1.0`), así que no existe tal paso.
5. **El perfil de voz es el formato único de la SPEC** (§3.1) con la compensación de tempo que decide el [ADR-008](008-synthesis-tempo.md); la temperatura por defecto y la duración recomendada de la referencia son del [ADR-007](007-default-temperature-and-reference-duration.md).

## Justificación por valor

- **Texto por pasos:** el silencio interno más largo baja de 0,92 s a 0,14 s de mediana (16 semillas) y el TTFA de ~698 ms a ~406 ms, confirmado de oído. El texto completo en el prompt producía pausas largas a mitad de frase porque el modelo está entrenado con la entrega paso a paso.
- **Talker INT8:** forzando los códigos de la implementación oficial, la diferencia mediana de logits frente a ella baja de 2,75 (Q4_0) a 1,04 (INT8), frente a 0,06 de BF16; en velocidad (frase larga) da RTF 0,65 frente a 0,62 (Q4_0) y 0,80 (BF16). De oído suena más natural que Q4_0 (entación plana y pronunciación degradada).

## Límite vigente: laringalización de la última sílaba

En algunas frases la última sílaba sale crepitante (voz laringalizada: más grave, áspera o robótica). Es un comportamiento del modelo —también ocurre en la implementación oficial, el códec lo representa y ninguna regla de muestreo lo evita sin forzar al modelo—, así que no tiene corrección en inferencia y queda como limitación conocida. La decisión se reparte por el contexto previo (en los frames de la vocal el Talker elige su código con probabilidad 0,99–1 y las ramas de muestreo cambian los códigos sin cambiar el desenlace), de modo que detectarla y regenerar exigiría retener ~2 s de audio en todas las síntesis, coste que no se asume. La temperatura por defecto del [ADR-007](007-default-temperature-and-reference-duration.md) reduce su frecuencia sin eliminarla.
