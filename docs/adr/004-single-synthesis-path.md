# ADR-004: Un único camino de síntesis

> Una sola entrada de síntesis, dos entregas (completa y *streaming*), una regla de idioma y una composición multi-tramo idéntica en ambas —con el estirado de tempo aplicado en el productor común ([ADR-008](008-synthesis-tempo.md))—: cualquier optimización del camino principal se aplica una sola vez y el mismo guion da el mismo PCM en los cuatro modos.

## Decisión

1. **Una sola entrada de síntesis:** `Synthesizer { runtime, model, voice }.synthesize(scratch, &req, &abort, &script, delivery)`. `Script` es `Plain(String)` o `Spans(Vec<SpanSpec>)`; `Delivery` es `Buffer` o `Stream(&mut dyn AudioSink)`. La petición es un solo tipo, `SynthesisRequest`, con los valores por defecto en un solo sitio; la voz es un solo tipo, `Voice`, con el idioma resuelto al construirla.
2. **Una regla de idioma:** el del pedido (`-l` o el campo `language`); si no hay, el de la voz; si tampoco, español (`2054`). La voz `default` declara español. El prompt siempre lleva idioma.
3. **Una composición multi-tramo idéntica en ambas entregas:** ganancia `x·(v·o)` por tramo, pausas y fundido cruzado de 45 ms junto a las muletillas, por el mismo camino en el WAV completo, en `--stdout` y en `/v1/tts/stream`. Una composición solo de pausas es un error (`Composición: nada que sintetizar`) también en la entrega completa.
4. **El estirado vive en el productor común:** la etapa incremental se construye en `generate_to_sink` para las cuatro combinaciones guion × entrega, sin un camino por lotes ni estirado de la entrega completa tras generar ([ADR-008](008-synthesis-tempo.md)).
5. **El servidor tiene un único trabajador** que atiende cada conexión en línea, con un solo enrutado y un solo calentamiento; no hay procesamiento por lotes ni servidor concurrente.
6. **Un solo destino de audio con rampas de borde** (`EdgeRampSink<W: PcmWrite>`), que no aplica ganancia: la ganancia se aplica en `synthesize`, justo antes de la etapa de estirado del productor común (`StretchSink`), que envuelve al destino. Los destinos `AudioSink` son `MemorySink` y `EdgeRampSink`; los escritores `PcmWrite` (`Vec<u8>`, `StdoutWriter`, `HttpChunkWriter`) solo escriben bytes.
7. **Preparación de la petición en un solo sitio** de `qwen-app` (`from_cli` y `from_http`) y una resolución única del modo de la CLI (`CliMode`).

## Justificación por valor

- Toda optimización del camino principal se propaga a CLI, *streaming*, servidor y composición sin replicarla ni probarla por separado.
- El mismo guion da el mismo PCM en la entrega completa y en *streaming* (también con ritmo distinto de la unidad, por la decisión 4); lo comprueba `qwen-engine/tests/synthesis_paths_tests.rs` en texto plano, con voz clonada y con marcado.
- Menos código y menos superficie de API: sin tipos sustituidos ni alias, y sin `#[allow(clippy::too_many_arguments)]` en el camino de síntesis.

## Límites vigentes

- Quien necesite atender varias peticiones a la vez ejecuta varios procesos del servidor.
- La equivalencia Buffer=Stream solo se sostiene mientras ambos compartan el generador; la prueba de equivalencia entre entregas es la que lo vigila.
