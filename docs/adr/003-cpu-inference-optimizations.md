# ADR-003: Optimización de la inferencia en CPU para uso local

> Una síntesis a la vez en un equipo modesto y solo CPU: el tiempo se modela como prefill más el mayor de productor y consumidor más el drenaje, y cada optimización se integra solo si su mejora es consistente en un A/B intercalado. La foto de rendimiento vigente vive en [`BASELINE.md`](../BASELINE.md).

## Decisión

1. **Modelo de coste.** El tiempo de una síntesis es aproximadamente `prefill + max(productor, consumidor) + drenaje final`. El productor (Talker + Code Predictor) genera un frame de 16 códigos (80 ms de audio decodificado, ~90–100 ms entregados tras el estirado con la voz incorporada) y, para ir en tiempo real, debe tardar menos que el audio que entrega cada frame. El consumidor (el hilo del decoder) decodifica en paralelo, casi todo en `sgemm` de BLAS, y ejecuta además la etapa de estirado (`StretchSink`) al entregar cada chunk; el primer audio (TTFA) lo gobierna el prefill, no el Code Predictor. Ver el marco de medición en `BASELINE.md` §3 y §6.
2. **Método.** Perfilar antes de optimizar algo cuyo coste no se conoce y predecir el efecto antes de medirlo. Cada cambio se verifica con la herramienta mínima suficiente (`--self-test`, hashes de audio, microbanco o 3 corridas) y se decide con un A/B intercalado de extremo a extremo, repetido también con carga (1 hilo copiando 256 MiB, `scripts/SyntheticLoad.ps1`): ahí se verifica el tiempo real. Una mejora consistente se integra aunque sea pequeña; un cambio sin mejora consistente se revierte. El protocolo completo está en [`VERIFICATION_PLAN.md`](../VERIFICATION_PLAN.md) §4 y en `BASELINE.md` §3 y §6.
3. **Optimizaciones vigentes** (las que están en el código, con su efecto medido):
   - Caché KV del Talker con 256 posiciones iniciales que crece bajo demanda: −84 MiB por sesión.
   - Staging F32 local y transitorio del prefill: pico de *commit* de la CLI −60 MiB.
   - `OPENBLAS_NUM_THREADS` fijado a `-j` antes de inicializar OpenBLAS y `set_threads` sin pedir más hilos que los iniciales ([ADR-002](002-compute-runtime.md)): servidor sin la variable, −1 539 MiB de *commit* y RTF 0,74–0,77 → 0,66–0,69.
   - Prefill con conversión BF16→F32 por bloques de 4 MiB y una `sgemm` por bloque: TTFA 618 → 493 ms (corta) y 702 → 590 ms (larga) sin carga. Cambia el audio (contrato en [`NUMERIC_CONTRACT.md`](../NUMERIC_CONTRACT.md) §3).
   - im2col en la `conv1` k=7 de los bloques residuales 2–3 del decoder: decoder −3/−7 %, drenaje hasta −38 %, SNR 104,7–105,8 dB (±1 LSB).
   - Atención del *streaming* con un único kernel (`causal_attention_windowed`): rendimiento neutro, un solo camino aritmético.
   - Microkernel `matmat` INT8/Q4_0 que lee cada fila de pesos una vez para hasta 8 columnas: `matmat` Q4_0 con B=2 −40 a −50 %; RTF corta 0,72 → 0,69.
   - Verificación especulativa de 1 adivinanza en el Code Predictor (`cp_step2`): pasadas de pesos por frame 15 → ~11,9; con carga, CP 51,6 → 45,6 ms/f y RTF 0,95 → 0,87; audio bit-idéntico.
   - Reparto dinámico de filas entre hilos (`parallel_rows`, 4 chunks por hilo) y `codec_head` solo con las filas válidas: con carga, productor −2,0 a −3,7 ms/f; audio bit-idéntico.
   - Calendario de chunks único en los cuatro modos: primer chunk de 2 frames (160 ms) y siguientes de `min(chunk_frames, 4 + 2 * (k / 8))`. PCM idéntico en CLI, `--stdout`, `/v1/tts` y `/v1/tts/stream`; coste aceptado: sin *streaming* el RTF sube +0,00 a +0,01 porque las fronteras de chunk fijan el redondeo del decoder. Bloques fijos de 10 frames en todos los modos retrasarían el primer audio (~450 → ~850 ms estimados).
   - NEON en dos variantes (`neon-dotprod` con SDOT y `neon`) con el orden de suma de AVX2 ([ADR-002](002-compute-runtime.md)): macOS 1,36–1,56 → 0,25–0,26; Linux N1 5,3 → 1,61–1,69.
   - Sin spin-wait en los pools cuando los hilos del productor ocupan todos los núcleos físicos (`spin_budget_for`, [ADR-002](002-compute-runtime.md)).
   - Afinidad Win32: un hilo lógico por núcleo físico (`affinity.rs`): primer audio 472 → 370 ms y RTF 0,815 → 0,666 sin carga en el equipo de referencia (8 núcleos, `-j 4`, frase larga, ABBA ×3); audio idéntico.
   - Carga del modelo sin `rintf`/`roundf` por peso (redondeo exacto en el propio código), cuantización de las capas del Talker y del Code Predictor y sus 15 `lm_head` en paralelo con el pool de `-j` hilos, y `gate_up` del Talker sin copia intermedia: carga del modelo 2 205 → 624 ms en CLI; audio idéntico.
   - OpenBLAS propio estático 0.3.34 con `DYNAMIC_ARCH` ([ADR-002](002-compute-runtime.md)): donde la distribución trae solo el kernel genérico, decoder 13,5 → 9,5 s y RTF 1,20–1,33 → 1,12–1,21.

## Límites vigentes

- El prefill permanece en BF16→F32: cuantizarlo degrada el tono y la inteligibilidad medidos. No se retiran `ftz_on()` de los kernels (única garantía FTZ/DAZ en los hilos que no la activan al nacer) ni se fusionan los despachos del Code Predictor cuyas capas dependen cada una de la anterior.
- Con 4 núcleos no hay tiempo real con carga: productor y decoder se reparten las mismas CPU y esa partición es la palanca pendiente conocida.
- La compatibilidad de audio entre plataformas no existe: BLAS y `libm` redondean distinto y el muestreo autorregresivo amplifica la diferencia; en ARM el audio se compara contra la ruta escalar de la misma máquina (ver [`NUMERIC_CONTRACT.md`](../NUMERIC_CONTRACT.md) §2, punto 4).
