# Baseline de rendimiento y calidad

Este documento define qué es un baseline en este proyecto, cómo se mide y cómo se comparan dos baselines entre sí. Es la única fuente canónica para esas tres preguntas: el rendimiento por plataforma vigente vive aquí (no en los ADR), y el protocolo de medición de rendimiento que detalla el plan de verificación ([`VERIFICATION_PLAN.md`](VERIFICATION_PLAN.md) §4) se interpreta con las definiciones de este documento.

---

## 1. Qué es un baseline

Un **baseline** es un conjunto congelado e identificable formado por:

- una versión publicada (tag) y su commit;
- el binario construido desde ese commit, con su SHA-256;
- el modelo, la voz incorporada (x-vector y compensación) y los parámetros por defecto;
- el corpus de evaluación;
- las tablas de hashes de referencia del contrato numérico ([`NUMERIC_CONTRACT.md`](NUMERIC_CONTRACT.md));
- el entorno de medición (equipo, hilos, ruta de kernels, OpenBLAS) declarado en el manifiesto.

Solo puede ser baseline una versión **publicada** (con tag) y **reproducible** en el equipo de referencia. Un commit sin publicar, una candidata de laboratorio y una rama de trabajo no son baselines: son candidatas que se miden contra el baseline vigente.

El baseline de una release puede medirse sobre su **commit candidato**, el que ya declara la versión, siempre que entre ese commit y el tag solo entre documentación (ningún cambio en `crates/`, `scripts/`, `Cargo.toml`, `Cargo.lock` ni `.circleci/`) y que el binario construido desde el tag reproduzca los hashes de referencia. Así la release se publica con su baseline y sus requisitos ya medidos, y el código medido es el publicado.

## 2. Manifiesto del baseline vigente

| Campo | Valor |
|---|---|
| Versión | `2.1.1` (tag `v2.1.1`), medida sobre su commit candidato (ver el manifiesto en git); mismo PCM que la 2.1.0 (identidad de PCM, §9) |
| Binario de medición | `qwen_tts` release `x86_64-pc-windows-gnu` construido desde el commit candidato en un worktree limpio; el construido desde ese commit (identifica el build que produjo la foto; reconstruir el mismo commit puede dar otro SHA-256 de ejecutable con el mismo PCM) |
| Modelo | Base en `models/qwen3-tts-0.6b-base` (único soportado) |
| Voz incorporada | `default`: x-vector de 4096 B (SHA-256 `14015110…933b3c`, norma 10,9431), clonado por el motor desde `assets/Speech Sampler.wav`, compensación 0,75, idioma español por defecto |
| Parámetros por defecto | Semilla 4, temperatura 0,45, `top_k`/`top_p`/penalización de repetición por defecto de `SamplingParams` (`qwen-core`), ritmo de petición 1.0 |
| Hilos y kernels | `-j 4`; ruta automática (`avx2` en el equipo de referencia); OpenBLAS propio estático 0.3.34 previsto en `OPENBLAS_LIB_DIR` |
| Equipo de referencia | Windows x86_64, Ryzen 7 5825U (8 núcleos físicos, afinidad habitual del runtime), sin carga ajena |
| Corpus de evaluación | El definido en §4 |
| Hashes de audio de referencia | Tabla «Audio de referencia (x86-64)» de `NUMERIC_CONTRACT.md` (los de esta versión) |

## 3. Entorno y controles de medición

Toda medición que pretenda comparabilidad con este baseline cumple:

1. **Secuencial y sin carga ajena.** Nunca dos procesos con el modelo a la vez: los hilos de BLAS son globales al proceso y las síntesis concurrentes divergen. Nada de compilaciones ni otras cargas durante la tanda; si aparece carga ajena, la tanda se repite entera (mezclar corridas de antes y después de retirarla invalida las medianas).
2. **Servidor persistente por brazo.** La carga del modelo (~0,6 s) queda fuera de los tiempos medidos; se descarta un calentamiento por arranque.
3. **Parámetros fijados e idénticos en ambos brazos:** `-j 4`, semilla 4, temperatura 0,45 (o la de defecto vigente, declarada), idioma por texto y ritmo de petición 1.0 (efectivo 0,75 con la voz incorporada: petición × compensación 0,75 de la voz; el ritmo de petición no es el efectivo). Todo lo demás queda como defecto de cada versión: eso es lo que define a un baseline «tal cual se publicó».
4. **Intercalado ABBA.** Las repeticiones alternan el orden entre brazos para que la deriva térmica no favorezca a ninguno; se reportan medianas, nunca la mejor corrida. Con un solo brazo (reemisión de la foto de un baseline ya publicado), el intercalado degenera en alternar el orden Buffer/Stream entre corridas del mismo texto, como prescribe §7 paso 4.
5. **Puerta de determinismo.** Antes de medir, la misma petición dos veces en cada brazo debe dar el mismo hash de PCM (sin cabecera de 44 B, 16 primeros hex del SHA-256, como define `pcm_hash` en `scripts/ci-common.sh`). Si no coincide, no se mide nada. Con el corpus vigente, la puerta se abre sobre los seis textos contra sus hashes publicados en la tabla de referencia de `NUMERIC_CONTRACT.md`.
6. **Identidad registrada.** Commits, hashes de binario y salida de `--caps`/`--self-test` de cada brazo se anotan junto a los resultados.
7. **Registro incremental y cierre limpio.** Cada corrida se anota y persiste al terminarla; una tanda interrumpida se reanuda desde sus corridas persistidas o se repite entera, nunca se completa mezclando tandas. Al cerrar, el scratchpad de medición y el registro de su worktree se eliminan (`git worktree remove`).

Definiciones de tiempo: **pared** es el tiempo de la petición completa en el servidor persistente; **duración entregada** son las muestras PCM devueltas / 24000; **RTF** es pared / duración entregada; **TTFA** es el instante del primer chunk no vacío en streaming; el **inicio sin cortes** es el máximo, sobre los fragmentos recibidos, de `llegada_i − audio entregado antes de i` (en segundos de audio): el primer instante en que el cliente puede empezar a reproducir sin quedarse nunca sin audio, que el TTFA subestima cuando el primer envío trae muy poco audio; un **stall** es un hueco entre chunks que supera en más de 200 ms la duración de audio del chunk anterior. La pared, el TTFA y los huecos se miden en el cliente (desde el envío de la petición: cuerpo completo o terminador para la pared, y el instante de llegada de cada chunk para TTFA y huecos), no con los tiempos internos del motor: el TTFA interno se marca en la primera escritura del estirado a su destino, y el destino aún puede retener muestras para la rampa de salida, así que no coincide con el primero que ve el cliente. El inicio sin cortes se mide igual, en el cliente.

## 4. Corpus de evaluación

Seis textos cerrados: una síntesis corta, una intermedia y una larga por idioma. Son las seis frases de la tabla «Audio de referencia (x86-64)» del contrato numérico, cuyo hash publicado actúa como ancla de no-regresión. El identificador expresa solo idioma y longitud.

| ID | Idioma | Texto |
|---|---|---|
| `en-corta` | English | Hello world, this is a quick baseline test. |
| `en-intermedia` | English | In this intermediate synthesis we measure the rhythm of the voice, the clarity of the pauses and the stability of the pitch during the sentence. |
| `en-larga` | English | In this long synthesis benchmark, we measure sustained memory bandwidth, Talker latency, Code Predictor throughput, and streaming Speech Decoder stability across multiple seconds of continuous speech generation. |
| `es-corta` | Spanish | Hola mundo, esta es una prueba rápida de referencia. |
| `es-intermedia` | Spanish | En esta síntesis intermedia medimos el ritmo de la voz, la claridad de las pausas y la estabilidad del tono durante la locución. |
| `es-larga` | Spanish | En esta prueba de síntesis larga medimos el ancho de banda de memoria sostenido, la latencia del Talker, el rendimiento del Code Predictor y la estabilidad del decodificador de voz en streaming durante varios segundos de generación continua. |

Los seis literales son los de esta tabla, los mismos que los de la tabla de referencia del contrato numérico y los de `scripts/ci-common.sh`. Las repeticiones de velocidad cubren los seis textos en ambos modos; la calidad se mide una vez por texto gracias al determinismo.

## 5. Catálogo de métricas programáticas

Sin umbrales de magnitud predefinidos: una mejora consistente cuenta aunque sea pequeña, y una regresión consistente también. «Consistente» se define en §6.

### 5.1 Velocidad y entrega

| Métrica | Definición | Mejor |
|---|---|---|
| Pared Buffer (s) | Tiempo de `POST /v1/tts` en servidor persistente | Menor |
| Pared stream (s) | Tiempo hasta el terminador de `POST /v1/tts/stream` | Menor |
| Duración entregada (s) | Muestras PCM / 24000 | Contexto (verdes: más corto no es mejor por sí mismo) |
| RTF Buffer / stream | Pared / duración entregada, por modo | Menor |
| TTFA (ms) | Instante en el cliente del primer chunk no vacío desde el envío (§3) | Menor |
| Inicio sin cortes (ms) | Máximo, sobre los fragmentos, de `llegada_i − audio entregado antes de i`, medido en el cliente (§3) | Menor |
| Hueco máximo / stalls | Hueco máximo entre chunks; stalls según §3 | Menor |
| Frames generados | Frames que cuenta el motor (`Generados N frames` en el log de CLI) | Menor = menos cómputo |

### 5.2 Limpieza automática (Praat vía parselmouth)

Los parámetros son los operativos siguientes, reutilizados sin alterar entre comparaciones. Antes de una tanda nueva se verifican reproduciendo una métrica ya publicada (p. ej. jitter y shimmer de una frase de referencia) sobre el WAV de la misma frase generado en la tanda en curso, contra los valores publicados en §8.2: si la reproducción no coincide, el pipeline no es el del catálogo y no se mide.

| Métrica | Definición operativa | Mejor |
|---|---|---|
| HNR (dB) | `to_harmonicity(time_step=0.01)`; media solo de frames con harmonicidad > −10 dB | Mayor |
| Jitter local / rap (%) | `To PointProcess (periodic, cc)` con pitch 75–400 Hz; `Get jitter (local|rap)` con argumentos `0, 0, 0.0001, 0.02, 1.3`; en % | Menor |
| Shimmer local (%) | `Get shimmer (local)` con Sound + PointProcess, argumentos `0, 0, 0.0001, 0.02, 1.3, 1.3`; en % | Menor |
| Intensidad (dB) | `to_intensity(minimum_pitch=100, time_step=0.01, subtract_mean=True)`; se conservan los frames cuyo instante (`xs()`) es sonoro según el pitch base (valor de `get_value_at_time` > 0) y se publican la media aritmética de sus dB y su desviación típica poblacional. El filtro excluye el relleno de silencio digital a −300 dB de Praat | Contexto |

Pitch base de estas métricas: `to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=400)`; frames sonoros son los de frecuencia > 0.

### 5.3 Tono e identidad tímbrica

| Métrica | Definición operativa | Mejor |
|---|---|---|
| Distancia de contorno de tono (st) | Percentiles 10/25/50/75/90 de la F0 sonora; RMS de `12·log2(p_k / p_k^ref)` en semitonos contra la grabación de referencia | Menor |
| Desplazamiento firmado p50 (st) | `12·log2(p50 / p50^ref)`; el signo distingue voz más baja de más aguda, que la distancia no separa | |Desplazamiento| menor |
| Mediana y rango de F0 | Mediana (p50) de la F0 sonora en Hz; rango p90−p10 en semitonos como `12·log2(p90/p10)` | Distancia menor |
| Distancia de formantes (%) | Medias de F1/F2/F3 con `to_formant_burg(time_step=0.00625, max_number_of_formants=5, maximum_formant=5500, window_length=0.025, pre_emphasis_from=50)` sobre los frames cuyo instante (`xs()`) es sonoro según el pitch base, con F1, F2 y F3 definidos, F1 > 100 Hz y F2 > 300 Hz; RMS de las tres diferencias % contra la grabación de referencia | Menor |
| Bandas LTAS | Fracción de energía 0–1, 1–3, 3–6 y 6–12 kHz del espectro de potencia | Diagnóstico |
| Coseno de perfil | Coseno del x-vector candidato contra el de la voz incorporada declarada como referencia en la comparación (vigente o saliente) | Contexto (proxy débil) |

El coseno de perfil es un proxy débil de identidad: un coseno de 0,9996 frente a la voz de referencia puede sonar distinto aun así. Se reporta, no decide.

La distancia de tono y de formantes contra la grabación de referencia solo se calcula en español; en inglés se publican los valores absolutos (mediana y rango de F0 y medias de formantes), sin distancia, porque la grabación de referencia es en español y la distancia mezclaría identidad del hablante con contenido fonético de otro idioma. La grabación de referencia es la del hablante de la voz incorporada, analizada completa tras convertirla a mono de 24 kHz (`convert_to_mono().resample(24000)`) con los mismos parámetros de pitch y de formantes.

### 5.4 Prosodia, cola espectral y vocal fry

| Métrica | Definición operativa | Mejor |
|---|---|---|
| Pausas (ms) | Frames RMS 480/240; umbral pico −30 dB; rachas ≥70 ms excluidos los extremos (≤100 ms inicial, >100 ms antes del final); total y detalle | Contexto |
| `erre_mod` | Envolvente RMS (hop 120) en ventanas de 0,2 s; máximo espectral 15–35 Hz normalizado en el tramo 40–70 % | Diagnóstico |
| Decaimiento de cola (dB) | `20·log10(RMS de las últimas 7200 muestras hasta el último sample con \|x\| > 0,03·pico / RMS de las 7200 muestras inmediatamente anteriores)` (300 ms a 24 kHz por ventana) | Más cercano a 0 |
| HF/LF de cola | Potencia media 2–6 kHz / 100–2 kHz (Hann) del último tramo de 300 ms | Diagnóstico |
| Fricativos (bursts) | Frames RMS 480/240 con ZCR > 0,28 y RMS > 2 % del máximo; rachas ≥30 ms; centroide, desviación, asimetría y curtosis del centroide espectral | Diagnóstico |
| Vocal fry total (%) | `to_pitch(time_step=0.01, pitch_floor=50, pitch_ceiling=400)`; % de frames sonoros con F0 < 85 Hz | Menor |
| Vocal fry, decil máximo (%) | El máximo de la métrica anterior por deciles temporales de la serie de F0 | Menor |

La **prosodia percibida** (naturalidad del ritmo y la entonación) no tiene métrica programática fiable en este catálogo: se mide con la escucha de confirmación de §6, y las magnitudes programáticas anteriores solo la aproximan.

### 5.5 Integridad verbal (ASR)

AI Voice-Interconnector con su modelo Parakeet V3 en local (`speech transcribe --source-language <es|en> --json --no-daemon`, sin limpieza previa del audio), con el idioma forzado por texto. Se registra la versión de AI Voice-Interconnector usada junto a los resultados (la foto de §8 se midió con la 0.52.0), y la salida de Parakeet se comprueba determinista repitiendo una transcripción y exigiendo el mismo texto. Normalización: NFKD, minúsculas, sin diacríticos, tokens `[a-z0-9]+`; comparación por `difflib.SequenceMatcher` contra el texto del corpus. Se cuentan palabras faltantes y sobrantes por texto y se atribuye a una configuración solo la **diferencia pareada** contra la base (los errores de generación preexistentes se cancelan en la resta).

### 5.6 Nivel y recorte

RMS y pico de cada WAV entregado, con detección explícita de recorte (pico ≥ 0,999). Las comparaciones de nivel entre versiones deben declarar la ganancia aplicada por cada cadena (la de tempo aplica +3 dB al estirar); las métricas de limpieza de §5.2 son invariantes al nivel.

## 6. Optimización multiobjetivo y frontera de Pareto

**Definiciones.** Una configuración **domina** a otra si mejora al menos una métrica primaria sin regresión consistente en ninguna (las métricas primarias son las del núcleo decisional publicado en §8.2). Una **mejora consistente** en una métrica es: la mediana del Δ pareado por texto a favor y signo favorable en más de la mitad de los textos evaluados (al menos 4 de los 6 del corpus vigente); una **regresión consistente** es el signo contrario con la misma fuerza. **No hay umbrales de magnitud**: ninguna mejora consistente se descarta por pequeña y ninguna regresión consistente se acepta por pequeña sin declararla.

**Clasificación de candidatas** contra la referencia declarada (base actual): *mejora neta sin regresión* (≥1 mejora consistente y ninguna regresión consistente en las primarias), *mixta* (≥1 mejora y ≥1 regresión consistentes) o *sin mejora neta*. La **frontera de Pareto** es el conjunto de candidatas no dominadas por ninguna otra del conjunto explorado; la elección sobre la frontera no la resuelve ninguna métrica: la resuelve el caso de uso declarado y, en última instancia, la escucha.

**Guardas contra el ruido de realización.** La generación es hipersensible al vector de voz: cualquier cambio voltea realizaciones por frase (prosodia, errores de palabra, defectos puntuales). Por eso toda candidata que reclame una mejora debe **validarse con una segunda semilla** (la misma configuración, distinta semilla de muestreo); si el signo se invierte con la segunda semilla, era suerte de realización y la mejora no se declara. El corpus de §4 es cerrado y no contiene textos reservados: la segunda semilla es la única guarda contra el ruido de realización.

**Confirmación humana.** La escucha ciega e igualada en sonoridad, sobre una muestra representativa fijada por el análisis programático, es el criterio final de adopción y se reserva a ese momento: no se evalúa cada combinación de oído. Las métricas guían la búsqueda; el oído decide entre los puntos de la frontera.

## 7. Protocolo de comparación entre baselines

1. Declarar los dos brazos tal cual se publicaron (tag, binario, voz incorporada, parámetros por defecto) y registrar su identidad.
2. Superar la puerta de determinismo de §3 en ambos brazos.
3. Generar el corpus de calidad en Buffer (los seis textos), que por la equivalencia Buffer=Stream sirve para ambos modos.
4. Medir velocidad por separado en los seis textos: mínimo 5 corridas válidas por texto y modo (Buffer y stream), alternando el modo entre corridas, servidor persistente y calentamiento descartado, con pared, TTFA y huecos medidos en el cliente (§3). Con un solo brazo (reemisión de la foto de un baseline publicado) no hay intercalado entre brazos: la alternancia entre modos es lo que reparte la deriva térmica.
5. Medir calidad, identidad, tono y ASR con el catálogo de §5, una generación por texto gracias al determinismo, con el entorno de análisis del Anexo A verificado antes de generar.
6. Agregar primero la mediana por texto de las repeticiones de velocidad; después, Δ pareados por métrica con conteo de signos entre textos y clasificación Pareto de §6.
7. Validar la candidata con una segunda semilla antes de declararla.
8. Confirmar por escucha ciega solo la candidata final contra el baseline saliente.
9. Reportar con la plantilla del §8, declarando la atribución a nivel de producto completo (comparar baselines publicados no es una ablación por piezas) y cualquier regresión consistente, aunque sea pequeña.

## 8. Foto del baseline vigente (v2.1.1)

Medición: la de la foto v2.0.0 de velocidad (§8.1 y §10) se hereda por la regla de §9 (el código de síntesis es idéntico y los fotogramas por segundo de audio medios de los seis textos con las semillas 4 y 7 —10,42 frente a 10,39— coinciden dentro del suelo de ruido entre semillas del saliente, 10,40 frente a 10,38); la calidad, la identidad y el ASR de §8.2 se midieron de nuevo sobre la voz regenerada, con la evaluación de la conversión de la referencia que motivó el cambio (véanse la justificación de la voz en el [ADR-008](adr/008-synthesis-tempo.md) y la del lector en el [ADR-009](adr/009-reference-audio-input.md)). La calidad se midió con el corpus de §4, semillas 4 y 7, temperatura 0,45, voz incorporada y sin limpieza previa; la identidad de la voz se midió con ECAPA de SpeechBrain con el modelo speechbrain/spkrec-ecapa-voxceleb contra la grabación de referencia.

### 8.1 Velocidad y entrega (medianas de 5 corridas)

| Texto | Modo | Pared (s) | Duración (s) | Frames generados | RTF | TTFA (ms) | Inicio sin cortes (ms) |
|---|---|---|---|---|---|---|---|
| `en-corta` | Buffer | 1,84 | 3,14 | 32 | 0,586 | — | — |
| `en-corta` | Stream | 1,85 | 3,14 | 32 | 0,591 | 317 | 491 |
| `en-intermedia` | Buffer | 4,43 | 8,19 | 85 | 0,541 | — | — |
| `en-intermedia` | Stream | 4,43 | 8,19 | 85 | 0,541 | 782 | 782 |
| `en-larga` | Buffer | 6,45 | 12,42 | 127 | 0,520 | — | — |
| `en-larga` | Stream | 6,41 | 12,42 | 127 | 0,516 | 778 | 778 |
| `es-corta` | Buffer | 2,01 | 3,18 | 36 | 0,634 | — | — |
| `es-corta` | Stream | 2,01 | 3,18 | 36 | 0,634 | 781 | 781 |
| `es-intermedia` | Buffer | 4,38 | 8,23 | 85 | 0,532 | — | — |
| `es-intermedia` | Stream | 4,40 | 8,23 | 85 | 0,534 | 780 | 780 |
| `es-larga` | Buffer | 7,25 | 14,55 | 145 | 0,498 | — | — |
| `es-larga` | Stream | 7,18 | 14,55 | 145 | 0,494 | 782 | 782 |

§8.1 y §10.2–§11.1 se heredan de la v2.0.0 por la regla de §9: el código de síntesis es idéntico y los fotogramas por segundo de audio medios coinciden dentro del suelo de ruido entre semillas. Stalls en streaming: uno en 30 corridas (en `en-corta`). Huecos máximos entre chunks entre 200 y 428 ms según texto (medianas). Los frames generados son los de la generación de cada texto, idéntica en ambos modos y en ambas versiones (mismo PCM).

### 8.2 Calidad de la voz actual (por texto)

Esta tabla publica el núcleo decisional del catálogo (§5); el resto de métricas del catálogo se mide cuando una comparación lo necesita.

| Texto | HNR (dB) | Jitter local (%) | Jitter rap (%) | Shimmer (%) | Intensidad media ± desv. (dB) | Fry (%) | Cola (dB) |
|---|---|---|---|---|---|---|---|
| `en-corta` | 15,96 | 1,706 | 0,654 | 5,61 | 70,0 ± 7,2 | 0,0 | −3,60 |
| `en-intermedia` | 15,57 | 1,451 | 0,659 | 6,73 | 68,7 ± 6,0 | 1,8 | −4,70 |
| `en-larga` | 16,65 | 1,607 | 0,749 | 5,61 | 70,8 ± 5,9 | 0,3 | −9,36 |
| `es-corta` | 16,34 | 1,623 | 0,818 | 6,34 | 69,7 ± 7,0 | 0,0 | −3,27 |
| `es-intermedia` | 16,00 | 1,472 | 0,654 | 5,83 | 70,9 ± 5,1 | 0,3 | −0,43 |
| `es-larga` | 17,43 | 1,382 | 0,617 | 5,87 | 70,2 ± 5,5 | 0,4 | −1,40 |

La intensidad se calcula sobre los frames sonoros (pitch > 0): sin ese filtro, el silencio digital entra en la media como valores de −300 dB.

Identidad en español contra la grabación de referencia (distancia de contorno de tono y de formantes; desplazamiento firmado de la mediana): `es-corta` mediana F0 193,5 Hz, distancia de tono 3,33 st, desplazamiento +1,69 st, distancia de formantes 10,5 %; `es-intermedia`, 178,8 Hz, 0,96 st, +0,49 st, 5,6 %; `es-larga`, 170,5 Hz, 0,44 st, −0,33 st, 6,2 %. En inglés solo van los valores absolutos: `en-corta` mediana F0 241,4 Hz y formantes F1/F2/F3 516/1634/2809 Hz; `en-intermedia`, 166,2 Hz y 452/1903/2804 Hz; `en-larga`, 192,1 Hz y 495/1867/2809 Hz. La grabación de referencia da mediana F0 173,8 Hz y formantes 470/1655/2727 Hz.

Sin recorte en ningún WAV (pico máximo 0,529, en `en-corta`; RMS entre 0,066 y 0,082 según texto). Similitud ECAPA de SpeechBrain contra la grabación de referencia (media de las semillas 4 y 7 por texto): entre 0,46 y 0,79 según el texto, sin regresión consistente frente a la voz anterior dentro del suelo de ruido entre semillas. ASR sobre el corpus con Parakeet vía AI Voice-Interconnector 0.52.0 (§5.5): una pérdida atribuible frente a la voz anterior («tolker» por «talker» en `es-larga` con semilla 4) y las sustituciones preexistentes («poses» por «pauses» en `en-intermedia`, «token» por «talker» en `en-larga`); `es-larga` se transcribe íntegra con semilla 7.

## 9. Cómo relevar el baseline

Cuando una versión publicada suceda a este baseline: se reemplazan el manifiesto de §2, la foto de §8 y los resultados de §10.2 y §11.1 (nunca se acumulan fotos), se conserva intacta la definición y el protocolo de §1–§7 salvo que la propia definición cambie por una decisión nueva, y el histórico queda en el CHANGELOG y en git. El scratchpad de la tanda y el registro de su worktree se eliminan al cerrar (§3, control 7). Antes de dar el relevo por válido se repite el protocolo de §7 contra el baseline saliente, con validación con una segunda semilla y confirmación por escucha de la candidata.

**Identidad de PCM.** Si la candidata da exactamente los mismos hashes de PCM que el baseline saliente en los seis textos con las semillas 4 y 7, su audio es idéntico bit a bit: las métricas de calidad de §5.2–§5.6, el ASR y la escucha dan por construcción el mismo resultado, así que se heredan del saliente sin repetirse y la foto lo declara. La velocidad (§5.1) sí se repite con §7, porque depende del binario y no del audio.

**Herencia de velocidad con otra voz.** Si una versión solo cambia la voz incorporada y su código de síntesis es idéntico al del baseline saliente, la velocidad (§8.1) y los requisitos (§10.2, §11.1) se heredan cuando los fotogramas por segundo de audio medios de los seis textos con las semillas 4 y 7 coinciden con los del saliente dentro del suelo de ruido entre semillas (media de |semilla 4 − semilla 7| del saliente); con otra voz, el RTF solo puede cambiar por los fotogramas por segundo de audio. Si no coinciden, se miden.

## 10. Requisitos de hardware en el equipo de referencia

Responde si un equipo sintetiza en tiempo real según sus núcleos y la carga de fondo. Se mide en el equipo de referencia, limitando por afinidad los núcleos que ve el proceso; el motor cuenta solo los núcleos que esa afinidad permite, así que una configuración limitada a N núcleos se aproxima a un equipo de N núcleos de la misma microarquitectura (con la diferencia de que conserva la caché L3 y el ancho de banda de memoria del chip completo).

### 10.1 Protocolo

- **Matriz:** 8 núcleos con `-j 4` y `-j 6`; 6 núcleos con `-j 4`; 4 núcleos con `-j 4` y `-j 2`. Cada configuración, en tres condiciones de carga: sin carga, con 1 hilo y con 2 hilos de `scripts/SyntheticLoad.ps1` (`-ChunkMB 256`: cada hilo copia 256 MiB en bucle y satura ancho de banda de memoria). La carga arranca sobre todo el equipo antes de limitar la afinidad del servidor y se detiene al terminar su bloque.
- **Medición:** la de §3 y §7, paso 4, con el `-j` de cada celda en lugar del `-j 4` de §3: servidor persistente por bloque con un calentamiento descartado, corpus completo de §4 en Buffer y Stream alternando el orden de los modos entre bloques, y pared, TTFA, inicio sin cortes, huecos y stalls medidos en el cliente.
- **Repeticiones:** 5 bloques por celda, intercalados entre configuraciones para repartir la deriva térmica. La puerta de determinismo de §3 se abre en el primer bloque de cada configuración, y toda corrida comprueba además su hash: con `-j 4`, contra la tabla de referencia; con otro `-j`, contra el de la puerta de su configuración, porque el número de hilos fija el orden de reducción de BLAS y cambia el PCM (de forma determinista). Una corrida con otro hash invalida la tanda.
- **Seguimiento:** una tanda larga informa cada 5 minutos del progreso, la celda en curso, las pendientes y el tiempo restante estimado; cada corrida se persiste al terminar (§3, control 7).
- **La celda «8 núcleos, `-j 4`, sin carga»** es el brazo de la versión en la comparación §7 del relevo y no se mide dos veces.
- **Veredicto:** una celda va en tiempo real si la mediana del RTF es menor que 1 en los seis textos y los dos modos. El inicio sin cortes máximo es el búfer que necesita un cliente para no cortarse nunca, y los stalls (§3) cuentan los cortes que notaría un cliente que reproduce cada envío nada más llegar, sin búfer; ambos se publican junto al veredicto. El requisito recomendado se fija con carga.
- **Memoria:** pico de memoria comprometida privada (`PeakPagefileUsage`) y pico de *working set* de la CLI con `es-larga`, `-j 4`, en una síntesis tras la carga del modelo.
- **Cota sin AVX2:** una CPU x86-64 sin AVX2 o FMA usa los kernels escalares del motor. Se acota midiendo esos kernels forzados (`QWEN_KERNELS=scalar`) en el equipo de referencia con 8 núcleos, `-j 4` y sin carga, con el mismo protocolo (5 bloques, corpus completo en ambos modos). Su PCM es otro, determinista, así que la puerta usa el hash de su propia configuración. OpenBLAS conserva el kernel de la CPU de referencia, de modo que la cifra es la cota optimista: una CPU real sin AVX2 también hace más lento lo que calcula OpenBLAS.

### 10.2 Resultados heredados de la 2.0.0 por §9

Medianas de 5 bloques por celda sobre el corpus completo, en ambos modos, con el binario del commit candidato (§2) y la puerta de hashes superada en cada configuración (con `-j 6` y `-j 2` el PCM es otro, determinista). La celda de 8 núcleos con `-j 4` sin carga es el brazo 2.0.0 de §8. La tanda se interrumpió una vez por un reinicio del equipo y se reanudó desde sus corridas persistidas (§3, control 7).

| Núcleos | `-j` | Carga | RTF (medianas, mín.–máx.) | Tiempo real | Inicio sin cortes máx. (s) | Stalls en 30 corridas Stream |
|---|---|---|---|---|---|---|
| 8 | 4 | sin carga | 0,494–0,634 | sí | 0,78 | 1 |
| 8 | 4 | 1 hilo | 0,712–0,891 | sí | 1,16 | 8 |
| 8 | 4 | 2 hilos | 0,995–1,232 | no | 2,08 | 54 |
| 8 | 6 | sin carga | 0,550–0,696 | sí | 0,83 | 3 |
| 8 | 6 | 1 hilo | 0,750–0,919 | sí | 1,17 | 28 |
| 8 | 6 | 2 hilos | 1,012–1,201 | no | 2,16 | 65 |
| 6 | 4 | sin carga | 0,554–0,683 | sí | 0,82 | 2 |
| 6 | 4 | 1 hilo | 0,820–0,985 | sí | 1,34 | 46 |
| 6 | 4 | 2 hilos | 1,130–1,363 | no | 3,73 | 107 |
| 4 | 4 | sin carga | 0,704–0,843 | sí | 1,24 | 37 |
| 4 | 4 | 1 hilo | 1,036–1,241 | no | 3,72 | 140 |
| 4 | 4 | 2 hilos | 1,498–1,720 | no | 9,64 | 310 |
| 4 | 2 | sin carga | 0,673–0,879 | sí | 1,11 | 30 |
| 4 | 2 | 1 hilo | 0,982–1,403 | no | 2,01 | 71 |
| 4 | 2 | 2 hilos | 1,509–1,869 | no | 8,51 | 340 |

- **Requisito con carga:** con un hilo de carga van en tiempo real 8 núcleos (peor texto 0,891) y 6 núcleos al límite (0,985); 4 núcleos no. Con dos hilos de carga ninguna configuración llega. El texto más exigente es siempre `es-corta`.
- **Hilos:** con 8 núcleos, `-j 4` es mejor que `-j 6` sin carga y con un hilo de carga (12 de 12 textos y modos; medianas −0,058 y −0,036), y con dos hilos `-j 6` gana por poco (8 de 12, mediana −0,008) sin que ninguno llegue a tiempo real. Con 4 núcleos, `-j 2` es mejor que `-j 4` sin carga y con un hilo (8 de 12; medianas −0,019 y −0,038) y peor con dos (11 de 12, mediana +0,030); con un hilo de carga ninguno de los dos llega a tiempo real.
- **Búfer:** sin carga basta esperar como mucho 0,8 s (8 y 6 núcleos) o 1,2 s (4 núcleos) para reproducir sin cortes; un cliente que reproduce cada envío nada más llegar nota cortes en cuanto el equipo va justo.
- **Cota sin AVX2** (binario publicado de la 2.0.0, kernels escalares forzados, 8 núcleos, sin carga): RTF entre 2,44 y 2,73 según texto y modo (medianas), entre 4,3 y 5 veces el de los kernels AVX2 en el mismo equipo. Ni en el mejor caso hay tiempo real sin AVX2 o FMA.
- **Memoria** (CLI, `es-larga`, `-j 4`, mediana de 3): pico de memoria comprometida privada 1 340 MiB y pico de *working set* 2 351 MiB, que incluye los pesos del modelo mapeados desde el disco.

## 11. Mediciones de plataforma en CI

El flujo `measure` de CircleCI ejecuta `scripts/ci-measure-rtf.sh` en cuatro máquinas virtuales: Linux x86_64 (Docker `large`, 4 vCPU), Linux ARM64 (Docker `arm.large`, 4 vCPU Neoverse N1), macOS ARM64 (`m4pro.medium`, Apple M4 Pro de 6 núcleos) y Windows x86_64 (`large`, 4 núcleos). En cada una, con `-j 4` y semilla 4:

- `--caps`, `--self-test` y el autotest de la carga sintética;
- puerta de determinismo: dos generaciones por texto con el mismo hash, que es la referencia de esa máquina (otra CPU u otro BLAS dan otro PCM, igual de determinista) y que toda corrida medida tiene que reproducir;
- el corpus completo de §4 sin carga y con un hilo de `scripts/SyntheticLoad.ps1` copiando 256 MiB en bucle (la carga de §10; en Linux y macOS con PowerShell 7.4.6), en 3 rondas alternadas;
- el RTF de la línea `Audio:` del log: tiempo de síntesis entre el audio entregado, el mismo RTF de §3, pero medido en el proceso y no en un cliente HTTP, así que no incluye inicio sin cortes ni stalls;
- el veredicto de §10.1 para esa máquina: tiempo real si la mediana de RTF es menor que 1 en todos los textos.

El plan de CircleCI del proyecto no ofrece máquinas Linux de más de 4 vCPU (ni Docker `xlarge`/`arm.xlarge` ni máquina `xlarge`/`arm.xlarge`), así que Linux solo se mide con 4 vCPU. Cada cifra dice si **esa máquina concreta** va en tiempo real, no si lo hace la plataforma con otro número de núcleos, y **no se compara con el equipo de referencia**: otra máquina, otra carga del sistema y otro punto de medida.

### 11.1 Resultados heredados de la 2.0.0 por §9

Pipeline `measure` sobre el código de la 2.0.0: rango de las medianas de RTF de los seis textos (3 rondas por condición) y veredicto de §10.1 para cada máquina:

| Máquina | Núcleos | Sin carga | Con 1 hilo de carga | Tiempo real en esa máquina |
|---|---|---|---|---|
| macOS ARM64, Apple M4 Pro (`m4pro.medium`) | 6 | 0,19–0,24 | 0,21–0,26 | sí, sin carga y con carga |
| Linux x86_64, Xeon con OpenBLAS `SkylakeX` (Docker `large`) | 4 vCPU | 0,93–1,18 | 1,12–1,38 | no |
| Linux ARM64, Neoverse N1 (Docker `arm.large`) | 4 vCPU | 1,14–1,41 | 1,37–1,65 | no |
| Windows x86_64 (`large`) | 4 | 1,20–1,52 | 1,27–2,11 | no |

El texto más exigente es `es-corta` en todas las máquinas salvo en Windows con carga. Son máquinas virtuales compartidas y su ruido es mucho mayor que el del equipo de referencia: en Windows las corridas individuales van de 0,95 a 2,85 sin carga, y otra ejecución del mismo flujo da la frase larga sin carga a 0,94–0,99 en Windows y a 0,83–0,86 en Linux x86_64. Por eso el requisito de Windows lo fija §10, no esta tabla.

## Anexo A. Reproducción mínima

Construcción de los binarios de medición (en worktrees limpios de cada tag, fuera del árbol principal):

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
$env:OPENBLAS_LIB_DIR = "C:/openblas/lib"
cargo build --release -p qwen-app --target x86_64-pc-windows-gnu
```

Medición por brazo: servidor persistente (`-j 4 --serve <puerto>`), un calentamiento descartado, y peticiones `POST /v1/tts` / `POST /v1/tts/stream` con `{"text", "language", "seed": 4, "temperature": 0.45}`, con pared, TTFA y huecos medidos en el cliente (§3). La puerta de determinismo exige dos generaciones idénticas en hash de PCM antes de empezar. Cada corrida se persiste al terminarla (§3, control 7).

Entorno de análisis de métricas: Python con parselmouth y AI Voice-Interconnector con su modelo Parakeet V3 provisionado (`speech transcribe`, sin daemon) disponibles antes de generar los WAV, verificados reproduciendo una métrica ya publicada (§5.2); la grabación de referencia de §5.3 debe estar disponible en el árbol de trabajo. Al terminar la tanda, eliminar el scratchpad y desregistrar su worktree con `git worktree remove --force <ruta>`.

## Anexo B. Glosario rápido de direcciones

| Métrica | Mejor valor |
|---|---|
| Pared, RTF, TTFA, inicio sin cortes, huecos, stalls, frames | Menor |
| Duración entregada | Contexto (no es un objetivo) |
| HNR | Mayor |
| Jitter local, jitter rap, shimmer, vocal fry | Menor |
| Intensidad | Contexto |
| Distancia de tono, |desplazamiento p50|, distancia de formantes | Menor |
| Cola (dB) | Más cercano a 0 |
| ASR faltantes/sobrantes | Menor |
| Coseno de perfil | Contexto (proxy débil) |
