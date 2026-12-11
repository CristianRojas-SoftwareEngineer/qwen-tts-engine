# Arquitectura de Qwen TTS Engine (`ARCHITECTURE.md`)

> Describe la topología del workspace Cargo, la política `unsafe`, la separación de estado en tiempos de vida, el camino único de síntesis y el modelo de concurrencia en CPU de **Qwen TTS Engine** (`qwen-tts-engine`), diseñado para cumplir [`INTERFACE_CONTRACT.md`](INTERFACE_CONTRACT.md), [`SPEC_06B.md`](SPEC_06B.md) y [`NUMERIC_CONTRACT.md`](NUMERIC_CONTRACT.md).

---

## 1. Grafo de crates (DAG estricto) y política `unsafe`

```text
   qwen-app          (Binario CLI + Servidor HTTP; afinidad SMT Win32)
      │
      ▼
  qwen-engine        (#![forbid(unsafe_code)] Modelo 0.6B, Talker, CP, Decoder, Encoder de locutor, Audio)
      │
      ├────────────────────┐
      ▼                    ▼
   qwen-core          qwen-kernels

   qwen-core         (Constantes 0.6B, MmapStore, BPE, Sampler, .qvoice v7, planificación de marcado)
  qwen-kernels       (AlignedBuf<64>, CpuCaps, ComputePool, FTZ, SIMD, Quant, FFI BLAS)
```

| Crate | Módulos principales | Política `unsafe` |
|---|---|---|
| **`qwen-kernels`** | `aligned`, `caps`, `pool`, `ftz`, `blas`, `quant`, `simd/{scalar,avx2,neon}` *(internos del crate)*, `dispatch`, `selftest`. | **Permitido y aislado** (intrínsecos `AVX2+FMA` y NEON, `asm!` para `SDOT`, `std::alloc`, `MXCSR`/`FPCR`, FFI BLAS); la API segura `KernelDispatch` valida límites antes de despachar. |
| **`qwen-core`** | `config`, `error`, `mmap_store`, `tokenizer`, `sampling`, `qvoice`, `markup`. | **Solo `Mmap::map` y cast de slices alineadas** en `mmap_store.rs`; resto 100 % seguro. |
| **`qwen-engine`** | `model`, `talker`, `code_predictor`, `speech_decoder`, `voice`, `voice_clone`, `reference_audio`, `request`, `prompt`, `synth`, `compose`, `audio`, `pipeline`, `error`. | **`#![forbid(unsafe_code)]`** |
| **`qwen-app`** | `main`, `cli`, `request`, `affinity`, `build.rs` + manifiesto UTF-8, `modes/{mod,single,serve,voice_cmd,diag}`, `server/{mod,http,validation}`. | **Solo llamada puntual** a Win32 (`SetProcessAffinityMask` / `GetLogicalProcessorInformationEx`). |

---

## 2. Separación del estado en tiempos de vida

El diseño separa los datos en niveles de vida para compartir pesos inmutables entre hilos sin copias superficiales ni fugas de estado entre peticiones:

```text
Model06B  [Inmutable, Send + Sync — se puede compartir entre hilos]
 ├── Bf16Ref / F32Ref (mmap)             // Arc<Mmap> manteniendo vivos los safetensors
 ├── tokenizer: BpeTokenizer
 ├── talker: TalkerWeights                // 28 capas `TalkerLayerWeights` (BF16 mmap para el prefill + INT8) + embeddings
 ├── cp: CodePredictorWeights             // 5 capas `CpLayerWeights` (INT8 + Q4_0) + 15 lm_head INT8 + 15 codec_emb
 ├── decoder: SpeechDecoderWeights        // F32 + Codebooks + W_k pre-reordenado
 └── speaker_encoder: SpeakerEncoderWeights  // ECAPA-TDNN (0.6B-Base)

Voice  [Inmutable por voz — unos pocos KB; la voz `default` va embebida en el binario]
 ├── name: String                         // `default`, el nombre guardado en el `.qvoice` o el del archivo
 ├── language_id: Option<i32>             // idioma declarado (`default` declara español)
 ├── xvector: Vec<f32>                    // x-vector de 1024 valores
 └── compensation_rate: f32               // ritmo de compensación al sintetizar (0,75 en la voz incorporada)
     (`Voice::load` solo lee el `.qvoice`; no modifica `Model06B`.)

Synthesizer<'a>  [Efímero, `Copy`: referencias a los tres niveles anteriores]
 └── { runtime: &ComputeRuntime, model: &Model06B, voice: &Voice }   // el contexto fijo de una sesión

SessionScratch  [Mutable, exclusivo por sesión — cero locks internos]
 ├── talker_kv / cp_kv                    // cachés KV BF16 (Talker inicia en KV_INITIAL_POSITIONS = 256 y duplica bajo demanda)
 ├── talker_bufs / cp_bufs                // AlignedBuf<64> (el staging F32 de pesos del prefill es local y transitorio de talker_prefill)
 ├── sd_stream + sd_ws                    // colas/acarreos streaming + 8 slots DecoderWorkspace
 └── sampler + rng: LcgRng                // muestreador + RNG propio

SynthesisRequest  [Efímero por síntesis — plano, `Clone`]
 ├── language_id: i32                     // ya resuelto: pedido, voz o español
 ├── sampling: SamplingParams             // temperature (0.45), top_k, top_p, rep_penalty, seed (4)
 └── max_frames, chunk_frames, volume, rate, compose_pause_s, silent

AbortHandle  [Efímero por síntesis]      // Arc<AtomicBool> + poll opcional acoplado por RAII (Drop); es un parámetro, no parte de la petición
```

---

## 3. Runtime de cómputo (`qwen-kernels`)

1. **`ComputeRuntime`**: instancia inyectable (sin estado global) con cinco componentes:
   - `caps: CpuCaps` — capacidades SIMD detectadas en runtime.
   - `dispatch: &'static KernelDispatch` — tabla de punteros resuelta según `CpuCaps` *(ver [ADR-002](adr/002-compute-runtime.md))*. `qwen-engine` nunca contiene `#[cfg(target_arch)]`.
   - `pool: ComputePool` — pool persistente para `Talker` y `CodePredictor` *(ver [ADR-002](adr/002-compute-runtime.md))*.
   - `sd_pool: ComputePool` — pool dedicado para `SpeechDecoder`, con tantos hilos como `-j`.
   - `blas: FfiBlas` — `sgemm` y `set_threads` *(ver [ADR-002](adr/002-compute-runtime.md))*.
2. **`ComputePool`**: sincronización con contador atómico de chunks (`AtomicUsize`), presupuesto de *spin-wait* (`4096` iteraciones, o `0` si los hilos que giran a la vez no caben en los núcleos: `spin_budget_for`) usando `std::hint::spin_loop()`, `Condvar` de respaldo y llamada única a `ftz_on()` al iniciar cada hilo trabajador.
   Al cargar el modelo, reparte la cuantización de las 28 capas del Talker, las 5 del Code Predictor y sus 15 `lm_head` (`load_parallel`, en `model.rs`).
   Si una tarea entra en pánico en un hilo trabajador, `parallel` lo relanza en quien llama y el trabajador sigue vivo.
3. **`FfiBlas`**: `OpenBLAS` en Linux y Windows, `Accelerate` en macOS. En Linux y Windows enlaza siempre el OpenBLAS propio (`scripts/build-openblas.sh`), estático y con `DYNAMIC_ARCH`, con `OPENBLAS_LIB_DIR` obligatoria.

---

## 4. Pipeline productor-consumidor y *streaming* (`qwen-engine`)

1. **Un solo camino de síntesis** (`Synthesizer::synthesize`): dos ejes independientes, el guion y la entrega.
   - **`Script`** (`qwen-core`): `Plain(String)` o `Spans(Vec<SpanSpec>)`. `plan_script(texto, MarkupMode)` es el único sitio que divide el texto en tramos (`Utterance` o `Pause`), sin estado global.
   - **`Delivery`**: `Buffer` (todo el audio en memoria) o `Stream(&mut dyn AudioSink)` (chunks a un destino); ambas entregas aplican el mismo estirado incremental dentro del productor común, según el ritmo efectivo (petición × compensación de la voz × tramo; ADR-008). El estirado encadena dos `StretchStage` (la primera a 0,75 con warp de pausas ×1,5 en silencios, la segunda de ajuste a `efectivo/0,75`; ADR-008); cada etapa suaviza antes el espectro (frames de 1024 con salto 256, magnitudes [0,35, 0,30, 0,35] con fase conservada) y empalma con un haz de 8 trayectorias cuyo retardo de compromiso crece en rampa con las ventanas ya comprometidas hasta 16 (8192 muestras de salida), para no retrasar el primer audio; a ritmo efectivo 1,0 la etapa no toca el audio.
   - Las cuatro combinaciones (`Plain`/`Spans` por `Buffer`/`Stream`) comparten el mismo generador, y `Buffer` y `Stream` dan el mismo PCM. `Plain` es un bucle productor-consumidor; `Spans` sintetiza cada tramo como `Plain` con ganancia `x·(v·o)` y los une con pausas y fundido cruzado de 45 ms (`compose.rs`).
   - **`AudioSink`** es el único destino de audio; `EdgeRampSink<W: PcmWrite>` hace solo rampas de borde y retiene lo que la cota de cola del estirado (`write_samples_ahead`) no descarta de los últimos 40 ms, y los escritores (`StdoutWriter`, `Vec<u8>` y el HTTP *chunked* de `qwen-app`) solo escriben bytes. La ganancia la aplica `synthesize` justo antes del estirado (`StretchSink` envuelve al destino).
   - **Una regla de idioma** (`effective_language`): pedido, voz o español. La preparación de la petición está en `qwen-app/src/request.rs` (`from_cli` y `from_http`), el único sitio que aplica `plan_script`, `resolve_sampling` y `effective_language`.
2. **Ejecución por tramo**:
   - **Prefill**: siempre completo (`kv_len = 0`) vía `FfiBlas` usando `nt` hilos.
   - **Paso de generación**: fija `blas.set_threads(gen_blas)` antes de iniciar el hilo decoder y lo mantiene constante hasta terminar el drenaje final.
   - **Paralelismo productor-consumidor (`std::thread::scope`)**:
     - **Hilo productor (`Talker + CodePredictor`)**: genera `[i32; 16]` por frame, comprueba `abort.is_cancelled()` antes de cada paso y empuja los códigos a `DecoderQueue`.
     - **Hilo consumidor (`SpeechDecoder`)**: agrupa los frames en chunks según el calendario creciente (`2` en el primer chunk y `min(chunk_frames, 4 + 2 * (k / 8))` para `k = 0, 1, 2, ...` en los siguientes), ejecuta `speech_decoder_decode_streaming` con `DecoderWorkspace` + tiles en `up2`/`up3` (`256 KB`) y la atención con ventana deslizante (`causal_attention_windowed` sobre la caché KV compactable), y entrega PCM a `AudioSink`, sin el audio de los frames iniciales de la cadena de silencio inicial (los decodifica, pero no los entrega; [ADR-006](adr/006-synthesis-edges.md)).
     - Cualquier error de escritura en `AudioSink` activa `queue.aborted` de inmediato y `thread::scope` garantiza *join* limpio sin hilos huérfanos.

---

## 5. Aplicación (`qwen-app`)

1. **Modos**: `cli.rs` resuelve una sola vez el `CliMode` (`Caps`, `SelfTest`, `ListVoices`, `CreateVoice`, `Serve`, `Synthesize` o `NoJob`) según la precedencia de los flags, y `main.rs` solo despacha. `modes/diag.rs` y `modes/voice_cmd.rs` no cargan el modelo; `modes/mod.rs` prepara runtime, modelo y voz para `modes/single.rs` (una síntesis) y `modes/serve.rs`.
2. **Servidor simple**: `ServerContext { runtime, model, voice }` y `serve(ctx, host, port)`. Usa el `ComputeRuntime` creado al arrancar, calienta una sesión (`warm_up`, con un `SynthesisRequest` directo, sin JSON) y atiende cada conexión en línea (`accept` + `handle_connection`), con un único trabajador, sin hilos ni cola. El presupuesto de *spin-wait* lo fija `ComputeRuntime::for_cores` según los núcleos que cuenta `affinity.rs`: en Windows, los físicos que permite la afinidad; fuera de Windows, los hilos lógicos.
3. **Un solo enrutado**: `handle_connection` atiende `/v1/health`, `/v1/voices`, `/v1/tts`, y `/v1/tts/stream`. `ValidatedTtsRequest::parse` valida todas las peticiones (HTTP `400` ante cualquier parámetro fuera de contrato, incluidos los campos desconocidos), `from_http` las convierte en `SynthesisRequest` y `Script`, y `AbortGuard` acopla el ciclo de vida del socket a `AbortHandle::cancel()` vía `Drop`.

---

## 6. Rendimiento

El tiempo de una síntesis es `prefill + max(productor, consumidor) + drenaje final`:

- **Productor** (`Talker + CodePredictor`, en `pool`): para que el *streaming* no se corte, debe generar cada frame en menos tiempo que el audio que ese frame entrega: 80 ms decodificados, que el estirado convierte en ~90–100 ms entregados con la voz incorporada (ritmo efectivo 0,75). Lo limita el ancho de banda de memoria: cada frame lee ~1 GiB de pesos cuantizados.
- **Consumidor** (hilo del decoder): decodifica con `SpeechDecoder` (en `sd_pool` y BLAS) y, al entregar cada chunk, ejecuta la etapa de estirado (`StretchSink`). El decoder pasa casi todo su tiempo en las convoluciones de los bloques de *upsample* (`sgemm`). Con la voz incorporada, productor y consumidor van a la par, ~47–50 ms por frame cada uno; el desglose está en `BACKLOG.md` («Acelerar el decoder»).
- **Primer audio**: lo gobierna el prefill, y después el primer chunk del decoder con audio fuera de la cadena de silencio inicial. El primer chunk decodificado es de 2 frames, pero el audio de la cadena no se entrega, así que el primer chunk entregado puede ser posterior al primero decodificado. Después el audio pasa por el estirado, que al arrancar compromete ventanas con un retardo en rampa (0 al principio, hasta 16), de modo que el arranque no espera 16 ventanas de anticipación, y por las rampas de borde, que con la cota de cola del estirado no retienen lo que no puede caer en los últimos 40 ms. El TTFA interno marca la primera entrega no vacía tras el estirado.

Con 4 núcleos físicos, productor y consumidor se reparten las mismas CPU: hay tiempo real sin carga, pero no con carga de fondo; las cifras de rendimiento por número de núcleos, carga y plataforma están en [`BASELINE.md`](BASELINE.md) §10 y §11. Las optimizaciones vigentes están en [ADR-003](adr/003-cpu-inference-optimizations.md).
