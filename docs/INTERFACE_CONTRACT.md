# Contrato de Interfaz Pública (`INTERFACE_CONTRACT.md`)

> Referencia normativa de las tres interfaces de **Qwen TTS Engine** (`qwen-tts-engine`): binario CLI (`qwen_tts`), servidor HTTP (`--serve`) y API Rust embebida (`qwen-engine`, `qwen-core`, `qwen-kernels`), además de variables de entorno y logs operativos. Las dos primeras son el contrato de uso, que las secciones 5 y 6 detallan y versionan; la API Rust es inestable y queda fuera del versionado.

> **Alcance**: Exclusivo para **Qwen3-TTS 0.6B Base**. Cualquier otro checkpoint se rechaza al cargar; una opción que el motor no define es un error de uso.

---

## 1. Interfaz CLI (`qwen_tts`)

### 1.1 Modos auxiliares y subcomando posicional

| Comando / Flag | Comportamiento | Código de salida |
|---|---|---:|
| `-h`, `--help` | Imprime la ayuda de uso por `stderr` y termina. | `0` |
| `--caps` | Inicializa el runtime con `-j`, imprime capacidades SIMD/hilos/BLAS a `stdout` y termina. | `0` |
| `--self-test` | Ejecuta la batería numérica de kernels hacia `stdout`. | `0` si pasa, `1` si falla |
| `--list-voices <directorio>` | Lista los `.qvoice` de `<directorio>` (o un archivo `.qvoice` puntual): por voz, archivo, idioma (`-` si no tiene) y tamaño. Un archivo que el lector rechaza (por ejemplo, una versión distinta de la 7) aparece con `no compatible: <mensaje>`. La voz `default` no se lista: no es un archivo. | `0` / `1` |

### 1.2 Flags de modelo, voz y muestreo

| Categoría | Flag(s) | Por defecto | Contrato y validación |
|---|---|---:|---|
| **Modelo y texto** | `-d, --model-dir <ruta>` | *(obligatorio con modelo)* | Directorio del modelo Qwen3-TTS `0.6B` Base. Rechaza cualquier checkpoint que no sea Base (`exit 1`, con el mensaje `Este motor solo carga Qwen3-TTS 0.6B Base: <detalle>`). |
| | `-t, --text <texto>` | `None` | Obligatorio salvo `--serve` y `--save-voice` sin texto. |
| | `-o, --output <ruta>` | `output.wav` | Ruta de salida WAV (24 kHz, PCM s16le mono). Lleva una rampa de entrada de 5 ms y otra de salida de 40 ms; el PCM es idéntico al de `--stdout` (`NUMERIC_CONTRACT.md` §4). |
| **Voz e idioma** | `-l, --language <nombre>` | el de la voz cargada o, si no tiene, `Spanish` (`2054`) | Acepta 10 idiomas *sin distinguir mayúsculas*: `english`, `german`, `spanish`, `chinese`, `japanese`, `french`, `korean`, `russian`, `italian`, `portuguese`. Una sola regla en todos los modos: el pedido (`-l`); si no hay, el idioma guardado en la voz (si es distinto de `0`; la voz `default` declara español); si tampoco, español. Desconocido → `exit 1`. El idioma es independiente de la voz: cualquier voz sintetiza en los diez; el diseño y las mediciones de calidad cubren español e inglés (ADR-010). |
| **Muestreo** | `-T, --temperature <f>` | `0.45` | Rango `[0.0, 2.0]`; `0.0` = voraz (siempre el código más probable). |
| | `-k, --top-k <n>` | `50` | Número de candidatos más probables entre los que se muestrea, en `[0, 3072]`. |
| | `-p, --top-p <f>` | `1.0` | Probabilidad acumulada máxima de esos candidatos, en `[0.0, 1.0]`. |
| | `-r, --rep-penalty <f>` | `1.05` | Penalización de repetición sobre tokens previos en `[0.5, 2.0]`. |
| | `--max-duration <segundos>` | `None` | Debe ser `> 0`; el tope es `max(1, floor(segundos · 12,5))` frames; sin el flag, `8192`; `≤ 0` → `exit 1`. |
| | `--seed <n>` | `4` (`< 0` reloj) | Entero `0..=u32::MAX` fija semilla; omitido usa `DEFAULT_SEED = 4`; negativo usa reloj del sistema; `> u32::MAX` → `exit 1`. |

**Cuantización**: no hay flags. El motor usa siempre el mismo perfil: Talker con el prefill en `BF16` y el decodificado paso a paso en `INT8`; Code Predictor con atención y `lm_head` en `INT8` y FFN en `Q4_0` (`[INT8+Q4_0-FFN]`).

### 1.3 Streaming, audio y post-procesado

| Flag(s) | Por defecto | Contrato y validación |
|---|---|---|
| `--stdout` | off | Emite PCM crudo s16le 24 kHz mono a `stdout`, también con marcado; implica `--silent`. |
| `--stream-chunk <n>` | `10` | Frames máximos por chunk (`clamp(2, 250)`). Rampa: `2` en el primer chunk y `min(n, 4 + 2 * (k / 8))` para `k = 0, 1, 2, ...` en los siguientes. |
| `--volume <f>` | `1.0` | Ganancia lineal en `[0.0, 10.0]` aplicada sobre las muestras PCM con *clamp* a `[-1.0, 1.0]`. |
| `--rate <f>` | `1.0` | Cambio de velocidad WSOLA en `[0.25, 4.0]` preservando el tono, también con `--stdout`. |

### 1.4 Voces, clonación y marcado `0.6B`

| Categoría | Flag(s) | Por defecto | Contrato y validación |
|---|---|---|---|
| **Clonación** | `--ref-audio <ruta>` | `None` | Lee la referencia antes de cargar el modelo y la convierte a mono de 24 kHz dentro del motor. Admite WAV de cualquier frecuencia, canales y profundidad, FLAC, MP3, Ogg Vorbis y M4A (AAC/ALAC); cualquier pista que no sea de audio, un formato no admitido (incluido Opus), un archivo vacío o corrupto y una frecuencia de muestreo de 0 Hz salen `1` antes de cargar el modelo con un mensaje que nombra los formatos admitidos, sin remitir a herramientas externas. Un archivo que termina antes de lo que declara su cabecera (por ejemplo, un WAV cortado) se acepta y se usa el audio que contiene. La referencia se usa entera, sin recorte. Se recomiendan al menos 5 s de habla continua y limpia; el motor acepta referencias más cortas, pero su timbre se aleja del de una referencia larga (ADR-007). |
| | `--save-voice <ruta>` | `None` | Guarda `.qvoice` v7; la voz se llama como el archivo (la extensión debe ser `.qvoice`; otra da `los archivos de voz deben ser .qvoice (se obtuvo <ruta>)`). Con idioma `-l` lo guarda; sin `-l` guarda «sin idioma». Sin `--text` ni `--serve`, crea el perfil y sale (`0`). Requiere `--ref-audio`. |
| | `--load-voice <ruta>` | voz `default` incorporada | Carga `.qvoice` v7; la voz se llama como el archivo (sin extensión). Otra extensión o una versión distinta de la 7 → `exit 1`. Sin este flag ni `--ref-audio`, se usa la voz `default`. |
| | Reglas de las opciones de voz (valen en todos los modos; la primera que falle da `exit 1`) | | 1) `--ref-audio` con `--load-voice`; 2) `--save-voice` sin `--ref-audio`. Una voz clonada se llama como el archivo de `--save-voice` (sin extensión) o, si no se guarda, como el archivo de `--ref-audio` (sin extensión). |
| **Marcado y estilo** | Marcado en `--text` | sin flag propio | Síntesis multitramo con pausas `[pause:<s>]`, `[break:<s>]`, `[0.5]` o `\|`, y muletillas como `[hmm]`. Sirve para la entrega completa y para `--stdout` (mismo PCM, `NUMERIC_CONTRACT.md` §4, invariante 5). Un texto solo de pausas, sin nada que hablar, es un error (`Composición: nada que sintetizar`) en las dos entregas. El texto se sintetiza con su punto final, con y sin marcado (también con `--no-compose`): si no termina en puntuación final, se le añade un `.` (`,`, `;` y `:` finales se sustituyen por `.`), y con marcado solo se cierra el último tramo hablado. |
| | `--compose-pause <s>` | `0.12` | Pausa entre tramos hablados seguidos del texto con marcado (no se aplica junto a las muletillas, que se funden). |
| | `--no-compose` | off | Desactiva la composición automática: el marcado de `--text` se lee como texto. |

### 1.5 Servidor HTTP y sistema

| Flag(s) | Por defecto | Contrato y validación |
|---|---|---|
| `--serve <puerto>` | `None` | Inicia el servidor HTTP en `<puerto>` (`> 0`). |
| `--host <ipv4>` | `127.0.0.1` | Dirección `Ipv4Addr` validada antes de cargar el modelo. Inválida → `exit 1`. |
| `--watch-stdin` | off | Vigila `stdin` en un hilo dedicado; al recibir EOF termina el proceso (`exit 0`). |
| `-j, --threads <n>` | `0` *(auto)* | Hilos de cómputo (`0` = `min(ncpus, 4)`). |
| `-S, --silent` | off | Suprime logs en `stderr`; no afecta el audio en `--stdout`. |

---

## 2. Interfaz HTTP (`--serve`)

### 2.1 Seguridad de red y límites

- **Enlace por defecto**: `127.0.0.1:<puerto>` (solo expone otra interfaz con `--host`).
- **Límite de cuerpo**: máximo `1 MiB` (`1_048_576` bytes) por petición HTTP. Si lo excede (o el `Content-Length` es inválido), la respuesta `400` llega aunque el cliente envíe el cuerpo entero: el servidor descarta lo que quede durante 2 s como máximo antes de cerrar, y mientras tanto la conexión siguiente espera (atiende una a la vez).
- **Formato de error**: `{"error":"<causa>"}` con `Content-Type: application/json`.
- **Una conexión a la vez**: el servidor atiende cada conexión en línea, con un único trabajador y sin cola.
- **Calentamiento al arrancar**: el servidor sintetiza y descarta 12 frames de «Hello.» antes de aceptar conexiones (~1 s), para que la primera petición no pague el arranque en frío. La memoria comprometida (*commit*) en reposo queda en el nivel de después de una petición; el audio de las peticiones no cambia. Log: `[HTTP] Calentamiento: <ms> ms`.

### 2.2 Endpoints y esquema JSON

| Método y Ruta | Entrada | Respuesta exitosa | Reglas específicas |
|---|---|---|---|
| `GET /v1/health` | — | `200` `{"status":"ok"}` | Comprobación de disponibilidad. |
| `GET /v1/voices` | — | `200` `{"voices":[{"name":"<nombre>","language":"<nombre o null>"}]}` | Devuelve la voz cargada. `"language"` es el idioma declarado por la voz (la voz `default` declara `"Spanish"`; `null` si una voz cargada no declara ninguno). |
| `POST /v1/tts` | JSON TTS | `200` `audio/wav` (24 kHz s16le mono) | WAV completo con rampas de 5 ms (entrada) y 40 ms (salida); mismo PCM que `/v1/tts/stream` y que la CLI. Usa `DEFAULT_CHUNK_FRAMES = 10`; `max_frames = 8192`. |
| `POST /v1/tts/stream` | JSON TTS | `200` `audio/pcm` (`Transfer-Encoding: chunked`) | Cabeceras: `X-Sample-Rate: 24000`, `X-Sample-Format: s16le`, `X-Channels: 1`. Admite `rate` en `[0.25, 4.0]`; `max_frames = 8192`. |

**Campos JSON aceptados en `POST`**:

| Campo | Tipo | Por defecto | Notas |
|---|---|---|---|
| `text` | `string` | *(obligatorio)* | No vacío ni solo espacios/escapes `\n`, `\t`, `\r`; `<= 8192` bytes. |
| `voice` | `string` | *(opcional)* | Si viene, debe coincidir (sin distinguir mayúsculas) con el nombre de la voz cargada; si no, `400` con `la voz '<x>' no está cargada (cargada: '<nombre>')`. |
| `language` | `string` | idioma de la voz cargada o, si no tiene, `Spanish` | Debe existir en `lookup_language`. Es el idioma efectivo: el pedido, el de la voz o español, la misma regla que la CLI. El log `idioma=` de las peticiones muestra el idioma efectivo. |
| `temperature` | `number` | `0.45` | Rango válido `[0.0, 2.0]`. |
| `top_k` | `integer` | `50` | Rango válido `[0, 3072]`. |
| `top_p` | `number` | `1.0` | Rango válido `[0.0, 1.0]`. |
| `rep_penalty` | `number` | `1.05` | Rango válido `[0.5, 2.0]`. |
| `seed` | `integer` | `4` (`< 0` reloj) | Entero `0..=u32::MAX` fija semilla; omitido usa `DEFAULT_SEED = 4`; negativo usa reloj; `> u32::MAX` devuelve `400`. |
| `volume` | `number` | `1.0` | Ganancia PCM lineal; rango válido `[0.0, 10.0]`. |
| `rate` | `number` | `1.0` | En ambas rutas: WSOLA que preserva el tono (`[0.25, 4.0]`). El motor lo compone además con la compensación guardada en la voz (ADR-008). |
| `chunk_frames` | `integer` | `10` | Solo en `/v1/tts/stream`; se acota con `clamp(2, 250)`. En `/v1/tts` es un campo desconocido (`400`). |

Un `null` cuenta como campo ausente. Cualquier otra clave da `400` con `campo desconocido '<clave>'`.

### 2.3 Validación HTTP `400` y valores acotados

Toda petición se valida en `ValidatedTtsRequest::parse` antes de sintetizar:

- Cuerpo JSON inválido, no objeto, `Content-Length` inválido o tamaño mayor que `1 MiB` → `400`.
- `text` ausente, vacío, solo espacios en blanco (o `\n`/`\t`/`\r` escapados) o `> 8192` bytes → `400`.
- `language` desconocido, o `voice` distinto de la voz cargada → `400`.
- Campo desconocido, o que la ruta no admite (`chunk_frames` en `/v1/tts`) → `400` con `campo desconocido '<clave>'`.
- `temperature` fuera de `[0.0, 2.0]`, `top_k` fuera de `[0, 3072]`, `top_p` fuera de `[0.0, 1.0]`, `rep_penalty` fuera de `[0.5, 2.0]`, `volume` fuera de `[0.0, 10.0]`, `rate` fuera de `[0.25, 4.0]` o `seed > u32::MAX` → `400`.
- `chunk_frames` en `/v1/tts/stream` se acota silenciosamente a `[2, 250]`.

### 2.4 Streaming *chunked*, cancelación y cierre

1. **Rampa de chunks (`/v1/tts/stream`)**: el decoder decodifica un primer chunk de `2` frames (`160 ms`); los siguientes (`k = 0, 1, 2, ...`) siguen `min(chunk_frames, 4 + 2 * (k / 8))`. Usa el mismo calendario también en `/v1/tts` y en la CLI.
   - **Silencio inicial**: los chunks cuyo audio es de la cadena de silencio inicial (los frames del arranque cuyo `code0` pertenece a `LEADING_SILENCE_CODES`) no envían nada, así que el tamaño del primer envío depende de cuántos frames se descarten. El primer chunk que sale de la cadena envía solo su audio posterior a ella.
   - **Rampa de salida de 40 ms**: el servidor solo retiene el audio que aún puede caer en los últimos 40 ms. Con el estirado activo (ritmo efectivo ≠ 1, como con la voz incorporada), el estirado comunica cuánto audio aún entregará como mínimo y se retiene poco o nada de lo recibido; sin estirado se retienen los últimos 40 ms, que salen con el envío siguiente o al cerrar. En ambos casos no se envía nada hasta reunir 80 ms.
2. **Señal de cierre vs fallo**: el terminador `0\r\n\r\n` solo se envía si la generación termina sin error y con `samples > 0`. Si falla o se corta la conexión, el servidor cierra el socket **sin** enviar `0\r\n\r\n` para que el cliente detecte transferencia truncada.
3. **Cancelación por socket**: el motor sondea desconexión del cliente antes de cada frame. El cliente **no** debe ejecutar `shutdown(SHUT_WR)` tras enviar la petición HTTP, o se interpretará como desconexión.

---

## 3. API Rust embebida (`qwen-engine`, `qwen-core`, `qwen-kernels`)

> **Inestable**: los crates no se publican y esta API puede cambiar en cualquier versión. Queda fuera del versionado de la sección 6.

La biblioteca comparte `ComputeRuntime`, `Model06B` y `Voice` entre hilos (todos inmutables durante la síntesis) mientras cada síntesis usa un `SessionScratch` mutable exclusivo. Una única entrada pública sintetiza: `Synthesizer::synthesize(scratch, &req, &abort, &script, delivery)`.

Los tipos de la petición viven en `qwen-core` (`Script`, `SamplingParams`, `plan_script`, `resolve_sampling`, `effective_language`) y los del motor en `qwen-engine` (`Voice`, `SynthesisRequest`, `Synthesizer`, `Delivery`, `AudioSink`, `EdgeRampSink`).

### 3.1 Inicialización de `ComputeRuntime` y carga de `Model06B`

```rust
use std::path::Path;
use qwen_engine::Model06B;
use qwen_kernels::ComputeRuntime;

let runtime = ComputeRuntime::new(Some(4)); // `None` -> min(ncpus, 4)
// Último argumento: `silent` (`true` suprime las trazas de carga por `stderr`).
let model = Model06B::load(Path::new("models/qwen3-tts-0.6b-base"), &runtime, false)?;
```

- `Model06B::load` valida `config.json` para `0.6B`, abre `safetensors` vía `MmapStore` y cuantiza las matrices con el perfil único en paralelo con el pool de `-j` hilos (Talker con el prefill en `BF16` y el decodificado paso a paso en `INT8`; Code Predictor `INT8` y `Q4_0`). El encoder del locutor es obligatorio: si falta, es un error de carga.

### 3.2 `Voice` y `SessionScratch`

`Voice` es la única representación de una voz: `name`, `language_id: Option<i32>` (idioma declarado; `None` si no declara ninguno), `xvector: Vec<f32>` y `compensation_rate: f32` (ritmo de compensación al sintetizar; 0,75 en la voz incorporada y en las clonadas).

- **Voz `default` incorporada**, que declara español (`2054`):
  ```rust
  use qwen_engine::{SessionScratch, Voice};

  let voice = Voice::builtin_default(); // nombre: "default"
  let mut scratch = SessionScratch::new(); // reutilizable entre síntesis secuenciales
  ```
- **Voz desde un `.qvoice` v7** (no toca el modelo): `Voice::load(path, silent)` o `Voice::from_qvoice(QVoiceFile, name)`. `load` llama a la voz como el archivo (sin extensión); `from_qvoice` usa el nombre dado.
- **Voz clonada desde un archivo de audio o muestras en memoria**: `clone_voice(&runtime, &model, ref_wav, &CloneOptions { language_id, silent })` lee la referencia en cualquier formato de audio admitido (WAV, FLAC, MP3, Ogg Vorbis, M4A) y la convierte a mono de 24 kHz con `load_reference_audio` (decodificación, mezcla a mono con protección frente a la contrafase y remuestreo síncrono de 1024 puntos en flotante; ADR-009), y delega en `clone_voice_from_samples(&runtime, &model, samples_24khz, &opts)`, devolviendo el `QVoiceFile` listo para guardarse; la voz se construye con `Voice::from_qvoice`. El x-vector se extrae del espectrograma mel de la referencia tal cual —sin recorte, eliminación de componente continua ni limpieza de la señal—, comprimido a 1,5× en el dominio mel con la media generalizada p=0,95 ponderada por área sobre spans de 1,5 frames antes del ECAPA-TDNN (ADR-008). El motor **no** incluye supresión de ruido ambiental (*denoising*): si la grabación proviene de un entorno ruidoso, su timbre lo reflejará. `Voice` no guarda archivos: `QVoiceFile` (`qwen-core`) es quien lee y escribe `.qvoice`.

### 3.3 Síntesis: `Synthesizer`, `Script` y `Delivery`

```rust
use std::path::Path;
use qwen_core::Script;
use qwen_engine::{
    write_wav, AbortHandle, Delivery, EdgeRampSink, SynthesisRequest, Synthesizer,
};

let synth = Synthesizer { runtime: &runtime, model: &model, voice: &voice };
let abort = AbortHandle::new();
let req = SynthesisRequest { language_id: 2050 /* English */, ..Default::default() };

// A) Entrega completa a Vec<f32> (24 kHz mono)
let out = synth.synthesize(
    &mut scratch, &req, &abort, &Script::Plain("Hello from Rust!".into()), Delivery::Buffer,
)?;
write_wav(Path::new("buffer.wav"), &out.samples.unwrap())?;

// B) Streaming progresivo hacia cualquier AudioSink + Send; aquí, PCM s16le hacia un
// destino propio `mi_destino` que implementa `PcmWrite`
let mut sink = EdgeRampSink::new(mi_destino);
synth.synthesize(
    &mut scratch, &req, &abort, &Script::Plain("Streaming audio!".into()),
    Delivery::Stream(&mut sink),
)?;
```

- **`Script`**: `Plain(String)` (texto sin marcado) o `Spans(Vec<SpanSpec>)` (tramos hablados y pausas). `qwen_core::plan_script(text, MarkupMode::{Auto, Literal})` es el único sitio que divide el texto en tramos y que fija su punto final. Quien construye un `Script` directamente (por ejemplo `Script::Plain("Hello from Rust!")`) no recibe el punto y sintetiza el texto tal cual.
- **`Delivery`**: `Buffer` devuelve todo el audio en `SynthesisOutput::samples`; `Stream(&mut sink)` entrega chunks al destino. Ambas entregas aplican el mismo estirado incremental dentro del productor común (ritmo efectivo: petición × compensación de la voz × tramo) y dan el mismo PCM, también con ritmo distinto de la unidad (`NUMERIC_CONTRACT.md` §4, invariante 5; ADR-008).
- **`SynthesisRequest`**: `language_id` (ya resuelto con `effective_language(pedido, voz)`: pedido, voz o español), `sampling: SamplingParams` (`temperature`, `top_k`, `top_p`, `rep_penalty`, `seed`), `max_frames`, `chunk_frames`, `volume`, `rate`, `compose_pause_s` y `silent: bool`. Los valores por defecto (0,45 / 50 / 1,0 / 1,05 / 4, 8192 frames, chunks de 10) están en un solo sitio.
- **Destinos de audio**: el trait `AudioSink` (`write_samples(&mut self, &[f32])`, `write_samples_ahead(&mut self, &[f32], usize)` y `finish(&mut self)`) es el único destino del camino; `write_samples_ahead` añade una cota inferior de las muestras que aún llegarán, y por defecto delega en `write_samples`. `MemorySink` acumula `f32`; `EdgeRampSink<W: PcmWrite>` aplica las rampas de borde (5 ms de entrada, 40 ms de salida, reteniendo solo lo que la cota de cola no descarta del final) y convierte a PCM `s16le`, y no aplica ganancia (la aplica `synthesize` antes de la etapa de estirado del productor común). `PcmWrite` (`write_pcm` y `finish`) tiene escritores incluidos —`StdoutWriter` y `Vec<u8>`— o uno propio.

### 3.4 Cancelación cooperativa (`AbortHandle`) y marcado

- **Cancelación manual o por sondeo**:
  ```rust
  use qwen_engine::{AbortHandle, EngineError};

  let abort = AbortHandle::new(); // o AbortHandle::with_poll(|| false)

  // Desde otro hilo:
  abort.cancel();
  // `synthesize` retorna `Err(EngineError::Aborted)`.
  ```
- **Marcado y multitramo**: `plan_script(text, mode)` devuelve el `Script`, con el punto final ya fijado (un `Script` construido a mano no lo recibe), y `resolve_sampling(base, seed, temperature)` aplica lo que pidió el usuario y, si no pidió nada, el valor por defecto. `Synthesizer::synthesize` compone los tramos con `compose_pause_s` entre ellos. Una composición sin nada que hablar (solo pausas) es un error.

---

## 4. Variables de entorno, ciclo de vida y logs operativos

### 4.1 Variables de entorno soportadas

| Variable | Ámbito | Por defecto | Efecto |
|---|---|---|---|
| `OPENBLAS_NUM_THREADS` (o `GOTO_NUM_THREADS`, `OMP_NUM_THREADS`) | OpenBLAS / Windows | `-j` *(lo fija el binario en Windows)* | El motor fija los hilos con `-j` e ignora estas variables. En Windows escribe `OPENBLAS_NUM_THREADS` al `-j` efectivo antes de que OpenBLAS se inicialice. En Linux, OpenBLAS las lee antes de `main`; si alguna está por debajo de `-j`, limita los hilos de BLAS (es la inicialización de OpenBLAS, no un ajuste del motor). |
| `OPENBLAS_LIB_DIR` | Compilación (`qwen-kernels`) | *(obligatoria en Linux y Windows)* | Directorio del `libopenblas.a` propio, que el motor enlaza estático (`scripts/build-openblas.sh` lo compila). Es obligatoria, sin valor por defecto, y debe contener `libopenblas.a`; si falta, la compilación falla con un mensaje que explica cómo compilarlo. En la documentación: `C:/openblas/lib` en Windows (`x86_64-pc-windows-gnu`) y `$HOME/openblas/lib` en Linux. En macOS no se usa (Accelerate). |
| `QWEN_KERNELS` | Runtime | `auto` | `auto`: los kernels más rápidos que soporte la CPU (AVX2 + FMA en x86-64; en aarch64, NEON en todos los kernels, con `SDOT` en Q4_0 e INT8 si la CPU tiene `dotprod`; `--caps` muestra la ruta en la línea `kernels:`). `scalar`: fuerza la ruta escalar, como referencia para comparar kernels en la misma máquina; `--caps` lo indica con `kernels: scalar (forzado por QWEN_KERNELS=scalar)`. Un valor no válido es un error al arrancar (`exit 1`). Cambiar de ruta cambia el redondeo y, por tanto, el audio. |

### 4.2 Afinidad SMT en Windows y gestión de OpenBLAS

- **Afinidad Win32 (`affinity.rs`)**: al arrancar en Windows con 1 grupo de procesadores, `qwen_tts` fija `SetProcessAffinityMask` a **1 hilo lógico por núcleo físico** dentro de la afinidad heredada, para evitar contención SMT del planificador, y cuenta como núcleos solo los físicos que esa afinidad permite (son los que recibe la regla de espera de los pools). El mensaje `Afinidad: …` no sale con `-S`. Fuera de Windows no se fija afinidad y el motor cuenta los hilos lógicos como núcleos. En ARM64 coinciden con los físicos (sin SMT). En Linux x86_64 con SMT, la espera de los pools solo cambia cuando `-j` es mayor o igual que los núcleos físicos y menor que los hilos lógicos, lo que no ocurre con el `-j` por defecto (4) en un equipo de más de 4 núcleos físicos, el requisito de Linux x86_64 para tiempo real.
- **OpenBLAS propio**: en Windows con `x86_64-pc-windows-gnu`, el OpenBLAS propio (0.3.34, sin OpenMP) está enlazado estático y se inicializa antes de `main`, reservando 128 MiB de memoria comprometida (*commit*) por hilo. El binario fija `OPENBLAS_NUM_THREADS` al `-j` efectivo antes de esa inicialización (`.CRT$XCT`); no hace falta definir nada. Cada `set_threads` hace una sola llamada, global al proceso, a `openblas_set_num_threads` y nunca pasa de los hilos iniciales (OpenBLAS 0.3.34 se cuelga si se le piden más).

### 4.3 Líneas de log de referencia

Formato actual de las líneas de diagnóstico que el motor escribe en `stderr`. Son texto para personas y no forman parte del contrato: pueden cambiar, y los scripts y las pruebas del repositorio que las leen se actualizan con ellas.

- **Carga del Talker** (`model.rs`):
  `  Talker: 28 capas cargadas, caché KV de <N> slots [INT8]`
- **Carga de Code Predictor** (`model.rs`):
  `  Code Predictor: 5 capas cargadas, q_dim=2048 kv_dim=1024 [INT8+Q4_0-FFN]`
- **Voz cargada** (`modes/voice_cmd.rs`, salvo con `-S`): `Voz: <nombre>` (`default`, el nombre del archivo `.qvoice` o el del WAV clonado).
- **Semilla resuelta** (`request.rs`):
  `semilla: <u32>` *(o `semilla: <u32> (automática/temporal)`)*
- **Generación en pipeline** (`pipeline.rs`):
  `  Frames de silencio inicial descartados: <K>` (solo sin `-S`; los frames de la cadena de silencio inicial cuyo audio no se entregó, también cuando valen 0; no sale si la síntesis se cancela o falla) y
  `  Generados <N> frames (<S>s de audio)` (`N` son los frames generados y `S` los segundos de audio que entrega el decodificador, antes del estirado; no incluye el audio descartado) seguida de `  Paso del Talker: <ms> ms (<ms/f> ms/f), Code Predictor: <ms> ms (<ms/f> ms/f)` (no sale si no se generó ningún frame) y `  Speech decoder: <ms> ms en total (<ms> ms de vaciado tras generar)`; al final, `Audio: <D>s entregados en <T>s (RTF <R>)` (`D` son los segundos del audio entregado tras el estirado, `T` el tiempo de la síntesis y `R = T / D`, la misma definición de RTF que el servidor y el baseline) y `  TTFA: <ms> ms (primera entrega tras el estirado)`
- **Final de la síntesis** (`pipeline.rs`, solo sin `-S`): `  EOS en el frame <N>` (el frame del primer `CODEC_EOS`; no sale si la síntesis llega al tope sin EOS) y `  Frames retenidos tras el EOS: <M>` (los frames que el Talker generó tras él: 2, o 1 si el tope lo cortó; no sale si la síntesis se cancela).
- **Servidor HTTP al arrancar** (`http.rs`): `[HTTP] Calentamiento: <ms> ms` (o `[HTTP] Calentamiento fallido (sin efecto en las peticiones): <causa>`).
- **Servidor HTTP al recibir una petición** (`http.rs`):
  `[HTTP] TTS: "<texto>" (voz=<nombre>, idioma=<id>, semilla=<n>)`
  `[HTTP] TTS stream: "<texto>" (voz=<nombre>, idioma=<id>, semilla=<n>)`
- **Servidor HTTP en petición exitosa** (`http.rs`):
  ```text
  [HTTP] Enviados <bytes> bytes de WAV (<dur>s de audio) en <sec>s (RTF <rtf>)
  [HTTP] Transmitidas <samples> muestras (<dur>s de audio) en <sec>s (RTF <rtf>)
  [HTTP] Desglose: prefill <ms> ms, Talker <ms> ms (<ms/f> ms/f), CP <ms> ms (<ms/f> ms/f), decoder <ms> ms, drenaje <ms> ms, <N> frames en <M> chunks, cola máxima <K> frames
  ```
- **Cancelación HTTP** (`http.rs`):
  `[HTTP] TTS cancelado: el cliente se desconectó tras <sec> s`
  `[HTTP] TTS stream cancelado: el cliente se desconectó tras <sec> s`

---

## 5. Garantías para clientes de proceso y HTTP

Lo que un programa que usa el motor como proceso o por HTTP puede asumir. Cada garantía de esta sección, salvo las obligaciones del cliente, la comprueba una prueba de integración que lanza el binario (`crates/qwen-app/tests/contract_tests.rs`). El texto de los mensajes (`error`, `stderr`, `stdout`, logs) no forma parte del contrato.

- **Proceso**:
  - Código de salida `0` en éxito y `1` en error de uso, validación o carga.
  - `--self-test` sale `0` si no hay fallos y `1` si los hay; `--caps` sale `0`; un flag desconocido sale distinto de `0`.
  - El clonado (`-d <modelo> --ref-audio <audio> --save-voice <archivo>`, sin `--text`) sale `0` y deja un `.qvoice` v7 de 4116 bytes (compensación 0,75), sin idioma si no se pasó `-l` (ADR-008).
  - Una combinación no válida de opciones de voz sale `1` antes de cargar el modelo. Una referencia de clonado con una pista que no sea de audio, un formato no admitido, vacía, corrupta o con una frecuencia de muestreo de 0 Hz sale `1` antes de cargar el modelo; cualquier formato de audio admitido se convierte dentro del motor sin conversión previa del cliente, y una referencia que termina antes de lo que declara su cabecera se clona con el audio que contiene.
  - `--serve` no termina por sí solo y escucha en `--host` (por defecto `127.0.0.1`).
- **`--watch-stdin`**: al cerrarse la entrada estándar, el proceso termina con `0` y abandona el trabajo en curso. En el clonado, si la entrada se cierra antes de terminar, no queda un `.qvoice` válido. El código de salida no distingue un abandono de un éxito: el cliente confirma el resultado por el archivo.
- **Estados HTTP**:
  - `200` con éxito.
  - `400` ante cualquier petición inválida: JSON inválido, cuerpo de más de 1 MiB, `Content-Length` inválido, campo desconocido o no admitido en esa ruta, texto vacío o de más de 8192 bytes, idioma desconocido, `voice` distinta de la voz de arranque o valor fuera de rango.
  - `404` ante una ruta o un método desconocidos.
  - `500` ante un fallo interno antes de enviar la cabecera de éxito.
  - No emite otros estados.
- **Cuerpo de error**: un objeto JSON con la clave `error` (cadena), con `Content-Type: application/json`, enviado entero antes de cerrar la conexión aunque el cliente siga enviando el cuerpo de la petición. El valor de `error` es texto para personas y puede cambiar.
- **`POST /v1/tts/stream`**: `200` con `Transfer-Encoding: chunked`, `Content-Type: audio/pcm`, `X-Sample-Rate: 24000`, `X-Sample-Format: s16le` y `X-Channels: 1`. Cada fragmento lleva un número par de bytes. El éxito se señala con el fragmento final de tamaño cero; si la generación falla o se corta tras la cabecera, el servidor cierra la conexión sin ese fragmento.
- **`POST /v1/tts`**: `200` con un WAV (`audio/wav`, 24 kHz, s16le, mono) cuyo PCM es el mismo que el de `/v1/tts/stream` para la misma petición.
- **Salud y voces**: `GET /v1/health` responde `200` y `{"status":"ok"}`. `GET /v1/voices` responde `{"voices":[{"name","language"}]}` con la voz de arranque, y `language` es `null` si la voz no declara idioma. La voz de arranque es la que carga el servidor al arrancar (`--load-voice <archivo>` o, sin esa opción, la voz `default` incorporada) y es la única que atiende. `voice` es opcional en la petición y, si viene, debe coincidir (sin distinguir mayúsculas) con su nombre.
- **Idioma**: los diez nombres de la tabla de `-l` (`English`, `German`, `Spanish`, `Chinese`, `Japanese`, `French`, `Korean`, `Russian`, `Italian`, `Portuguese`), sin distinguir mayúsculas. Regla única: el pedido; si no hay, el de la voz; si tampoco, español.
- **Atención**: una conexión a la vez, sin cola; la segunda espera. Un cliente que se desconecta cancela la generación antes del siguiente fotograma y el servidor sigue atendiendo.
- **Petición**: la lista de campos de cada ruta es cerrada. Mismos texto, voz, parámetros y semilla dan el mismo audio en la misma máquina, con la misma ruta de kernels y el mismo `-j`: el número de hilos fija el orden de reducción de BLAS, así que otro `-j` da otro audio, también determinista.
- **Entorno**: los hilos salen de `-j`. `QWEN_KERNELS` admite `auto` y `scalar`; cualquier otro valor sale con `1`.
- **Obligaciones del cliente** (sin prueba, porque dependen de él):
  - No cerrar solo la mitad de escritura del socket tras enviar la petición: el servidor lo interpreta como una desconexión.
  - En Linux y macOS, no definir las variables de hilos de OpenBLAS (`OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS`, `OMP_NUM_THREADS`): OpenBLAS las lee antes de `main` y pueden limitar sus hilos. En Windows el motor las ignora.

---

## 6. Versionado

Las versiones siguen el [versionado semántico](https://semver.org/lang/es/) sobre el contrato de uso: la sección 5, los flags de la sección 1, las rutas y los campos de la sección 2 y el formato `.qvoice` (`SPEC_06B.md` §3.1).

- Un cambio incompatible en cualquiera de ellos sube la versión **mayor**.
- Una garantía nueva y compatible sube la versión **menor**.
- Un cambio del audio para la misma petición (mismo texto, voz, semilla y temperatura) sube la versión **menor**: la tabla «Audio de referencia (x86-64)» de `NUMERIC_CONTRACT.md` se regenera.
- Una corrección sube el **parche**.

Quedan fuera del versionado y pueden cambiar en cualquier versión: la API Rust (sección 3) y el texto de los mensajes y de los logs (sección 4.3).
