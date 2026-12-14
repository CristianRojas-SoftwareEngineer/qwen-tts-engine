# Qwen TTS Engine (`qwen-tts-engine`)

Clona una voz desde 5 s de habla y hazla hablar en diez idiomas, en tiempo real y en tu propio equipo: solo CPU, sin GPU, sin nube y sin coste. Motor de inferencia en Rust estable para Qwen3-TTS 0.6B.

[![CircleCI](https://dl.circleci.com/status-badge/img/gh/CristianRojas-SoftwareEngineer/qwen-tts-engine/tree/main.svg?style=shield)](https://dl.circleci.com/status-badge/redirect/gh/CristianRojas-SoftwareEngineer/qwen-tts-engine/tree/main)
[![License: MPL-2.0](https://img.shields.io/badge/License-MPL--2.0-blue.svg)](LICENSE)
![Rust: Stable](https://img.shields.io/badge/Rust-stable-orange.svg)
![Model: Qwen3--TTS 0.6B](https://img.shields.io/badge/Model-Qwen3--TTS%200.6B-informational.svg)

**Qwen TTS Engine** pone al alcance de un portátil corriente, sin GPU ni servicios de pago, la clonación de voz, la síntesis en otros idiomas y la generación de audio más rápida que su duración. Se distribuye como binario nativo para Windows, Linux y macOS y se integra por CLI (`qwen_tts`), servidor HTTP (`--serve`) o como crate de Rust (`qwen-engine`).

---

## Tabla de contenidos

- [Alcance y capacidades](#alcance-y-capacidades)
- [Descargas](#descargas)
- [Requisitos de entorno](#requisitos-de-entorno)
- [Descarga de modelos](#descarga-de-modelos)
- [Uso rápido](#uso-rápido)
- [Verificación rápida](#verificación-rápida)
- [Documentación y arquitectura](#documentación-y-arquitectura)
- [Contribución y atribuciones](#contribución-y-atribuciones)
- [Licencia](#licencia)

---

## Alcance y capacidades

- **Clonación zero-shot y síntesis cross-lingual**: desde 5 s de habla continua, sin transcripción ni entrenamiento, obtienes una voz que habla cualquiera de los diez idiomas del contrato (`english`, `german`, `spanish`, `chinese`, `japanese`, `french`, `korean`, `russian`, `italian`, `portuguese`). El timbre lo fija la voz (x-vector `ECAPA-TDNN`, guardado como perfil `.qvoice` v7 de 4116 bytes) y el idioma se elige en cada síntesis; el motor trae incorporada la voz `default`. El diseño y las mediciones de calidad cubren español e inglés; los otros ocho funcionan y están comprobados a la escucha, sin calidad medida ([ADR-010](docs/adr/010-acotacion-de-idiomas.md)). Escúchala en [Una voz, diez idiomas](#una-voz-diez-idiomas).
- **Tiempo real en CPU, en local y sin GPU**: cuantización fija (`Q4_0` + `INT8`), despacho en runtime de kernels `AVX2 + FMA` en x86-64 y NEON en ARM64 (con `SDOT` si la CPU tiene `dotprod`) y *streaming* progresivo; sin conexión una vez descargado el modelo. Además: marcado en línea (pausas y muletillas como `[hmm]`). Ver los [requisitos para sintetizar en tiempo real](#requisitos-para-sintetizar-en-tiempo-real).
- **Binario nativo y tres interfaces de integración** (Windows x86-64, Linux x86-64 y ARM64, macOS ARM64):
  - **CLI (`qwen_tts`)**: síntesis directa a WAV, PCM crudo por `stdout` y creación de voces.
  - **Servidor HTTP (`--serve`)**: rutas `/v1/tts` y `/v1/tts/stream`, una síntesis a la vez.
  - **Biblioteca Rust (`qwen-engine`)**: API segura (`#![forbid(unsafe_code)]`) para incrustar el motor compartiendo `&Model06B` (`Send + Sync`) entre hilos.

### Una voz, diez idiomas

La voz `default`, clonada de una grabación en español, diciendo la misma frase en los diez idiomas del contrato. Cada audio es la salida del motor sin edición (`qwen_tts -d models/qwen3-tts-0.6b-base -j 4 --seed 4 -l <idioma> --text "<texto>"`), convertida a MP3 de 160 kb/s:

| Idioma (`-l`) | Texto | Audio |
|---|---|---|
| Español (`spanish`) | Hola, mi nombre es Cristián, y esta es una prueba de síntesis en español. | [▶ spanish.mp3](assets/demo/spanish.mp3?raw=true) |
| Inglés (`english`) | Hello, my name is Cristián, and this is a synthesis test in English. | [▶ english.mp3](assets/demo/english.mp3?raw=true) |
| Alemán (`german`) | Hallo, mein Name ist Cristián, und dies ist ein Synthesetest auf Deutsch. | [▶ german.mp3](assets/demo/german.mp3?raw=true) |
| Chino (`chinese`) | 你好，我叫 Cristián，这是我用中文进行的合成测试。 | [▶ chinese.mp3](assets/demo/chinese.mp3?raw=true) |
| Japonés (`japanese`) | こんにちは、私の名前はクリスチャンです。これは日本語での合成テストです。 | [▶ japanese.mp3](assets/demo/japanese.mp3?raw=true) |
| Francés (`french`) | Bonjour, je m'appelle Cristián, et ceci est un test de synthèse en français. | [▶ french.mp3](assets/demo/french.mp3?raw=true) |
| Coreano (`korean`) | 안녕하세요, 제 이름은 Cristián입니다. 이것은 한국어 합성 테스트입니다. | [▶ korean.mp3](assets/demo/korean.mp3?raw=true) |
| Ruso (`russian`) | Здравствуйте, меня зовут Кристиан, и это тест синтеза на русском языке. | [▶ russian.mp3](assets/demo/russian.mp3?raw=true) |
| Italiano (`italian`) | Ciao, mi chiamo Cristián, e questo è un test di sintesi in italiano. | [▶ italian.mp3](assets/demo/italian.mp3?raw=true) |
| Portugués (`portuguese`) | Olá, meu nome é Cristián, e este é um teste de síntese em português. | [▶ portuguese.mp3](assets/demo/portuguese.mp3?raw=true) |

> **Modelo soportado (`Qwen3-TTS 0.6B Base`)**: este motor ejecuta exclusivamente el checkpoint **Qwen3-TTS `0.6B` Base**; cualquier otro se rechaza al cargar. Al cargar un modelo, `config.json` valida automáticamente esta geometría (`HIDDEN_SIZE=1024`, `28` capas Talker, `5` capas Code Predictor).

---

## Descargas

Las releases están en [GitHub Releases](https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/releases). Cada una trae un paquete por sistema, las fuentes y `SHA256SUMS`:

| Sistema | Paquete |
|---|---|
| Windows x86_64 | `qwen-tts-engine-v<versión>-x86_64-pc-windows-gnu.zip` |
| Linux x86_64 | `qwen-tts-engine-v<versión>-x86_64-unknown-linux-gnu.tar.gz` |
| Linux ARM64 | `qwen-tts-engine-v<versión>-aarch64-unknown-linux-gnu.tar.gz` |
| macOS ARM64 | `qwen-tts-engine-v<versión>-aarch64-apple-darwin.tar.gz` |

Cada paquete contiene el binario `qwen_tts` (`qwen_tts.exe` en Windows), `LICENSE`, `NOTICE` y `THIRD-PARTY-LICENSES.md`.

- **Requisitos de los binarios**: Linux con glibc 2.28 o posterior, macOS 26.0 o posterior y Windows x86_64. En x86_64 la ruta rápida necesita AVX2 y FMA; sin ellos el motor usa la ruta escalar, sin tiempo real (ver [Requisitos de entorno](#requisitos-de-entorno)).
- **Verificación**: descarga todos los archivos en una misma carpeta y ejecuta `sha256sum -c SHA256SUMS`.
- **Modelo**: los pesos no van en el paquete; se descargan aparte como indica [Descarga de modelos](#descarga-de-modelos).
- **Versionado**: las versiones siguen el [versionado semántico](https://semver.org/lang/es/) sobre el contrato de uso; ver la sección «Versionado» de [`docs/INTERFACE_CONTRACT.md`](docs/INTERFACE_CONTRACT.md). Lo que cambia en cada versión está en [`CHANGELOG.md`](CHANGELOG.md).

---

## Requisitos de entorno

### Requisitos para sintetizar en tiempo real

«Tiempo real» significa que el motor genera el audio más rápido de lo que dura: un RTF menor que 1 en todas las frases del corpus de evaluación (ver [Rendimiento medido](#rendimiento-medido)), así que el *streaming* no se corta una vez que el cliente ha acumulado un búfer inicial. El requisito se fija con una carga de fondo moderada: un hilo copiando 256 MiB en bucle, que compite por el ancho de banda de memoria como el uso normal del equipo. Todas las cifras de esta sección salen de [`docs/BASELINE.md`](docs/BASELINE.md): §10 para el equipo de referencia y §11 para las máquinas de la CI.

| Plataforma | CPU | Núcleos físicos | RAM | Disco | Verificación |
|---|---|---|---|---|---|
| **Windows x86_64** (`x86_64-pc-windows-gnu`) | x86_64 con **AVX2 y FMA** (Intel Core de 4.ª generación / Haswell o posterior; AMD Ryzen / Zen o posterior) | **8** (6, al límite) | 8 GB, doble canal | ~2,5 GB (el modelo) | Equipo de referencia con 8, 6 y 4 núcleos, sin carga y con carga |
| **Linux x86_64** (`x86_64-unknown-linux-gnu`) | Igual que Windows | Más de 4 (8 sin verificar) | 8 GB, doble canal | ~2,5 GB | Máquina virtual de 4 vCPU, sin carga y con carga |
| **macOS ARM64** (`aarch64-apple-darwin`) | Apple Silicon (M1 o posterior) | 6 con un Apple M4 Pro (otros chips sin verificar) | 8 GB | ~2,5 GB | Máquina virtual de 6 núcleos (Apple M4 Pro), sin carga y con carga |
| **Linux ARM64** (`aarch64-unknown-linux-gnu`) | ARMv8.2 o posterior con NEON y `dotprod` (Neoverse N1/V1, Cortex-A76 o posterior); también corre en ARMv8.0, más lento | Más de 4 (8 sin verificar) | 8 GB | ~2,5 GB | Máquina virtual de 4 vCPU (Neoverse N1), sin carga y con carga |

El requisito de núcleos está verificado en el equipo de referencia (Windows) y en la máquina de 6 núcleos con Apple M4 Pro. En Linux la CI del proyecto solo dispone de máquinas de 4 vCPU, que no llegan a tiempo real ni sin carga; con 8 núcleos se espera el mismo comportamiento que en Windows, porque comparten kernels, pero no está medido.

### Rendimiento medido

Las cifras de esta sección son **RTF** (*real-time factor*, factor de tiempo real): el tiempo que tarda el motor en sintetizar un texto dividido entre la duración del audio que entrega. Un RTF de 0,5 significa que 10 s de audio se generan en 5 s; por debajo de 1 hay tiempo real, y cuanto menor, mejor. El tiempo no incluye la carga del modelo, que ocurre una sola vez al arrancar.

Cada configuración se mide con el corpus de evaluación (seis frases: corta, intermedia y larga, en español y en inglés), repitiendo cada frase varias veces y tomando la mediana de cada una. La celda muestra la mayor de esas medianas, es decir, el RTF de la frase más exigente, que en estas mediciones casi siempre es la corta en español. ✅ indica que las seis frases van en tiempo real y ❌ que al menos una no.

**Equipo de referencia**: Windows x86_64 con un AMD Ryzen 7 5825U de 8 núcleos. Las filas de 6 y 4 núcleos son el mismo equipo limitado por afinidad. Cada frase se pide 5 veces al servidor ya arrancado (`--serve`), como WAV completo (`POST /v1/tts`) y en *streaming* (`POST /v1/tts/stream`). El tiempo lo mide el cliente HTTP, desde que envía la petición hasta que recibe la última muestra. Las columnas de carga corresponden a 1 o 2 hilos que copian 256 MiB en bucle mientras se mide:

| Núcleos (`-j`) | RTF sin carga | RTF con 1 hilo de carga | RTF con 2 hilos de carga |
|---|---|---|---|
| 8 (`-j 4`, por defecto) | 0,634 ✅ | 0,891 ✅ | 1,232 ❌ |
| 6 (`-j 4`) | 0,683 ✅ | 0,985 ✅ (al límite) | 1,363 ❌ |
| 4 (`-j 4`) | 0,843 ✅ | 1,241 ❌ | 1,720 ❌ |
| 4 (`-j 2`) | 0,879 ✅ | 1,403 ❌ | 1,869 ❌ |

**Máquinas virtuales de CircleCI**: cada frase se sintetiza 3 veces con la CLI (`qwen_tts -o`), sin carga y con 1 hilo de carga. Aquí el tiempo lo mide el propio motor, desde que empieza la síntesis hasta que termina de entregar el audio (la línea `Audio:` del log). Cada fila dice si esa máquina concreta va en tiempo real. Estas cifras no son comparables con las del equipo de referencia, porque cambian la máquina y el punto de medida:

| Máquina | Núcleos | RTF sin carga | RTF con 1 hilo de carga |
|---|---|---|---|
| macOS ARM64, Apple M4 Pro | 6 | 0,24 ✅ | 0,26 ✅ |
| Linux x86_64, Xeon | 4 vCPU | 1,18 ❌ | 1,38 ❌ |
| Linux ARM64, Neoverse N1 | 4 vCPU | 1,41 ❌ | 1,65 ❌ |
| Windows x86_64 | 4 | 1,52 ❌ | 2,11 ❌ |

Las máquinas virtuales son compartidas y varían mucho entre ejecuciones; el requisito de Windows lo fija el equipo de referencia.

Notas sobre estas cifras:
- **Búfer inicial.** En tiempo real, el cliente de *streaming* puede reproducir sin cortes tras esperar como mucho unos 0,8 s sin carga con 8 o 6 núcleos (unos 1,2 s con 4); un cliente que reproduce cada envío nada más llegar nota cortes en cuanto el equipo va justo.
- **Núcleos físicos, no hilos.** En Windows el motor se fija a un hilo lógico por núcleo físico dentro de su afinidad. Con menos núcleos, el decoder y OpenBLAS compiten con el productor por las mismas CPU. Fuera de Windows no se fija afinidad y el motor cuenta los hilos lógicos: en Linux x86_64 con SMT, con `-j` entre los núcleos físicos y los hilos lógicos, los hilos esperan girando.
- **Ajuste de hilos.** `-j` fija los hilos de cómputo; por defecto, los hilos lógicos de la CPU hasta un máximo de 4. Con 8 núcleos, `-j 4` rinde mejor que `-j 6` sin carga y con un hilo de carga. Con 4 núcleos, `-j 2` rinde algo mejor que `-j 4` sin carga y con un hilo de carga en la mayoría de textos, aunque el texto más exigente va algo peor; con carga ninguno de los dos llega a tiempo real.
- **CPU x86-64 sin AVX2 o FMA.** El motor funciona con sus kernels escalares, pero sin tiempo real: forzar esa ruta en el equipo de referencia da un RTF de 2,44–2,73, y una CPU real sin AVX2 va más lenta, porque también lo es su OpenBLAS. AVX2 y FMA son requisito para tiempo real.
- **Memoria.** Pico de memoria comprometida privada de 1 340 MiB y pico de *working set* de 2 351 MiB (CLI, frase larga), que incluye los pesos del modelo mapeados desde el disco. El motor está limitado por el ancho de banda de memoria, por eso se recomienda doble canal.

### Dependencias por plataforma (BLAS nativo)

| Plataforma | Toolchain y bibliotecas | Notas |
|---|---|---|
| **Windows (`x86_64-pc-windows-gnu`)** | Rust con host `x86_64-pc-windows-gnu` (ver abajo), MSYS2 UCRT64 (`mingw-w64-ucrt-x86_64-gcc`, `make`, `mingw-w64-ucrt-x86_64-binutils`) y el OpenBLAS propio | El motor enlaza un OpenBLAS 0.3.34 propio, estático y sin OpenMP ni Fortran: `OPENBLAS_LIB_DIR` es obligatoria (`C:/openblas/lib`). |
| **Linux** | Rust estable + OpenBLAS propio | El motor enlaza siempre un OpenBLAS propio: `scripts/build-openblas.sh "$HOME/openblas"` (OpenBLAS 0.3.34 estático, solo BLAS, `DYNAMIC_ARCH`: elige el kernel de cada CPU al arrancar) y `OPENBLAS_LIB_DIR="$HOME/openblas/lib" cargo build --release -p qwen-app`; `OPENBLAS_LIB_DIR` es obligatoria. El de la distribución puede traer solo el kernel genérico: Ubuntu 22.04 en ARM64 usa `armv8`. `qwen_tts --caps` muestra el kernel en la línea `BLAS (prefill)`. |
| **macOS** | Rust estable + Xcode Command Line Tools | Enlaza con el framework del sistema `Accelerate`. |

#### Toolchain de Rust en Windows

El repositorio se compila con el host `x86_64-pc-windows-gnu`, fijado solo para esta carpeta. En la carpeta del repositorio:

```powershell
rustup toolchain install 1.96.0-x86_64-pc-windows-gnu --component clippy --target x86_64-pc-windows-gnu
rustup override set 1.96.0-x86_64-pc-windows-gnu
```

La versión es la de `channel` en `rust-toolchain.toml`; al cambiarla, repite los dos comandos con la nueva. El override no cambia el host por defecto de la máquina, así que no afecta a otros proyectos Rust que usen MSVC, y no hace falta Visual Studio. El `gcc` de MSYS2 UCRT64 debe estar en el `PATH` (`C:\msys64\ucrt64\bin`) o fijado como enlazador en la configuración de Cargo de usuario (ver [Uso rápido](#uso-rápido)).

---

## Descarga de modelos

Descarga el único modelo que usa el motor, **Qwen3-TTS `0.6B` Base**, desde Hugging Face dentro de `models/`:

- **`models/qwen3-tts-0.6b-base`** ← `Qwen/Qwen3-TTS-12Hz-0.6B-Base`

```bash
huggingface-cli download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir models/qwen3-tts-0.6b-base
```

---

## Uso rápido

### 1. CLI (`qwen_tts`)

#### Windows (MSYS2 UCRT64)

Antes de la primera compilación, compila una vez el OpenBLAS propio en `C:/openblas`:

```powershell
$env:MSYSTEM = "UCRT64"; $env:CHERE_INVOKING = "1"
C:\msys64\usr\bin\bash.exe -lc 'pacman -S --needed --noconfirm make && bash scripts/build-openblas.sh /c/openblas 0.3.34'
```

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
$env:OPENBLAS_LIB_DIR = "C:/openblas/lib"

cargo build -p qwen-app --release --target x86_64-pc-windows-gnu
.\target\x86_64-pc-windows-gnu\release\qwen_tts.exe --caps
.\target\x86_64-pc-windows-gnu\release\qwen_tts.exe -d models\qwen3-tts-0.6b-base -j 4 --seed 4 -l English --text "Hello, world!" -o output.wav
```

En lugar de anteponer `C:\msys64\ucrt64\bin` al `PATH` en cada sesión, se puede fijar una vez el `gcc` de UCRT64 como enlazador en la configuración de Cargo de usuario (`%USERPROFILE%\.cargo\config.toml`). Cargo enlaza con él, y la compilación del manifiesto toma `windres` y su preprocesador de esa misma carpeta:

```toml
[target.x86_64-pc-windows-gnu]
linker = "C:/msys64/ucrt64/bin/gcc.exe"
```

Sin ninguna de las dos cosas, rustup enlaza con su MinGW propio, que usa `msvcrt` en vez de la UCRT, y el enlazado contra el OpenBLAS propio falla con `undefined reference to __conio_common_vcprintf`.

#### Linux / macOS

```bash
cargo build -p qwen-app --release
./target/release/qwen_tts --caps
./target/release/qwen_tts -d models/qwen3-tts-0.6b-base -j 4 --seed 4 -l English --text "Hello, world!" -o output.wav
```

> **Nota**: sin `--load-voice` ni `--ref-audio`, el motor habla con la voz `default` incorporada (la CLI imprime `Voz: default` en `stderr`). Esa voz está clonada de una grabación en español, así que con `-l English` estos ejemplos ya son síntesis cross-lingual. Sin `-l`, el idioma es el de la voz cargada o, si no tiene, español. Los valores por defecto de muestreo son `temperature = 0.45` y `seed = 4`.

### 2. Clonación de voz

El perfil guarda el timbre (x-vector) y, si das `-l`, el idioma, que solo es el valor por defecto: cada síntesis puede pedir cualquiera de los diez idiomas con la misma voz. Se recomiendan **al menos 5 s de habla continua y limpia**: con menos, el timbre extraído se aleja del de una referencia larga, y a partir de unos 10 s ya casi no cambia ([ADR-007](docs/adr/007-default-temperature-and-reference-duration.md)). El audio de referencia puede ser **WAV** de cualquier frecuencia, número de canales y profundidad (entera o flotante), **FLAC**, **MP3**, **Ogg Vorbis** o **M4A** (AAC o ALAC): el motor lo decodifica, mezcla a mono y remuestrea a 24 kHz por su cuenta, sin conversión previa. Un archivo con pista de vídeo u otro formato no admitido se rechaza con un mensaje que nombra los formatos admitidos; un WAV cortado antes de lo que declara su cabecera se acepta y se clona con el audio que contiene.

```bash
# 1. Extraer perfil .qvoice reutilizable y sintetizar el primer audio
./target/release/qwen_tts -d models/qwen3-tts-0.6b-base -j 4 \
  --ref-audio mi_grabacion.mp3 \
  --save-voice mi_voz.qvoice -l Spanish --text "Hola, esta es mi voz clonada." -o clon.wav

# 2. Reutilizar el perfil guardado (sin volver a codificar la referencia)
./target/release/qwen_tts -d models/qwen3-tts-0.6b-base -j 4 \
  --load-voice mi_voz.qvoice -l Spanish --text "Segunda frase con la misma voz." -o clon2.wav

# 3. La misma voz en otro idioma (síntesis cross-lingual)
./target/release/qwen_tts -d models/qwen3-tts-0.6b-base -j 4 \
  --load-voice mi_voz.qvoice -l English --text "Same voice, now speaking English." -o clon_en.wav
```

### 3. Servidor HTTP (`--serve`)

Inicia el servidor en `127.0.0.1:8080` con 4 hilos:

```bash
./target/release/qwen_tts -d models/qwen3-tts-0.6b-base -j 4 --serve 8080
```

El servidor sin `--load-voice` usa la voz `default`; con `--load-voice mi_voz.qvoice` usa esa voz. El idioma se elige en cada petición con el campo `language`: los ejemplos de abajo hacen hablar en inglés a la voz `default`, clonada de una grabación en español. El campo `voice` de las peticiones es opcional y, si viene, debe coincidir con el nombre de la voz cargada (si no, responde `400`); `GET /v1/voices` devuelve la voz cargada.

Envía peticiones síncronas (WAV completo) o en *streaming* (PCM `s16le` 24 kHz mono):

```bash
# WAV completo
curl -X POST http://127.0.0.1:8080/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello from Qwen TTS Engine!","voice":"default","language":"English"}' \
  --output speech.wav

# Streaming PCM s16le 24 kHz mono (Transfer-Encoding: chunked)
curl -X POST http://127.0.0.1:8080/v1/tts/stream \
  -H "Content-Type: application/json" \
  -d '{"text":"Streaming audio frame by frame.","language":"English"}' \
  --output stream.pcm
```

### 4. Biblioteca embebida en Rust (`qwen-engine`)

Agrega las dependencias del workspace en tu `Cargo.toml`:

```toml
[dependencies]
qwen-engine = { path = "crates/qwen-engine" }
qwen-core = { path = "crates/qwen-core" }
qwen-kernels = { path = "crates/qwen-kernels" }
```

Ejemplo mínimo de síntesis directa en memoria:

```rust
use std::path::Path;
use qwen_core::Script;
use qwen_engine::{
    write_wav, AbortHandle, Delivery, Model06B, SessionScratch,
    SynthesisRequest, Synthesizer, Voice,
};
use qwen_kernels::ComputeRuntime;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runtime = ComputeRuntime::new(Some(4));
    let model = Model06B::load(Path::new("models/qwen3-tts-0.6b-base"), &runtime, true)?; // `true`: sin trazas por stderr

    let voice = Voice::builtin_default(); // voz incorporada, idioma español
    let synth = Synthesizer { runtime: &runtime, model: &model, voice: &voice };
    let mut scratch = SessionScratch::new();
    let abort = AbortHandle::new();
    let req = SynthesisRequest::default(); // idioma por defecto: español

    let out = synth.synthesize(
        &mut scratch,
        &req,
        &abort,
        &Script::Plain("Hola desde Rust.".to_string()),
        Delivery::Buffer,
    )?;
    write_wav(Path::new("out.wav"), &out.samples.unwrap())?;
    Ok(())
}
```

El idioma de la síntesis es `SynthesisRequest::language_id`, ya resuelto por el llamador. La regla del motor (el pedido; si no hay, el de la voz; y si tampoco, español) la aplica `qwen_core::config::effective_language(pedido, voice.language_id)`. Para *streaming* (`Delivery::Stream` sobre un `AudioSink`, por ejemplo `EdgeRampSink`), cancelación cooperativa (`AbortHandle`), guiones con marcado (`Script::Spans`) y carga de voces clonadas, consulta [`docs/INTERFACE_CONTRACT.md`](docs/INTERFACE_CONTRACT.md).

---

## Verificación rápida

Comprueba los kernels numéricos del binario compilado y la batería de pruebas del workspace:

```bash
# Linux / macOS
./target/release/qwen_tts --self-test
cargo test --workspace --release
```

En Windows (`x86_64-pc-windows-gnu`):

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
$env:OPENBLAS_LIB_DIR = "C:/openblas/lib"

.\target\x86_64-pc-windows-gnu\release\qwen_tts.exe --self-test
cargo test --workspace --release --target x86_64-pc-windows-gnu
```

Consulta el detalle de suites, pruebas de integración con pesos reales y matriz de CI en [`docs/VERIFICATION_PLAN.md`](docs/VERIFICATION_PLAN.md).

---

## Documentación y arquitectura

La documentación sigue el modelo **Diátaxis** para separar guías prácticas, contratos de referencia, arquitectura y decisiones de diseño:

| Documento | Rol Diátaxis | Audiencia principal | Qué contiene |
|---|---|---|---|
| [`docs/INTERFACE_CONTRACT.md`](docs/INTERFACE_CONTRACT.md) | Referencia | Usuarios avanzados, integradores HTTP y Rust | Flags CLI (`qwen_tts`), endpoints HTTP (`--serve`), API Rust embebida, variables de entorno y líneas de log de referencia. |
| [`docs/SPEC_06B.md`](docs/SPEC_06B.md) | Referencia | Ingenieros del motor y mantenedores | Geometría fija `0.6B`, mapa de tensores `safetensors`, formato `.qvoice` v7, vocabularios, *prefill* y marcado en línea. |
| [`docs/NUMERIC_CONTRACT.md`](docs/NUMERIC_CONTRACT.md) | Referencia | Ingenieros de kernels y optimización | Cuantización `INT8`/`Q4_0`, `FTZ`/`DAZ`, reglas IEEE-754/`FMA`, determinismo de *streaming* y tolerancias. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Explicación | Desarrolladores y contribuidores | Grafo de *crates* (DAG), política `unsafe`, tiempos de vida del estado, `ComputeRuntime`, camino único de síntesis y servidor. |
| [`docs/VERIFICATION_PLAN.md`](docs/VERIFICATION_PLAN.md) | Guía operativa | QA, contribuidores y mantenimiento de CI | Suites `cargo test`, verificación numérica de kernels, CI en CircleCI (`.circleci/config.yml`) y protocolo de medición de rendimiento. |
| [`docs/BACKLOG.md`](docs/BACKLOG.md) | Planificación | Mantenedores y contribuidores | Funcionalidades aplazadas: qué son, por qué esperan, cuándo retomarlas, lo decidido y lo pendiente. |
| [`docs/BASELINE.md`](docs/BASELINE.md) | Referencia | Mantenedores y contribuidores | Definición de baseline, protocolo de medición, catálogo de métricas, marco Pareto, comparación entre baselines, foto del baseline vigente y requisitos de hardware por núcleos, carga y plataforma. |
| [`docs/adr/001-only-06b.md`](docs/adr/001-only-06b.md) | ADR | Mantenedores | Especialización del motor para Qwen3-TTS `0.6B`. |
| [`docs/adr/002-compute-runtime.md`](docs/adr/002-compute-runtime.md) | ADR | Mantenedores | Runtime de cómputo: BLAS propio, pool de hilos y despacho SIMD en runtime sobre Rust estable. |
| [`docs/adr/003-cpu-inference-optimizations.md`](docs/adr/003-cpu-inference-optimizations.md) | ADR | Mantenedores | Optimizaciones de CPU vigentes en la inferencia local, su método de medición y sus límites operativos. |
| [`docs/adr/004-single-synthesis-path.md`](docs/adr/004-single-synthesis-path.md) | ADR | Mantenedores | Un único camino de síntesis (`Synthesizer`, `Script` × `Delivery`), una regla de idioma y un servidor de un solo trabajador. |
| [`docs/adr/005-natural-voice-stepwise-text-int8-talker.md`](docs/adr/005-natural-voice-stepwise-text-int8-talker.md) | ADR | Mantenedores | Texto por pasos como la oficial, Talker `INT8` en el decodificado, clonación solo por x-vector y la limitación de laringalización. |
| [`docs/adr/006-synthesis-edges.md`](docs/adr/006-synthesis-edges.md) | ADR | Mantenedores | Bordes de la síntesis: descarte de la cadena de silencio inicial, retención tras el primer EOS y punto final del texto. |
| [`docs/adr/007-default-temperature-and-reference-duration.md`](docs/adr/007-default-temperature-and-reference-duration.md) | ADR | Mantenedores | Temperatura por defecto 0,45 (menos voz crujiente al cierre de las frases) y duración recomendada de la referencia de clonación (al menos 5 s). |
| [`docs/adr/008-synthesis-tempo.md`](docs/adr/008-synthesis-tempo.md) | ADR | Mantenedores | Tempo de síntesis por referencia acelerada a 1,5× con compensación 0,75 y estirado en dos pasadas en el productor común. |
| [`docs/adr/009-reference-audio-input.md`](docs/adr/009-reference-audio-input.md) | ADR | Mantenedores | Entrada de la referencia de clonación en cualquier formato de audio, convertida por el propio motor. |
| [`docs/adr/010-acotacion-de-idiomas.md`](docs/adr/010-acotacion-de-idiomas.md) | ADR | Mantenedores | Acotación del diseño, la medición y la documentación a español e inglés por coste de evaluación; los diez idiomas del contrato funcionan sin rediseño. |

---

## Contribución y atribuciones

- **Issues y Pull Requests**: reporta errores o propón cambios mediante GitHub Issues y Pull Requests verificando previamente `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --release` y la alineación con los contratos de `docs/`.
- **Atribución del proyecto original**: implementación independiente en Rust inspirada y portada a partir del motor en C `gabriele-mastrapasqua/qwen3-tts` (licencia MIT). Consulta [`NOTICE`](NOTICE) para el detalle completo.

---

## Licencia

Este proyecto está licenciado bajo **Mozilla Public License Version 2.0 (`MPL-2.0`)**.

Copyright (c) 2026 Cristián Rojas Arredondo y colaboradores de qwen-tts-engine.

- [`LICENSE`](LICENSE): texto completo de la MPL-2.0.
- [`NOTICE`](NOTICE): titular, dónde obtener el código fuente, atribución al motor original en C y avisos del proyecto.
- [`THIRD-PARTY-LICENSES.md`](THIRD-PARTY-LICENSES.md): avisos y licencias de los componentes de terceros que entran en el binario.

La voz `default` incorporada en el binario es un x-vector calculado de una grabación propia del autor, cedido bajo la licencia del proyecto (MPL-2.0). Los pesos del modelo Qwen3-TTS 0.6B Base no forman parte del repositorio ni del binario y tienen su propia licencia (Apache-2.0).
