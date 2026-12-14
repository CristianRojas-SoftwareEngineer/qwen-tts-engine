# Registro de cambios

Cambios de cada versión de **Qwen TTS Engine** (`qwen-tts-engine`) que afectan a quien lo usa. Las versiones siguen el versionado semántico sobre el contrato de uso ([`docs/INTERFACE_CONTRACT.md`](docs/INTERFACE_CONTRACT.md), sección «Versionado»): un cambio del audio para la misma petición sube la versión menor.

## [No publicado]

## [2.1.2] — 2026-12-13

### Añadido

- **Decisión de acotación de idiomas (ADR-010):** el diseño, la medición y la documentación se acotan a español e inglés por coste de evaluación, mientras el contrato acepta los diez idiomas del modelo y la voz clonada sintetiza en cualquiera de ellos con solo cambiar el idioma pedido. Verificado a la escucha con la voz `default` en los diez idiomas; extender el producto a los diez no requiere rediseño, solo mediciones y documentación. [ADR-010](docs/adr/010-acotacion-de-idiomas.md).
- **Narrativa del README:** la cabecera y el párrafo introductorio presentan la propuesta del motor —clonar una voz desde 5 s de habla y hacerla hablar en diez idiomas, en tiempo real, solo en CPU, sin GPU, sin nube y sin coste— y «Alcance y capacidades» la ordena en tres puntos: clonación zero-shot y síntesis cross-lingual (español e inglés medidos, los otros ocho comprobados a la escucha), tiempo real en CPU en local con enlace a sus requisitos, y binario nativo con tres interfaces de integración. La sección de clonación incluye un ejemplo de la misma voz en otro idioma.
- **Demostración cross-lingual en el README:** «Una voz, diez idiomas» enlaza diez audios (`assets/demo/`) de la voz `default` diciendo la misma frase en los diez idiomas del contrato, y los ejemplos de la CLI y del servidor señalan que su voz `default`, clonada en español, ya habla en inglés.
- **Documentación sincronizada con el estado vigente:** el baseline declara que la velocidad heredada de la 2.0.0 se midió con la voz de esa versión y nombra el instrumento de ASR solo por su modelo; el plan de verificación usa el nombre vigente del workflow de pruebas y describe el rechazo de una referencia con vídeo y la prueba de regeneración de la voz `default`; la arquitectura lista el módulo `reference_audio`; el contrato, la especificación y el corpus del baseline enlazan la acotación de idiomas del ADR-010; el contrato numérico incluye los audios de `assets/demo/` entre lo que se regenera cuando cambia el audio.

### Corregido

- **Referencia con frecuencia de 0 Hz:** `--ref-audio` y `clone_voice` la rechazan como formato no admitido, con el mensaje que nombra los formatos admitidos, en lugar de fallar en el remuestreador con un error interno. Un archivo que termina antes de lo que declara su cabecera sigue aceptándose y se usa el audio que contiene; ahora el contrato y una prueba lo garantizan. [ADR-009](docs/adr/009-reference-audio-input.md).

## [2.1.1] — 2026-12-11

### Cambiado

- **Pipelines de CI armonizados:** caché del modelo y de Rust por sistema y arquitectura (Rust v2 con el toolchain completo), MSYS2 cacheado, ejecutores con imagen fijada por digest, jobs por arquitectura (linux-x64, linux-arm64, macos-arm64, windows-x64) bajo el workflow ejecutar-tests y shell de Windows/comunes en scripts/. Sin cambio de audio, de formato .qvoice ni de contrato de uso: los seis hashes de referencia son los de la 2.1.0.

## [2.1.0] — 2026-12-11

### Añadido

- **Referencia de clonación en cualquier formato de audio:** `--ref-audio` y `clone_voice` aceptan WAV de cualquier frecuencia, número de canales y profundidad (entera o flotante), FLAC, MP3, Ogg Vorbis y M4A (AAC o ALAC). El motor decodifica, mezcla a mono y remuestrea a 24 kHz por su cuenta; un archivo con pista de vídeo u otro formato no admitido se rechaza con un mensaje que nombra los formatos admitidos, sin remitir a herramientas externas. Decisión y evidencia en [ADR-009](docs/adr/009-reference-audio-input.md).

### Cambiado

- **Método de conversión de la referencia:** un único lector (`load_reference_audio`) con mezcla a mono que protege la contrafase y remuestreo síncrono de 1024 puntos en flotante a 24 kHz; un WAV mono de 16 bits a 24 kHz produce exactamente las mismas muestras que antes.
- **Voz `default` regenerada:** el x-vector incorporado se reproduce byte a byte desde `assets/Speech Sampler.wav` con el lector del motor (antes dependía de una conversión externa no documentada); SHA-256 `14015110…933b3c`, norma 10,9431.
- **Audio de referencia:** cambian los seis hashes (inglés: corta `98e42319c3ec4dc7`, intermedia `dcd86ddb85dfc0bc`, larga `d39f0bc17f337487`; español: corta `81b83e0941c6936a`, intermedia `711cab6cad6fde0d`, larga `41561a7467a5485c`) y sus duraciones (2,88 s, 8,06 s, 12,74 s, 3,07 s, 7,83 s, 15,06 s).
- **Regla de herencia del baseline:** [`docs/BASELINE.md`](docs/BASELINE.md) §9 hereda la velocidad y los requisitos cuando una versión solo cambia la voz incorporada y los fotogramas por segundo de audio coinciden dentro del suelo de ruido entre semillas; §8.1, §10.2 y §11.1 se heredan de la 2.0.0.

### Cambiado

- **Medición de plataformas en CI:** el flujo `measure` mide el corpus completo sin carga y con la carga sintética de referencia, con puerta de determinismo, en Linux x86_64, Linux ARM64, macOS ARM64 y Windows x86_64, y resume la mediana por texto y el veredicto de tiempo real de cada máquina ([`docs/BASELINE.md`](docs/BASELINE.md) §11).

### Corregido

- **Requisitos de hardware del README:** la tabla de requisitos ya no da veredictos por plataforma a partir de una sola máquina; su columna de verificación dice qué se midió y dónde. Con las mediciones de la CI, 6 núcleos de Apple M4 Pro quedan verificados para tiempo real con carga, y las máquinas Linux de 4 vCPU (las mayores que ofrece el plan de CircleCI del proyecto) no llegan ni sin carga, así que el requisito de Linux queda en más de 4 núcleos, con 8 sin verificar. La sección «Rendimiento medido» define el RTF y explica qué muestra cada celda y cómo se midió cada tabla.
- **CPU sin AVX2:** el requisito de AVX2 y FMA se apoya en una cota medida: los kernels escalares, forzados en el equipo de referencia, van a RTF 2,44–2,73 (§10.2).
- **Determinismo y `-j`:** el contrato de uso y el contrato numérico precisan que el mismo audio exige también el mismo `-j`, porque el número de hilos fija el orden de reducción de BLAS; con otro `-j` el audio es otro, igual de determinista.
- **Nombres de los paquetes de la release:** la documentación los nombra con la `v` del tag (`qwen-tts-engine-v<versión>-<triple>`), como los genera la CI.

## [2.0.0] — 2026-12-11

### Cambios incompatibles

- **Perfil de voz `.qvoice` v7:** el lector solo acepta la versión 7 (4116 bytes, con el ritmo de compensación); un perfil de otra versión se rechaza al cargarlo, con `--load-voice` o `--list-voices`. El cambio entró en la 1.5.0 y se publicó entonces como versión menor; el contrato de uso exige una versión mayor para un cambio incompatible del formato `.qvoice`, y esta versión lo reconoce. **Migración:** volver a clonar cada voz desde su WAV de referencia con `--ref-audio` y `--save-voice`.

### Añadido

- **Requisitos de hardware y plataformas en el baseline:** [`docs/BASELINE.md`](docs/BASELINE.md) define cómo se miden los requisitos de tiempo real según los núcleos y la carga de fondo en el equipo de referencia, y las mediciones de plataforma en CI, declaradas no comparables con él.

### Corregido

- **Espera activa de los hilos en Windows:** con 6 núcleos y `-j 4` los dos pools de cálculo (productor y decoder) giraban a la vez sobre menos núcleos de los que ocupaban, y el decoder se quedaba sin CPU: RTF entre 0,16 y 0,19 peor y hasta 6 s de espera antes de poder reproducir el *streaming* sin cortes. En Windows el spin-wait solo se activa si los dos pools caben en los núcleos; con 8 núcleos y `-j 4` el comportamiento no cambia.
- **Núcleos dentro de la afinidad:** en Windows el motor contaba todos los núcleos físicos del sistema aunque la afinidad heredada del proceso permitiera menos; ahora cuenta solo los que puede usar, y elige por núcleo su hilo más bajo permitido.
- **RTF del log:** la línea `Audio:` dividía el tiempo de síntesis entre el audio previo al estirado; ahora muestra los segundos entregados y el RTF sobre ellos, la misma definición que el servidor y el baseline.
- **Requisitos del README:** se retiran las cifras de rendimiento publicadas tras la 1.6.0, que mezclaban el RTF sobre el audio previo al estirado (las de CircleCI) con mediciones del servidor sin el protocolo del baseline y negaban por error el tiempo real de Windows con 4 núcleos en CircleCI; las cifras vigentes salen del baseline de esta versión.
- **Intensidad y formantes del baseline:** [`docs/BASELINE.md`](docs/BASELINE.md) fija todos los parámetros de su cálculo (análisis de Praat, selección de frames sonoros y estadísticos), y la foto del baseline publica sus valores con esa definición.
- **Textos en español de la CLI:** la ayuda nombra los valores de cada opción en español (`<ruta>`, `<texto>`, `<entero>`, `<decimal>`, `<nombre>`, `<segundos>`, `<directorio>`, `<puerto>`), y el rechazo de un `.qvoice` de otra versión escribe «versión» con tilde.

## [1.6.0] — 2026-12-10

### Añadido

- **Inicio sin cortes en el baseline:** [`docs/BASELINE.md`](docs/BASELINE.md) define y mide el inicio sin cortes en *streaming* (el primer instante desde el que se puede reproducir sin quedarse sin audio), que el TTFA subestima cuando el primer envío trae poco audio.
- **Frases intermedias de referencia:** la tabla «Audio de referencia (x86-64)» de [`docs/NUMERIC_CONTRACT.md`](docs/NUMERIC_CONTRACT.md) y su prueba de hashes incluyen las síntesis intermedias en inglés y en español.

### Cambiado

- **Primer audio más temprano en *streaming*:** el haz del estirado compromete ventanas con un retardo que crece en rampa hasta 16, en vez de exigir 16 ventanas de anticipación desde el arranque, y las rampas de borde usan la cota de cola del estirado (`AudioSink::write_samples_ahead`) para no retener lo que no puede caer en los últimos 40 ms. El inicio sin cortes baja de 94 a 218 ms en los seis textos del corpus, con la misma pared y calidad; el hueco máximo entre chunks no cambia de forma consistente y solo sube en la frase corta en inglés, por el hueco que sigue al primer envío, que ahora sale antes y con poco audio.
- **Cambia el audio de referencia:** cambian los seis hashes de la tabla, con las mismas duraciones (inglés: corta `d1c81dcc78f53438`, intermedia `3fdec7cb3892d2fc`, larga `ae282a19d6426402`; español: corta `b2c50b94670d508d`, intermedia `0db5b21d6f8b885e`, larga `19016bd578448d98`). Buffer y Stream siguen dando el mismo PCM.
- **Corpus del baseline:** [`docs/BASELINE.md`](docs/BASELINE.md) redefine su corpus como seis síntesis (corta, intermedia y larga en español y en inglés) y publica la foto de la 1.6.0 medida contra la v1.5.0; la justificación de la voz aceptada pasa al ADR-008.

### Corregido

- **TTFA interno:** el log (`TTFA: N ms`) y `SynthesisTiming::ttfa_ms` marcan la primera entrega tras el estirado, en vez del primer chunk decodificado, que el estirado aún retenía.
- **Deriva documental y de comentarios:** se retiran las referencias a documentos y a un paso de preprocesado que no existen en el árbol vigente, se alinea el comentario de `compensation_rate` con el valor 0,75 de las voces que produce el motor y se formulan en presente las definiciones del baseline y de los ADR; estas correcciones no tocan el audio.

## [1.5.0] — 2026-12-09

### Añadido

- **Tempo de síntesis:** toda voz clonada nace de una referencia acelerada a 1,5× (compresión mel con media generalizada p=0,95, sin preprocesar la señal) y guarda una compensación fija de **0,75** que se aplica al sintetizar. La voz incorporada `default` se regeneró con la misma cadena desde la grabación `Speech Sampler`. El cómputo por segundo entregado baja: locución larga de aceptación de 0,695 s a 0,517 s (−25,6 %) y textos cortos −22,4 % ([ADR-008](docs/adr/008-synthesis-tempo.md)).
- **Estirado con ritmo distinto de 1 en *streaming*:** desaparecen las tres prohibiciones (síntesis, CLI `--stdout` y campo `rate` en `/v1/tts/stream`, que ahora se honra dentro de `[0,25, 4,0]`).

### Cambiado

- **Un solo estirado en el productor común, en dos pasadas:** `StretchSink` encadena dos etapas incrementales (`StretchStage`): la primera estira siempre a 0,75 con warp de pausas (×1,5 en silencios casi digitales) y la segunda ajusta al ritmo efectivo; cada una lleva suavizado espectral previo `[0,35, 0,30, 0,35]` y empalme WSOLA en haz de 8 trayectorias con retardo de 16 ventanas y búsqueda de ±96 muestras. Se construye en `generate_to_sink` para las cuatro combinaciones guion × entrega; `Buffer` y `Stream` dan el mismo PCM.
- **Perfil `.qvoice` v7** (4116 bytes, con el campo `compensation_rate`): el lector solo acepta la versión 7; los perfiles anteriores se reclonan desde su WAV de referencia.
- **Voz `default` nueva:** es la de la cadena de tempo anterior (misma grabación `Speech Sampler`); suena distinta a la de la 1.4.0.
- **Cambia el audio de referencia:** cambian los cuatro hashes de la tabla (inglés, corta: 3,14 s, `a16ef8f45711caa5`; inglés, larga: 12,42 s, `c756fe1b85df9714`; español, corta: 3,18 s, `f860acf52a8e0381`; español, larga: 14,55 s, `ad3aa5dcb1f09bed`).

### Corregido

- **Voz crujiente grave (*vocal fry*) del estirador:** al acotar la búsqueda del haz a ±96 muestras (antes ±256) desaparece el crujido de inicio medido (14 % → 0 % de frames en la celda del defecto), con limpieza igual o mejor.
- **Sílaba final débil en tempo rápido:** al cerrar, si el último tramo sonoro decae por debajo del 60 % del anterior, se compensa con una rampa suave acotada por pico; los finales sostenidos no se tocan.
- **Nivel entregado:** con la huella de tempo, `StretchSink` aplica +3 dB solo cuando estira (el pico máximo del corpus de validación, 0,63, queda en 0,89, sin recorte), en lugar de normalizar la ganancia de la referencia al clonar.

## [1.4.0] — 2026-11-27

### Cambiado

- **Temperatura por defecto 0,45** (antes 0,325), en la CLI, el HTTP y la API Rust. Es la que menos voz crujiente añade al cierre de las frases de las medidas entre 0,300 y 0,500, y la que suena más natural a la escucha ([ADR-007](docs/adr/007-default-temperature-and-reference-duration.md)). Cambia el audio de toda petición sin temperatura explícita.
- **Cambia el audio de referencia:** cambian tres de los cuatro hashes de la tabla y dos duraciones (inglés, larga: 12,80 s; español, larga: 14,24 s). La frase corta en inglés no cambia.
- **La ayuda de la CLI toma la temperatura por defecto de la constante**, en lugar de repetirla escrita.

### Añadido

- **Duración recomendada de la referencia de clonación:** al menos 5 s de habla continua y limpia, en el README y en el contrato de `--ref-audio`. Con menos, el timbre extraído se aleja del de una referencia larga; a partir de unos 10 s ya casi no cambia. Es una recomendación: el motor sigue aceptando cualquier duración.

## [1.3.0] — 2026-11-26

### Añadido

- **Prueba del audio de referencia:** con `QWEN_TTS_CHECK_REFERENCE_AUDIO=1`, `cargo test` sintetiza las cuatro frases de la tabla «Audio de referencia (x86-64)» de [`docs/NUMERIC_CONTRACT.md`](docs/NUMERIC_CONTRACT.md) y falla si algún hash cambia. Los hashes son del equipo de referencia: otra CPU x86-64 da otros, así que en la CI la prueba se omite.
- **Pruebas del cambio de velocidad (`--rate`):** la duración, el tono, los límites del factor y los casos sin estiramiento de `time_stretch`.
- **Este registro de cambios.**

### Cambiado

- **Preprocesamiento de la referencia de clonación:** `preprocess_ref_audio` sustituye al recorte del silencio final. Aplica un pasa-altos Butterworth de 70 Hz, recorta los silencios inicial y final, compacta las pausas de más de 260 ms a 100 ms con un fundido cruzado de 5 ms y normaliza el RMS a -20 dBFS con techo de -1 dBFS. La misma referencia da otra huella de timbre que con la v1.2.1.
- **Voz `default` nueva:** su x-vector se extrae de nuevo de `Speech Sampler.wav`, limpiado antes con DPDFNet y pasado por el preprocesamiento anterior. La voz suena distinta.
- **Cambia el audio de referencia:** cambian los cuatro hashes de la tabla y sus duraciones (inglés: corta 2,56 s, larga 13,68 s; español: corta 3,12 s, larga 13,52 s).

### Corregido

- **README:** la fila de Windows de «Dependencias por plataforma» decía que no hacía falta MSYS2 ni el OpenBLAS propio; solo Visual Studio sobra.
- **Cifras de rendimiento** (README, [ADR-003](docs/adr/003-cpu-inference-optimizations.md) y `ARCHITECTURE.md`), medidas de nuevo con la v1.2.1:
  - **Equipo de referencia:** sin carga se mantiene (RTF 0,67 en la frase larga en español). Con una carga de fondo moderada da 0,99–1,02, no 0,93–0,95, así que con carga no hay margen de tiempo real.
  - **Máquina Windows de 4 núcleos de la CI:** da 1,16–1,28 y ya no llega a tiempo real. La v1.0.0 da hoy 1,47–1,63 en ella, así que cambió la máquina, no el motor.
  - **macOS:** sin cambios (0,23–0,25).
  - **Linux ARM64:** 1,43–1,48.

## [1.2.1] — 2026-11-25

Sin cambios en el binario ni en el audio.

- **Pruebas:** los temporales de las pruebas van a `target/` y cada prueba borra los suyos al terminar, también si falla.
- **Documentación:** la voz crepitante ocasional de la última sílaba queda descrita como limitación del modelo ([ADR-005](docs/adr/005-natural-voice-stepwise-text-int8-talker.md)).

## [1.2.0] — 2026-11-24

### Cambiado

- **El audio empieza con voz:** el motor ya no entrega el silencio con que el modelo arranca cada síntesis y cada tramo del marcado (los frames iniciales seguidos con los códigos de silencio de este checkpoint). En 36 síntesis en español, el silencio inicial baja de 480 a 40 ms de mediana. Detalle en [ADR-006](docs/adr/006-synthesis-edges.md).
  - El primer audio entregado (TTFA) llega más tarde, de unos 400 a unos 570–610 ms, porque el primer chunk ya no es silencio; la voz se oye antes.
  - El audio entregado dura menos para el mismo trabajo, así que el RTF calculado sobre él sube.
  - Las pausas del marcado se acercan a lo pedido, porque cada tramo ya no suma su silencio inicial.
- **Cambia el audio de referencia:** tres de las cuatro frases duran 400 ms menos; la corta en inglés no tiene ese silencio y no cambia.

## [1.1.0] — 2026-11-24

### Cambiado

- **La última sílaba ya no se corta** («Hola mundo» se oía «Hola mund»): tras el primer fin de síntesis que elige el modelo, el motor genera 2 frames más. Detalle en [ADR-006](docs/adr/006-synthesis-edges.md).
- **El texto termina con punto final:** si el texto, o el último tramo hablado del marcado, no termina en `.`, `!`, `?`, `…` o `...`, el motor añade un punto; una `,`, `;` o `:` final se sustituye por punto. El punto añade un token, así que un texto que llegaba justo al límite de posiciones puede pasar a rechazarse.
- **Cambia el audio de referencia** de las cuatro frases.

## [1.0.0] — 2026-11-23

Primera versión publicada: CLI `qwen_tts`, servidor HTTP (`--serve`) y clonación de voz a `.qvoice` v6 para Qwen3-TTS 0.6B Base, con binarios para Windows x86_64, Linux x86_64, Linux ARM64 y macOS ARM64.

[No publicado]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v2.1.2...HEAD
[2.1.2]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v2.1.1...v2.1.2
[2.1.1]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v2.1.0...v2.1.1
[2.1.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v1.6.0...v2.0.0
[1.6.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/CristianRojas-SoftwareEngineer/qwen-tts-engine/releases/tag/v1.0.0
