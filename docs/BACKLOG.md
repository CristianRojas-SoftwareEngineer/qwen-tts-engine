# Backlog

Funcionalidades pedidas o diseñadas que se dejaron para más adelante, con lo necesario para retomarlas sin conocer la conversación en que surgieron.

## Convenciones

- **Una entrada por funcionalidad**, con estas secciones: qué es, por qué no se hace ahora, cuándo merece la pena retomarla, lo que ya está decidido, lo que falta por analizar y el trabajo que supone.
- **Autocontenida y en términos generales:** describe la capacidad del motor para cualquier cliente, sin nombrar a un integrador concreto.
- **Código citado por archivo y símbolo**, no por número de línea.
- **Lo decidido, separado de lo pendiente.** Lo que no se ha analizado no se presenta como resuelto.
- **Al empezar una entrada**, pasa a un plan de trabajo y se borra de aquí; al descartarla, se borra y el motivo queda en el commit.

## Selección de voz por petición en el servidor HTTP

### Qué es

Hoy el servidor (`--serve`) carga una sola voz al arrancar: la de `--load-voice <archivo>` o, sin esa opción, la voz `default` incorporada. El campo `voice` de una petición solo puede repetir el nombre de esa voz; si no coincide, la respuesta es `400` (`ValidatedTtsRequest::parse` en `crates/qwen-app/src/server/validation.rs`). Un cliente que necesita otra voz tiene que reiniciar el servidor.

La funcionalidad consiste en que el campo `voice` elija la voz de cada petición, de modo que un solo servidor atienda varias voces sin reiniciarse.

### Por qué no se hace ahora

- **Ningún cliente necesita hoy alternar voces a menudo.** El uso previsto es una sola voz activa, que cambia de forma ocasional.
- **El beneficio de cada cambio es pequeño:** evita reiniciar el servidor, es decir, la carga del modelo (624 ms en el equipo de referencia, Ryzen 7 5825U) y el calentamiento previo a aceptar conexiones (~1 s); unos 1,5 s en total, según esa suma.
- **El coste no lo es:** una opción nueva, un cambio en la validación de la petición, el listado del catálogo en cada petición y un caso límite sin analizar (abajo).

### Cuándo retomarla

Cuando un cliente necesite alternar voces entre peticiones seguidas, por ejemplo una voz distinta por cada interlocutor, y el reinicio por cambio de voz se note en cada síntesis.

### Lo que ya está decidido

- **Catálogo de voces del servidor.** Lo forman la voz incorporada `default` (siempre), la voz de arranque (la de `--load-voice`, o la clonada con `--ref-audio`) y, con la opción nueva `--voices-dir <carpeta>`, los `.qvoice` de esa carpeta. Cada voz se llama como hoy: la incorporada, `default`; las demás, como su archivo sin la extensión, con la misma regla y el mismo filtro de extensión que `--list-voices`.
- **`--voices-dir`** solo es válida con `--serve` (si no, el proceso sale con `1` antes de cargar el modelo) y la carpeta debe existir al arrancar.
- **Una sola regla para `voice`, con o sin carpeta:** si viene, se busca en el catálogo sin distinguir mayúsculas, como hoy; si no está, `400` con la clave `error`. Sin `voice`, se usa la voz de arranque, y el audio de esas peticiones no cambia.
- **Resolución por listado:** en cada petición con `voice` el servidor lista la carpeta (lectura de directorio, como `--list-voices`) y compara el nombre pedido con los nombres listados; el texto del cliente nunca se convierte en una ruta. Así no hay forma de leer fuera de la carpeta, no influyen los nombres reservados de Windows ni los enlaces que apunten fuera, y las mayúsculas se tratan igual en Windows y en Linux.
- **El archivo se lee en cada petición** (un `.qvoice` v7 ocupa 4116 bytes), después de validar la petición y antes de enviar la cabecera, para que una voz recién creada o reemplazada sirva sin reiniciar. Un archivo ilegible, a medio escribir (el lector exige los 4116 bytes) o de otra versión da `400`.
- **Ambigüedad:** si dos voces distintas del catálogo tienen el mismo nombre sin distinguir mayúsculas, la petición que lo pide da `400`; si la ambigüedad existe al arrancar, el proceso sale con `1`. La voz de arranque cargada desde un archivo de la propia carpeta es la misma entrada, no una ambigüedad. El nombre `default` queda reservado para la voz incorporada: un `default.qvoice` en la carpeta no forma parte del catálogo y el servidor lo avisa al arrancar.
- **`GET /v1/voices`** devuelve el catálogo completo con la forma de hoy (`{"voices":[{"name","language"}]}`), leído en el momento de la petición.
- **Sin estado por voz:** una voz solo aporta el x-vector, el idioma y la compensación de tempo (`Voice` en `crates/qwen-engine/src/voice.rs`), así que el calentamiento con la voz de arranque sirve para cualquier otra.
- El idioma sigue la regla única del motor: el pedido; si no hay, el de la voz; y si tampoco, español.
- Descartado que `voice` lleve una ruta (expone rutas del cliente y obliga a validar caminos) y un registro de voces fijado al arrancar (añadir una voz exigiría reiniciar).

### Lo que falta por analizar

- **Reemplazo de un archivo abierto en Windows:** si el servidor lee una voz en el instante en que el cliente la reemplaza, comprobar si la lectura bloquea el reemplazo o si el cliente recibe un error de acceso.

### Trabajo que supone

- `crates/qwen-app/src/cli.rs`: la opción, su regla y la ayuda.
- `crates/qwen-app/src/modes/voice_cmd.rs`: el listado de `.qvoice` de una carpeta pasa a una función compartida por `--list-voices` y el servidor, para que ambos nombren las voces igual.
- `crates/qwen-app/src/server/validation.rs`: `ValidatedTtsRequest::parse` busca `voice` en los nombres del catálogo en vez de compararlo con la voz cargada.
- `crates/qwen-app/src/server/mod.rs` y `http.rs`: `ServerContext` guarda la voz de arranque y la carpeta; `prepare` construye el `Synthesizer` con la voz resuelta del catálogo, y `handle_voices` devuelve el catálogo.
- Pruebas de integración con el binario: dos peticiones con voces distintas de la carpeta, sin reiniciar, dan cada una el mismo PCM que la CLI con `--load-voice` de ese archivo; `default` sintetiza con la voz incorporada aunque se arrancara con `--load-voice`; una petición sin `voice` usa la voz de arranque; un archivo reemplazado entre dos peticiones se usa en la segunda; un nombre ausente o ambiguo da `400`; `GET /v1/voices` lista el catálogo; sin `--voices-dir`, el nombre de la voz de arranque en cualquier combinación de mayúsculas sigue sintetizando con ella.
- Documentación: `docs/INTERFACE_CONTRACT.md` (opción, campo `voice`, `GET /v1/voices` y validación), `docs/ARCHITECTURE.md` (servidor) y el README (sección del servidor).
- Versión menor: sin `--voices-dir` el campo `voice` mantiene su regla, y que `default` sea alcanzable con `--load-voice` amplía el contrato sin romper a ningún cliente.

## Acelerar el decoder: las convoluciones de upsample son el primer objetivo

### Qué es

El hilo del decoder es co-crítico con el productor (Talker + Code Predictor). Ese hilo ejecuta el decoder (`SpeechDecoder`, en `sd_pool`) y además la etapa de estirado (`StretchSink`), que corre dentro de la entrega de cada chunk. Desglose en el equipo de referencia: servidor persistente, `-j 4`, semilla 4 y medianas de 3 corridas por cada texto del corpus de `BASELINE.md` §4, con los hashes de referencia reproducidos antes de medir:

| Etapa | ms por frame generado |
|---|---|
| Productor: Talker + Code Predictor | 47,8–49,1 (Talker 15,0–15,9; Code Predictor 31,9–33,6) |
| Hilo del decoder: decoder + estirado | 47,2–50,1 |
| Decoder solo (estirado en bypass) | 43,6–47,3 |
| Estirado (diferencia entre las dos filas anteriores) | 2,7–3,7 |

El tiempo de pared no cambia al quitar el estirado (diferencia ≤ 0,09 s por texto): hoy marca el ritmo el productor, pero el hilo del decoder está a su altura, así que acelerar solo una de las dos ramas apenas mueve la pared. El vaciado tras el último frame es de 173–250 ms y la cola máxima, de 4–8 frames (nunca más de un chunk). En locuciones largas cada frame entrega ~100 ms de audio, así que el hilo del decoder fija en ellas un techo de RTF de ~0,47, más el prefill y el vaciado, que son fijos; en esa medición `es-larga` dio 0,508.

Dentro del decoder, sobre el código vigente de `speech_decoder.rs` y de los kernels, los cuatro bloques de upsample concentran ~84 % del tiempo. Dentro de cada bloque residual, la `conv1` dilatada de 7 taps consume ~78 % (~50 % del decoder completo); es una convolución completa `[ch, ch, 7]`, no depthwise. El decoder mueve sus pesos a ~1,07 GB/s, muy por debajo del ritmo de un `matvec`, así que su límite son los FLOP de la convolución dilatada, no el bus.

### Por qué no se hace ahora

- No hay una palanca de kernel identificada: si el recurso saturado son los FLOP por segundo, bajar bytes no baja tiempo.
- Acelerar solo el decoder no reduce la pared mientras el productor siga en ~48 ms/frame.

### Cuándo retomarla

- Junto con una mejora del productor: cuando el Talker o el Code Predictor bajen el productor por debajo de ~47 ms/frame, el hilo del decoder pasa a marcar el ritmo, y cada ms que se le quite (al decoder o al estirado) baja la pared.

### Lo que ya está decidido

- Nada sobre la forma de la optimización.

### Lo que falta por analizar

- Si una formulación matricial de la convolución dilatada (im2col ya cubre `conv1` en los bloques 2–3) puede extenderse al resto de bloques sin cambiar el redondeo, y a qué ritmo de FLOP/s está realmente cada variante en el equipo objetivo.
- El reparto interno entre upsample y `conv1` exige instrumentar `speech_decoder.rs`: la línea `[HTTP] Desglose` del servidor solo da el total del hilo.

### Trabajo que supone

- Medir el desglose por etapas con la línea `[HTTP] Desglose` del servidor persistente. El coste del estirado se aísla con `rate` 4/3: con la compensación 0,75 de la voz, el ritmo efectivo queda en 1 y el estirado pasa a bypass, mientras la generación sigue idéntica.
- Instrumentar `speech_decoder.rs` por etapas, prototipar la formulación ganadora y decidirla con el protocolo de `BASELINE.md` §7 contra el baseline vigente.

## Desempaquetado Q4_0 sin `vinserti128`: procesar dos bloques por iteración

### Qué es

El desempaquetado del kernel Q4_0 usa inserciones de 128 bits; procesar dos bloques por iteración sin `vinserti128` es la única palanca que queda para acelerar el Code Predictor por la vía del kernel.

### Por qué no se hace ahora

- El margen realista medido de la familia es pequeño: −1,5 a −2,5 ms/frame en el CP (del orden de −0,02 a −0,03 de RTF).
- El hilo del decoder (decoder + estirado, 47,2–50,1 ms/frame) va a la par del productor (47,8–49,1 ms/frame), según el desglose de la entrada anterior. Si solo baja el CP, la pared baja como mucho hasta el ritmo de ese hilo: del orden de 1 ms/frame o menos.

### Cuándo retomarla

- Junto con una aceleración del hilo del decoder (entrada anterior), o cuando el CP vuelva a ser el único camino crítico tras un cambio de modelo o de hilos.

### Lo que ya está decidido

- El kernel está limitado por ALU, no por bus (medido directamente): el modelo de bytes por segundo no predice su techo. Toda propuesta debe medirse en Gpesos/s por kernel, no en GB/s.

### Lo que falta por analizar

- La formulación exacta del desempaquetado a dos bloques y su orden de suma (debe reproducir los mismos bits que la ruta vigente para no invalidar los hashes de referencia).

### Trabajo que supone

- Un kernel nuevo en `qwen-kernels/src/simd/` para las rutas afectadas, su espejo escalar y NEON con el mismo orden de suma, y la decisión con el protocolo de `BASELINE.md` §7.

## Acotar la KV del Talker en locuciones largas

### Qué es

La caché KV del Talker crece linealmente con la duración, y su tráfico acumulado, cuadráticamente: a 400 frames (410 posiciones con el prompt), cada paso lee ~44,8 MiB de K y V en BF16 (28 capas × 1024 × 2 bytes por tensor y posición), y es el único término del coste cuyo crecimiento cambia la ley con la longitud de la locución.

### Por qué no se hace ahora

- Las locuciones habituales del caso de uso (interpretación frase a frase) no llegan a longitudes donde el término domine; acotarla cambia la atención y exige validar calidad en textos largos.

### Cuándo retomarla

- Cuando existan síntesis largas recurrentes (>30 s) en el caso de uso real o el perfil por etapas muestre la KV como porción dominante.

### Lo que ya está decidido

- Nada sobre el mecanismo (ventana deslizante o sumidero de atención); cualquier acotación debe preservar el audio en las longitudes actuales o declararse como cambio de audio con su regeneración de hashes.

### Lo que falta por analizar

- El punto donde la KV supera al resto de términos en el equipo de referencia y el efecto de una ventana/sumidero sobre la calidad en textos largos. Escalado medido: el Talker pasa de 16,6 ms/f (282 frames) a 19,9 (814), 26,5 (1750) y 74,1 (7506), con el Code Predictor plano (~33→28 ms/f); un prototipo por compactación con sumidero (prompt y tokens de texto) reproduce los hashes publicados con el tope inactivo y baja el Talker a 23,8 ms/f a 2193 frames, pero en un texto de estrés de 24 frases repetidas la adherencia verbal por ASR se degrada tras la primera expulsión (353 frente a 254 palabras faltantes; limpieza idéntica). Se mantiene diferida hasta que existan locuciones largas reales y pueda validarse en texto variado.

### Trabajo que supone

- Medición de escalado con el protocolo de `BASELINE.md`, prototipo acotado en el Talker y decisión con textos largos de validación.
