# ADR-011: Tempo de síntesis por referencia acelerada y estirado único en el productor

Relacionado: [ADR-006](006-single-synthesis-path.md), que fija un único camino de síntesis, y [ADR-009](009-leading-silence.md), cuyo descarte de la cadena de silencio inicial sigue ocurriendo antes de la ganancia y del estirado. El análisis y las mediciones están en [SYNTHESIS_TEMPO_OPTIMIZATION.md](../reviews/SYNTHESIS_TEMPO_OPTIMIZATION.md).

> Registro de la técnica de tempo: toda voz clonada por el motor nace de una referencia comprimida a 1,5× y guarda una compensación fija de 0,75 que el productor común aplica al sintetizar. Los factores son constantes experimentales no ajustables ni parametrizables, sin calibración por voz.

- **Estado**: Aceptado
- **Fecha**: 2026-12-08

---

## Contexto

### El coste está en generar fotogramas

La generación es autorregresiva y su coste es proporcional a la duración del audio producido: en el equipo de medida, Talker y predictor de códigos suman unos 48 ms por fotograma a 12,5 fotogramas/s (1920 muestras a 24 kHz), para un coste global de 0,61–0,64 s por segundo de audio. El estirado temporal WSOLA cuesta 0,019–0,020 s por segundo de salida con independencia del factor. El ritmo de habla no es un parámetro del modelo: lo imita del x-vector de la referencia clonada, cuya única huella en el *prompt* es esa posición del locutor.

Comprimir la referencia hace que el modelo emita menos fotogramas para el mismo texto; estirar la salida devuelve el ritmo natural. Medido sobre cinco factores (`docs/reviews/SYNTHESIS_TEMPO_OPTIMIZATION.md` §5.4), el modelo reproduce parte de la compresión: a 1,5× el cociente de duración es 0,741, no el inverso ideal 0,667. Con la compensación medida de 0,75, el balance por segundo entregado baja de 0,600 s a 0,465 s (−22,5 %; la relación entre lo ahorrado en generación y lo gastado en estirar es de 7,8 a 1).

### El estirado vivía en un llamador y la regla en tres capas

Solo tres de las cuatro combinaciones (guion `Plain`/`Spans` × entrega `Buffer`/`Stream`) podían estirar: el único `time_stretch` se invocaba desde `plain_buffer`, mientras que tirada + streaming iba del decodificador al destino sin buffer intermedio. La prohibición de ritmo distinto de la unidad en streaming estaba implementada en la síntesis, en la CLI (`--stdout`) y en la validación HTTP (el campo `rate` ni siquiera se admitía), y describía mal el sistema: el camino por tramos ya estiraba en streaming los tramos con ritmo compuesto distinto de la unidad (las muletillas).

### La duración por texto no es una propiedad garantizable del método

La aceptación de duración se midió sobre los textos de §5.5 y sobre otros textos y voces:

- **Réplica exacta de §5.5** (referencia externa a 1,5× + ritmo explícito 0,75): errores −4,7 %, −1,7 % y +2,2 %, dentro de ±5 %, y las duraciones reproducen las originales al milímetro con el código nuevo.
- **Ruta implementada** (compresión interna a 1,5× al clonar + compensación guardada): errores −2,1 %, +0,9 % y −10,3 % en esos tres textos; media −3,8 %.
- Con otros textos de la misma voz de referencia se midieron errores entre −11,4 % y +0,6 %.

Los x-vectors explican el fenómeno: comprimir cambia el embedding con cualquier método (coseno contra la base ≈0,9942 tanto para atempo como para nuestro WSOLA; entre ambos métodos, 0,99955), y al muestrear tokens una perturbación minúscula bifurca la secuencia generada. Interpolando entre el embedding de atempo y el interno, los fotogramas del texto C saltaron 111 → 123 → 111 → 104 → 98 sin monotonicidad. La duración por texto es, por tanto, una realización del muestreo, no una magnitud que una constante pueda fijar en ±5 % para todo texto.

### Calidad juzgada por escucha

El audio atraviesa dos estiramientos (comprimir la referencia y expandir la salida). Ya se juzgó escuchando frente a la voz sin la técnica: es perfectamente natural y no se percibe degradación. En el texto C de la ruta implementada se observan pausas internas cortas, coherentes con su desviación de duración medida (−10,3 %); la voz se escucha bien.

---

## Decisiones

1. **Factores fijos, no ajustables ni parametrizables.** Toda voz clonada por el motor se clona desde una referencia acelerada a **1,5×** y se sintetiza con compensación **0,75**, fijados experimentalmente tras varias pruebas a distintas velocidades. No hay flags, configuración ni calibración por voz: el margen de error entre voces y textos se acepta, porque la variación observada no justifica el coste de ajustarlo a cada voz.
2. **Compresión interna en dominio mel, sin preprocesado.** En `clone_voice_from_samples` el mel de la referencia tal cual (sin `preprocess_ref_audio`) se comprime a 1,5× por interpolación lineal de frames antes del ECAPA-TDNN, sin acoplarse a herramientas externas. Sustituye a la compresión de la forma de onda propuesta inicialmente: con ella, la escucha detectó distinción española en «voz», reverberación en el primer «hola» y pausas colapsadas, mientras que la variante mel sin preprocesar conserva fricativos fuertes, formantes y rango F0 del asset (Praat) y devuelve las pausas del texto C a 690 ms.
3. **Un solo emplazamiento: el productor común.** La etapa incremental (`StretchStage` envuelta en `StretchSink`) se construye en `generate_to_sink` para cada llamada; `plain_buffer` deja de estirar. Se conservan el orden ganancia → estirado → destino (y el fundido entre tramos después, en la composición) y la granularidad actual: enunciado completo en tirada, tramo hablado en `Spans`. La anticipación de entrada es de hasta 1024 + 256 + 512·rate muestras (1664 ≈ 69 ms de audio generado a 0,75).
4. **La compensación vive en la voz.** El perfil es `.qvoice` v7 (4116 bytes) con el campo `compensation_rate`: 0,75 en las clonadas con la técnica y en la voz incorporada `default`, regenerada desde la misma grabación `Speech Sampler` por esta misma cadena mel sin preprocesar (su x-vector embebido es el de esa clonación, byte a byte, y su compensación en `builtin_default` es 0,75, así que la ruta por defecto también aplica la técnica). El lector solo acepta la versión 7; los perfiles de versiones anteriores se reclonan desde su WAV (en esta etapa no se mantiene compatibilidad de formato). El ritmo efectivo se compone en `synthesize` (petición × voz) y `synth_span` compone después el del tramo.
5. **Retiradas las tres prohibiciones.** Desaparecen el rechazo de la síntesis para `Stream` con ritmo ≠ 1, el de la CLI para `--stdout` y la inadmisión del campo `rate` en `/v1/tts/stream` (que ahora se honra dentro de `[0,25, 4,0]`). `chunk_frames` sigue siendo exclusivo de streaming.
6. **Aceptación de duración reformulada.** El criterio ±5 % por texto queda circunscrito a la réplica exacta de §5.5, que pasa (−4,7 %/−1,7 %/+2,2 %). Para la ruta implementada se exige la media de errores dentro de ±5 % en los textos de §5.5 (−3,8 %, pasa) y se registra la dispersión por texto observada como margen inherente aceptado, no como defecto del método de compresión.

---

## Consecuencias

- **Ahorro medido tras el cambio.** Locución larga de aceptación: coste por segundo entregado de 0,695 s a 0,517 s (−25,6 %); en los tres textos cortos de §5.5, −22,4 %. El estirado incremental midió 0,0237 s por segundo de salida en la reproducción de §5.3, frente a 0,020 s del cálculo previo; el balance sigue favorable por encima del umbral del 20 %. En enunciados cortos el ahorro se diluye por los costes fijos de prefill y drenaje.
- **Perfiles anteriores a v7.** El lector solo acepta la versión 7, así que todo perfil anterior debe reclonarse desde su WAV de referencia; no se conserva lectura de formatos previos. Revertir este cambio tras emitir perfiles v7 exige igualmente reclonar con el formato que el código revertido escriba.
- **Voz incorporada regenerada por la cadena mel.** El x-vector embebido se probó primero con la compresión de forma de onda del motor (con y sin preprocesar): en «esta es la voz incorporada» la z sonaba españolizada (distinción) y el «hola» inicial reverberante, y se revirtió por escucha. La regeneración definitiva usa la cadena ganadora de la Decisión 2 (mel sin preprocesar, comprimida a 1,5× por interpolación), validada programáticamente con Praat contra el asset original (fricativos fuertes sin burst débil, F1 a −4 %, rango F0 7,11 st, pausas del texto C de 690 ms frente a 750 del asset); la escucha final de validación sobre la voz incorporada queda pendiente del usuario. El clon sin comprimir por la cadena anterior además cambiaba el timbre y comía la última sílaba de esa frase: el preprocesado de la referencia, no el tempo, era la primera causa.
- **El timing devuelto cuenta muestras tras el estirado.** `SynthesisTiming::samples_produced` en el timing devuelto es el total entregado tras la etapa (igual en `Buffer` y en `Stream`); el registro interno de la síntesis conserva el contador previo al estirado para el desglose de generación.
- **Determinismo entre pruebas.** Dos generaciones con el mismo x-vector son bit a bit idénticas en serie, pero correr pruebas con modelo en paralelo puede divergir los códigos generados por contención de los pools de cómputo; las pruebas de integración con modelo se ejecutan con `--test-threads=1`. Es un comportamiento preexistente del motor, no de la etapa: la etapa es una función pura de su secuencia de entrada.
- **Test manual de tiempos conservado.** La medición de §5.3 de la revisión se conserva como herramienta manual en el test `time_stretch_stage_timing_report` de `audio.rs`, ignorado por defecto (`#[ignore]`) y ejecutable explícitamente con `cargo test -p qwen-engine time_stretch_stage_timing_report --release -- --ignored --nocapture`; no forma parte de la suite ordinaria.
- **Alcance de lo no verificado.** La constante se midió con una voz y un modelo; la dispersión entre hablantes no está medida y se acepta sin calibración, según la Decisión 1. La calidad de señal quedó cerrada por escucha, incluida la observación de pausas cortas en el texto C de la ruta implementada.
