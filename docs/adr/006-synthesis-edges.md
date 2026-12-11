# ADR-006: Bordes de la síntesis: inicio y final del audio entregado

> La síntesis entrega su audio sin la cadena de silencio inicial del modelo y completa el sonido que sigue al primer EOS: el principio y el final del audio son responsabilidad del motor, no del Talker.

## Decisión

### Inicio: descarte de la cadena de silencio inicial

1. **El Talker y el decodificador procesan todos los frames** y el calendario de chunks no cambia. El motor no entrega las muestras de los frames iniciales cuyo `code0` pertenece a `{1995, 215, 212, 1181, 462}`, desde el primero y mientras sigan perteneciendo; el primer frame que no pertenece termina el descarte, aunque después vuelva a salir uno de esos códigos. Cada tramo del marcado descarta su propia cadena (cada tramo es una síntesis con su propio *prefill*). El descarte ocurre en el hilo del decodificador, antes de la ganancia. `SynthesisTiming::leading_silence_frames` guarda cuántos frames se descartaron.
2. **La lista es una constante del checkpoint:** `LEADING_SILENCE_CODES: [i32; 5] = [1995, 215, 212, 1181, 462]` en `pipeline.rs`, junto a `EOS_HOLD_FRAMES` — son los ids que el códec de este checkpoint asigna al silencio digital, y el motor no tiene el codificador del códec para derivarlos al arrancar. La prueba `test_leading_silence_discard` (con el modelo real) falla si con la voz `default` en español la cadena deja de aparecer al principio y comprueba que lo descartado es exactamente la cadena inicial. Aquí la lista sí sirve porque solo reconoce un prefijo fijo que el modelo emite al arrancar: si un código de silencio no está en ella, se entrega audio de más (silencio), nunca de menos.
3. **Si la síntesis termina sin salir de la cadena, su audio se entrega entero** (`leading_silence_frames` vale 0), porque un tramo vacío sería un error de la composición. Si la síntesis se cancela o falla, no se entrega el audio apartado.
4. **El silencio que sigue a la cadena con otros códigos se conserva.** Recortarlo exigiría una lista incompleta o un umbral de energía que puede comerse consonantes suaves.
5. **El TTFA interno es la primera entrega no vacía tras el estirado** (el audio de la cadena no se entrega, así que no cuenta y el TTFA llega después de ella). El log muestra `Frames de silencio inicial descartados: <K>` antes de `Generados <N> frames (<S>s de audio)`, donde `N` son los frames generados y `S` los segundos de audio del decodificador antes del estirado.

### Final: retención tras el primer EOS y punto final del texto

6. **Retención de 2 frames tras el primer EOS** (`EOS_HOLD_FRAMES = 2` en `pipeline.rs`; cada frame son 80 ms): en el primer frame en que el muestreo devuelve `CODEC_EOS`, ese EOS se descarta y no entra en `prev_tokens`; se recalculan los logits de ese mismo frame con las mismas reglas bloqueando `CODEC_EOS` (logit `-1e30`) y se vuelve a muestrear con el mismo generador, sin reiniciarlo —ese es el primer frame retenido—; el EOS sigue bloqueado en el segundo retenido y tras entregarlo la síntesis termina sin otro paso del Talker. La retención nunca supera `max_frames` (si el primer EOS cae en el último frame permitido, se retiene uno). `SynthesisTiming::first_eos_frame` guarda el frame del primer EOS.
7. **La parada no depende de clasificar el silencio:** no hay lista de códigos de silencio ni puerta sobre ella para decidir cuándo terminar (la cobertura de los códigos del códec es parcial y una lista aprendida queda incompleta por construcción; cualquier error aquí recorta voz, no silencio).
8. **Punto final del texto sintetizado.** `plan_script` cierra el texto del enunciado completo —o el último tramo hablado, si hay marcado, ignorando las pausas posteriores— con la regla de `close_final_sentence` (`markup.rs`): espacios son todo `char::is_whitespace`; los signos de cierre son `"`, `'`, `»`, `”`, `’` y `)`; si el último carácter que no es espacio ni cierre es `.`, `!`, `?`, `…`, `。`, `！` o `？`, el texto no cambia; si es `,`, `;` o `:`, se sustituye por `.`; en cualquier otro caso se inserta `.` justo después de ese carácter (detrás de los signos de cierre), conservando los espacios finales detrás. Quien construye un `Script` directamente (API Rust, calentamiento del servidor, pruebas) no recibe el punto.
9. **Se conservan el refuerzo del EOS y la rampa de salida de 40 ms:** el refuerzo acota los textos muy cortos (donde el modelo apenas propone terminar) y la rampa actúa sobre el final ya retenido.

Los cuatro modos de entrega (CLI con `-o`, CLI con `--stdout`, `/v1/tts` y `/v1/tts/stream`) dan el mismo PCM.

## Justificación por valor

- **Inicio:** en español el silencio inicial baja de 480 a 40 ms de mediana y 27 de 36 síntesis empiezan con voz en ≤80 ms; en inglés, 18 de 18. Descartar no cambia el resto del audio (idéntico bit a bit tras la rampa de entrada en texto plano con ritmo efectivo 1), no introduce chasquidos y lo descartado no pasa de −96 dB. En el marcado, las pausas entre tramos se acercan a lo pedido. Prohibir la cadena al Talker se descartó porque obliga a un arranque que el modelo no elegiría y se oyó un chasquido.
- **Final:** con 2 frames retenidos, «Hola mundo» con voz clonada termina a −65 dB (con 1 frame queda cortado a −41 dB) y se oye completo; donde ya había silencio los frames retenidos siguen en silencio, así que la retención no hace hablar al modelo. Frente a terminar en el primer EOS, la retención solo afecta a los últimos 40 ms de ese final y añade hasta 160 ms. Los textos sin punto final cierran con entonación natural al añadirlo (3 de 3 anuncios escuchados).

## Límites vigentes

- La cadena de silencio no aparece en todas las síntesis (en inglés, en las frases que empiezan por «Hello» la voz arranca desde el frame 0); la constante de códigos es de este checkpoint y otro checkpoint u otra ruta de cálculo puede emitir otros ids —la prueba con el modelo avisa si deja de aparecer—.
- El silencio posterior a la cadena con otros códigos se conserva (regla 4).
- La retención de 2 frames sale de pocos casos con una semilla, no de un barrido; el punto final solo se escuchó en español, aunque la regla se aplica igual a los demás idiomas, y añade un token que puede hacer rechazar un texto justo en el límite de posiciones.
- La voz crepitante de la última sílaba es una limitación del modelo y no depende del punto final (ver la limitación conocida del ADR-005).
