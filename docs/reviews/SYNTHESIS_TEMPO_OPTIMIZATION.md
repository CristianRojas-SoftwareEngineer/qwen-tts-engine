# Optimización del tempo de síntesis

> Revisión del camino de síntesis de **Qwen TTS Engine**. Documenta una oportunidad de rendimiento
> y la deuda de consistencia que hay que corregir para aprovecharla. Tiene **dos objetivos de igual
> jerarquía**: reducir la inferencia necesaria por segundo de habla entregada, y hacer que todos los
> caminos de síntesis converjan en una sola implementación del procesado de audio. No es un registro
> de decisión: las decisiones que se adopten a partir de aquí van a `docs/adr/`.

## Tabla de contenidos

- [1. Resumen](#1-resumen)
- [2. Alcance, método y clases de afirmación](#2-alcance-método-y-clases-de-afirmación)
- [3. Estado actual del camino de síntesis](#3-estado-actual-del-camino-de-síntesis)
- [4. Deuda técnica identificada](#4-deuda-técnica-identificada)
- [5. Objetivo primero: rendimiento](#5-objetivo-primero-rendimiento)
- [6. Viabilidad de la tirada con entrega por partes](#6-viabilidad-de-la-tirada-con-entrega-por-partes)
- [7. Objetivo segundo: convergencia](#7-objetivo-segundo-convergencia)
- [8. Diseño propuesto](#8-diseño-propuesto)
- [9. Costes, límites y riesgos](#9-costes-límites-y-riesgos)
- [10. Lo que no está verificado](#10-lo-que-no-está-verificado)
- [11. Criterios de aceptación](#11-criterios-de-aceptación)

---

## 1. Resumen

El coste del motor está dominado por la generación, y la generación es proporcional a la **duración**
del audio: en el equipo de medida, el Talker consume unos 17 ms por fotograma y el predictor de
códigos unos 31 ms, a 12,5 fotogramas por segundo de audio (un fotograma cada 1920 muestras a
24 kHz; el cociente del registro, que incluye los frames de la cadena de silencio inicial descartados,
sube a ≈12,63 —véase la nota de §5.2—). El ritmo del habla no se puede pedir por
parámetro: se imita de la referencia con la que se clonó la voz.

Eso abre una palanca: **comprimir la referencia antes de clonarla** hace que el modelo emita menos
fotogramas para el mismo texto; **estirar la salida después** devuelve el audio a su ritmo natural.
Medido, el cambio reduce un **22,5 % el cómputo por segundo de habla entregada**, y la relación entre
lo ahorrado en generación (0,155 s) y lo gastado en estirar (0,020 s) es de **7,8 a 1** (6,8 a 1 en
términos netos).

Pero la palanca no puede implantarse sobre el diseño actual sin empeorarlo: hoy el estirado vive en
un llamador, su contrato está validado en tres capas y uno de los cuatro caminos de síntesis no
puede usarlo. Añadir la capacidad creando un segundo sitio donde estirar cumpliría el objetivo de
rendimiento y crearía deuda de inmediato.

Por eso el segundo objetivo tiene el mismo peso: **una capacidad, un emplazamiento, una
implementación**. El cambio no se considera completo si cumple el objetivo de rendimiento y no el de
convergencia.

---

## 2. Alcance, método y clases de afirmación

**Qué se revisó.** El camino de síntesis completo: las formas del guion, las formas de entrega, el
productor de audio, la interfaz de destino y sus implementaciones, y el contrato del parámetro de
ritmo en las capas que lo validan.

**Qué no se revisó.** Entrenamiento, cuantización, kernels de cómputo, decodificador de habla y
protocolo HTTP, salvo en lo que toca al contrato del ritmo.

**Clases de afirmación.** Las afirmaciones cuantitativas de este documento se marcan con una de estas
tres clases. Las descripciones del código y las propuestas de diseño no llevan marca porque no son
magnitudes: se contrastan leyendo el archivo que citan.

| Clase | Significado |
|---|---|
| **Leída** | Se comprobó en el código del motor, por símbolo y archivo. |
| **Medida** | Se obtuvo de una ejecución instrumentada, con método y condiciones declarados. |
| **Estimada** | Se deduce de las anteriores sin ejecución directa. Se marca como tal en la misma línea. |

**Entorno de medida.** Rust 1.96.0, cadena `x86_64-pc-windows-gnu`, OpenBLAS estático propio, equipo
de 8 núcleos físicos, 4 hilos de cómputo configurados en el motor, audio de trabajo mono a 24 kHz.
Las cifras de este documento valen para ese entorno; otras condiciones requieren repetir el método.

---

## 3. Estado actual del camino de síntesis

### 3.1 La superficie

La síntesis tiene una única entrada pública, `Synthesizer::synthesize`, con dos ejes
independientes.

**Qué decir.** Un guion es `Plain(texto)` —una tirada— o `Spans(lista)` de
`SpanSpec::Utterance { text, is_filler, rate, volume }` y `SpanSpec::Pause { seconds }`
(`qwen-core/src/markup.rs`). La forma la decide `plan_script(texto, MarkupMode)`: `Literal` (solo la
CLI con `--no-compose`) produce siempre una tirada, con las marcas leídas como texto; `Auto` (CLI sin
la flag y HTTP siempre) produce tramos solo si `has_markup` detecta `|`, `[pause…]`/`[break…]`,
`[<n>]` o una macro de muletilla —un *tag* desconocido no cuenta y el texto queda como tirada—. En
los tramos ordinarios que produce el analizador, `rate` y `volume` valen 0,0 como centinela de
«heredar los de la petición»; solo las muletillas (macros `[hmm]`, `[uhm]`, …) llevan ritmo y volumen
propios, que `synth_span` compone multiplicativamente con los de la petición (`compose.rs`).

**Cómo entregarlo.** `Delivery::Buffer` devuelve el audio completo en memoria.
`Delivery::Stream` lo escribe en trozos hacia un `AudioSink`.

Dos formas de guion por dos formas de entrega dan **cuatro combinaciones**. Las cuatro son
alcanzables desde las entradas existentes, aunque no haya una entrada por combinación: la forma del
guion la decide el marcado del texto y la forma de entrega la decide la naturaleza de la entrada, de
modo que cada entrada puede producir más de una combinación.

### 3.2 El recorrido del audio

El productor común es `generate_to_sink`: recibe el trabajo, el texto y un destino, escribe las
muestras conforme el decodificador las produce y cierra el destino al terminar.

La interfaz de destino tiene dos métodos: `write_samples(&[f32])` y `finish()`. Existen dos
implementaciones en producción: una que acumula las muestras en memoria, y `EdgeRampSink`, que aplica
las rampas de borde —5 ms de entrada y 40 ms de salida, con retención de la cola— y entrega bytes a
un escritor.

La ganancia se aplica dentro del productor (`deliver` en `pipeline.rs`), justo antes del destino y
antes de cualquier post-proceso, con saturación a [-1, 1]. Las rampas de borde (5 ms de entrada y
40 ms de salida, acotadas a la mitad del audio) se aplican sobre el audio final: en `Stream`, dentro
de `EdgeRampSink`; en `Buffer`, al codificar el WAV con `encode_wav_bytes` —el `MemorySink` no las
aplica—, con resultado bit a bit idéntico en ambos caminos.

### 3.3 Dónde se aplica hoy el estirado

Existe una sola función, `time_stretch`, y un solo sitio que la invoca: `plain_buffer`, que genera el
audio de una tirada o de un tramo y, si el ritmo no es la unidad, lo estira antes de devolverlo.

La composición por tramos (`compose_spans` en `compose.rs`) llama a `plain_buffer` una vez por cada
tramo hablado —las pausas no generan audio—, de modo que cada tramo con ritmo compuesto distinto de
la unidad se estira en memoria y luego se escribe al destino, sea completo o por partes (hoy, en las
entradas reales por partes, ese caso es el de las muletillas con `rate` propio: el ritmo de la
petición está bloqueado en las tres capas de §3.4). Cuando dos tramos hablados son consecutivos se
inserta entre ellos una pausa automática (`compose_pause_s`, 0,12 s por defecto) salvo junto a una
muletilla; las pausas explícitas `Pause` escriben su silencio tal cual, y junto a una muletilla —el
tramo actual o el anterior— los tramos se unen con un fundido cruzado de 45 ms, para lo que
`SeamWriter` retiene siempre las últimas 45 ms emitidas.

Con eso, el estado real es:

| Combinación | ¿Se estira? | Motivo |
|---|---|---|
| Tirada + completa | Sí | el llamador estira el enunciado completo |
| Tramos + completa | Sí | cada tramo hablado pasa por el llamador |
| Tramos + por partes | Sí | cada tramo con ritmo ≠ 1 se estira en memoria antes de escribirse |
| Tirada + por partes | **No** | el audio va del decodificador al destino sin buffer intermedio |

### 3.4 El contrato del ritmo, tal como está implementado

El ritmo es un campo de la petición de síntesis (`SynthesisRequest.rate`). El rango admitido, 0,25 a
4,0, lo imponen las fronteras de aplicación —un `RATE_RANGE` compartido por CLI y HTTP
(`qwen-app/src/request.rs`)— y lo vuelve a acotar `time_stretch`, y también `synth_span` para el
ritmo compuesto; el propio `synthesize` no comprueba el rango, solo usa tolerancias de igualdad
(|rate − 1| > 10⁻⁴). La prohibición de combinar ritmo distinto de la unidad con la entrega por partes
está validada hoy en **tres capas**:

1. La propia síntesis rechaza ritmo distinto de la unidad con entrega por partes, con un error
   explícito. Mira solo el ritmo de la petición, también con guion de tramos.
2. La CLI rechaza la combinación de ritmo distinto de la unidad con salida estándar (`--stdout`).
3. La validación de la petición HTTP rechaza el campo de ritmo cuando la petición es de streaming
   —aunque valga 1,0: la lista estricta de campos lo devuelve como desconocido—.

Las tres son coherentes entre sí. El problema no es su corrección de hoy, sino su número.

---

## 4. Deuda técnica identificada

Las cinco entradas siguientes no son observaciones marginales: **constituyen el segundo objetivo** y
su corrección forma parte del alcance de este cambio.

### 4.1 La misma regla escrita en tres capas

**Síntoma.** Una sola decisión —que el ritmo no se combina con la entrega por partes— está
implementada en tres sitios de validación distintos.

**Causa.** Cada capa protege su propia puerta de entrada en lugar de apoyarse en una garantía del
núcleo.

**Consecuencia.** Mientras las tres digan lo mismo no hay daño visible; el día que una cambie sin las
otras, la misma petición se comportará distinto según se invoque por la CLI o por el servidor, y
nada fallará para avisarlo.

### 4.2 La etapa de audio vive en un llamador

**Síntoma.** El estirado se aplica en el punto que genera el audio de un enunciado, no en el
productor común.

**Causa.** El post-proceso se añadió donde resultaba cómodo, sobre un buffer ya completo.

**Consecuencia.** Es la causa —no el síntoma— de que una de las cuatro combinaciones no pueda tener
estirado: no existe un punto compartido donde colocarlo. También impide razonar sobre el orden del
procesado en un único lugar.

### 4.3 El contrato declarado es más estrecho que el real

**Síntoma.** El error de la capa de síntesis afirma que el ritmo no se puede combinar con la entrega
por partes, pero el camino por tramos sí estira en *streaming* los tramos cuyo ritmo compuesto es
distinto de la unidad —en la práctica, hoy, las muletillas con `rate` propio (p. ej. `[hmm]`, 0,88)—:
cada uno de esos tramos se estira en memoria y luego se entrega por partes.

**Causa.** La comprobación mira el ritmo de la petición, mientras que el ritmo de cada tramo se
compone por separado en `synth_span` (petición × tramo, acotado a [0,25, 4,0]) y no pasa por ella.

**Consecuencia.** El mensaje de error describe mal el sistema. Quien lo lea concluirá que estirar por
partes es imposible, cuando lo que es imposible es una forma concreta de pedirlo.

### 4.4 Dos granularidades sin declarar

**Síntoma.** Con guion de una tirada se estira el enunciado completo; con guion troceado se estira
tramo a tramo.

**Causa.** No hay una decisión escrita; la granularidad es consecuencia de dónde se colocó la etapa.

**Consecuencia.** Con ritmo distinto de la unidad, las pausas entre tramos no se estiran y cada tramo
recibe su propio tratamiento de ventana. Puede ser lo deseable, pero hoy no está declarado ni
probado como comportamiento intencionado.

### 4.5 Producción y política mezcladas

**Síntoma.** En la orquestación de `plain_buffer`, la producción encadena sin etapa separada la
ganancia (aplicada dentro de `generate_to_sink`) y el estirado (aplicado en `plain_buffer` al volver).

**Causa.** El post-proceso no se separó del productor.

**Consecuencia.** Añadir cualquier etapa nueva invita a repetir el patrón en cada llamador, que es
exactamente cómo se acumulan las divergencias que este documento quiere eliminar.

---

## 5. Objetivo primero: rendimiento

### 5.1 El mecanismo

La generación es autorregresiva y avanza por fotogramas; el número de fotogramas es proporcional a la
duración del audio producido. El coste por fotograma es fijo y alto comparado con cualquier
procesado posterior de la señal.

El ritmo con que el modelo habla no es un parámetro: lo imita de la referencia de clonación, cuya
única huella en el *prompt* es el x-vector del locutor que el codificador de hablante extrae de su
espectrograma mel (posición `Speaker` de la sección 2 del *prompt*, en `prompt.rs`). Por tanto:

> Si la referencia está comprimida en el tiempo, el modelo imita un habla más rápida, emite menos
> fotogramas para el mismo texto y hace menos inferencia. Estirar la salida después devuelve la
> duración natural.

El intercambio es favorable porque generar un fotograma es mucho más caro que estirar el audio que
ese fotograma habría durado.

### 5.2 Coste de generar (**medida**)

Del registro del propio motor en el equipo de medida, para locuciones de 33,5 a 45,5 s de audio:

| Magnitud | Valor |
|---|---|
| Talker | 16,4 – 18,5 ms por fotograma |
| Predictor de códigos | 30,2 – 31,2 ms por fotograma |
| Fotogramas por segundo de audio entregado (cociente del registro) | 12,62 – 12,67 |
| Prefill (una vez por enunciado) | 135 – 179 ms |
| Drenaje final | 221 – 281 ms |
| **Coste global de generación** | **0,61 – 0,64 s por segundo de audio** |

El prefill y el drenaje son costes fijos por enunciado; el resto es proporcional a la duración. Para
enunciados muy cortos, el coste fijo diluye la ganancia de este objetivo. La tasa del códec es
exactamente 12,5 fotogramas/s (1920 muestras a 24 kHz); el cociente de la tabla sale mayor porque el
`frames` del registro incluye los frames de la cadena de silencio inicial que el decodificador
descarta —generados, no entregados—, mientras que los segundos cuentan solo el audio entregado.

### 5.3 Coste de estirar (**medida**)

Medido sobre la propia función del motor, compilada con su cadena, procesando 32,08 s de habla
sintetizada a 24 kHz mono, cinco repeticiones, mediana del tiempo de proceso:

| Ritmo | Salida | Cómputo | Por segundo de entrada | **Por segundo de salida** | Velocidad |
|---|---:|---:|---:|---:|---:|
| 0,741 (expandir) | 43,264 s | 0,870 s | 0,0271 s | **0,0201 s** | ×37 |
| 1,5 (comprimir) | 21,397 s | 0,413 s | 0,0129 s | **0,0193 s** | ×78 |
| 2,0 (comprimir) | 16,064 s | 0,308 s | 0,0096 s | **0,0192 s** | ×104 |
| 1,0 | 32,080 s | 0,0004 s | — | — | no hace trabajo |

La función devuelve la entrada sin tocarla cuando el ritmo es la unidad. Su coste es **proporcional a
la longitud de la salida**, no a la de entrada: 0,019–0,020 s por segundo generado, con
independencia del factor. Por eso la columna «por segundo de entrada» parece crecer al bajar el
ritmo —al bajar el ritmo se genera más audio por cada segundo de entrada— mientras la columna «por
segundo de salida» se mantiene. Es la segunda la que importa para el balance, porque el habla
entregada es la salida.

### 5.4 Relación entre compresión de la referencia y duración (**medida**)

Se prepararon cinco referencias comprimidas a factores conocidos con una herramienta externa de
estiramiento que conserva el tono, para fijar el factor con independencia de la implementación del
motor. Cada una se clonó con el modo de clonación del motor, y se sintetizaron tres textos en
español con semilla fija. Cociente de duración respecto de la voz sin comprimir:

| Referencia | Texto A | Texto B | Texto C | Media |
|---|---:|---:|---:|---:|
| 1,10× | 0,906 | 0,949 | 0,928 | 0,927 |
| 1,20× | 0,840 | 0,898 | 0,862 | 0,867 |
| 1,30× | 0,745 | 0,847 | 0,833 | 0,809 |
| 1,40× | 0,802 | 0,764 | 0,746 | 0,771 |
| 1,50× | 0,717 | 0,739 | 0,768 | **0,741** |

El modelo reproduce solo parte de la compresión: el cociente no es el inverso del factor. A 1,5×, la
reducción de duración observada (1 − 0,741 = 0,259) es ≈78 % de la ideal (1 − 1/1,5 = 0,333), y la
pendiente ajustada (−0,468) es cerca de la mitad de la del inverso en el origen (−1). Ajustando los
valores medios:

> cociente de duración ≈ 0,963 − 0,468 × (factor − 1), con un residuo máximo de 0,014

El ajuste se da como descripción de la tendencia, no como ley de la que deducir la compensación: la
constante que se adopta se mide directamente, como muestra 5.5.

### 5.5 Validación de la compensación (**medida**)

Con la referencia a 1,5×, se sintetizaron los tres textos aplicando un ritmo de compensación y se
comparó la duración con la de la voz sin comprimir:

| Texto | Natural | Acelerada | Ritmo 0,742 | Error | Ritmo 0,75 | Error |
|---|---:|---:|---:|---:|---:|---:|
| A | 8,480 s | 6,080 s | 8,171 s | −3,6 % | 8,085 s | −4,7 % |
| B | 12,560 s | 9,280 s | 12,480 s | −0,6 % | 12,352 s | −1,7 % |
| C | 11,040 s | 8,480 s | 11,413 s | +3,4 % | 11,285 s | +2,2 % |

Dos conclusiones operativas:

- Una constante de compensación basta para devolver el ritmo natural con un error de pocos puntos
  porcentuales. El cociente medio medido para un factor de 1,5 es 0,741. La constante que adopta el
  diseño es **0,75**, un valor redondo cuyo error medido es −4,7 %, −1,7 % y +2,2 % en los tres
  textos: 1,1 puntos de sesgo medio más que 0,742 y una dispersión equivalente —6,9 puntos entre los
  extremos frente a 7,0—.
- **El inverso del factor no sirve como compensación.** Usar 0,667 con una referencia a 1,5× deja
  las frases entre un 7,5 % y un 15,2 % más largas que el habla natural (media: +11,1 %; sale de
  dividir la duración «Acelerada» entre 0,667), porque el modelo solo reproduce parte del ritmo de la
  referencia. La compensación se mide; no se deduce.

### 5.6 El balance (**calculado sobre medidas**)

Por cada segundo de habla entregada a ritmo natural, con referencia a 1,5× y compensación 0,75. El
coste de estirar se toma de la columna «por segundo de salida» de 5.3 (0,020 s), que no depende del
factor. La tabla toma un coste de generación de 0,600 s por segundo, ligeramente por debajo del
intervalo medido en 5.2 (0,61–0,64); con ese intervalo el ahorro queda entre el 22,6 % y el 22,8 %:

| Concepto | Sin técnica | Con técnica |
|---|---:|---:|
| Audio generado | 1,000 s | 0,741 s |
| Coste de generar | 0,600 s | 0,445 s |
| Coste de estirar | — | 1,000 × 0,020 = 0,020 s |
| **Total** | **0,600 s** | **0,465 s** |

**Ahorro: 0,135 s por segundo entregado, un 22,5 %.** Lo ahorrado en generación (0,155 s) frente a lo
gastado en estirar (0,020 s) da una relación de **7,8 a 1** (6,8 a 1 en términos netos, contando solo
el ahorro final de 0,135 s).

En el extremo de la clonación, comprimir una referencia de 30 s produce 20 s de audio comprimido, que
cuestan 20 × 0,019 = **0,39 s, una sola vez por voz**.

---

## 6. Viabilidad de la tirada con entrega por partes

**Qué se exige.** Al terminar el cambio, las cuatro combinaciones sintetizan con una referencia
acelerada y entregan el audio a su ritmo natural (véase 7.3). Hoy esa estrategia no existe en ninguna:
lo que tres combinaciones ya pueden hacer es aplicar el estirado de salida (§3.3). Esta sección
establece que la cuarta —texto de una tirada con entrega por partes— podrá hacerlo sin rehacer el
camino.

**Qué no es el obstáculo.** No es la entrega por partes. El camino por tramos entrega por partes y
estira, hoy, en producción: cada tramo con ritmo compuesto ≠ 1 se estira en memoria y se escribe al
destino dentro de la composición. Lo que falta en la tirada no es el streaming, sino un punto en su recorrido donde el audio
exista como buffer, porque va del decodificador al destino sin pasar por ninguno. La limitación es de
emplazamiento, no de modo de entrega.

**Los tres hechos que lo establecen**, leídos en el código:

1. **La función de estirado ya es una máquina de estados por dentro.** Su bucle lleva tres variables
   de posición (`xs`, `oy`, `nominal`) y procesa ventana a ventana; para trabajar en flujo necesita
   que ese estado sobreviva entre llamadas —con el buffer de entrada aún no consumido y la región de
   solapamiento en curso— y que la normalización por solapamiento se haga sobre regiones ya cerradas
   en vez de al final del buffer completo, distinguiendo «aún no ha llegado» de «fin de la entrada» al
   buscar la siguiente ventana. Es una conversión, no una reescritura.
2. **La interfaz de destino ya tiene la forma adecuada.** Dos métodos —escribir y cerrar— y dos
   implementaciones en producción. Una etapa que envuelva un destino es el patrón que el motor ya
   usa, no uno nuevo.
3. **Estirar y entregar por partes ya conviven en este motor.** El camino por tramos con `Stream` ya
   estira en producción los tramos con ritmo compuesto ≠ 1 (hoy, las muletillas) antes de
   escribirlos. La coexistencia está demostrada aquí, no es una hipótesis sobre otro sistema.

**Parámetro de diseño: hay que mirar por delante, y cuánto depende del ritmo.** El estirado necesita
ver las ventanas candidatas completas para elegir dónde empalmar. Con la geometría actual —ventana
de 1024 muestras, salto de síntesis de 512 y búsqueda de ±256 alrededor del avance nominal
512·rate— decidir la siguiente ventana exige hasta **1024 + 256 + 512·rate muestras de entrada**: con
el ritmo de diseño de 0,75 son **1664 muestras, ≈69 ms de audio generado** (el primer salto de
512 muestras ya se cierra con la primera ventana; cada salto siguiente exige haber recibido las
candidatas de la búsqueda siguiente). De ahí salen dos consecuencias que el diseño asume y que son
aritmética de la geometría: la etapa trabaja con ese colchón de entrada por delante de la emisión, y
al cerrar hay que vaciarlo. El coste de cómputo está en la tabla de 5.3.

**Conclusión.** La cuarta combinación puede aplicar la estrategia completa con los medios que el
motor ya tiene. No hay ningún obstáculo de diseño que la deje fuera.

---

## 7. Objetivo segundo: convergencia

### 7.1 Qué cuenta como divergencia justificada

Para que el criterio sea aplicable y no una expresión de deseo, se fija la definición:

> Una diferencia de comportamiento entre caminos de síntesis es **deuda** salvo que cumpla las tres
> condiciones siguientes: corresponde a una diferencia real del comportamiento observable, está
> declarada en el contrato del camino, y existe una prueba que la fija.

Con esa definición, la ausencia de estirado en la tirada con entrega por partes es, hoy, una
divergencia **no justificada**: el comportamiento observable no la exige —el camino por tramos
demuestra que estirar y entregar por partes son compatibles—, no está declarada como decisión sino
como error de una validación, y no tiene prueba que la fije como intencionada.

### 7.2 Divergencias que este cambio elimina

| Divergencia | Cómo se elimina |
|---|---|
| La regla del ritmo en tres capas de validación | Queda una sola validación, en el núcleo |
| La etapa de audio en un llamador | Se traslada al productor común |
| Producción y política en el mismo punto | El llamador vuelve a producir; el procesado vive en la etapa del destino |
| Granularidad no declarada | Se declara y se prueba |

### 7.3 Invariantes que deben cumplirse al terminar

- **Las cuatro combinaciones aplican la estrategia completa.** Cada una, por separado, sintetiza con
  una referencia acelerada y devuelve el audio a su ritmo natural. Ninguna queda fuera y ninguna
  tiene una variante propia. Este invariante es la obligación; los demás son su consecuencia.
- **Una sola implementación del estirado**, usada tanto para comprimir la referencia al clonar como
  para expandir la salida al sintetizar. Si fueran dos, se calibrarían contra sí mismas y la deriva
  sería invisible hasta que el audio sonara mal.
- **Un solo emplazamiento**: el productor común, de modo que ningún camino pueda saltárselo.
- **Una sola validación** del contrato del ritmo, en el núcleo, y ninguna capa que la duplique.
- **Ninguna etapa de audio nueva en un llamador.**

### 7.4 El mecanismo que impide la reaparición

Una prueba de equivalencia entre las cuatro combinaciones sobre un mismo enunciado:
`Plain(texto)` frente a `Spans([Utterance { texto }])` construido por programa —un solo tramo
hablado, sin pausas ni muletillas—, misma semilla y misma voz, en entrega completa y por partes,
exigiendo la misma duración y muestras equivalentes. Un guion de varios tramos no tiene equivalente
`Plain` —cada tramo se genera con su propio *prefill* frío—, así que la prueba entre formas solo
puede formularse sobre un enunciado único.

Hoy existe una parte de esa prueba: `test_buffer_and_stream_deliver_same_pcm_and_clone_bytes`
(`synthesis_paths_tests.rs`) compara `Buffer` y `Stream` a ritmo unidad para `Plain` y para `Spans`
por separado, con el mismo PCM tras las rampas de borde. No existe con ritmo ≠ 1 —donde un camino
rechaza y otro estira solo los tramos con ritmo compuesto ≠ 1—, ni fija la igualdad entre
`Plain(texto)` y `Spans([texto])`, que a ritmo unidad sí producen el mismo audio pero hoy ninguna
prueba lo exige. Después del cambio podrá exigirse en las dos situaciones, y su función es
disciplinaria: fallará el día que alguien vuelva a colocar una etapa en un llamador o añada un camino
que no herede la del productor común.

---

## 8. Diseño propuesto

El criterio es uno —**una capacidad, un emplazamiento, una implementación**— y los pasos se derivan
de él. Cada paso cierra además una deuda concreta.

### 8.1 Estirado incremental

Convertir la función actual en una etapa con estado: conservar posición y fase de solapamiento entre
llamadas, emitir lo que ya puede cerrarse y vaciar el colchón al terminar.

*Cierra:* la imposibilidad de estirar sin buffer completo.

### 8.2 La etapa dentro del productor común

Un destino envolvente que estira y reenvía, construido por el productor común en cada llamada. La
ganancia se sigue aplicando en `deliver`, justo antes de esta etapa, conservando el orden actual
ganancia → estirado → destino (y, en `Spans`, el fundido entre tramos sigue operando después, en
`compose_spans`). La granularidad resultante es la que ya existe: un enunciado completo cuando el
guion es una tirada, un tramo cuando está troceado.

*Cierra:* la etapa en el llamador, y da la capacidad al camino que no la tenía sin código propio.
*Conserva:* el comportamiento de las tres combinaciones que hoy funcionan.

### 8.3 Eliminación de las tres validaciones

Con la etapa en el productor común, la restricción deja de ser cierta en todas las combinaciones, de
modo que las tres validaciones sobran. **Deben eliminarse en este mismo cambio**: dejarlas sería
conservar una regla que ya no describe el sistema.

*Cierra:* la regla duplicada en tres capas y el contrato más estrecho que el real.

### 8.4 El factor de compensación en el perfil de voz

El factor se guarda con la voz, no en la petición. Si dependiera de que cada llamador pase un ritmo,
reaparecería el problema de las tres copias: quien se olvide sintetiza a otro ritmo. Guardado en la
voz, el motor lo aplica al cargarla y todas las combinaciones lo heredan sin que nadie lo pida.

El ritmo de la petición se conserva como ajuste de usuario y se compone sobre la compensación de la
voz —en un solo punto, coordinado con el *clamp* a [0,25, 4,0] que hoy aplica `synth_span` al componer
petición × tramo y que `time_stretch` reaplica al final—. El formato del perfil de voz es hoy
`.qvoice` versión 6: un registro fijo de 4112 bytes (*magic*, *version*, *enc_dim*, x-vector de 1024
`f32` y *lang_id*; `qvoice.rs`), y su lector rechaza cualquier otra versión o byte sobrante pidiendo
reclonar. Añadir el factor (un `f32`, 4116 bytes) exige la versión 7 como único formato que el lector
acepta; los perfiles de versiones anteriores se reclonan desde su WAV de referencia. La voz incorporada `default` no es un `.qvoice`
sino un x-vector suelto incrustado en el binario (`Voice::builtin_default`): el diseño debe declarar
su compensación —la unidad, si su referencia no se comprimió— en vez de darla por cubierta por el
formato.

*Cierra:* la posibilidad de que la corrección dependa de la disciplina de cada llamador.

### 8.5 Factor fijo de compensación

El factor no se calibra por voz: es una constante del diseño. Toda voz clonada por el motor se clona
desde una referencia acelerada **1,5×** y se sintetiza con un ritmo de compensación de **0,75** (la
voz incorporada `default` no pasa por la clonación del motor; véase §8.4). Los dos valores se fijan
con las mediciones de 5.4 y 5.5 y solo se revisan si aparece evidencia de que alguna voz se desvía
más allá de la tolerancia.

Con eso, el paso de clonación no gana un paso de calibración: comprime la referencia con el mismo
en el dominio mel a 1,5× y sin preprocesar la señal —en las mediciones de §5.4 la referencia
externa ya comprimida en forma de onda entraba por el camino habitual—, la pasa por el codificador de
hablante y escribe el perfil con la compensación fijada. El único trabajo añadido es esa compresión
(0,39 s una vez por voz para una referencia de 30 s, §5.6). No hay síntesis de prueba ni medición por
voz.

*Coste asumido y aceptado:* la dispersión entre hablantes distintos no está medida (véase §10) y se
acepta: los dos factores son constantes experimentales fijas —no ajustables, no parametrizables y sin
calibración por voz—, porque la variación esperada entre voces no justifica la complejidad de
ajustarlos a cada voz.

### 8.6 Prueba de equivalencia

La descrita en 7.4, como criterio de aceptación del cambio y como protección permanente.

---

## 9. Costes, límites y riesgos

**Latencia.** La etapa necesita mirar por delante para decidir cada ventana: hasta 1024 + 256 +
512·rate muestras de entrada (1664 ≈ 69 ms de audio generado con el ritmo de diseño 0,75; véase §6).
Es el único coste de latencia nuevo y es consecuencia de la geometría actual del estirado; reducirlo
exigiría ventanas o búsqueda más cortas, con menos calidad de empalme. En las entradas reales por
partes, el primer *chunk* del decodificador (2 frames) y la retención de `EdgeRampSink` (nada hasta
acumular 80 ms; cola de 40 ms) ya dominan el primer byte, así que el retraso percibido del primer
envío puede quedar enmascarado por esas etapas.

**Cómputo.** El estirado añade 0,020 s por segundo entregado y la generación ahorra 0,155 s. El
balance es favorable en una relación de 7,8 a 1 entre lo ahorrado y lo gastado, pero solo mientras la
generación sea el cuello de botella y el coste por fotograma se mantenga en el orden medido.

**Calidad de la señal.** El audio atraviesa dos procesos de estiramiento: uno al comprimir la
referencia —que afecta a lo que el modelo imita— y otro al expandir la salida. La degradación
resultante ya se juzgó escuchando, frente a la voz sin la técnica: el resultado es perfectamente
natural y no se percibe degradación. Queda cerrada como no-preocupación.

**Enunciados cortos.** El prefill y el drenaje son costes fijos por enunciado; en frases muy cortas,
la ganancia proporcional se diluye y el balance empeora.

**Riesgo principal del diseño.** Que el factor acabe guardándose en la petición en lugar de en la
voz. Funcionaría para el llamador que lo pase y dejaría a los demás sintetizando a otro ritmo: es la
misma divergencia que este documento quiere eliminar, reintroducida por otra puerta.

**Dispersión entre hablantes no medida y aceptada.** La constante de compensación se midió con una
sola voz y se aplica a todas. Una voz cuya respuesta al ritmo de la referencia difiera de la medida
devolverá un audio algo más rápido o más lento que su habla natural. No es un fallo del mecanismo:
es el margen asumido de las constantes fijas de §8.5, que no se ajustan por voz.

---

## 10. Lo que no está verificado

**La relación de 5.4 y la constante de 0,75 se midieron con una sola voz y un modelo, y se aplican a
todas las voces.** Con esa voz, los errores por texto van de −4,7 % a +2,2 %, esto es, unos 3,5
puntos a cada lado. La dispersión **entre hablantes distintos no está medida y no se va a medir para
calibrar**: tras varias pruebas a distintas velocidades se fijaron experimentalmente 1,5× y 0,75 como
constantes no ajustables ni parametrizables, y el margen entre voces se acepta sin ajuste por voz —
se asume que no variará significativamente, y ajustarlo añadiría complejidad a cambio de muy poco
valor—. Si otra voz respondiera al ritmo de la referencia de forma distinta, se manifestaría como un
habla algo más rápida o más lenta que la natural, no como un fallo.

**El coste por fotograma procede del registro del propio motor**, no de una medición independiente.
Es consistente con el rendimiento global que el mismo registro informa (0,61–0,64 s por segundo de
audio), pero no se ha contrastado con un instrumento externo. Además, el «Talker» del registro es
solo el tiempo de `talker_step`: no incluye `talker_codec_logits` ni `build_step_embed` de cada
fotograma, así que las cifras por fotograma de §5.2 son una cota inferior del coste del hilo
principal.

---

## 11. Criterios de aceptación

El cambio se considera completo solo si cumple **los dos bloques**. Cumplir el de rendimiento sin el
de convergencia no cierra el cambio.

### Rendimiento

- La inferencia por segundo de habla entregada baja **al menos un 20 %**, medido con el método de 5.2
  y 5.3 sobre las mismas condiciones.
- La duración del audio final queda dentro de **±5 %** de la duración del habla natural de la misma
  voz, en los textos de prueba de §5.5 (la voz medida; las demás voces aceptan su margen sin
  calibración, según §10). El valor medido con la constante de 0,75 llega a −4,7 % en el peor caso,
  así que el margen de la tolerancia sobre la medición es estrecho a propósito: si el cambio lo
  empeora, se sabrá.
- La anticipación de la entrada no supera lo que fija la geometría de §6: 1024 + 256 + 512·rate
  muestras (1664 ≈ 69 ms de audio generado para el ritmo de diseño 0,75).

### Convergencia

- **Cada una de las cuatro combinaciones, probada por separado,** sintetiza con una referencia
  acelerada y entrega el audio a su ritmo natural. No se admite ninguna combinación sin la
  capacidad, ni con una variante propia.
- Existe **una sola** implementación del estirado, y es la que usan tanto la compresión de la
  referencia como la expansión de la salida.
- Existe **una sola** validación del contrato del ritmo, y ninguna capa por encima la duplica.
- Ninguna etapa de estirado de la síntesis se aplica fuera del productor común (la compresión de la
  referencia al clonar comparte implementación, pero vive en la clonación, no en la síntesis; el
  fundido entre tramos y las rampas de borde conservan su sitio actual).
- Las cuatro combinaciones producen la misma duración y muestras equivalentes para el mismo
  enunciado (`Plain` frente a `Spans` de un solo tramo hablado), la misma semilla y la misma voz,
  según la prueba definida en §7.4.
- Ningún camino nuevo de síntesis puede añadirse sin heredar la etapa, y la prueba de equivalencia
  lo detecta.

---

## 12. Índice de evidencia conservada de la búsqueda del estirador

El comportamiento actual del estirador (suavizado espectral previo dentro de `StretchStage` y
empalme en haz de 8 trayectorias con retardo acotado) está decidido y evidenciado en
[ADR-011](../adr/011-synthesis-tempo.md) (Decisión 7). Los experimentos que lo sustentan vivieron
en `C:\Users\Cristian\AppData\Local\Temp\opencode\tempo-focus\` y `tempo-baseline\`; tras la
limpieza se conserva allí únicamente la evidencia resumida (informes, JSON, registros y scripts
pequeños) y los insumos de la verificación final, y se han eliminado los artefactos regenerables
(compilaciones `target/`, ejecutables y librerías de arneses, WAV de síntesis y cachés).

Insumos conservados expresamente (SHA-256, primeros 16 hex):

| Artefacto | Ruta | SHA-256 (16) |
|---|---|---|
| WAV de laboratorio de la combinación (suave+beam8, semilla 8) | `tempo-focus\genp095-combinacion\fase2\pri-g095dec-corta-s8__suave-beam875.wav` | `f0ecfb7b32171655` |
| Perfil genp095 con compensación 0,75 | `tempo-focus\genp095-validacion\perfiles\principal-genp095-c075.qvoice` | `02b2801ec489e167` |
| Perfil base (crudo, compensación 1,0) | `tempo-focus\genp095-validacion\perfiles\principal-base.qvoice` | `4582675fc98ff2dd` |
| Perfil `default` anterior a la técnica | `tempo-baseline\escuchar-default\viejo-default.qvoice` | `c268601dc977586f` |
| Fuentes del arnés `rtf_measure` | `tempo-fit-extract\src\main.rs` | `4cbffee79ea66af0` |
| | `tempo-fit-extract\src\bin\rtf_measure.rs` | `2ca53caad97de5ac` |
| | `tempo-fit-extract\src\bin\mel_variants.rs` | `2fdb6f9f302e0da6` |

Informes y resultados conservados por experimento (bajo `tempo-focus\`): `genp095-diagnostico\`
(INFORME y fases de mel, ECAPA, varianza, estirado y holdout), `genp095-estirador\` (INFORME,
protocolos, resultados factoriales de la réplica y del combo, escucha), `genp095-estrategias\`
(INFORME y fases de muestreo, repetición, estirado, pulido y presupuesto), `genp095-combinacion\`
(protocolo factorial congelado, `fase2\generacion.json`, `fase3\resumen.md` del holdout y registro
de la escucha), `genp095-correccion\` (INFORME y caminos de corrección), `genp095-validacion\`
(INFORME y PROTOCOLO), `genp090\`, `top5\`, `mel-arealin\`, `st-hop256\` y `g24p102f\` (informes,
JSON de evaluación y scripts). Los scripts que definen los algoritmos del laboratorio se conservan
en `genp095-estrategias\scripts\pulido.py` (suavizado espectral), `estirador_avanzado.py` (haz) y
`genp095-combinacion\scripts\factorial.py` (factorial suave × estirador).