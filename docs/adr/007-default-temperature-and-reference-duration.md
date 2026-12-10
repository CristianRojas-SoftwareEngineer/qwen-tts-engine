# ADR-007: Temperatura por defecto y duración recomendada de la referencia de clonación

> La temperatura de muestreo por defecto es 0,45 —la que menos voz crujiente añade al cierre de las frases entre las medidas— y la referencia de clonación recomendada tiene al menos 5 s de habla continua y limpia.

## Decisión

1. **`DEFAULT_TEMPERATURE = 0.45`** (`qwen-core/src/config.rs`). Se aplica cuando la CLI, el HTTP o la API Rust no indican temperatura; cambiarla altera el audio de toda petición sin temperatura explícita, así que cualquier cambio futuro de este valor sube la versión menor del motor (ver la regla de versionado en [`INTERFACE_CONTRACT.md`](../INTERFACE_CONTRACT.md)).
2. **Duración recomendada de la referencia de clonación: al menos 5 s de habla continua y limpia.** Es una recomendación, no un límite: el motor clona con cualquier duración y usa la referencia entera. A partir de unos 10 s la huella apenas cambia. La recomendación consta en el README y en el contrato de `--ref-audio`.

## Justificación por valor

- **Temperatura:** a 0,45 el crujido medido al cierre de las frases es el mínimo del barrido (1,51 % del tiempo sonoro frente a 2,88 % a 0,325), con la menor dispersión entre textos, y de oído suena más natural y con menos crujido. No hay tendencia monótona: a una misma temperatura la diferencia entre textos supera a la diferencia entre temperaturas, y ninguna baja al nivel de la referencia (0,49 %). Temperaturas mucho más altas no corrigen el crujido (ver el límite vigente del [ADR-005](005-natural-voice-stepwise-text-int8-talker.md)).
- **Duración:** con el criterio fijado antes de medir —la duración más corta a partir de la cual la similitud coseno con la huella de 30 s se mantiene ≥ 0,995 en todos los puntos siguientes—, el umbral es 5 s en ambos tramos medidos; a 10 s la similitud ya es ≥ 0,9986. La clonación es determinista: tres duraciones repetidas dieron perfiles idénticos byte a byte.

## Límites vigentes

- El crujido baja pero no desaparece: sigue en torno a tres veces el de la grabación de referencia. Es la limitación del modelo documentada en el ADR-005; este ADR solo elige el punto de temperatura que menos la produce.
- La medición de temperatura es de una voz y dos idiomas con un detector de crujido entrenado en habla conversacional en alemán: los porcentajes absolutos son orientativos; la comparación entre temperaturas con el mismo detector y procesado es la parte válida.
- La similitud coseno mide la estabilidad del timbre, no la calidad percibida; con referencias ruidosas o de otros locutores la curva de duración puede desplazarse.
