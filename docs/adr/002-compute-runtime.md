# ADR-002: Runtime de cómputo: BLAS propio, pool de hilos y despacho SIMD

> El cómputo denso va a un BLAS propio con hilos fijados por `-j`, el paralelismo de grano fino a un pool instanciable sin estado global, y los kernels cuantizados a un despacho SIMD en runtime sobre Rust estable: un único binario por sistema operativo, con el mismo audio en todas las rutas SIMD de una misma plataforma.

## Decisión

1. **BLAS directo, sin trait.** `FfiBlas` se usa directamente, sin abstraer BLAS detrás de un trait (`sgemm` y `set_threads` son métodos de `FfiBlas`). El backend es **OpenBLAS en Linux y Windows** y **Accelerate en macOS**.
   - Linux y Windows (`x86_64-pc-windows-gnu`) enlazan **solo** el OpenBLAS propio estático (`scripts/build-openblas.sh`: 0.3.34, solo BLAS, servidor de hilos propio sin OpenMP ni Fortran, `DYNAMIC_ARCH` con base `CORE2` en x86_64 y `ARMV8` en ARM64), con `OPENBLAS_LIB_DIR` obligatoria y sin enlace alternativo alguno. `DYNAMIC_ARCH` elige el kernel de cada CPU al arrancar; `--caps` muestra el kernel elegido (`openblas_get_corename`).
   - `-j` es la única fuente del número de hilos de BLAS. Cada `set_threads` hace una sola llamada, global al proceso, a `openblas_set_num_threads` **sin pedir más hilos que los iniciales** (pedir más cuelga la primera `sgemm`). En Windows el binario fija además `OPENBLAS_NUM_THREADS = -j` antes de que OpenBLAS se inicialice (inicializador en `.CRT$XCT`): sin la variable, el OpenBLAS propio reserva 128 MiB de memoria comprometida por hilo inicial (uno por CPU lógica: +1 539 MiB en el servidor y RTF un 12 % peor).
   - El BLAS se invoca en las fronteras entre *prefill* y generación para las convoluciones del `SpeechDecoder`, el codificador del locutor y el *prefill* del Talker. El orden de reducción queda fijado por el número de hilos, y el determinismo está validado en `SpeechDecoder` y *prefill*.
2. **Pool de hilos instanciable.** `ComputePool` en `qwen-kernels` no usa estado global estático: cada instancia de `ComputeRuntime` lleva el suyo. Usa `AtomicUsize`, spin-wait corto (4096 iteraciones con `std::hint::spin_loop()`), `Condvar` y una única llamada a `ftz_on()` al arrancar cada hilo trabajador. También reparte la cuantización de las capas al cargar el modelo. Si una tarea entra en pánico en un hilo trabajador, el trabajador guarda el pánico y sigue vivo, y `ComputePool::parallel` lo relanza en quien llama al terminar la tarea.
   - **Control de sobresuscripción:** el spin-wait se desactiva (`spin_budget = 0` vía `spin_budget_for(threads, cores)`) cuando los hilos que pueden girar a la vez no caben en los núcleos, tanto en CLI como en servidor: si no caben, los hilos que giran quitan CPU a los que calculan. En Windows giran a la vez el pool del productor y el del decoder (`2·-j` hilos frente a los núcleos físicos de la afinidad): con `-j 4`, en 8 núcleos el spin baja el RTF entre 0,03 y 0,085 con y sin carga, y en 6 núcleos lo sube entre 0,16 y 0,19 y retrasa el inicio sin cortes en streaming de 0,6–0,9 s a 1,5–6,0 s. Fuera de Windows se cuenta un pool (`-j` frente a los hilos lógicos), porque en un Apple M4 Pro de 6 núcleos quitar el spin con `-j 4` empeora el RTF de 0,25 a 0,43.
3. **Despacho SIMD en runtime.** El motor compila en **Rust estable** y resuelve las rutas al inicializar `ComputeRuntime` mediante `CpuCaps::detect()` (`KernelDispatch`):
   - **x86-64 (`avx2`)**: `maddubs`/`sign_epi8`/`fmadd`, *prefetch* de 5120 B y kernel de 1 fila para `cols >= 2048`.
   - **aarch64 (`neon` y `neon-dotprod`)**: mismos bits que AVX2 salvo donde interviene `libm`, porque cada registro de 8 `f32` es un par de registros NEON con el mismo orden de suma. Q4_0 e INT8 usan `SDOT` si la CPU tiene `dotprod` (emitido con `asm!`, porque `vdotq_s32` no es estable en Rust 1.96) y multiplicación ampliada `SMULL` si no (ARMv8.0). El resto de kernels es NEON base, común a ambas rutas.
   - **Escalar (`scalar`)**: para x86-64 sin AVX2 o FMA y como referencia numérica (sin tiempo real: [`BASELINE.md`](../BASELINE.md) §10.2); `QWEN_KERNELS=scalar` la fuerza en cualquier CPU como control.
   - `KernelDispatch::available` lista las rutas ejecutables en la CPU (la escalar primero) y `for_caps` elige la última. `--self-test` compara cada ruta SIMD contra la escalar.
   - **Fuera** quedan `AVX-512 VNNI/BF16` y `ARM i8mm`, de soporte heterogéneo en Rust estable, hasta incorporarse como tablas nuevas.

## Justificación por valor

- Máximo rendimiento en generación larga, con los hilos de BLAS fijados por `-j` y sin la memoria comprometida ni el RTF extra de inicializar OpenBLAS al número de CPUs lógicas.
- Baja latencia de despacho en los bucles `matvec` cortos del productor (cientos por frame de 80 ms), portabilidad nativa sobre `std::thread`/`std::sync` con una única implementación compartida, y aislamiento completo entre instancias de `ComputeRuntime`.
- Un único binario portable por sistema operativo, compilable en Rust estable y verificable kernel a kernel con `--self-test`, sin variantes por microarquitectura ni riesgo de `SIGILL` en CPUs sin la extensión.

## Límites vigentes

- Linux y Windows requieren compilar el OpenBLAS propio una vez (en macOS se usa Accelerate); lo mitigan `scripts/build-openblas.sh`, la caché de la CI y el mensaje de `qwen-kernels/build.rs` que explica cómo compilarlo si falta.
- Cada kernel existe en tres rutas (AVX2, NEON y escalar); las pruebas de hash en CI fijan el orden de AVX2 para que un cambio en una ruta que no se replique en la otra falle en ARM64 o x86.
- El audio depende de la plataforma: BLAS y `libm` redondean distinto y el muestreo autorregresivo amplifica la diferencia. En ARM se compara contra la ruta escalar de la misma máquina, no por hash con x86 (ver [`NUMERIC_CONTRACT.md`](../NUMERIC_CONTRACT.md)).
- `spin_budget_for` recibe como núcleos los físicos en Windows (los que permite la afinidad) y los lógicos fuera de Windows, que coinciden con los físicos en ARM64; en Linux x86_64 con SMT el resultado solo cambia si `-j` está entre los núcleos físicos y los lógicos.
