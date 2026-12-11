// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

mod common;

use std::path::PathBuf;

use common::MODEL_LOCK;

use qwen_core::config::{lookup_language, DEFAULT_SEED, DEFAULT_TEMPERATURE, NUM_CODEBOOKS};
use qwen_core::Script;
use qwen_engine::model::{DecoderWorkspace, SdStreamState};
use qwen_engine::{
    encode_wav_bytes, speech_decoder_decode_streaming, AbortHandle, Delivery, EngineError,
    MemorySink, Model06B, SessionScratch, SynthesisRequest, Synthesizer, Voice,
};
use qwen_kernels::ComputeRuntime;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn test_e2e_determinism_and_abort() {
    let _serial = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = repo_root();
    let model_dir = root.join("models/qwen3-tts-0.6b-base");
    if !model_dir.exists() {
        eprintln!("Se omite test_e2e_determinism_and_abort (falta el modelo)");
        return;
    }

    let runtime = ComputeRuntime::new(Some(4));
    let model = Model06B::load(&model_dir, &runtime, true).unwrap();

    let lang = lookup_language("Spanish").unwrap();
    let voice = Voice::builtin_default();

    let req = SynthesisRequest {
        language_id: lang,
        silent: true,
        ..Default::default()
    };
    assert_eq!(req.sampling.temperature, DEFAULT_TEMPERATURE);
    assert_eq!(req.sampling.seed, DEFAULT_SEED);

    let abort = AbortHandle::new();
    let mut scratch1 = SessionScratch::new();
    let script = Script::Plain("Hola, ¿cómo estás?".to_string());
    let synth = Synthesizer {
        runtime: &runtime,
        model: &model,
        voice: &voice,
    };
    let out1 = synth
        .synthesize(&mut scratch1, &req, &abort, &script, Delivery::Buffer)
        .unwrap();
    let (s1, t1) = (out1.samples.unwrap(), out1.timing);
    assert!(t1.frames >= 10 && !s1.is_empty());

    let mut scratch2 = SessionScratch::new();
    let out2 = synth
        .synthesize(&mut scratch2, &req, &abort, &script, Delivery::Buffer)
        .unwrap();
    let (s2, t2) = (out2.samples.unwrap(), out2.timing);
    assert_eq!(t1.frames, t2.frames);
    assert_eq!(
        encode_wav_bytes(&s1),
        encode_wav_bytes(&s2),
        "Dos ejecuciones idénticas de Rust deben producir bytes WAV idénticos bit a bit"
    );

    // Comprobación de cancelación mediante AbortHandle
    let abort_now = AbortHandle::new();
    abort_now.cancel();
    let mut sink = MemorySink::new(0);
    let err = synth
        .synthesize(
            &mut scratch2,
            &req,
            &abort_now,
            &script,
            Delivery::Stream(&mut sink),
        )
        .err()
        .unwrap();
    assert!(matches!(err, EngineError::Aborted));

    // Rechazo explícito de buffers de códigos truncados en SpeechDecoder
    let bad_codes = vec![0i32; NUM_CODEBOOKS - 1];
    let mut bad_st = SdStreamState::new();
    let mut bad_ws = DecoderWorkspace::new();
    assert!(matches!(
        speech_decoder_decode_streaming(
            &runtime,
            &model.decoder,
            &mut bad_st,
            &mut bad_ws,
            &bad_codes,
            1
        ),
        Err(EngineError::InvalidArg(_))
    ));
}

/// Frames que el motor retiene tras el primer EOS (el mismo valor que `EOS_HOLD_FRAMES`).
const EOS_HOLD_FRAMES: usize = 2;
/// Muestras decodificadas reales (sin estirar) y frames de la misma síntesis con la voz a
/// ritmo 1: el conteo de frames por 1920 no siempre coincide con lo que el decodificador
/// entrega al cerrar (la secuencia generada depende de la plataforma), y la duración
/// estirada esperada debe calcularse sobre las muestras reales que entran al estirador.
fn generated_unstretched(
    runtime: &ComputeRuntime,
    model: &Model06B,
    voice: &Voice,
    req: &SynthesisRequest,
    abort: &AbortHandle,
    script: &Script,
) -> (usize, usize) {
    let mut plain_voice = voice.clone();
    plain_voice.compensation_rate = 1.0;
    let synth = Synthesizer {
        runtime,
        model,
        voice: &plain_voice,
    };
    let mut scratch = SessionScratch::new();
    let out = synth
        .synthesize(&mut scratch, req, abort, script, Delivery::Buffer)
        .unwrap();
    (out.samples.unwrap().len(), out.timing.frames)
}

#[test]
fn test_eos_hold_frames() {
    let _serial = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = repo_root();
    let model_dir = root.join("models/qwen3-tts-0.6b-base");
    if !model_dir.exists() {
        eprintln!("Se omite test_eos_hold_frames (falta el modelo)");
        return;
    }

    let runtime = ComputeRuntime::new(Some(4));
    let model = Model06B::load(&model_dir, &runtime, true).unwrap();
    let voice = Voice::builtin_default();
    let synth = Synthesizer {
        runtime: &runtime,
        model: &model,
        voice: &voice,
    };
    let abort = AbortHandle::new();
    let lang = lookup_language("Spanish").unwrap();
    let make_req = |max_frames: usize| SynthesisRequest {
        language_id: lang,
        silent: true,
        max_frames,
        ..Default::default()
    };

    // Tras el primer EOS se generan exactamente `EOS_HOLD_FRAMES` frames más, y las muestras
    // entregadas (sin los de la cadena de silencio inicial) se estiran después al ritmo
    // efectivo de la voz.
    let full_req = make_req(SynthesisRequest::default().max_frames);
    for text in ["Hola mundo", "Hmmm..."] {
        let mut scratch = SessionScratch::new();
        let script = Script::Plain(text.to_string());
        let out = synth
            .synthesize(&mut scratch, &full_req, &abort, &script, Delivery::Buffer)
            .unwrap();
        let t = out.timing;
        let samples = out.samples.unwrap();
        let eos = t
            .first_eos_frame
            .unwrap_or_else(|| panic!("«{text}» debe terminar con un EOS"));
        assert!(eos + EOS_HOLD_FRAMES <= full_req.max_frames);
        assert_eq!(t.frames, eos + EOS_HOLD_FRAMES, "frames de «{text}»");
        assert_eq!(
            t.samples_produced,
            samples.len(),
            "muestras entregadas de «{text}» (tras el estirado)"
        );
        // Las muestras decodificadas reales se miden sin estirar (mismo helper en todos los
        // targets): el número de frames por 1920 no da la duración esperada, porque el
        // decodificador no siempre entrega eso al cerrar.
        let (generated, plain_frames) =
            generated_unstretched(&runtime, &model, &voice, &full_req, &abort, &script);
        assert_eq!(plain_frames, t.frames, "frames sin estirar de «{text}»");
        let expected =
            ((generated - 1024) as f64 / voice.compensation_rate as f64 + 1024.0) as usize;
        // Tolerancia del estirador: un salto de síntesis (512) por cerrar el bucle en saltos
        // enteros, más el desvío máximo del último inicio (96 muestras de entrada / ritmo).
        // El warp de pausas (×1,5 solo en silencios) solo puede acortar: la cota inferior
        // es el caso extremo de todo el audio en silencio (2/3 de lo estirado sin warp).
        let tolerance = 512.0 + 96.0 / voice.compensation_rate as f64;
        let lower = (generated - 1024) as f64 / voice.compensation_rate as f64 * (2.0 / 3.0)
            + 1024.0
            - tolerance;
        let len = samples.len() as f64;
        assert!(
            len <= expected as f64 + tolerance && len >= lower,
            "muestras generadas de «{text}»: {generated} sin la cadena; estiradas se esperaban {expected} (con warp, entre {lower:.0} y {}) y hay {}",
            expected as f64 + tolerance,
            samples.len()
        );
        if text == "Hola mundo" {
            // La retención no pasa del tope: con `max_frames` igual al frame del primer EOS
            // más 1, solo cabe el frame retenido que sustituye al EOS.
            let capped_req = make_req(eos + 1);
            let mut scratch = SessionScratch::new();
            let capped = synth
                .synthesize(&mut scratch, &capped_req, &abort, &script, Delivery::Buffer)
                .unwrap()
                .timing;
            assert_eq!(capped.first_eos_frame, Some(eos));
            assert_eq!(capped.frames, capped_req.max_frames);
        }
    }
}

/// `code0` de la cadena de silencio inicial (la misma lista que `LEADING_SILENCE_CODES`).
const LEADING_SILENCE_CODES: [i32; 5] = [1995, 215, 212, 1181, 462];

#[test]
fn test_leading_silence_discard() {
    let _serial = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = repo_root();
    let model_dir = root.join("models/qwen3-tts-0.6b-base");
    if !model_dir.exists() {
        eprintln!("Se omite test_leading_silence_discard (falta el modelo)");
        return;
    }

    let runtime = ComputeRuntime::new(Some(4));
    let model = Model06B::load(&model_dir, &runtime, true).unwrap();
    let voice = Voice::builtin_default();
    let synth = Synthesizer {
        runtime: &runtime,
        model: &model,
        voice: &voice,
    };
    let abort = AbortHandle::new();
    let lang = lookup_language("Spanish").unwrap();
    let script = Script::Plain("Hola mundo.".to_string());
    let make_req = |max_frames: usize| SynthesisRequest {
        language_id: lang,
        silent: true,
        max_frames,
        ..Default::default()
    };
    // Frames iniciales seguidos de `codec_codes` cuyo `code0` pertenece a la cadena.
    let chain_len = |scratch: &SessionScratch| {
        scratch
            .codec_codes
            .chunks(NUM_CODEBOOKS)
            .take_while(|frame| LEADING_SILENCE_CODES.contains(&frame[0]))
            .count()
    };

    // Con el tope por defecto se descarta exactamente la cadena inicial. Lo entregado
    // es esa generación sin la cadena, estirada al ritmo efectivo (petición × voz).
    let stretched_len = |generated: usize| -> usize {
        let rate = voice.compensation_rate as f64;
        ((generated - 1024) as f64 / rate + 1024.0) as usize
    };
    let mut scratch = SessionScratch::new();
    let out = synth
        .synthesize(
            &mut scratch,
            &make_req(SynthesisRequest::default().max_frames),
            &abort,
            &script,
            Delivery::Buffer,
        )
        .unwrap();
    let t = out.timing;
    let samples = out.samples.unwrap();
    assert!(
        t.leading_silence_frames > 0,
        "la cadena de silencio inicial de este checkpoint ha dejado de aparecer al principio de la voz default en español: revisar los ids de LEADING_SILENCE_CODES"
    );
    assert_eq!(t.leading_silence_frames, chain_len(&scratch));
    assert_eq!(
        t.samples_produced,
        samples.len(),
        "el timing devuelto cuenta las muestras entregadas tras el estirado"
    );
    // Como en `test_eos_hold_frames`, lo generado se mide sin estirar y la tolerancia es la
    // del estirador en todos los targets: un salto de síntesis (512) por cerrar el bucle en
    // saltos enteros, más el desvío máximo del último inicio (96 muestras de entrada / ritmo).
    let (generated, plain_frames) = generated_unstretched(
        &runtime,
        &model,
        &voice,
        &make_req(SynthesisRequest::default().max_frames),
        &abort,
        &script,
    );
    assert_eq!(plain_frames, t.frames, "frames sin estirar");
    let tolerance = 512.0 + 96.0 / voice.compensation_rate as f64;
    let expected = stretched_len(generated);
    // El warp de pausas (×1,5 solo en silencios) solo puede acortar lo estirado sin warp;
    // la cota inferior es el extremo de todo en silencio (2/3), como en `test_eos_hold_frames`.
    let lower = (generated - 1024) as f64 / voice.compensation_rate as f64 * (2.0 / 3.0) + 1024.0
        - tolerance;
    let len = samples.len() as f64;
    assert!(
        len <= expected as f64 + tolerance && len >= lower,
        "generadas {generated} muestras sin la cadena; estiradas se esperaban {expected} (con warp, entre {lower:.0} y {}) y hay {}",
        expected as f64 + tolerance,
        samples.len()
    );

    // Si la síntesis termina sin salir de la cadena, se entrega todo su audio (estirado).
    let mut scratch = SessionScratch::new();
    let out = synth
        .synthesize(
            &mut scratch,
            &make_req(3),
            &abort,
            &script,
            Delivery::Buffer,
        )
        .unwrap();
    let t = out.timing;
    let samples = out.samples.unwrap();
    assert_eq!(t.frames, 3);
    assert_eq!(
        chain_len(&scratch),
        3,
        "los tres frames deben ser de la cadena"
    );
    assert_eq!(t.leading_silence_frames, 0);
    assert_eq!(t.samples_produced, samples.len());
    let (generated, plain_frames) =
        generated_unstretched(&runtime, &model, &voice, &make_req(3), &abort, &script);
    assert_eq!(plain_frames, 3, "frames sin estirar de la cadena");
    let expected = stretched_len(generated);
    let lower = (generated - 1024) as f64 / voice.compensation_rate as f64 * (2.0 / 3.0) + 1024.0
        - tolerance;
    let len = samples.len() as f64;
    assert!(
        len <= expected as f64 + tolerance && len >= lower,
        "las 3 frames de cadena entregadas: {generated} muestras generadas; estiradas se esperaban {expected} (con warp, entre {lower:.0} y {}) y hay {}",
        expected as f64 + tolerance,
        samples.len()
    );
}

/// Audio de referencia de x86-64: con la ruta de kernels `avx2`, `-j 4`, la semilla y la
/// temperatura por defecto y la voz `default`, cada frase tiene que dar exactamente este PCM.
/// El hash son los 16 primeros dígitos hexadecimales del SHA-256 del PCM s16le del WAV, sin su
/// cabecera de 44 bytes. Si el audio cambia a propósito, esta lista y la tabla de audio de referencia
/// del contrato numérico se regeneran juntas; si cambia sin querer, la prueba falla.
///
/// Los hashes son los del equipo de referencia: otra CPU x86-64 da otros, porque OpenBLAS elige
/// su kernel según la CPU y el redondeo del prefill cambia el audio (las máquinas Windows y Linux
/// de la CI dan hashes distintos en las seis frases). Por eso solo corre con
/// `QWEN_TTS_CHECK_REFERENCE_AUDIO=1`, que se fija en el equipo de referencia; sin la variable, o
/// con otra ruta de kernels (ARM64 o `QWEN_KERNELS=scalar`), se omite.
#[test]
fn test_reference_audio_hashes() {
    use sha2::{Digest, Sha256};

    if std::env::var("QWEN_TTS_CHECK_REFERENCE_AUDIO").as_deref() != Ok("1") {
        eprintln!(
            "Se omite test_reference_audio_hashes (solo en el equipo de referencia, con QWEN_TTS_CHECK_REFERENCE_AUDIO=1)"
        );
        return;
    }
    let _serial = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model_dir = repo_root().join("models/qwen3-tts-0.6b-base");
    if !model_dir.exists() {
        eprintln!("Se omite test_reference_audio_hashes (falta el modelo)");
        return;
    }
    let runtime = ComputeRuntime::new(Some(4));
    if runtime.dispatch.name() != "avx2" {
        eprintln!(
            "Se omite test_reference_audio_hashes (ruta de kernels {}, la tabla es de avx2)",
            runtime.dispatch.name()
        );
        return;
    }
    let model = Model06B::load(&model_dir, &runtime, true).unwrap();
    let voice = Voice::builtin_default();
    let synth = Synthesizer {
        runtime: &runtime,
        model: &model,
        voice: &voice,
    };

    let cases = [
        ("English", "Hello world, this is a quick baseline test.", "d1c81dcc78f53438"),
        (
            "English",
            "In this intermediate synthesis we measure the rhythm of the voice, the clarity of the pauses and the stability of the pitch during the sentence.",
            "3fdec7cb3892d2fc",
        ),
        (
            "English",
            "In this long synthesis benchmark, we measure sustained memory bandwidth, Talker latency, Code Predictor throughput, and streaming Speech Decoder stability across multiple seconds of continuous speech generation.",
            "ae282a19d6426402",
        ),
        ("Spanish", "Hola mundo, esta es una prueba rápida de referencia.", "b2c50b94670d508d"),
        (
            "Spanish",
            "En esta síntesis intermedia medimos el ritmo de la voz, la claridad de las pausas y la estabilidad del tono durante la locución.",
            "0db5b21d6f8b885e",
        ),
        (
            "Spanish",
            "En esta prueba de síntesis larga medimos el ancho de banda de memoria sostenido, la latencia del Talker, el rendimiento del Code Predictor y la estabilidad del decodificador de voz en streaming durante varios segundos de generación continua.",
            "19016bd578448d98",
        ),
    ];
    let mut mismatches = Vec::new();
    for (language, text, expected) in cases {
        let req = SynthesisRequest {
            language_id: lookup_language(language).unwrap(),
            silent: true,
            ..Default::default()
        };
        let script = qwen_core::plan_script(text, qwen_core::MarkupMode::Auto);
        let out = synth
            .synthesize(
                &mut SessionScratch::new(),
                &req,
                &AbortHandle::new(),
                &script,
                Delivery::Buffer,
            )
            .unwrap();
        let wav = encode_wav_bytes(&out.samples.unwrap());
        let digest = Sha256::digest(&wav[44..]);
        let got: String = digest.iter().take(8).map(|b| format!("{b:02x}")).collect();
        if got != expected {
            mismatches.push(format!(
                "{language} «{text}»: se esperaba {expected}, salió {got}"
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "el audio de referencia cambió:\n{}",
        mismatches.join("\n")
    );
}
