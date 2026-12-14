// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

mod common;

use std::fs;
use std::path::PathBuf;

use qwen_core::config::{DEFAULT_SEED, ENC_DIM, SAMPLE_RATE};
use qwen_core::{
    plan_script, resolve_sampling, MarkupMode, QVoiceFile, SamplingParams, Script, SeedChoice,
    SpanSpec,
};
use qwen_engine::{
    clone_voice, clone_voice_from_samples, encode_wav_bytes, load_reference_audio, write_wav,
    AbortHandle, CloneOptions, Delivery, MemorySink, Model06B, SessionScratch, SynthesisRequest,
    Synthesizer, Voice,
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

fn temp_dir(name: &str) -> common::TestDir {
    common::TestDir::new(&format!("qwen_engine_voice_clone_tests_{name}"))
}

fn fixture(nombre: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(nombre)
}

fn wav_bytes(channels: u16, rate: u32, bits: u16, format: u16, samples: &[f32]) -> Vec<u8> {
    // WAV PCM o flotante con la profundidad pedida, para ejercitar la conversión del lector.
    let bytes_per = (bits / 8) as usize;
    let data_size = (samples.len() * bytes_per) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_size).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&format.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * channels as u32 * bits as u32 / 8).to_le_bytes());
    out.extend_from_slice(&(channels * bits / 8).to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    for &s in samples {
        match (format, bits) {
            (1, 16) => out.extend_from_slice(
                &((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes(),
            ),
            (1, 24) => {
                let v = (s * 8388608.0).round().clamp(-8388608.0, 8388607.0) as i32;
                out.extend_from_slice(&v.to_le_bytes()[..3]);
            }
            (3, 32) => out.extend_from_slice(&s.to_le_bytes()),
            _ => panic!("combinación no soportada por la prueba"),
        }
    }
    out
}

#[test]
fn test_reference_audio_formats_and_identity() {
    let guard = temp_dir("reference_audio");
    let dir = guard.path();
    let sine48: Vec<f32> = (0..24000)
        .map(|i| ((i as f32) * 2.0 * std::f32::consts::PI * 440.0 / 48000.0).sin() * 0.2)
        .collect();

    // Cada formato admitido se lee a mono de 24 kHz con duración aproximada de 0,5 s.
    for name in [
        "tone-440.flac",
        "tone-440.mp3",
        "tone-440.ogg",
        "tone-440.m4a",
        "tone-440-alac.m4a",
    ] {
        let samples = load_reference_audio(&fixture(name))
            .unwrap_or_else(|e| panic!("formato {name} rechazado: {e}"));
        assert!(
            (10800..13200).contains(&samples.len()),
            "{name}: {} muestras",
            samples.len()
        );
        assert!(
            samples.iter().all(|s| s.is_finite()),
            "{name} con muestras no finitas"
        );
    }

    // WAV estéreo de 48 kHz: la mezcla promedia los canales idénticos.
    let stereo: Vec<f32> = sine48.iter().flat_map(|&s| [s, s]).collect();
    let wav = dir.join("stereo48.wav");
    fs::write(&wav, wav_bytes(2, 48000, 16, 1, &stereo)).unwrap();
    let samples = load_reference_audio(&wav).unwrap();
    assert!(
        (11400..12600).contains(&samples.len()),
        "{} muestras",
        samples.len()
    );

    // WAV de 24 bits y flotante de 32 bits a 48 kHz también se convierten.
    for (bits, format) in [(24u16, 1u16), (32, 3)] {
        let wav = dir.join(format!("ref_{bits}.wav"));
        fs::write(&wav, wav_bytes(1, 48000, bits, format, &sine48)).unwrap();
        let samples = load_reference_audio(&wav).unwrap();
        assert!(
            (11400..12600).contains(&samples.len()),
            "{bits} bits: {} muestras",
            samples.len()
        );
    }

    // Identidad: un WAV mono de 16 bits a 24 kHz da exactamente las mismas muestras
    // que i16 / 32768 (el lector histórico).
    let samples24: Vec<f32> = (0..24000)
        .map(|i| ((i as f32) * 0.05).sin() * 0.2)
        .collect();
    let wav24 = dir.join("ref24.wav");
    // Sin las rampas de borde del escritor de síntesis: el archivo contiene las muestras tal cual.
    fs::write(&wav24, wav_bytes(1, 24000, 16, 1, &samples24)).unwrap();
    let expected: Vec<f32> = samples24
        .iter()
        .map(|&s| ((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16) as f32 / 32768.0)
        .collect();
    assert_eq!(load_reference_audio(&wav24).unwrap(), expected);

    // Con otra frecuencia y a la misma frecuencia también se lee entero.
    let wav16 = dir.join("ref16.wav");
    fs::write(&wav16, wav_bytes(1, 16000, 16, 1, &samples24[..8000])).unwrap();
    let samples16 = load_reference_audio(&wav16).unwrap();
    assert!(
        (11400..12600).contains(&samples16.len()),
        "{} muestras",
        samples16.len()
    );
}

#[test]
fn test_reference_audio_rejections() {
    let guard = temp_dir("reference_reject");
    let dir = guard.path();

    // Un MP4 con pista de vídeo se rechaza nombrando los formatos admitidos.
    let err = load_reference_audio(&fixture("video-audio.mp4"))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("WAV, FLAC, MP3, Ogg Vorbis o M4A") && err.contains("vídeo"),
        "se obtuvo: {err}"
    );
    assert!(
        !err.contains("ffmpeg"),
        "sin remisión a herramientas externas: {err}"
    );

    // Un archivo de texto se rechaza.
    let text = dir.join("not_audio.txt");
    fs::write(&text, b"esto no es audio").unwrap();
    let err = load_reference_audio(&text).unwrap_err().to_string();
    assert!(
        err.contains("WAV, FLAC, MP3, Ogg Vorbis o M4A"),
        "se obtuvo: {err}"
    );

    // Un WAV vacío se rechaza.
    let empty = dir.join("empty.wav");
    fs::write(&empty, wav_bytes(1, 24000, 16, 1, &[])).unwrap();
    assert!(load_reference_audio(&empty).is_err());

    // Un WAV que declara una frecuencia de 0 Hz se rechaza nombrando los formatos admitidos.
    let zero_rate = dir.join("zero_rate.wav");
    fs::write(&zero_rate, wav_bytes(1, 0, 16, 1, &[0.25; 2400])).unwrap();
    let err = load_reference_audio(&zero_rate).unwrap_err().to_string();
    assert!(
        err.contains("WAV, FLAC, MP3, Ogg Vorbis o M4A") && err.contains("0 Hz"),
        "se obtuvo: {err}"
    );

    // Un archivo inexistente se rechaza nombrando la ruta.
    let missing = dir.join("missing.wav");
    let err = load_reference_audio(&missing).unwrap_err().to_string();
    assert!(err.contains("missing.wav"), "se obtuvo: {err}");
}

#[test]
fn test_reference_audio_truncated_wav_decodes_available_audio() {
    // Un WAV cuya cabecera declara más datos de los que contiene se acepta y da las
    // mismas muestras que el mismo audio con la cabecera correcta.
    let guard = temp_dir("reference_truncated");
    let dir = guard.path();
    let samples: Vec<f32> = (0..24000)
        .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24000.0).sin())
        .collect();
    let complete = wav_bytes(1, 24000, 16, 1, &samples);
    let mut truncated = complete.clone();
    let declared = (samples.len() * 2 * 2) as u32;
    truncated[4..8].copy_from_slice(&(36 + declared).to_le_bytes());
    truncated[40..44].copy_from_slice(&declared.to_le_bytes());
    let complete_path = dir.join("complete.wav");
    let truncated_path = dir.join("truncated.wav");
    fs::write(&complete_path, &complete).unwrap();
    fs::write(&truncated_path, &truncated).unwrap();
    let expected = load_reference_audio(&complete_path).unwrap();
    let decoded = load_reference_audio(&truncated_path).unwrap();
    assert_eq!(decoded.len(), samples.len());
    assert!(
        decoded
            .iter()
            .zip(&expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "el WAV truncado debe dar las mismas muestras que el completo"
    );
}

/// Bits exactos (`f32::to_bits`) de los valores 0, 511 y 1023 de `assets/default_voice.xvec`.
const DEFAULT_VOICE_BITS: [(usize, u32); 3] =
    [(0, 0x3be8cdba), (511, 0xbe1e3df6), (1023, 0x3d99f92b)];

#[test]
fn test_default_voice_is_embedded() {
    let voice = Voice::builtin_default();
    assert_eq!(voice.name, "default");
    assert_eq!(voice.language_id, Some(2054));
    assert_eq!(
        voice.compensation_rate, 0.75,
        "la voz incorporada se regeneró con la técnica: referencia comprimida en dominio mel y compensación guardada"
    );
    let emb = &voice.xvector;
    assert_eq!(emb.len(), ENC_DIM);
    assert!(emb.iter().all(|v| v.is_finite()));
    let norm = emb
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    assert!((norm - 10.9431).abs() < 1e-3, "norma {norm}");
    for (idx, bits) in DEFAULT_VOICE_BITS {
        assert_eq!(emb[idx].to_bits(), bits, "valor {idx}");
    }
    // El archivo embebido es el mismo que el del repositorio
    let raw = fs::read(repo_root().join("crates/qwen-engine/assets/default_voice.xvec")).unwrap();
    assert_eq!(raw.len(), 4096);
    for (idx, bits) in DEFAULT_VOICE_BITS {
        let b = &raw[idx * 4..idx * 4 + 4];
        assert_eq!(u32::from_le_bytes([b[0], b[1], b[2], b[3]]), bits);
    }
}

#[test]
fn test_default_voice_regenerates_from_recording() {
    // El x-vector embebido se reproduce clonando la grabación con el lector del motor.
    if std::env::var("QWEN_TTS_CHECK_REFERENCE_AUDIO").as_deref() != Ok("1") {
        eprintln!("Se omite test_default_voice_regenerates_from_recording (solo con QWEN_TTS_CHECK_REFERENCE_AUDIO=1)");
        return;
    }
    let _serial = common::MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = repo_root();
    let base_dir = root.join("models/qwen3-tts-0.6b-base");
    if !base_dir.exists() {
        eprintln!("Se omite test_default_voice_regenerates_from_recording (falta el modelo Base)");
        return;
    }
    let runtime = ComputeRuntime::new(Some(4));
    let model = Model06B::load(&base_dir, &runtime, true).unwrap();
    let qv = clone_voice(
        &runtime,
        &model,
        &root.join("assets/Speech Sampler.wav"),
        &CloneOptions {
            silent: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        qv.speaker_embedding,
        Voice::builtin_default().xvector,
        "la voz incorporada debe ser el clonado de assets/Speech Sampler.wav con el lector del motor"
    );
}

#[test]
fn test_voice_file_extension_and_version_errors() {
    let guard = temp_dir("voice_errors");
    let dir = guard.path();

    // Una extensión distinta de .qvoice se rechaza antes de leer (ni siquiera existe el archivo)
    let bin = dir.join("voice.bin");
    let err = Voice::load(&bin, true).err().unwrap().to_string();
    assert_eq!(
        err,
        format!(
            "los archivos de voz deben ser .qvoice (se obtuvo {})",
            bin.display()
        )
    );

    // Un .qvoice de otra versión se rechaza nombrando la ruta
    let other = dir.join("other_version.qvoice");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"QVCE");
    let unsupported_version = 5u32;
    bytes.extend_from_slice(&unsupported_version.to_le_bytes());
    bytes.extend_from_slice(&1024u32.to_le_bytes());
    fs::write(&other, bytes).unwrap();
    let err = Voice::load(&other, true).err().unwrap().to_string();
    assert!(
        err.contains(&format!("versión {unsupported_version}"))
            && err.contains("versión 7")
            && err.contains("other_version.qvoice"),
        "se obtuvo: {err}"
    );
}

#[test]
fn test_markup_unknown_tag_and_pause() {
    // Un tag desconocido no es marcado: queda como texto y no activa el modo compose
    let plan = plan_script("Devo andare [xyz] Ciao.", MarkupMode::Auto);
    let Script::Plain(text) = &plan else {
        panic!("se esperaba Plain");
    };
    assert!(text.contains("[xyz]"));

    // Una pausa con duración produce tramos (`Spans`) que incluyen la pausa de 0,5 s
    let plan = plan_script("Oh! [hmm] [pause:0.5] Great!", MarkupMode::Auto);
    let Script::Spans(spans) = &plan else {
        panic!("se esperaba Spans");
    };
    assert!(spans.iter().any(
        |s| matches!(s, qwen_core::SpanSpec::Pause { seconds } if (*seconds - 0.5).abs() < 1e-6)
    ));
}

#[test]
fn test_clone_from_default_voice_e2e() {
    let _serial = common::MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = repo_root();
    let base_dir = root.join("models/qwen3-tts-0.6b-base");
    if !base_dir.exists() {
        eprintln!("Se omite test_clone_from_default_voice_e2e (falta el modelo Base)");
        return;
    }

    let guard = temp_dir("e2e_clone");
    let dir = guard.path();
    let runtime = ComputeRuntime::new(Some(4));
    let model = Model06B::load(&base_dir, &runtime, true).unwrap();
    let default_voice = Voice::builtin_default();
    let mut scratch = SessionScratch::new();

    // 1. Referencia: la voz `default` dice un texto conocido (WAV de 24 kHz)
    let ref_wav = dir.join("ref.wav");
    let ref_phrase = "The weather is beautiful today, perfect for a walk in the park.";
    let req = |lang: i32| SynthesisRequest {
        language_id: lang,
        sampling: SamplingParams {
            seed: DEFAULT_SEED,
            ..SamplingParams::default()
        },
        silent: true,
        ..Default::default()
    };
    let abort = AbortHandle::new();
    let out_ref = Synthesizer {
        runtime: &runtime,
        model: &model,
        voice: &default_voice,
    }
    .synthesize(
        &mut scratch,
        &req(2050),
        &abort,
        &Script::Plain(ref_phrase.to_string()),
        Delivery::Buffer,
    )
    .unwrap();
    let (ref_samples, t_ref) = (out_ref.samples.unwrap(), out_ref.timing);
    assert!(t_ref.frames >= 10 && !ref_samples.is_empty());
    write_wav(&ref_wav, &ref_samples).unwrap();

    // 2. Clonado solo con x-vector
    let xvec_path = dir.join("xvec.qvoice");
    let xvec_qv = clone_voice(
        &runtime,
        &model,
        &ref_wav,
        &CloneOptions {
            silent: true,
            ..Default::default()
        },
    )
    .unwrap();
    let raw_ref = load_reference_audio(&ref_wav).unwrap();
    let xvec_from_samples = clone_voice_from_samples(
        &runtime,
        &model,
        &raw_ref,
        &CloneOptions {
            silent: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        xvec_qv, xvec_from_samples,
        "clone_voice y clone_voice_from_samples deben producir el mismo perfil"
    );
    xvec_qv.write_to_file(&xvec_path).unwrap();
    let xvec_built = Voice::from_qvoice(xvec_qv.clone(), "ref".to_string());
    assert_eq!(xvec_built.name, "ref");

    // 3. Tamaño exacto del .qvoice v7
    assert_eq!(fs::metadata(&xvec_path).unwrap().len() as usize, 4116);
    let xvec_file = QVoiceFile::read_from_file(&xvec_path).unwrap();
    assert_eq!(xvec_file.lang_id, 0, "clonar sin -l no guarda idioma");

    // 4. Carga de la voz y síntesis de un texto corto
    let xvec_voice = Voice::load(&xvec_path, true).unwrap();
    assert_eq!(xvec_voice.name, "xvec", "la voz se llama como su archivo");
    assert_eq!(xvec_voice.language_id, None);

    let out = Synthesizer {
        runtime: &runtime,
        model: &model,
        voice: &xvec_voice,
    }
    .synthesize(
        &mut scratch,
        &req(2050),
        &abort,
        &Script::Plain(
            "Hello, this is a test of the cloned voice running with the new engine.".to_string(),
        ),
        Delivery::Buffer,
    )
    .unwrap();
    let (samples, t) = (out.samples.unwrap(), out.timing);
    assert!(t.frames >= 10 && !samples.is_empty());

    // 5. Guardar con una extensión que no sea .qvoice es un error
    let err = qwen_engine::ensure_qvoice_path(&dir.join("clone.bin"))
        .err()
        .unwrap()
        .to_string();
    assert!(
        err.contains("los archivos de voz deben ser .qvoice"),
        "se obtuvo: {err}"
    );

    // 6. Marcado multitramo y streaming de tramos, con la voz `default`
    let plan = plan_script(
        "Che bella notizia! [pause:400ms] Devo andare... Ciao.",
        MarkupMode::Auto,
    );
    let Script::Spans(spans) = &plan else {
        panic!("se esperaba Spans");
    };
    let sampling = resolve_sampling(
        SamplingParams::default(),
        SeedChoice::Fixed(DEFAULT_SEED),
        None,
    );
    assert!(spans.len() >= 3);
    let compose_req = SynthesisRequest {
        language_id: 2070,
        sampling,
        silent: true,
        ..Default::default()
    };
    let n_spoken = spans
        .iter()
        .filter(|sp| matches!(sp, SpanSpec::Utterance { .. }))
        .count();
    let default_synth = Synthesizer {
        runtime: &runtime,
        model: &model,
        voice: &default_voice,
    };
    let composed = default_synth
        .synthesize(&mut scratch, &compose_req, &abort, &plan, Delivery::Buffer)
        .unwrap()
        .samples
        .unwrap();
    assert!(n_spoken >= 2 && composed.len() > SAMPLE_RATE);
    let _ = encode_wav_bytes(&composed);

    // En la entrega en streaming de los tramos no se devuelven muestras y el destino recibe audio
    let mut stream_sink = MemorySink::new(composed.len());
    let streamed = default_synth
        .synthesize(
            &mut scratch,
            &SynthesisRequest {
                volume: 2.0,
                ..compose_req
            },
            &abort,
            &plan,
            Delivery::Stream(&mut stream_sink),
        )
        .unwrap();
    assert!(streamed.samples.is_none());
    assert!(!stream_sink.samples.is_empty());
}
