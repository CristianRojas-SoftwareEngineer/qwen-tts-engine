// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Lector único de la referencia de clonación: decodifica cualquier formato de
//! audio admitido, lo mezcla a mono y lo remuestrea a 24 kHz en flotante.
//!
//! Formatos admitidos, por la extensión y por el contenido del archivo: WAV
//! (cualquier frecuencia, número de canales y profundidad entera o flotante),
//! FLAC, MP3, Ogg Vorbis y M4A (AAC y ALAC). Opus y vídeo quedan fuera. La
//! mezcla a mono promedia los canales salvo que su correlación sea negativa o
//! que uno quede más de 20 dB por debajo del otro, en cuyo caso se toma el
//! canal de mayor RMS. Un archivo que termina antes de lo que declara su
//! cabecera se decodifica hasta donde llega; una frecuencia de muestreo de 0 Hz
//! se rechaza. No hay recorte de silencios, eliminación de componente
//! continua ni cuantización: las muestras llegan al mel tal cual las deja el
//! remuestreo síncrono de 1024 puntos con ventana BlackmanHarris2.

use std::fs::File;
use std::path::Path;

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::audioadapter_buffers::owned::InterleavedOwned;
use rubato::{Async, FixedAsync, Resampler, SincInterpolationParameters, WindowFunction};
use symphonia::core::codecs::audio::AudioCodecParameters;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use qwen_core::config::SAMPLE_RATE;

use crate::error::EngineError;

/// Longitud del filtro síncrono del remuestreo a 24 kHz.
const SINC_LEN: usize = 1024;

/// Textos de los formatos que el mensaje de rechazo nombra.
const FORMATS_TEXT: &str = "WAV, FLAC, MP3, Ogg Vorbis o M4A (AAC/ALAC)";

fn invalid_arg(message: String) -> EngineError {
    EngineError::InvalidArg(message)
}

fn unsupported(path: &Path, detail: &str) -> EngineError {
    EngineError::InvalidArg(format!(
        "la referencia de clonación {} no es un formato de audio admitido ({FORMATS_TEXT}): {detail}",
        path.display()
    ))
}

/// Decodifica el primer canal de audio puro a `f32` entrelazado, con su
/// frecuencia y número de canales. Rechaza contenedores con pistas que no
/// sean de audio, formatos no admitidos, archivos vacíos o corruptos y una
/// frecuencia de muestreo de 0 Hz. Un archivo cortado antes de lo que declara su
/// cabecera se decodifica hasta donde llega.
fn decode_interleaved(path: &Path) -> Result<(Vec<f32>, u32, usize), EngineError> {
    let file = File::open(path).map_err(|e| {
        EngineError::InvalidArg(format!(
            "no se puede abrir el archivo de referencia {}: {e}",
            path.display()
        ))
    })?;
    if file.metadata().map(|m| m.len()).unwrap_or(0) == 0 {
        return Err(unsupported(path, "el archivo está vacío"));
    }
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| unsupported(path, &format!("no se pudo reconocer el formato ({e})")))?;

    // Cualquier pista que no sea de audio rechaza el archivo entero.
    for track in format.tracks() {
        match &track.codec_params {
            Some(CodecParameters::Audio(_)) => {}
            Some(CodecParameters::Video(_)) => {
                return Err(unsupported(path, "contiene una pista de vídeo"));
            }
            Some(CodecParameters::Subtitle(_)) => {
                return Err(unsupported(path, "contiene una pista de subtítulos"));
            }
            None => {
                return Err(unsupported(path, "la pista no declara un códec de audio"));
            }
            _ => {
                return Err(unsupported(path, "contiene una pista que no es de audio"));
            }
        }
    }

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| unsupported(path, "no tiene pista de audio"))?;
    let params: &AudioCodecParameters = track
        .codec_params
        .as_ref()
        .and_then(|p| p.audio())
        .ok_or_else(|| unsupported(path, "la pista de audio no declara parámetros"))?;
    if params.codec == symphonia::core::codecs::audio::CODEC_ID_NULL_AUDIO {
        return Err(unsupported(path, "la pista de audio no declara un códec"));
    }
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &Default::default())
        .map_err(|e| unsupported(path, &format!("códec de audio no admitido ({e})")))?;

    let mut interleaved: Vec<f32> = Vec::new();
    let mut rate: Option<u32> = None;
    let mut channels: Option<usize> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(SymphoniaError::IoError(ref e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => {
                return Err(unsupported(
                    path,
                    &format!("error al leer el contenedor ({e})"),
                ));
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded = decoder
            .decode(&packet)
            .map_err(|e| unsupported(path, &format!("error al decodificar el audio ({e})")))?;
        if rate.is_none() {
            rate = Some(decoded.spec().rate());
            channels = Some(decoded.spec().channels().count());
        }
        let mut buf = vec![0.0f32; decoded.samples_interleaved()];
        decoded.copy_to_slice_interleaved(&mut buf);
        interleaved.extend_from_slice(&buf);
    }
    let _ = decoder.finalize();

    let rate = rate.ok_or_else(|| unsupported(path, "no se decodificó ninguna muestra"))?;
    if rate == 0 {
        return Err(unsupported(
            path,
            "declara una frecuencia de muestreo de 0 Hz",
        ));
    }
    let channels = channels.unwrap_or(0);
    if channels == 0 || interleaved.is_empty() {
        return Err(unsupported(path, "no se decodificó ninguna muestra"));
    }
    Ok((interleaved, rate, channels))
}

/// Mezcla a mono: promedio de canales, salvo correlación negativa entre dos
/// canales o un canal más de 20 dB por debajo del de mayor RMS, en cuyo caso
/// se toma el canal de mayor RMS completo.
fn mix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let frames = interleaved.len() / channels;
    // RMS por canal.
    let mut sums = vec![0.0f64; channels];
    for frame in interleaved[..frames * channels].chunks_exact(channels) {
        for (c, &s) in frame.iter().enumerate() {
            sums[c] += (s as f64) * (s as f64);
        }
    }
    let rms: Vec<f64> = sums
        .iter()
        .map(|&s| (s / frames.max(1) as f64).sqrt())
        .collect();
    let (loudest, &loudest_rms) = rms
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap();
    // Correlación entre el canal más fuerte y cada uno de los demás.
    let mut negative_correlation = false;
    for other in 0..channels {
        if other == loudest {
            continue;
        }
        let (mut sxy, mut sxx, mut syy) = (0.0f64, 0.0f64, 0.0f64);
        for f in 0..frames {
            let x = interleaved[f * channels + loudest] as f64;
            let y = interleaved[f * channels + other] as f64;
            sxy += x * y;
            sxx += x * x;
            syy += y * y;
        }
        if sxy < 0.0 && sxx > 0.0 && syy > 0.0 {
            negative_correlation = true;
            break;
        }
    }
    let weakest_rms = rms.iter().cloned().fold(f64::INFINITY, f64::min);
    let level_falloff = loudest_rms <= 0.0
        || weakest_rms <= 0.0
        || 20.0 * (loudest_rms / weakest_rms).log10() > 20.0;
    if negative_correlation || level_falloff {
        return (0..frames)
            .map(|f| interleaved[f * channels + loudest])
            .collect();
    }
    (0..frames)
        .map(|f| {
            let sum: f32 = interleaved[f * channels..(f + 1) * channels].iter().sum();
            sum / channels as f32
        })
        .collect()
}

/// Remuestrea mono a 24 kHz con el remuestreador síncrono adoptado. Sin
/// cambio de frecuencia, devuelve las muestras tal cual.
fn resample_mono(mono: &[f32], rate_in: u32) -> Result<Vec<f32>, EngineError> {
    let rate_out = SAMPLE_RATE as u32;
    if rate_in == rate_out {
        return Ok(mono.to_vec());
    }
    let frames = mono.len();
    let ratio = rate_out as f64 / rate_in as f64;
    let params = SincInterpolationParameters::new(SINC_LEN, WindowFunction::BlackmanHarris2);
    let chunk = (frames / 8).max(256);
    let mut resampler = Async::<f32>::new_sinc(ratio, 1.0, &params, chunk, 1, FixedAsync::Input)
        .map_err(|e| invalid_arg(format!("no se pudo crear el remuestreador: {e}")))?;
    let input = InterleavedSlice::new(mono, 1, frames)
        .map_err(|e| invalid_arg(format!("entrada de remuestreo inválida: {e}")))?;
    let rendered: InterleavedOwned<f32> = resampler
        .process_all(&input, frames, None)
        .map_err(|e| invalid_arg(format!("error al remuestrear: {e}")))?;
    let out = rendered.take_data();
    if out.is_empty() {
        return Err(invalid_arg(
            "la conversión de la referencia no produjo muestras".to_string(),
        ));
    }
    Ok(out)
}

/// Único lector de la referencia de clonación: devuelve muestras mono a
/// 24 kHz desde cualquier formato admitido.
pub fn load_reference_audio(path: &Path) -> Result<Vec<f32>, EngineError> {
    let (interleaved, rate, channels) = decode_interleaved(path)?;
    let mono = mix_to_mono(&interleaved, channels);
    resample_mono(&mono, rate)
}
