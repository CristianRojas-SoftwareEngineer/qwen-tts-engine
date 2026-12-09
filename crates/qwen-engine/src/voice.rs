// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! La voz de una síntesis: x-vector del locutor e idioma declarado.

use std::path::Path;

use qwen_core::config::{DEFAULT_LANGUAGE_ID, MEL_DIM, SAMPLE_RATE};
use qwen_core::QVoiceFile;
use qwen_kernels::ComputeRuntime;

use crate::audio::read_wav_24khz;
use crate::error::EngineError;
use crate::model::Model06B;
use crate::voice_clone::{mel_spectrogram, speaker_encoder_forward};

/// x-vector de la voz `default` incorporada (1024 `f32` little-endian).
const DEFAULT_VOICE_XVEC: &[u8] = include_bytes!("../assets/default_voice.xvec");
const _: () = assert!(DEFAULT_VOICE_XVEC.len() == 4096);

/// Nombre de la voz incorporada.
pub const DEFAULT_VOICE_NAME: &str = "default";

/// Voz de una síntesis. Es inmutable una vez construida.
#[derive(Debug, Clone)]
pub struct Voice {
    pub name: String,
    /// Idioma propio de la voz (`None` si no declara ninguno).
    pub language_id: Option<i32>,
    /// x-vector del locutor.
    pub xvector: Vec<f32>,
    /// Ritmo de compensación al sintetizar con esta voz (1,0 si su referencia no se comprimió).
    pub compensation_rate: f32,
}

/// Opciones para clonar una voz desde un audio de referencia.
#[derive(Debug, Clone, Default)]
pub struct CloneOptions {
    pub language_id: Option<i32>,
    pub silent: bool,
}

/// Error si `path` no tiene extensión `.qvoice`.
pub fn ensure_qvoice_path(path: &Path) -> Result<(), EngineError> {
    let is_qvoice = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("qvoice"));
    if is_qvoice {
        Ok(())
    } else {
        Err(EngineError::InvalidArg(format!(
            "los archivos de voz deben ser .qvoice (se obtuvo {})",
            path.display()
        )))
    }
}

impl Voice {
    /// Voz `default` incorporada en el binario; es la voz por defecto del motor.
    pub fn builtin_default() -> Self {
        let xvector: Vec<f32> = DEFAULT_VOICE_XVEC
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Self {
            name: DEFAULT_VOICE_NAME.to_string(),
            language_id: Some(DEFAULT_LANGUAGE_ID),
            xvector,
            compensation_rate: 0.75,
        }
    }

    /// Carga un perfil `.qvoice` v7. La voz se llama como el archivo (sin extensión).
    pub fn load(path: &Path, silent: bool) -> Result<Self, EngineError> {
        ensure_qvoice_path(path)?;
        let qv = QVoiceFile::read_from_file(path)?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                EngineError::InvalidArg(format!(
                    "no se puede obtener el nombre de la voz de {}",
                    path.display()
                ))
            })?
            .to_string();
        let voice = Self::from_qvoice(qv, name);
        if !silent {
            eprintln!(
                "Clonación de voz: .qvoice cargado desde {}",
                path.display()
            );
        }
        Ok(voice)
    }

    /// Construye la voz desde un perfil ya leído, con el nombre dado. Es el único camino que
    /// construye una voz desde un perfil, al cargar y al clonar.
    pub fn from_qvoice(qv: QVoiceFile, name: String) -> Self {
        let language_id = if qv.lang_id == 0 {
            None
        } else {
            Some(qv.lang_id as i32)
        };
        Self {
            name,
            language_id,
            xvector: qv.speaker_embedding,
            compensation_rate: qv.compensation_rate,
        }
    }
}

/// Comprime un espectrograma mel en el tiempo por interpolación lineal de frames:
/// la salida tiene `n_frames / rate` frames y cada uno mezcla los dos frames vecinos
/// de la entrada. Es la compresión de la referencia al clonar (sin tocar la forma de
/// onda ni aplicar ningún preprocesado a las muestras).
fn compress_mel_frames(mel: &[f32], n_frames: usize, rate: f64) -> (Vec<f32>, usize) {
    let out_frames = (n_frames as f64 / rate).round() as usize;
    let mut compressed = vec![0.0f32; out_frames * MEL_DIM];
    for i in 0..out_frames {
        let pos = i as f64 * rate;
        let lo = (pos.floor() as usize).min(n_frames - 1);
        let hi = (lo + 1).min(n_frames - 1);
        let frac = (pos - lo as f64) as f32;
        for d in 0..MEL_DIM {
            compressed[i * MEL_DIM + d] =
                mel[lo * MEL_DIM + d] * (1.0 - frac) + mel[hi * MEL_DIM + d] * frac;
        }
    }
    (compressed, out_frames)
}

/// Clona una voz desde muestras PCM `f32` mono a 24 kHz en memoria.
///
/// Extrae el espectrograma mel de la referencia tal cual (sin preprocesado de la señal),
/// lo comprime a 1,5× en el dominio mel con [`compress_mel_frames`] y extrae el x-vector
/// de ese mel acelerado: el modelo imita un habla más rápida desde la huella y el perfil
/// guarda la compensación fija 0,75 para devolver el ritmo natural al sintetizar. Es el
/// camino común para referencias procedentes de archivo o de micrófono.
pub fn clone_voice_from_samples(
    runtime: &ComputeRuntime,
    model: &Model06B,
    samples_24khz: &[f32],
    opts: &CloneOptions,
) -> Result<QVoiceFile, EngineError> {
    let (mel, n_frames) = mel_spectrogram(samples_24khz)?;
    let (compressed, out_frames) = compress_mel_frames(&mel, n_frames, 1.5);
    if !opts.silent {
        eprintln!("Espectrograma mel: {out_frames} frames x {MEL_DIM} mels");
    }
    let speaker_embedding =
        speaker_encoder_forward(runtime, &model.speaker_encoder, &compressed, out_frames);

    Ok(QVoiceFile {
        speaker_embedding,
        lang_id: opts.language_id.map_or(0, |l| l as u32),
        compensation_rate: 0.75,
    })
}

/// Clona una voz desde un archivo WAV de referencia (PCM mono de 16 bits a 24 kHz).
///
/// Lee el WAV y delega en [`clone_voice_from_samples`]. Devuelve solo el perfil (`QVoiceFile`,
/// con `lang_id` 0 si no se dio idioma): es lo que se guarda y de lo que se construye la voz
/// con [`Voice::from_qvoice`].
pub fn clone_voice(
    runtime: &ComputeRuntime,
    model: &Model06B,
    ref_wav: &Path,
    opts: &CloneOptions,
) -> Result<QVoiceFile, EngineError> {
    let audio = read_wav_24khz(ref_wav)?;
    if !opts.silent {
        eprintln!(
            "Audio de referencia: {} ({} muestras, {} Hz, {:.2}s)",
            ref_wav.display(),
            audio.len(),
            SAMPLE_RATE,
            audio.len() as f32 / SAMPLE_RATE as f32
        );
    }
    clone_voice_from_samples(runtime, model, &audio, opts)
}

