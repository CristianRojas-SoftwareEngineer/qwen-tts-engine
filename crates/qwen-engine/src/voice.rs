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

/// Exponente fijo de la media generalizada con la que se comprime el mel al clonar.
const COMPRESS_GENP_P: f64 = 0.95;

/// Comprime un espectrograma mel en el tiempo con la media generalizada de exponente
/// `COMPRESS_GENP_P` ponderada por área: la salida tiene `n_frames / rate` frames y el
/// frame de salida `i` es `ln(Σ w·exp(p·mel) / Σw) / p` sobre el span de entrada
/// `[i·rate, (i+1)·rate)`, con pesos `w` de solape fraccionario de cada frame de entrada
/// con ese span. Es la compresión de la referencia al clonar (sin tocar la forma de onda
/// ni aplicar ningún preprocesado a las muestras).
fn compress_mel_frames(mel: &[f32], n_frames: usize, rate: f64) -> (Vec<f32>, usize) {
    if n_frames == 0 {
        return (Vec::new(), 0);
    }
    let out_frames = (n_frames as f64 / rate).round() as usize;
    let mut compressed = vec![0.0f32; out_frames * MEL_DIM];
    for i in 0..out_frames {
        let a = i as f64 * rate;
        let b = a + rate;
        let j0 = a.floor().max(0.0) as usize;
        let j1 = (b.ceil() as usize).min(n_frames);
        let (mut sw, mut sv) = (0.0f64, vec![0.0f64; MEL_DIM]);
        for j in j0..j1.max(j0 + 1) {
            let w = (b.min((j + 1) as f64) - a.max(j as f64)).max(0.0);
            if w <= 0.0 {
                continue;
            }
            let jj = j.min(n_frames - 1);
            sw += w;
            for d in 0..MEL_DIM {
                sv[d] += w * (COMPRESS_GENP_P * mel[jj * MEL_DIM + d] as f64).exp();
            }
        }
        for d in 0..MEL_DIM {
            compressed[i * MEL_DIM + d] = if sw > 0.0 && sv[d] > 0.0 {
                ((sv[d] / sw).ln() / COMPRESS_GENP_P) as f32
            } else {
                mel[j0.min(n_frames - 1) * MEL_DIM + d]
            };
        }
    }
    (compressed, out_frames)
}

/// RMS objetivo de los tramos sonoros de la referencia al clonar.
const REF_VOICED_RMS: f64 = 0.1;

/// Escala la ganancia de la referencia para que el RMS de sus tramos sonoros sea
/// `REF_VOICED_RMS`. Los tramos sonoros son los frames de 10 ms cuyo RMS supera en
/// 40 dB al frame más fuerte de la propia señal: el umbral relativo hace la escala
/// invariante a la ganancia de entrada y a los silencios añadidos. Solo cambia la
/// ganancia (no filtra ni recorta); sin tramos sonoros devuelve la entrada intacta.
fn normalize_ref_rms(samples: &[f32]) -> Vec<f32> {
    const FRAME: usize = 240;
    if samples.is_empty() {
        return Vec::new();
    }
    let frame_rms: Vec<f64> = samples
        .chunks(FRAME)
        .map(|f| {
            let ss: f64 = f.iter().map(|&v| (v as f64) * (v as f64)).sum();
            (ss / f.len() as f64).sqrt()
        })
        .collect();
    let max_rms = frame_rms.iter().copied().fold(0.0f64, f64::max);
    if max_rms <= 0.0 {
        return samples.to_vec();
    }
    let threshold = max_rms * 0.01;
    let (mut ss, mut count) = (0.0f64, 0usize);
    for (i, &fr) in frame_rms.iter().enumerate() {
        if fr > threshold {
            let f = &samples[i * FRAME..((i + 1) * FRAME).min(samples.len())];
            ss += f.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
            count += f.len();
        }
    }
    if count == 0 {
        return samples.to_vec();
    }
    let gain = (REF_VOICED_RMS / (ss / count as f64).sqrt()) as f32;
    samples.iter().map(|&v| v * gain).collect()
}

/// Clona una voz desde muestras PCM `f32` mono a 24 kHz en memoria.
///
/// Escala la ganancia de la referencia ([`normalize_ref_rms`]), extrae su espectrograma
/// mel sin filtrar ni recortar la señal,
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
    let samples_24khz = normalize_ref_rms(samples_24khz);
    let (mel, n_frames) = mel_spectrogram(&samples_24khz)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compress_mel_frames_uses_generalized_mean_p095() {
        // Mel sintético determinista: valor(j, d) = ((j·37 + d·11) mod 13)·0,31 − 1,7.
        // Los esperados salen de la misma fórmula (span de 1,5 frames con pesos de solape,
        // ln(Σw·exp(0,95·x)/Σw)/0,95 en f64) evaluada sobre esos valores.
        let n_frames = 5usize;
        let mut mel = vec![0.0f32; n_frames * MEL_DIM];
        for j in 0..n_frames {
            for d in 0..MEL_DIM {
                mel[j * MEL_DIM + d] =
                    (((j * 37 + d * 11) % 13) as f32) * 0.31 - 1.7;
            }
        }
        let (out, out_frames) = compress_mel_frames(&mel, n_frames, 1.5);
        assert_eq!(out_frames, 3);
        let expected: [(usize, usize, f64); 6] = [
            (0, 0, 0.6329848083932281),
            (0, 5, -0.9390593106914492),
            (1, 0, 1.33943544583736),
            (1, 127, -0.8305645677509171),
            (2, 3, 0.942984751172769),
            (2, 64, 0.9209406828447166),
        ];
        for (i, d, want) in expected {
            let got = out[i * MEL_DIM + d] as f64;
            assert!(
                (got - want).abs() < 1e-5,
                "salida {i} banda {d}: {got}, se esperaba {want}"
            );
        }
        assert_eq!(compress_mel_frames(&[], 0, 1.5), (Vec::new(), 0));
    }

    #[test]
    fn normalize_ref_rms_targets_voiced_level_invariance() {
        let sine = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| {
                    0.05f32
                        * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 24000.0).sin()
                })
                .collect()
        };
        let mut x = vec![0.0f32; 12_000];
        x.extend(sine(24_000));
        x.extend(vec![0.0f32; 12_000]);
        let y = normalize_ref_rms(&x);
        let voiced = &y[12_000..36_000];
        let rms = (voiced.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
            / voiced.len() as f64)
            .sqrt();
        assert!((rms - REF_VOICED_RMS).abs() < 1e-3, "RMS sonoro {rms}");

        // Invariante a la ganancia de entrada y a silencios añadidos: la misma voz a
        // −12 dB y con más silencio normaliza a la misma forma de onda sonora.
        let mut x2 = vec![0.0f32; 24_000];
        x2.extend(sine(24_000).iter().map(|&v| v * 0.25));
        x2.extend(vec![0.0f32; 24_000]);
        let y2 = normalize_ref_rms(&x2);
        let voiced2 = &y2[24_000..48_000];
        for (a, b) in voiced.iter().zip(voiced2.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} frente a {b}");
        }

        let silencio = vec![0.0f32; 1000];
        assert_eq!(normalize_ref_rms(&silencio), silencio);
        assert!(normalize_ref_rms(&[]).is_empty());
    }
}

