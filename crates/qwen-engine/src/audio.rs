// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use qwen_core::config::SAMPLE_RATE;

use crate::error::EngineError;

#[inline]
fn f32_to_s16le_clamped(s: f32) -> i16 {
    let clamped = if s.is_nan() { 0.0 } else { s.clamp(-1.0, 1.0) };
    (clamped * 32767.0f32) as i16
}

pub fn apply_gain(samples: &mut [f32], gain: f32) {
    if (gain - 1.0).abs() < f32::EPSILON {
        return;
    }
    for s in samples.iter_mut() {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }
}

fn hann_window(n: usize) -> Vec<f32> {
    let mut win = vec![0.0f32; n];
    for (i, w) in win.iter_mut().enumerate() {
        *w = 0.5f32 * (1.0f32 - (2.0f32 * std::f32::consts::PI * i as f32 / (n - 1) as f32).cos());
    }
    win
}

/// Etapa incremental de estiramiento temporal WSOLA: produce el mismo resultado que
/// procesar el audio completo, pero aceptando muestras por trozos y emitiendo cada salto
/// de salida cuando su solapamiento está cerrado. Para decidir la siguiente ventana se
/// exigen las candidatas completas de la búsqueda, así que la anticipación de entrada es
/// de hasta `1024 + 256 + 512·rate` muestras.
pub struct StretchStage {
    rate: f32,
    bypass: bool,
    ha: f64,
    n: usize,
    hs: usize,
    tol: usize,
    win: Vec<f32>,
    in_buf: Vec<f32>,
    in_base: usize,
    out_buf: Vec<f32>,
    wsum_buf: Vec<f32>,
    out_base: usize,
    xs: usize,
    oy: usize,
    nominal: f64,
    added: bool,
    done: bool,
    finished: bool,
    emitted: usize,
}

impl StretchStage {
    pub fn new(rate: f32) -> Self {
        let rate = if !rate.is_finite() || rate <= 0.0 {
            1.0
        } else {
            rate.clamp(0.25, 4.0)
        };
        let n = 1024usize;
        let hs = n / 2;
        Self {
            rate,
            bypass: (rate - 1.0).abs() < f32::EPSILON,
            ha: hs as f64 * rate as f64,
            n,
            hs,
            tol: n / 4,
            win: hann_window(n),
            in_buf: Vec::new(),
            in_base: 0,
            out_buf: Vec::new(),
            wsum_buf: Vec::new(),
            out_base: 0,
            xs: 0,
            oy: 0,
            nominal: 0.0,
            added: false,
            done: false,
            finished: false,
            emitted: 0,
        }
    }

    /// Alimenta muestras y devuelve las de salida que ya pueden cerrarse.
    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if self.finished {
            return Vec::new();
        }
        if self.bypass {
            return samples.to_vec();
        }
        self.in_buf.extend_from_slice(samples);
        let mut out = Vec::new();
        self.process(false, &mut out);
        out
    }

    /// Cierra la entrada: reproduce el fin del proceso por lotes y vacía el colchón.
    pub fn finish(&mut self) -> Vec<f32> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        if self.bypass {
            return Vec::new();
        }
        let total = self.total_in();
        if total < 16 {
            return self.in_buf.clone();
        }
        if total < self.n && self.emitted == 0 && !self.added {
            // Sin ninguna ventana cerrada aún, la geometría por lotes es la de la entrada completa.
            self.n = total;
            self.hs = total / 2;
            self.tol = total / 4;
            self.win = hann_window(total);
            self.ha = self.hs as f64 * self.rate as f64;
        }
        let mut out = Vec::new();
        self.process(true, &mut out);
        let final_len = self.oy + self.n;
        self.emit_until(final_len, &mut out);
        self.in_buf.clear();
        self.out_buf.clear();
        self.wsum_buf.clear();
        out
    }

    fn total_in(&self) -> usize {
        self.in_base + self.in_buf.len()
    }

    fn input_at(&self, abs: usize) -> f32 {
        self.in_buf[abs - self.in_base]
    }

    fn ensure_out(&mut self, end_abs: usize) {
        let end_idx = end_abs - self.out_base;
        if end_idx > self.out_buf.len() {
            self.out_buf.resize(end_idx, 0.0);
            self.wsum_buf.resize(end_idx, 0.0);
        }
    }

    fn emit_until(&mut self, until: usize, out: &mut Vec<f32>) {
        if until <= self.emitted {
            return;
        }
        self.ensure_out(until);
        for abs in self.emitted..until {
            let idx = abs - self.out_base;
            if self.wsum_buf[idx] > 1e-6 {
                self.out_buf[idx] /= self.wsum_buf[idx];
            }
            out.push(self.out_buf[idx]);
        }
        self.emitted = until;
    }

    fn drain_output(&mut self) {
        if self.emitted > self.out_base {
            let d = self.emitted - self.out_base;
            self.out_buf.drain(..d);
            self.wsum_buf.drain(..d);
            self.out_base = self.emitted;
        }
    }

    fn drain_input(&mut self) {
        let keep = self.xs.saturating_sub(2 * self.tol);
        if keep > self.in_base {
            let d = keep - self.in_base;
            self.in_buf.drain(..d);
            self.in_base = keep;
        }
    }

    fn process(&mut self, end: bool, out: &mut Vec<f32>) {
        loop {
            if self.done || self.xs + self.n > self.total_in() {
                break;
            }
            if !self.added {
                self.ensure_out(self.oy + self.n);
                for i in 0..self.n {
                    let idx = (self.oy + i) - self.out_base;
                    let acc = self.input_at(self.xs + i) * self.win[i];
                    self.out_buf[idx] += acc;
                    self.wsum_buf[idx] += self.win[i];
                }
                self.added = true;
                // Este salto ya tiene todas sus contribuciones: la ventana siguiente
                // empieza justo donde termina.
                self.emit_until(self.oy + self.hs, out);
                self.drain_output();
            }
            let tstart = self.xs + self.hs;
            let nominal_next = self.nominal + self.ha;
            let center = (nominal_next + 0.5) as isize;
            if !end {
                // Sin fin de entrada no se decide: falta la ventana de correlación o
                // alguna candidata completa de la búsqueda.
                if tstart + self.n > self.total_in() {
                    break;
                }
                if center + self.tol as isize + self.n as isize > self.total_in() as isize {
                    break;
                }
            }
            let next: isize = if tstart + self.n > self.total_in() {
                center
            } else {
                let mut best_d = 0isize;
                let mut best = -1e300f64;
                for d in -(self.tol as isize)..=(self.tol as isize) {
                    let s = center + d;
                    if s < 0 || (s as usize) + self.n > self.total_in() {
                        continue;
                    }
                    let su = s as usize;
                    let mut num = 0.0f64;
                    let mut en = 0.0f64;
                    for i in 0..self.n {
                        let a = self.input_at(su + i) as f64;
                        num += a * (self.input_at(tstart + i) as f64);
                        en += a * a;
                    }
                    let score = num / (en.sqrt() + 1e-9);
                    if score > best {
                        best = score;
                        best_d = d;
                    }
                }
                center + best_d
            };
            self.nominal = nominal_next;
            let next = next.max(0) as usize;
            if next + self.n > self.total_in() {
                self.done = true;
                break;
            }
            self.xs = next;
            self.oy += self.hs;
            self.added = false;
            self.drain_input();
        }
    }
}

/// Estiramiento temporal preservando el tono mediante WSOLA (`--rate`), sobre la etapa incremental.
pub fn time_stretch(input: &[f32], rate: f32) -> Vec<f32> {
    let mut stage = StretchStage::new(rate);
    let mut out = stage.push(input);
    out.extend(stage.finish());
    out
}

pub fn encode_wav_bytes(samples: &[f32]) -> Vec<u8> {
    let sample_rate = SAMPLE_RATE as u32;
    let n_samples = samples.len();
    let data_bytes_usize = n_samples.saturating_mul(2);
    let data_size = u32::try_from(data_bytes_usize).unwrap_or(u32::MAX);
    let file_size = 36u32.saturating_add(data_size);
    let byte_rate = sample_rate.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + data_bytes_usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());

    let (fade_in, fade_out) = edge_fade_lens(n_samples);
    for (i, &orig) in samples.iter().enumerate() {
        let s = edge_fade_out(edge_fade_in(orig, i, fade_in), i, n_samples, fade_out);
        out.extend_from_slice(&f32_to_s16le_clamped(s).to_le_bytes());
    }
    out
}

/// Longitudes de las rampas de borde de una síntesis de `n_samples` muestras: entrada de 5 ms y
/// salida de 40 ms, cada una acotada a la mitad del audio.
fn edge_fade_lens(n_samples: usize) -> (usize, usize) {
    let fade_in = (SAMPLE_RATE / 200).min(n_samples / 2);
    let fade_out = (SAMPLE_RATE * 40 / 1000).min(n_samples / 2);
    (fade_in, fade_out)
}

#[inline]
fn edge_fade_in(s: f32, i: usize, fade_in: usize) -> f32 {
    if fade_in > 0 && i < fade_in {
        s * ((i as f32) / (fade_in as f32))
    } else {
        s
    }
}

#[inline]
fn edge_fade_out(s: f32, i: usize, n_samples: usize, fade_out: usize) -> f32 {
    if fade_out > 0 && i >= n_samples - fade_out {
        s * (((n_samples - 1 - i) as f32) / (fade_out as f32))
    } else {
        s
    }
}

/// Rampas de borde para salidas en *streaming*, con el mismo resultado bit a bit que
/// `encode_wav_bytes` sobre el audio completo (la ganancia se aplica antes, fuera de aquí).
///
/// La rampa de salida necesita saber dónde acaba el audio: se retienen los últimos 40 ms (y todo
/// hasta acumular 80 ms, para que las longitudes de rampa sean las definitivas) y se emiten con la
/// llamada siguiente o en `finish`.
struct StreamEdgeRamp {
    pending: Vec<f32>,
    emitted: usize,
}

impl StreamEdgeRamp {
    fn new() -> Self {
        Self {
            pending: Vec::new(),
            emitted: 0,
        }
    }

    /// Añade `samples` y escribe en `out` (PCM s16le) las muestras que ya no pueden caer en la
    /// rampa de salida.
    fn push(&mut self, samples: &[f32], out: &mut Vec<u8>) {
        self.pending.extend_from_slice(samples);
        let (fade_in_max, hold) = edge_fade_lens(usize::MAX);
        // Con al menos 2 × `hold` muestras en total, las rampas definitivas son las máximas y
        // ninguna muestra fuera de las últimas `hold` cae en la de salida.
        if self.emitted + self.pending.len() < 2 * hold {
            return;
        }
        let ready = self.pending.len() - hold;
        out.reserve(ready * 2);
        for (j, &s) in self.pending[..ready].iter().enumerate() {
            let v = edge_fade_in(s, self.emitted + j, fade_in_max);
            out.extend_from_slice(&f32_to_s16le_clamped(v).to_le_bytes());
        }
        self.pending.drain(..ready);
        self.emitted += ready;
    }

    /// Escribe en `out` las muestras retenidas con la rampa de salida definitiva.
    fn finish(&mut self, out: &mut Vec<u8>) {
        let n_samples = self.emitted + self.pending.len();
        let (fade_in, fade_out) = edge_fade_lens(n_samples);
        out.reserve(self.pending.len() * 2);
        for (j, &s) in self.pending.iter().enumerate() {
            let i = self.emitted + j;
            let v = edge_fade_out(edge_fade_in(s, i, fade_in), i, n_samples, fade_out);
            out.extend_from_slice(&f32_to_s16le_clamped(v).to_le_bytes());
        }
        self.emitted = n_samples;
        self.pending.clear();
    }
}

pub fn write_wav(path: &Path, samples: &[f32]) -> Result<(), EngineError> {
    let bytes = encode_wav_bytes(samples);
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(&bytes)?;
    w.flush()?;
    Ok(())
}

pub trait AudioSink: Send {
    fn write_samples(&mut self, samples: &[f32]) -> Result<(), EngineError>;
    fn finish(&mut self) -> Result<(), EngineError>;
}

pub struct MemorySink {
    pub samples: Vec<f32>,
}

impl MemorySink {
    pub fn new(capacity: usize) -> Self {
        Self {
            samples: Vec::with_capacity(capacity),
        }
    }
}

impl AudioSink for MemorySink {
    fn write_samples(&mut self, samples: &[f32]) -> Result<(), EngineError> {
        self.samples.extend_from_slice(samples);
        Ok(())
    }

    fn finish(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// Destino envolvente que aplica la etapa de estirado y reenvía al destino interno.
/// El umbral de paso conserva el de `plain_buffer`: un ritmo a 10⁻⁴ de la unidad o menos
/// no estira; el resto lo sanea la propia etapa.
pub struct StretchSink<'a> {
    stage: StretchStage,
    dest: &'a mut (dyn AudioSink + Send),
    written: usize,
}

impl<'a> StretchSink<'a> {
    pub fn new(rate: f32, dest: &'a mut (dyn AudioSink + Send)) -> Self {
        let effective = if (rate - 1.0).abs() <= 1e-4 { 1.0 } else { rate };
        Self {
            stage: StretchStage::new(effective),
            dest,
            written: 0,
        }
    }

    /// Muestras entregadas al destino interno tras el estirado.
    pub fn written(&self) -> usize {
        self.written
    }

    fn forward(&mut self, out: &[f32]) -> Result<(), EngineError> {
        if !out.is_empty() {
            self.dest.write_samples(out)?;
            self.written += out.len();
        }
        Ok(())
    }
}

impl AudioSink for StretchSink<'_> {
    fn write_samples(&mut self, samples: &[f32]) -> Result<(), EngineError> {
        let out = self.stage.push(samples);
        self.forward(&out)
    }

    fn finish(&mut self) -> Result<(), EngineError> {
        let out = self.stage.finish();
        self.forward(&out)?;
        self.dest.finish()
    }
}

/// Destino de bytes PCM s16le ya procesados (ganancia y rampas de borde aplicadas).
pub trait PcmWrite {
    fn write_pcm(&mut self, b: &[u8]) -> std::io::Result<()>;
    /// Cierra el destino tras el último `write_pcm`.
    fn finish(&mut self) -> std::io::Result<()>;
}

/// Único destino de audio del camino de síntesis en *streaming*: aplica las rampas de borde
/// (entrada de 5 ms, salida de 40 ms, con retención de la cola) y entrega el PCM a `W`.
/// No aplica ganancia: el llamador la aplica justo antes (`apply_gain`).
pub struct EdgeRampSink<W: PcmWrite> {
    ramp: StreamEdgeRamp,
    writer: W,
    total_samples: usize,
}

impl<W: PcmWrite> EdgeRampSink<W> {
    pub fn new(writer: W) -> Self {
        Self {
            ramp: StreamEdgeRamp::new(),
            writer,
            total_samples: 0,
        }
    }

    /// Muestras recibidas hasta ahora (antes de retener la cola).
    pub fn total_samples(&self) -> usize {
        self.total_samples
    }
}

impl<W: PcmWrite + Send> AudioSink for EdgeRampSink<W> {
    fn write_samples(&mut self, samples: &[f32]) -> Result<(), EngineError> {
        if samples.is_empty() {
            return Ok(());
        }
        let mut buf = Vec::new();
        self.ramp.push(samples, &mut buf);
        self.total_samples += samples.len();
        if !buf.is_empty() {
            self.writer.write_pcm(&buf)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), EngineError> {
        let mut buf = Vec::new();
        self.ramp.finish(&mut buf);
        if !buf.is_empty() {
            self.writer.write_pcm(&buf)?;
        }
        self.writer.finish()?;
        Ok(())
    }
}

impl PcmWrite for Vec<u8> {
    fn write_pcm(&mut self, b: &[u8]) -> std::io::Result<()> {
        self.extend_from_slice(b);
        Ok(())
    }

    fn finish(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Escritor de PCM s16le en bruto por la salida estándar.
pub struct StdoutWriter;

impl PcmWrite for StdoutWriter {
    fn write_pcm(&mut self, buf: &[u8]) -> std::io::Result<()> {
        let mut out = std::io::stdout().lock();
        out.write_all(buf)?;
        out.flush()
    }

    fn finish(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn ffmpeg_convert_hint(path: &Path) -> String {
    format!(
        "La clonación de voz requiere un WAV de 24 kHz (PCM, 16 bits, mono).\nConvierte primero:\n  ffmpeg -i \"{}\" -ar 24000 -ac 1 output.wav",
        path.display()
    )
}

/// Único lector WAV de la clonación: solo WAV PCM mono de 16 bits a 24 kHz; cualquier otra cosa da un error con la sugerencia de `ffmpeg`.
pub fn read_wav_24khz(path: &Path) -> Result<Vec<f32>, EngineError> {
    let hint = ffmpeg_convert_hint(path);
    let invalid = |msg: String| EngineError::InvalidArg(format!("{msg}\n{hint}"));

    let f = File::open(path).map_err(|e| {
        EngineError::InvalidArg(format!(
            "Error: no se puede abrir el archivo {}: {e}",
            path.display()
        ))
    })?;
    let mut r = BufReader::new(f);
    let mut riff_hdr = [0u8; 12];
    let n = r.read(&mut riff_hdr)?;
    if n < 12 || &riff_hdr[..4] != b"RIFF" || &riff_hdr[8..12] != b"WAVE" {
        return Err(invalid(format!(
            "Error: {} no es un archivo WAV",
            path.display()
        )));
    }

    // (formato, canales, frecuencia, bits por muestra)
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut raw_data: Option<Vec<u8>> = None;

    loop {
        let mut chunk_id = [0u8; 4];
        if r.read_exact(&mut chunk_id).is_err() {
            break;
        }
        let mut sz_buf = [0u8; 4];
        if r.read_exact(&mut sz_buf).is_err() {
            break;
        }
        let chunk_size = u32::from_le_bytes(sz_buf);

        if &chunk_id == b"fmt " {
            let truncated = || invalid(format!("Error: chunk fmt truncado en {}", path.display()));
            if chunk_size < 16 {
                return Err(truncated());
            }
            let mut fmt_buf = [0u8; 16];
            r.read_exact(&mut fmt_buf).map_err(|_| truncated())?;
            fmt = Some((
                u16::from_le_bytes([fmt_buf[0], fmt_buf[1]]),
                u16::from_le_bytes([fmt_buf[2], fmt_buf[3]]),
                u32::from_le_bytes([fmt_buf[4], fmt_buf[5], fmt_buf[6], fmt_buf[7]]),
                u16::from_le_bytes([fmt_buf[14], fmt_buf[15]]),
            ));
            let extra = (chunk_size as usize) - 16 + ((chunk_size & 1) as usize);
            if extra > 0 {
                r.seek(SeekFrom::Current(extra as i64))?;
            }
        } else if &chunk_id == b"data" {
            let mut buf = Vec::new();
            let mut limited = (&mut r).take((chunk_size as u64).min(256 * 1024 * 1024));
            limited.read_to_end(&mut buf)?;
            raw_data = Some(buf);
            break;
        } else {
            let skip = (chunk_size as i64) + ((chunk_size & 1) as i64);
            if r.seek(SeekFrom::Current(skip)).is_err() {
                break;
            }
        }
    }

    let Some((audio_format, num_channels, sample_rate, bits_per_sample)) = fmt else {
        return Err(invalid(format!(
            "Error: el archivo WAV no tiene chunk fmt: {}",
            path.display()
        )));
    };
    if audio_format != 1
        || num_channels != 1
        || bits_per_sample != 16
        || sample_rate as usize != SAMPLE_RATE
    {
        return Err(invalid(format!(
            "Error: {} debe ser WAV PCM mono de 16 bits a {SAMPLE_RATE} Hz (se obtuvo: formato {audio_format}, {num_channels} canales, {bits_per_sample} bits, {sample_rate} Hz)",
            path.display()
        )));
    }

    let raw = raw_data.ok_or_else(|| {
        invalid(format!(
            "Error: el archivo WAV no tiene chunk data: {}",
            path.display()
        ))
    })?;
    if raw.is_empty() {
        return Err(invalid(format!(
            "Error: chunk data vacío en el archivo WAV: {}",
            path.display()
        )));
    }

    Ok(raw
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0f32)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// PCM s16le de referencia: ganancia y rampas sobre el audio completo (camino sin streaming).
    fn reference_pcm(samples: &[f32], volume: f32) -> Vec<u8> {
        let mut s = samples.to_vec();
        apply_gain(&mut s, volume);
        encode_wav_bytes(&s)[44..].to_vec()
    }

    fn streamed_pcm(samples: &[f32], volume: f32, chunk: usize) -> Vec<u8> {
        let mut sink = EdgeRampSink::new(Vec::<u8>::new());
        for c in samples.chunks(chunk) {
            let mut g = c.to_vec();
            apply_gain(&mut g, volume);
            sink.write_samples(&g).unwrap();
        }
        sink.finish().unwrap();
        sink.writer
    }

    /// Senoide de 220 Hz y amplitud 0,5 durante `secs` segundos a 24 kHz.
    fn sine_220(secs: usize) -> Vec<f32> {
        let sr = SAMPLE_RATE;
        (0..secs * sr)
            .map(|i| 0.5 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / sr as f32).sin())
            .collect()
    }

    /// Cruces por cero por muestra: proporcional a la frecuencia de una senoide.
    fn zero_crossing_rate(x: &[f32]) -> f64 {
        let n = x.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
        n as f64 / x.len() as f64
    }

    #[test]
    fn time_stretch_leaves_audio_unchanged_without_a_valid_rate() {
        let input = sine_220(1);
        for rate in [1.0f32, 0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(time_stretch(&input, rate), input, "rate {rate}");
        }
        assert!(time_stretch(&[], 0.5).is_empty());
        // Con menos de 16 muestras no cabe una ventana de análisis.
        let short = [0.1f32; 15];
        assert_eq!(time_stretch(&short, 0.5), short.to_vec());
    }

    #[test]
    fn time_stretch_clamps_the_rate_to_its_range() {
        let input = sine_220(1);
        assert_eq!(time_stretch(&input, 10.0), time_stretch(&input, 4.0));
        assert_eq!(time_stretch(&input, 0.1), time_stretch(&input, 0.25));
    }

    #[test]
    fn time_stretch_scales_duration_and_keeps_pitch() {
        let input = sine_220(3);
        let n_in = input.len() as f64;
        // Ventana de análisis y salto de síntesis del WSOLA para una entrada de más de 1 024 muestras.
        let (win, hop) = (1024.0f64, 512.0f64);
        let rate_zc = zero_crossing_rate(&input);
        for rate in [0.25f32, 0.5, 0.8, 1.25, 2.0, 4.0] {
            let out = time_stretch(&input, rate);
            // Cada salto avanza `hop * rate` muestras de entrada y escribe `hop` de salida, y la
            // última ventana completa añade `win`: la salida dura (n_in - win) / rate + win, con
            // el error de un salto porque el bucle termina en saltos enteros.
            let expected = (n_in - win) / rate as f64 + win;
            let len = out.len() as f64;
            assert!(
                (len - expected).abs() <= hop,
                "rate {rate}: {len} muestras, se esperaban {expected:.0} ± {hop}"
            );
            // El tono se conserva: cambiar la velocidad remuestreando movería la frecuencia en el
            // factor `rate` (20 % o más en estos casos); un 1 % separa los dos comportamientos.
            // Se excluye una ventana en cada extremo, donde el solapamiento está incompleto.
            let middle = &out[1024..out.len() - 1024];
            let ratio = zero_crossing_rate(middle) / rate_zc;
            assert!((ratio - 1.0).abs() < 0.01, "rate {rate}: la frecuencia cambió en {ratio}");
            // La suma solapada normalizada es una media ponderada de muestras de la entrada.
            let peak = out.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            assert!(peak.is_finite() && peak <= 0.5 + 1e-6, "rate {rate}: pico {peak}");
        }
    }

    #[test]
    fn stretch_stage_matches_batch_for_any_chunking() {
        let input = sine_220(3);
        for rate in [0.75f32, 1.5, 0.5, 2.0] {
            let expected = time_stretch(&input, rate);
            for chunk in [1usize, 997, 1920, 100_000] {
                let mut stage = StretchStage::new(rate);
                let mut out = Vec::new();
                for part in input.chunks(chunk) {
                    out.extend(stage.push(part));
                }
                out.extend(stage.finish());
                assert_eq!(out, expected, "rate {rate} con trozos de {chunk}");
            }
        }
    }

    #[test]
    fn stretch_stage_lookahead_at_design_rate() {
        let input = sine_220(1);
        let mut stage = StretchStage::new(0.75);
        assert!(stage.push(&input[..1023]).is_empty(), "sin ventana completa no emite");
        assert_eq!(
            stage.push(&input[1023..1024]).len(),
            512,
            "la primera ventana cierra el primer salto"
        );
        assert!(
            stage.push(&input[1024..1663]).is_empty(),
            "la búsqueda siguiente aún no tiene todas las candidatas"
        );
        assert_eq!(
            stage.push(&input[1663..1664]).len(),
            512,
            "con 1664 muestras de entrada se decide y cierra el segundo salto"
        );
    }

    #[test]
    fn stretch_stage_short_inputs_match_batch() {
        let mut stage = StretchStage::new(0.5);
        let short: Vec<f32> = (0..15).map(|i| i as f32 * 0.01).collect();
        let mut out = stage.push(&short);
        out.extend(stage.finish());
        assert_eq!(out, short, "menos de 16 muestras pasa intacto");

        let full = sine_220(1);
        let input = &full[..100];
        let mut stage = StretchStage::new(0.5);
        let mut out = stage.push(input);
        out.extend(stage.finish());
        assert_eq!(out, time_stretch(input, 0.5), "con menos de una ventana rige la geometría por lotes");
    }

    /// Medición de §5.3 del documento de revisión del tempo: se ejecuta a mano con
    /// `cargo test -p qwen-engine time_stretch_stage_timing_report --release -- --ignored --nocapture`.
    #[test]
    #[ignore = "medición de tiempos: ejecutar explícitamente con --ignored"]
    fn time_stretch_stage_timing_report() {
        let input = sine_220(32);
        for rate in [0.741f32, 1.5] {
            let mut times = Vec::new();
            let mut out_len = 0usize;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                let mut stage = StretchStage::new(rate);
                let mut out = stage.push(&input);
                out.extend(stage.finish());
                times.push(t0.elapsed().as_secs_f64());
                out_len = out.len();
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            eprintln!(
                "rate {rate}: salida {:.3}s, mediana {:.4}s ({:.4}s por segundo de salida)",
                out_len as f64 / SAMPLE_RATE as f64,
                times[2],
                times[2] / (out_len as f64 / SAMPLE_RATE as f64)
            );
        }
    }

    #[test]
    fn stream_edge_ramp_matches_full_wav_bit_exact() {
        let mut seed = 0x1234_5678u32;
        for &n in &[0usize, 1, 100, 1919, 1920, 1921, 2880, 5000, 48_000] {
            let samples: Vec<f32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 2.4
                })
                .collect();
            for &volume in &[1.0f32, 0.7, 2.0] {
                let expected = reference_pcm(&samples, volume);
                for &chunk in &[1usize, 7, 960, 1920, 3840, 100_000] {
                    assert_eq!(
                        streamed_pcm(&samples, volume, chunk),
                        expected,
                        "n={n} volume={volume} chunk={chunk}"
                    );
                }
            }
        }
    }

    #[test]
    fn stream_edge_ramp_holds_back_only_the_fade_out() {
        let mut sink = EdgeRampSink::new(Vec::<u8>::new());
        sink.write_samples(&vec![0.5f32; 1000]).unwrap();
        assert!(sink.writer.is_empty(), "con menos de 80 ms no se emite nada");
        sink.write_samples(&vec![0.5f32; 2840]).unwrap();
        let out = &sink.writer;
        // 3 840 muestras recibidas (2 frames): se emiten todas salvo las 960 de la rampa de salida.
        assert_eq!(out.len(), (3840 - 960) * 2);
    }
}
