// SPDX-License-Identifier: MPL-2.0
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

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

/// Transformada de Fourier discreta (FFT) radix-2 en sitio: directa con el signo habitual e
/// inversa escalada por `1/n`. Solo se usa con longitudes potencia de dos.
fn fft_radix2_dir(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    let log2n = n.trailing_zeros() as usize;
    for i in 0..n {
        let mut j = 0usize;
        for b in 0..log2n {
            if (i & (1 << b)) != 0 {
                j |= 1 << (log2n - 1 - b);
            }
        }
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    for s in 1..=log2n {
        let m = 1usize << s;
        let half = m >> 1;
        let sign = if inverse { 2.0f32 } else { -2.0f32 };
        let angle = sign * std::f32::consts::PI / (m as f32);
        let wm_re = angle.cos();
        let wm_im = angle.sin();
        for k in (0..n).step_by(m) {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for j in 0..half {
                let idx1 = k + j;
                let idx2 = k + j + half;
                let t_re = w_re * re[idx2] - w_im * im[idx2];
                let t_im = w_re * im[idx2] + w_im * re[idx2];
                re[idx2] = re[idx1] - t_re;
                im[idx2] = im[idx1] - t_im;
                re[idx1] += t_re;
                im[idx1] += t_im;
                let new_w_re = w_re * wm_re - w_im * wm_im;
                w_im = w_re * wm_im + w_im * wm_re;
                w_re = new_w_re;
            }
        }
    }
    if inverse {
        let scale = 1.0f32 / (n as f32);
        for v in re.iter_mut() {
            *v *= scale;
        }
        for v in im.iter_mut() {
            *v *= scale;
        }
    }
}

/// Producto escalar con cuatro acumuladores independientes: la suma estrictamente
/// secuencial no admite paralelismo del sumidero, y esta sí (el orden de la suma es fijo,
/// así que el resultado es determinista).
fn dot4(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut ca = a.chunks_exact(4);
    let mut cb = b.chunks_exact(4);
    for (x, y) in ca.by_ref().zip(cb.by_ref()) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder().iter()) {
        s += x * y;
    }
    s
}

/// Índice reflejado sin repetir el extremo, como el acolchado reflectivo: el periodo es
/// `2·(len−1)` y la segunda mitad del periodo espeja la primera.
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let m = idx.rem_euclid(period) as usize;
    if m >= len {
        2 * len - 2 - m
    } else {
        m
    }
}

/// Anchura del haz de trayectorias y retardo máximo de compromiso, en ventanas. El retardo
/// crece con las ventanas ya comprometidas hasta este máximo (`BEAM_DELAY.min(compromisos)`),
/// para que al arrancar cada ventana no espere 16 de anticipación antes de comprometerse.
const BEAM_WIDTH: usize = 8;
const BEAM_DELAY: usize = 16;

/// Una trayectoria viva de la búsqueda en haz: puntuación acumulada, número de transiciones
/// y posiciones de ventana aún no comprometidas (nunca el historial completo emitido).
struct BeamPath {
    score: f64,
    steps: usize,
    pending: VecDeque<usize>,
}

impl BeamPath {
    fn mean(&self) -> f64 {
        self.score / (self.steps.max(1) as f64)
    }

    fn last_start(&self, committed_xs: usize) -> usize {
        self.pending.back().copied().unwrap_or(committed_xs)
    }
}

enum BeamStep {
    Expanded,
    NotReady,
    NoMore,
}

/// Etapa incremental de estiramiento temporal WSOLA: produce el mismo resultado que
/// procesar el audio completo, pero aceptando muestras por trozos y emitiendo cada salto
/// de salida cuando su solapamiento está cerrado.
///
/// El empalme se decide con una búsqueda en haz de 8 trayectorias: cada una se expande con
/// sus 8 mejores candidatas por correlación normalizada del solapamiento (primera mitad),
/// penalización por desvío de `0,05·|desvío|/tol` y bonificación de fase por periodo cuando
/// la autocorrelación de la continuación natural es fiable (ratio ≥ 0,3). El haz compromete
/// la ventana más antigua de la mejor trayectoria cuando esta acumula `min(16, ventanas ya
/// comprometidas)` pendientes: el retardo crece en rampa desde 0 al arrancar hasta 16
/// ventanas (8192 muestras de salida, ≈341 ms) en régimen estable, de modo que las primeras
/// ventanas no esperan 16 de anticipación. Al cerrar se vacía por la mejor restante.
/// Para decidir cada paso se exigen las candidatas completas, así que la anticipación de
/// entrada suma la de la búsqueda (`1024 + 96 + 512·rate` muestras ya suavizadas) y los
/// pasos de avance del retardo vigente (`retardo·512·rate`).
///
/// Cuando el ritmo no es la unidad, la alimentación pasa antes por un suavizado espectral
/// temporal incremental: magnitudes STFT de frames de 1024 con salto 256 suavizadas
/// `[0,35, 0,30, 0,35]` con los vecinos inmediatos y fase conservada (el primer y el último
/// frame quedan sin suavizar), frames anclados en múltiplos de 256 con relleno reflectivo
/// de 512 muestras en ambos bordes y reconstrucción por solapamiento normalizada, con un
/// frame de anticipación. Solo actúa con estirado: a ritmo 1,0 la etapa devuelve la entrada
/// intacta, y con menos de 16 muestras también. Con el warp de pausas activado (lo hace la
/// primera pasada de `StretchSink`), en silencio casi digital el salto de análisis se
/// multiplica por 1,5 y el silencio entregado queda en dos tercios sin tocar la voz.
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
    beam: Vec<BeamPath>,
    // Ventanas comprometidas por el haz: fijan el retardo vigente (`BEAM_DELAY.min(commits)`).
    commits: usize,
    // Estado del suavizado espectral previo (inactivo en bypass).
    sm_win: Vec<f32>,
    sm_raw: Vec<f32>,
    sm_raw_base: usize,
    sm_in_total: usize,
    sm_next_frame: usize,
    sm_pending: VecDeque<(Vec<f32>, Vec<f32>)>,
    sm_prev_mag: Vec<f32>,
    sm_smoothed_up_to: isize,
    sm_acc: Vec<f32>,
    sm_wsum: Vec<f32>,
    sm_acc_base: usize,
    sm_emitted: usize,
    emit_tail: Vec<f32>,
    // Warp de pausas: solo lo activa la primera pasada de StretchSink, la que estira siempre a 0,75.
    pause_warp: bool,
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
            tol: n * 3 / 32,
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
            beam: vec![BeamPath {
                score: 0.0,
                steps: 0,
                pending: VecDeque::new(),
            }],
            commits: 0,
            sm_win: hann_window(1024),
            sm_raw: Vec::new(),
            sm_raw_base: 0,
            sm_in_total: 0,
            sm_next_frame: 0,
            sm_pending: VecDeque::new(),
            sm_prev_mag: Vec::new(),
            sm_smoothed_up_to: -1,
            sm_acc: Vec::new(),
            sm_wsum: Vec::new(),
            sm_acc_base: 0,
            sm_emitted: 0,
            emit_tail: Vec::new(),
            pause_warp: false,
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
        self.sm_raw.extend_from_slice(samples);
        self.sm_in_total += samples.len();
        let smoothed = self.sm_advance(false);
        self.in_buf.extend_from_slice(&smoothed);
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
        // Con menos de 16 muestras no hay geometría de frames: la entrada pasa intacta, como
        // siempre, sin que el suavizado llegue a tocarla.
        if self.sm_in_total < 16 {
            return self.sm_raw.clone();
        }
        let smoothed = self.sm_advance(true);
        self.in_buf.extend_from_slice(&smoothed);
        let total = self.total_in();
        if total < self.n && self.emitted == 0 && !self.added {
            // Sin ninguna ventana cerrada aún, la geometría por lotes es la de la entrada completa.
            self.n = total;
            self.hs = total / 2;
            self.tol = total * 3 / 32;
            self.win = hann_window(total);
            self.ha = self.hs as f64 * self.rate as f64;
        }
        let mut out = Vec::new();
        let prev_tail: Vec<f32> = self.emit_tail.clone();
        self.process(true, &mut out);
        let final_len = self.oy + self.n;
        self.emit_until(final_len, &mut out);
        // Si la sílaba final llega débil (decaimiento al entrar el EOS en la
        // generación rápida), se compensa con una rampa suave hasta el último
        // sample sonoro. La rampa solo toca las muestras que emite este cierre
        // (`abs >= base`), que ningún troceado ha entregado aún, así que la
        // equivalencia por troceado se mantiene.
        if prev_tail.len() >= 16384 && out.len() >= 8192 {
            let mut combined: Vec<f32> = prev_tail;
            combined.extend_from_slice(&out);
            let base = combined.len() - out.len();
            let peak = combined.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if peak > 0.0 {
                if let Some(last_rel) = combined.iter().rposition(|&v| v.abs() > 0.03 * peak) {
                    let rms = |seg: &[f32]| -> f64 {
                        if seg.is_empty() {
                            0.0
                        } else {
                            (seg.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                                / seg.len() as f64)
                                .sqrt()
                        }
                    };
                    let (lo_end, lo_prev) = (
                        last_rel.saturating_sub(8192),
                        last_rel.saturating_sub(16384),
                    );
                    let r_prev = rms(&combined[lo_prev..lo_end]);
                    let r_last = rms(&combined[lo_end..=last_rel]);
                    if r_prev > 0.02 && r_last < 0.6 * r_prev && last_rel >= base {
                        let seg_peak = combined[lo_prev..=last_rel]
                            .iter()
                            .fold(0.0f32, |m, &v| m.max(v.abs()));
                        let gmax = (0.99f32 / seg_peak.max(1e-9)).min(1.8);
                        if gmax > 1.0 {
                            for (i, s) in out.iter_mut().enumerate() {
                                let abs = base + i;
                                if abs > lo_prev && abs <= last_rel {
                                    let t = (abs - lo_prev) as f32 / 16384.0;
                                    let smooth = t * t * (3.0 - 2.0 * t);
                                    *s *= 1.0 + (gmax - 1.0) * smooth;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.in_buf.clear();
        self.out_buf.clear();
        self.wsum_buf.clear();
        out
    }

    /// Cota inferior de las muestras que la etapa aún emitirá hasta cerrar:
    /// `(oy + n − emitted) + min(pendientes del haz)·hs`. Es una cota porque `oy` nunca
    /// decrece y el cierre emite hasta `oy + n` tras comprometer todas las pendientes de la
    /// mejor trayectoria, cada una con un salto `hs`. Vale 0 en bypass, tras cerrar o antes de
    /// colocar la primera ventana (allí el cierre aún puede cambiar la geometría).
    pub fn guaranteed_ahead(&self) -> usize {
        if self.bypass || self.finished || !self.added {
            return 0;
        }
        let placed = (self.oy + self.n).saturating_sub(self.emitted);
        let pending = self.beam.iter().map(|p| p.pending.len()).min().unwrap_or(0);
        placed + pending * self.hs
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
        let out_start = out.len();
        self.ensure_out(until);
        for abs in self.emitted..until {
            let idx = abs - self.out_base;
            if self.wsum_buf[idx] > 1e-6 {
                self.out_buf[idx] /= self.wsum_buf[idx];
            }
            out.push(self.out_buf[idx]);
        }
        self.emitted = until;
        self.emit_tail.extend_from_slice(&out[out_start..]);
        if self.emit_tail.len() > 16384 {
            let excess = self.emit_tail.len() - 16384;
            self.emit_tail.drain(..excess);
        }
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

    /// Espectro (513 frecuencias) del frame `k`: ventana de 1024 anclada en `k·256 − 512`,
    /// centrada en múltiplos de 256 desde el inicio. Al cerrar se refleja en ambos bordes;
    /// en streaming el frame solo se calcula con sus muestras reales ya recibidas (a la
    /// izquierda, el reflejo de los índices negativos exige haber recibido 513 muestras).
    fn sm_frame_spectrum(&self, k: usize, finishing: bool) -> (Vec<f32>, Vec<f32>) {
        let mut re = vec![0.0f32; 1024];
        let mut im = vec![0.0f32; 1024];
        for (j, slot) in re.iter_mut().enumerate() {
            let idx = k as isize * 256 - 512 + j as isize;
            let s = if finishing {
                let r = reflect_index(idx, self.sm_in_total);
                self.sm_raw[r - self.sm_raw_base]
            } else if idx < 0 {
                let r = (-idx) as usize;
                self.sm_raw[r - self.sm_raw_base]
            } else {
                self.sm_raw[idx as usize - self.sm_raw_base]
            };
            let w = self.sm_win[j];
            *slot = s * w;
        }
        fft_radix2_dir(&mut re, &mut im, false);
        (re[..513].to_vec(), im[..513].to_vec())
    }

    /// Suma al acumulador de reconstrucción el frame `k` ya suavizado (espectro de 513
    /// frecuencias), con ventana de síntesis y suma de sus cuadrados para normalizar
    /// (el análisis ya aplicó la ventana una vez: dividir por Σw dejaría la salida
    /// atenuada por Σw²/Σw ≈ 0,73 en el interior).
    fn sm_add_frame(&mut self, k: usize, sre: &[f32], sim: &[f32]) {
        let mut re = vec![0.0f32; 1024];
        let mut im = vec![0.0f32; 1024];
        re[..513].copy_from_slice(&sre[..513]);
        im[..513].copy_from_slice(&sim[..513]);
        im[512] = 0.0;
        for i in 1..512 {
            re[1024 - i] = re[i];
            im[1024 - i] = -im[i];
        }
        fft_radix2_dir(&mut re, &mut im, true);
        let start = k as isize * 256 - 512;
        for (j, &rv) in re.iter().enumerate() {
            let p = start + j as isize;
            if p < 0 {
                continue;
            }
            let p = p as usize;
            if p >= self.sm_in_total {
                continue;
            }
            let idx = p - self.sm_acc_base;
            if idx >= self.sm_acc.len() {
                let extra = idx + 1 - self.sm_acc.len();
                self.sm_acc.resize(self.sm_acc.len() + extra, 0.0);
                self.sm_wsum.resize(self.sm_wsum.len() + extra, 0.0);
            }
            let w = self.sm_win[j];
            self.sm_acc[idx] += rv * w;
            self.sm_wsum[idx] += w * w;
        }
    }

    /// Avanza el suavizado: calcula los espectros de los frames ya completos, suaviza los
    /// que tienen vecino derecho (el primero y, al cerrar, el último quedan sin suavizar,
    /// como en el procesado por lotes) y emite las muestras cuyo solapamiento está cerrado.
    /// Devuelve las muestras suavizadas ya cerradas, en orden.
    fn sm_advance(&mut self, finishing: bool) -> Vec<f32> {
        let total = self.sm_in_total;
        let last_frame = total / 256;
        loop {
            let k = self.sm_next_frame;
            if finishing {
                if k > last_frame {
                    break;
                }
            } else if total < 513 || total <= k * 256 + 511 {
                break;
            }
            let spec = self.sm_frame_spectrum(k, finishing);
            self.sm_pending.push_back(spec);
            self.sm_next_frame += 1;
        }
        loop {
            let k = (self.sm_smoothed_up_to + 1) as usize;
            if self.sm_pending.is_empty() || (finishing && k > last_frame) {
                break;
            }
            let (front_re, front_im) = (&self.sm_pending[0].0, &self.sm_pending[0].1);
            let mag_k: Vec<f32> = front_re
                .iter()
                .zip(front_im.iter())
                .map(|(&a, &b)| (a * a + b * b).sqrt())
                .collect();
            let smoothed_mag: Vec<f32> = if k == 0 || (finishing && k == last_frame) {
                mag_k.clone()
            } else if self.sm_pending.len() >= 2 && !self.sm_prev_mag.is_empty() {
                let (next_re, next_im) = (&self.sm_pending[1].0, &self.sm_pending[1].1);
                (0..513)
                    .map(|i| {
                        let mn = (next_re[i] * next_re[i] + next_im[i] * next_im[i]).sqrt();
                        0.35 * self.sm_prev_mag[i] + 0.30 * mag_k[i] + 0.35 * mn
                    })
                    .collect()
            } else {
                break;
            };
            let (sre, sim) = self.sm_pending.pop_front().unwrap();
            let mut out_re = vec![0.0f32; 513];
            let mut out_im = vec![0.0f32; 513];
            for i in 0..513 {
                let scale = if mag_k[i] > 1e-12 {
                    smoothed_mag[i] / mag_k[i]
                } else {
                    0.0
                };
                out_re[i] = sre[i] * scale;
                out_im[i] = sim[i] * scale;
            }
            self.sm_add_frame(k, &out_re, &out_im);
            self.sm_smoothed_up_to = k as isize;
            self.sm_prev_mag = mag_k;
        }
        let mut out = Vec::new();
        loop {
            let p = self.sm_emitted;
            if p >= total {
                break;
            }
            if !finishing {
                // La última muestra que el frame `sm_smoothed_up_to` puede cerrar: los frames
                // posteriores empiezan después de `p` y ya no lo tocan.
                let k_hi = ((p + 512) / 256) as isize;
                if k_hi > self.sm_smoothed_up_to {
                    break;
                }
            }
            let idx = p - self.sm_acc_base;
            let v = if idx < self.sm_acc.len() && self.sm_wsum[idx] > 1e-6 {
                self.sm_acc[idx] / self.sm_wsum[idx].max(1e-12)
            } else {
                0.0
            };
            out.push(v);
            self.sm_emitted += 1;
        }
        if self.sm_acc_base < self.sm_emitted {
            let d = self.sm_emitted - self.sm_acc_base;
            self.sm_acc.drain(..d);
            self.sm_wsum.drain(..d);
            self.sm_acc_base = self.sm_emitted;
        }
        // La materia prima solo hace falta desde el próximo frame sin calcular (hacia
        // atrás, el reflejo de los dos primeros exige conservar el principio).
        let keep_raw = if self.sm_next_frame <= 2 {
            0
        } else {
            self.sm_next_frame * 256 - 512
        };
        if keep_raw > self.sm_raw_base && keep_raw < total {
            let d = keep_raw - self.sm_raw_base;
            self.sm_raw.drain(..d);
            self.sm_raw_base = keep_raw;
        }
        out
    }

    /// Coloca la ventana que empieza en `start` en la posición de salida `oy`.
    fn add_at(&mut self, start: usize, oy: usize) {
        self.ensure_out(oy + self.n);
        for i in 0..self.n {
            let idx = (oy + i) - self.out_base;
            let acc = self.input_at(start + i) * self.win[i];
            self.out_buf[idx] += acc;
            self.wsum_buf[idx] += self.win[i];
        }
    }

    /// Periodo estimado por autocorrelación de la continuación natural en `tstart`
    /// (segmento de `n` muestras sin su media): `Some(periodo)` solo si el pico de los
    /// retardos 60..=320 es fiable (ratio ≥ 0,3 sobre el pico cero).
    fn pitch_period(&self, tstart: usize) -> Option<usize> {
        let n = self.n;
        if n <= 60 {
            return None;
        }
        let mean: f32 = (0..n).map(|i| self.input_at(tstart + i)).sum::<f32>() / (n as f32);
        let seg: Vec<f32> = (0..n).map(|i| self.input_at(tstart + i) - mean).collect();
        let ac0: f32 = dot4(&seg, &seg);
        if ac0 <= 0.0 {
            return None;
        }
        let hi = 320.min(n - 1);
        let mut best_lag = 60usize;
        let mut best_val = -f32::MAX;
        for lag in 60..=hi {
            let ac: f32 = dot4(&seg[..n - lag], &seg[lag..]);
            if ac > best_val {
                best_val = ac;
                best_lag = lag;
            }
        }
        if best_val / ac0 >= 0.3 {
            Some(best_lag)
        } else {
            None
        }
    }

    /// Expande todas las trayectorias vivas un paso nominal: cada una suma sus 8 mejores
    /// candidatas por correlación normalizada del solapamiento (primera mitad) menos la
    /// penalización por desvío (0,05·|desvío|/tol), más la bonificación de fase por periodo
    /// cuando es fiable; se conservan las 8 mejores por puntuación media sin repetir último
    /// inicio. En *streaming* no se decide hasta tener la continuación natural y todas las
    /// candidatas de cada trayectoria.
    fn beam_expand_step(&mut self, end: bool) -> BeamStep {
        let total = self.total_in();
        // Warp de pausas: en silencio casi digital el salto de análisis se multiplica
        // por 1,5 y el silencio entregado queda en dos tercios sin tocar la voz. Solo
        // en la pasada que estira (rate<1) y con el warp activado por el consumidor.
        let probe = (self.nominal + self.ha) as i64;
        let (lo_p, hi_p) = (probe - 512, probe + 512);
        let ha_local = if self.pause_warp
            && self.rate < 1.0
            && lo_p >= self.in_base as i64
            && hi_p <= total as i64
        {
            let (l, h) = (
                (lo_p as usize) - self.in_base,
                (hi_p as usize) - self.in_base,
            );
            let rms = (self.in_buf[l..h]
                .iter()
                .map(|&v| (v as f64) * (v as f64))
                .sum::<f64>()
                / 1024.0)
                .sqrt();
            if rms < 0.003 {
                self.ha * 1.5
            } else {
                self.ha
            }
        } else {
            self.ha
        };
        let nominal_next = self.nominal + ha_local;
        let center = (nominal_next + 0.5) as isize;
        if !end {
            if center + self.tol as isize + self.n as isize > total as isize {
                return BeamStep::NotReady;
            }
            for path in &self.beam {
                if path.last_start(self.xs) + self.hs + self.n > total {
                    return BeamStep::NotReady;
                }
            }
        }
        let committed_xs = self.xs;
        let base = self.in_base;
        let buf = &self.in_buf;
        // Energía de cada candidata por suma prefija sobre el rango de candidatas (común a
        // todas las trayectorias en este paso): el mismo cálculo que repetir la suma por
        // candidata, sin repetir el trabajo.
        let pref: Vec<f64> = if total >= self.n {
            let lo0 = (center - self.tol as isize).max(0) as usize;
            let hi0 = (center + self.tol as isize).min((total - self.n) as isize) as usize;
            if hi0 >= lo0 {
                let mut p = vec![0.0f64; hi0 - lo0 + self.hs + 1];
                for i in 0..(hi0 - lo0 + self.hs) {
                    let x = buf[lo0 - base + i] as f64;
                    p[i + 1] = p[i] + x * x;
                }
                p
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let pref_lo = (center - self.tol as isize).max(0) as usize;
        let old_paths = std::mem::take(&mut self.beam);
        let mut new_paths: Vec<BeamPath> = Vec::new();
        let mut any_expand = false;
        for path in old_paths {
            let tstart = path.last_start(committed_xs) + self.hs;
            if tstart + self.n > total || total < self.n {
                new_paths.push(path);
                continue;
            }
            let lo = (center - self.tol as isize).max(0) as usize;
            let hi = (center + self.tol as isize).min((total - self.n) as isize) as usize;
            if hi < lo {
                new_paths.push(path);
                continue;
            }
            any_expand = true;
            let period = self.pitch_period(tstart);
            let nat = &buf[tstart - base..tstart - base + self.hs];
            let enn: f32 = dot4(nat, nat);
            let pen_scale = 0.05f32 / (self.tol.max(1) as f32);
            let mut scored: Vec<(f32, usize)> = Vec::with_capacity(hi - lo + 1);
            for s in lo..=hi {
                let cand = &buf[s - base..s - base + self.hs];
                let num: f32 = dot4(cand, nat);
                let enc = (pref[s - pref_lo + self.hs] - pref[s - pref_lo]) as f32;
                let corr = num / ((enc * enn).sqrt() + 1e-12);
                let mut trans = corr - pen_scale * ((s as isize - center).abs() as f32);
                if let Some(p) = period {
                    let d = ((s as isize - tstart as isize).unsigned_abs()) % p;
                    let dist = d.min(p - d) as f32;
                    trans += 0.05 * (1.0 - dist / (p as f32));
                }
                scored.push((trans, s));
            }
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for &(trans, s) in scored.iter().take(BEAM_WIDTH) {
                let mut np = BeamPath {
                    score: path.score + trans as f64,
                    steps: path.steps + 1,
                    pending: path.pending.clone(),
                };
                np.pending.push_back(s);
                new_paths.push(np);
            }
        }
        if !any_expand {
            self.beam = new_paths;
            return BeamStep::NoMore;
        }
        new_paths.sort_by(|a, b| {
            b.mean()
                .partial_cmp(&a.mean())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut deduped: Vec<BeamPath> = Vec::new();
        for path in new_paths {
            let last = path.last_start(committed_xs);
            if deduped.iter().any(|p| p.last_start(committed_xs) == last) {
                continue;
            }
            deduped.push(path);
            if deduped.len() >= BEAM_WIDTH {
                break;
            }
        }
        self.beam = deduped;
        self.nominal = nominal_next;
        BeamStep::Expanded
    }

    /// Índice de la trayectoria con mejor puntuación media (la primera en caso de empate).
    fn beam_best_idx(&self) -> usize {
        let mut best = 0usize;
        for (i, path) in self.beam.iter().enumerate() {
            if path.mean() > self.beam[best].mean() {
                best = i;
            }
        }
        best
    }

    /// Compromete la ventana más antigua de la mejor trayectoria y descarta las que no
    /// comparten ese inicio; el salto de salida queda cerrado al colocar la ventana.
    fn beam_commit_oldest(&mut self, out: &mut Vec<f32>) {
        let best = self.beam_best_idx();
        let Some(start0) = self.beam[best].pending.front().copied() else {
            return;
        };
        let next_oy = self.oy + self.hs;
        self.add_at(start0, next_oy);
        self.xs = start0;
        self.oy = next_oy;
        self.added = true;
        self.commits += 1;
        self.beam
            .retain(|p| p.pending.front().copied() == Some(start0));
        for path in &mut self.beam {
            path.pending.pop_front();
        }
        self.emit_until(self.oy + self.hs, out);
        self.drain_output();
        self.drain_input();
    }

    /// Cierre al acabar la entrada: compromete en orden las pendientes de la mejor
    /// trayectoria restante y después las ventanas finales centradas que aún quepan.
    fn beam_drain_final(&mut self, out: &mut Vec<f32>) {
        if !self.beam.is_empty() {
            let best = self.beam_best_idx();
            // La mejor por puntuación media puede tener un paso menos que las trayectorias
            // que completaron la última ventana (su media cubre menos transiciones y las
            // que no caben sin otra ventana completa dejan de expandirse antes): el relleno
            // centrado parte de su propio paso nominal, no del global, para no perder ese
            // salto al cerrar.
            let best_steps = self.beam[best].steps;
            let pending: Vec<usize> = self.beam[best].pending.drain(..).collect();
            for start in pending {
                let next_oy = self.oy + self.hs;
                self.add_at(start, next_oy);
                self.xs = start;
                self.oy = next_oy;
                self.added = true;
                self.emit_until(self.oy + self.hs, out);
                self.drain_output();
            }
            self.beam.clear();
            if !self.pause_warp {
                self.nominal = best_steps as f64 * self.ha;
            }
            // Con warp activo el nominal ya es el global (no hay nominal=pasos*ha).
        }
        loop {
            let nominal_next = self.nominal + self.ha;
            let center = (nominal_next + 0.5) as isize;
            if center < 0 || (center as usize) + self.n > self.total_in() {
                break;
            }
            let next_oy = self.oy + self.hs;
            self.add_at(center as usize, next_oy);
            self.xs = center as usize;
            self.oy = next_oy;
            self.nominal = nominal_next;
            self.added = true;
            self.emit_until(self.oy + self.hs, out);
            self.drain_output();
        }
    }

    fn process(&mut self, end: bool, out: &mut Vec<f32>) {
        loop {
            if self.done {
                break;
            }
            if !self.added {
                if self.xs + self.n > self.total_in() {
                    break;
                }
                self.add_at(self.xs, self.oy);
                self.added = true;
                // Este salto ya tiene todas sus contribuciones: la ventana siguiente
                // empieza justo donde termina.
                self.emit_until(self.oy + self.hs, out);
                self.drain_output();
            }
            match self.beam_expand_step(end) {
                BeamStep::Expanded => {
                    if self.beam_best_idx_pending() >= BEAM_DELAY.min(self.commits) {
                        self.beam_commit_oldest(out);
                    }
                }
                BeamStep::NotReady => break,
                BeamStep::NoMore => {
                    if !end {
                        break;
                    }
                    self.beam_drain_final(out);
                    self.done = true;
                    break;
                }
            }
        }
    }

    fn beam_best_idx_pending(&self) -> usize {
        if self.beam.is_empty() {
            0
        } else {
            self.beam[self.beam_best_idx()].pending.len()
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
/// `encode_wav_bytes` sobre el audio completo (la ganancia y el estirado van antes, fuera de aquí).
///
/// La rampa de salida necesita saber dónde acaba el audio. Con `ahead`, cota inferior de las
/// muestras que aún llegarán, el total final es al menos `n_min = emitidas + retenidas + ahead`:
/// se emite todo hasta `n_min − 960` (fuera de los 40 ms finales) y nada mientras `n_min` no
/// llegue a 1920 (80 ms, para que las longitudes de rampa sean las definitivas). Con `ahead`
/// 0 se retienen los últimos 40 ms recibidos; el resto se emite con la llamada siguiente o en
/// `finish`.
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
    /// rampa de salida, sabiendo que llegarán al menos `ahead` muestras más.
    fn push_ahead(&mut self, samples: &[f32], ahead: usize, out: &mut Vec<u8>) {
        self.pending.extend_from_slice(samples);
        let (fade_in_max, hold) = edge_fade_lens(usize::MAX);
        let n_min = self.emitted + self.pending.len() + ahead;
        // Con al menos 2 × `hold` muestras en total, las rampas definitivas son las máximas y
        // ninguna muestra antes de `n_min − hold` cae en la de salida.
        if n_min < 2 * hold {
            return;
        }
        // Una cota anterior mayor pudo dejar `emitted` por encima de `n_min − hold`.
        let ready = (n_min - hold)
            .saturating_sub(self.emitted)
            .min(self.pending.len());
        if ready == 0 {
            return;
        }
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

    /// Como `write_samples`, con `ahead`: cota inferior de las muestras que el emisor aún
    /// entregará después de estas antes de `finish`. Puede llegar con `samples` vacío para
    /// anunciar que la cota creció. Los destinos que no la usan la ignoran.
    fn write_samples_ahead(&mut self, samples: &[f32], ahead: usize) -> Result<(), EngineError> {
        let _ = ahead;
        self.write_samples(samples)
    }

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

/// Ganancia de compensación del nivel tras el estirado (+3 dB): el decodificado con la
/// huella de tempo sale de media unos 3–4 dB más flojo que el de una voz sin comprimir;
/// con esta ganancia el pico máximo medido en el corpus de validación (0,63) queda en
/// 0,89, sin recorte. Solo se aplica cuando la etapa estira de verdad (no en bypass).
const STRETCH_MAKEUP_GAIN: f32 = 1.4125;

/// Destino envolvente que aplica la etapa de estirado (suavizado espectral previo y empalme
/// WSOLA en haz, ver `StretchStage`), la ganancia de compensación de nivel cuando estira,
/// y reenvía al destino interno.
/// El umbral de paso conserva el de `plain_buffer`: un ritmo a 10⁻⁴ de la unidad o menos
/// no estira; el resto lo sanea la propia etapa.
pub struct StretchSink<'a> {
    stage: StretchStage,
    stage2: StretchStage,
    dest: &'a mut (dyn AudioSink + Send),
    written: usize,
    first_write: Option<Instant>,
}

impl<'a> StretchSink<'a> {
    pub fn new(rate: f32, dest: &'a mut (dyn AudioSink + Send)) -> Self {
        let effective = if (rate - 1.0).abs() <= 1e-4 {
            1.0
        } else {
            rate
        };
        // Doble pasada: la primera estira siempre a 0,75 (el solape promedia el ruido del
        // vocoder) con el warp de pausas activo; la segunda ajusta al ritmo efectivo. El
        // producto de ambas tasas es el ritmo efectivo, así que la duración no cambia.
        let first = if effective == 1.0 { 1.0 } else { 0.75 };
        let second = if effective == 1.0 {
            1.0
        } else {
            effective / 0.75
        };
        let mut stage = StretchStage::new(first);
        stage.pause_warp = effective != 1.0;
        Self {
            stage,
            stage2: StretchStage::new(second),
            dest,
            written: 0,
            first_write: None,
        }
    }

    /// Muestras entregadas al destino interno tras el estirado.
    pub fn written(&self) -> usize {
        self.written
    }

    /// Instante de la primera escritura no vacía al destino interno, si la hubo.
    pub fn first_write(&self) -> Option<Instant> {
        self.first_write
    }

    /// Cota inferior de las muestras que el estirado aún entregará: la de la segunda pasada
    /// cuando estira, y si no la de la primera (0 si ambas están en bypass).
    fn guaranteed_ahead(&self) -> usize {
        if self.stage2.bypass {
            self.stage.guaranteed_ahead()
        } else {
            self.stage2.guaranteed_ahead()
        }
    }

    /// Escribe `out` con la cota `ahead`; también con `out` vacío si la cota es positiva, para
    /// que el destino libere muestras retenidas.
    fn forward(&mut self, out: &[f32], ahead: usize) -> Result<(), EngineError> {
        if out.is_empty() {
            if ahead > 0 {
                self.dest.write_samples_ahead(out, ahead)?;
            }
            return Ok(());
        }
        if self.first_write.is_none() {
            self.first_write = Some(Instant::now());
        }
        if self.stage.bypass && self.stage2.bypass {
            self.dest.write_samples_ahead(out, ahead)?;
        } else {
            let boosted: Vec<f32> = out.iter().map(|&v| v * STRETCH_MAKEUP_GAIN).collect();
            self.dest.write_samples_ahead(&boosted, ahead)?;
        }
        self.written += out.len();
        Ok(())
    }
}

impl AudioSink for StretchSink<'_> {
    fn write_samples(&mut self, samples: &[f32]) -> Result<(), EngineError> {
        let mid = self.stage.push(samples);
        let out = self.stage2.push(&mid);
        let ahead = self.guaranteed_ahead();
        self.forward(&out, ahead)
    }

    fn finish(&mut self) -> Result<(), EngineError> {
        let mid = self.stage.finish();
        let mut out = self.stage2.push(&mid);
        out.extend(self.stage2.finish());
        self.forward(&out, 0)?;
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
/// (entrada de 5 ms, salida de 40 ms) y entrega el PCM a `W`. Retiene solo lo que aún puede
/// caer en los últimos 40 ms según la cota de cola que recibe con `write_samples_ahead` (la de
/// `StretchSink` cuando estira); con cota 0, como en la composición por tramos (`SeamWriter`),
/// retiene los últimos 40 ms recibidos. Una cancelación entrega el audio ya emitido sin rampa
/// de salida.
/// No aplica ganancia: la aplica `synthesize` antes de la etapa de estirado (`apply_gain`).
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
        self.write_samples_ahead(samples, 0)
    }

    fn write_samples_ahead(&mut self, samples: &[f32], ahead: usize) -> Result<(), EngineError> {
        if samples.is_empty() && ahead == 0 {
            return Ok(());
        }
        let mut buf = Vec::new();
        self.ramp.push_ahead(samples, ahead, &mut buf);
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
        let n = x
            .windows(2)
            .filter(|w| (w[0] < 0.0) != (w[1] < 0.0))
            .count();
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
            // última ventana completa añade `win`: la salida dura (n_in - win) / rate + win. El
            // bucle termina en saltos enteros y el último inicio elegido por el haz puede
            // desviarse hasta `tol` de la nominal, lo que desplaza el cierre hasta
            // `tol / rate` muestras de salida: la tolerancia suma ambos efectos.
            let expected = (n_in - win) / rate as f64 + win;
            let tolerance = hop + 96.0 / rate as f64;
            let len = out.len() as f64;
            assert!(
                (len - expected).abs() <= tolerance,
                "rate {rate}: {len} muestras, se esperaban {expected:.0} ± {tolerance:.0}"
            );
            // El tono se conserva: cambiar la velocidad remuestreando movería la frecuencia en el
            // factor `rate` (20 % o más en estos casos); un 1 % separa los dos comportamientos.
            // Se excluye una ventana en cada extremo, donde el solapamiento está incompleto.
            let middle = &out[1024..out.len() - 1024];
            let ratio = zero_crossing_rate(middle) / rate_zc;
            assert!(
                (ratio - 1.0).abs() < 0.01,
                "rate {rate}: la frecuencia cambió en {ratio}"
            );
            // La suma solapada normalizada es una media ponderada de muestras de la entrada.
            let peak = out.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
            // El promedio de magnitudes puede sobrepasar el pico de entrada en una fracción
            // mínima (medido ≤ 0,01 %): se admite ese margen, no un crecimiento de nivel.
            assert!(
                peak.is_finite() && peak <= 0.5 * 1.001,
                "rate {rate}: pico {peak}"
            );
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
        // Con el suavizado previo, la anticipación suma su retardo: el suavizado cierra las
        // muestras en bloques de 256 con 1024 de entrada por delante, así que las primeras
        // 1024 muestras suavizadas exigen 2048 de entrada. Los saltos siguientes esperan el
        // compromiso del haz, cuyo retardo crece con las ventanas comprometidas: con retardo 0
        // la ventana 1 se compromete en el paso 1, que exige 1504 muestras suavizadas (centro
        // 384 + 96 + 1024, cerradas con 2560 de entrada); la ventana 3, con retardo 2, en el
        // paso 4, que exige 2656 (centro 1536 + 96 + 1024, cerradas con 3840 de entrada).
        let input = sine_220(1);
        let mut stage = StretchStage::new(0.75);
        assert!(
            stage.push(&input[..1023]).is_empty(),
            "sin ventana completa no emite"
        );
        assert!(
            stage.push(&input[1023..2047]).is_empty(),
            "aún no hay 1024 muestras suavizadas que cierren la primera ventana"
        );
        assert_eq!(
            stage.push(&input[2047..2048]).len(),
            512,
            "la primera ventana cierra el primer salto"
        );
        assert!(
            stage.push(&input[2048..2559]).is_empty(),
            "el haz aún no ha dado el paso 1 que compromete la segunda ventana"
        );
        assert_eq!(
            stage.push(&input[2559..2560]).len(),
            512,
            "con 2560 muestras de entrada el haz compromete y cierra el segundo salto"
        );
        assert_eq!(
            stage.push(&input[2560..3839]).len(),
            512,
            "con retardo 1 la tercera ventana se compromete en el paso 2"
        );
        assert_eq!(
            stage.push(&input[3839..3840]).len(),
            512,
            "con 3840 muestras de entrada el haz llega al paso 4 y cierra el cuarto salto"
        );
    }

    #[test]
    fn stretch_stage_tail_compensation_boosts_decaying_end() {
        // Señal con final que decae (últimos 500 ms a amplitud decreciente) y silencio
        // final corto: el tramo que decae debe salir compensado, por trozos igual que
        // por lotes, y un final sostenido no debe recibir ganancia.
        let sr = SAMPLE_RATE;
        let mut input = Vec::new();
        for i in 0..36000 {
            input.push(0.5f32 * (2.0 * std::f32::consts::PI * 180.0 * i as f32 / sr as f32).sin());
        }
        for i in 0..12000 {
            let t = i as f32 / 12000.0;
            let amp = 0.5 * (1.0 - 0.9 * t);
            input.push(
                amp * (2.0 * std::f32::consts::PI * 180.0 * (36000 + i) as f32 / sr as f32).sin(),
            );
        }
        input.extend(vec![0.0f32; 2400]);
        let rms = |v: &[f32]| -> f64 {
            (v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / v.len() as f64).sqrt()
        };
        let expected = time_stretch(&input, 0.75);
        for chunk in [997usize, 100_000] {
            let mut stage = StretchStage::new(0.75);
            let mut out = Vec::new();
            for part in input.chunks(chunk) {
                out.extend(stage.push(part));
            }
            out.extend(stage.finish());
            assert_eq!(
                out, expected,
                "troceado de {chunk} con compensación de cola"
            );
        }
        // Segmento de entrada [45000, 48000] (decaimiento avanzado) -> salida
        // [60000, 64000] a ritmo 0,75: debe salir claramente por encima de su nivel.
        let tail = rms(&expected[60000..64000]);
        let in_tail = rms(&input[45000..48000]);
        assert!(
            tail > 1.3 * in_tail,
            "cola compensada {tail} frente a entrada {in_tail}"
        );

        // Final sostenido (sin decaimiento): no se aplica ganancia de cola.
        let mut sustained = Vec::new();
        for i in 0..48000 {
            sustained
                .push(0.5f32 * (2.0 * std::f32::consts::PI * 180.0 * i as f32 / sr as f32).sin());
        }
        sustained.extend(vec![0.0f32; 2400]);
        let out2 = time_stretch(&sustained, 0.75);
        let tail2 = rms(&out2[out2.len() - 9600 - 4800..out2.len() - 9600]);
        let in2 = rms(&sustained[36000..38400]);
        assert!(
            tail2 < 1.15 * in2,
            "final sostenido sin ganancia: {tail2} frente a {in2}"
        );
    }

    #[test]
    fn stretch_stage_beam_edges_match_batch() {
        // Bordes de la geometría: por debajo de una ventana rige la geometría por lotes
        // redimensionada, y en torno a ella el haz con retardo y la cola final deben dar
        // por trozos exactamente lo mismo que por lotes.
        let full = sine_220(1);
        for len in [
            16usize, 17, 100, 511, 512, 513, 1023, 1024, 1025, 1536, 2048, 5000,
        ] {
            let input = &full[..len];
            for rate in [0.75f32, 2.0] {
                let expected = time_stretch(input, rate);
                for chunk in [1usize, 997, 100_000] {
                    let mut stage = StretchStage::new(rate);
                    let mut out = Vec::new();
                    for part in input.chunks(chunk) {
                        out.extend(stage.push(part));
                    }
                    out.extend(stage.finish());
                    assert_eq!(out, expected, "len {len} rate {rate} con trozos de {chunk}");
                }
            }
        }
    }

    #[test]
    fn stretch_stage_smoothing_matches_batch_for_irregular_chunking() {
        // Señal no estacionaria (envolvente y dos tonos variables): el suavizado por trozos
        // arbitrarios debe dar exactamente el resultado por lotes, y el bypass a ritmo 1,0
        // o sin tasa válida debe devolverla intacta.
        let mut seed = 0x2545_f491u32;
        let input: Vec<f32> = (0..48_000)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8) as f32 / 16_777_216.0 - 0.5;
                let t = i as f32 / SAMPLE_RATE as f32;
                let envolvente = 0.4 + 0.3 * (2.0 * std::f32::consts::PI * 0.7 * t).sin();
                envolvente * (0.4 * (2.0 * std::f32::consts::PI * 330.0 * t).sin() + 0.3 * noise)
            })
            .collect();
        for rate in [1.0f32, 0.0, f32::NAN] {
            assert_eq!(time_stretch(&input, rate), input, "bypass con tasa {rate}");
        }
        for rate in [0.75f32, 1.5] {
            let expected = time_stretch(&input, rate);
            for chunk in [1usize, 7, 255, 256, 257, 511, 513, 1024, 1920, 100_000] {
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
    fn stretch_stage_pause_warp_matches_batch_for_any_chunking() {
        // Ráfagas con silencios largos: con el warp de pausas activo, trocear la entrada
        // no cambia la salida, y el warp acorta el silencio entregado respecto al uniforme.
        let sr = SAMPLE_RATE;
        let mut input = Vec::new();
        for burst in 0..4 {
            for i in 0..12000 {
                let t = (burst * 24000 + i) as f32 / sr as f32;
                input.push(0.5f32 * (2.0 * std::f32::consts::PI * 180.0 * t).sin());
            }
            input.extend(vec![0.0f32; 12000]);
        }
        let mut stage = StretchStage::new(0.75);
        stage.pause_warp = true;
        let mut expected = stage.push(&input);
        expected.extend(stage.finish());
        assert!(
            expected.len() < time_stretch(&input, 0.75).len(),
            "el warp debe acortar los silencios"
        );
        for chunk in [1usize, 997, 1920, 100_000] {
            let mut stage = StretchStage::new(0.75);
            stage.pause_warp = true;
            let mut out = Vec::new();
            for part in input.chunks(chunk) {
                out.extend(stage.push(part));
            }
            out.extend(stage.finish());
            assert_eq!(out, expected, "warp con trozos de {chunk}");
        }
    }

    #[test]
    fn stretch_sink_makeup_gain_only_when_stretching() {
        let input = sine_220(2);
        let rms = |v: &[f32]| {
            (v.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>() / v.len() as f64).sqrt()
        };
        let plain = time_stretch(&input, 0.75);
        let mut dest = MemorySink::new(0);
        {
            let mut sink = StretchSink::new(0.75, &mut dest);
            sink.write_samples(&input).unwrap();
            sink.finish().unwrap();
        }
        assert_eq!(dest.samples.len(), plain.len());
        let ratio = rms(&dest.samples) / rms(&plain);
        assert!(
            (ratio - STRETCH_MAKEUP_GAIN as f64).abs() < 0.01,
            "ganancia aplicada {ratio}"
        );
        // En bypass no se aplica ganancia: la entrada pasa intacta.
        let mut dest = MemorySink::new(0);
        {
            let mut sink = StretchSink::new(1.0, &mut dest);
            sink.write_samples(&input).unwrap();
            sink.finish().unwrap();
        }
        assert_eq!(dest.samples, input);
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
        assert_eq!(
            out,
            time_stretch(input, 0.5),
            "con menos de una ventana rige la geometría por lotes"
        );
    }

    /// Medición manual de tiempos de la etapa de estirado a dos factores: se ejecuta a mano con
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
    fn stretch_sink_tail_bound_matches_full_wav() {
        // Senoide modulada con ruido y una pausa en medio (para el warp de pausas): con el
        // estirado activo y cualquier troceado, la cota de cola de cada etapa nunca supera lo
        // que la etapa emite después, y las rampas emitidas con ella dan el mismo PCM que las
        // rampas sobre el audio estirado completo, también en audios cortos, donde la cota
        // decide cuándo se alcanzan los 80 ms.
        let mut seed = 0x9e37_79b9u32;
        let mut long: Vec<f32> = sine_220(3)
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 0.1;
                s * (0.6 + 0.4 * (i as f32 / 3000.0).sin()) + noise
            })
            .collect();
        long[30_000..40_000].iter_mut().for_each(|s| *s = 0.0);
        for len in [2_100usize, 2_600, 3_500, 6_000, long.len()] {
            let input = &long[..len];
            for rate in [0.75f32, 1.2] {
                for chunk in [1usize, 997, 1920] {
                    let mut stage = StretchStage::new(rate);
                    let mut emitted = 0usize;
                    let mut bounds = Vec::new();
                    for part in input.chunks(chunk) {
                        emitted += stage.push(part).len();
                        bounds.push(emitted + stage.guaranteed_ahead());
                    }
                    let total = emitted + stage.finish().len();
                    let worst = bounds.iter().copied().max().unwrap_or(0);
                    assert!(
                        worst <= total,
                        "len {len}, rate {rate}, trozos de {chunk}: cota {worst} > total {total}"
                    );
                }
            }
            check_tail_bound_ramps(input);
        }
    }

    fn check_tail_bound_ramps(input: &[f32]) {
        for rate in [0.75f32, 0.9] {
            let mut batch = MemorySink::new(0);
            {
                let mut sink = StretchSink::new(rate, &mut batch);
                sink.write_samples(input).unwrap();
                sink.finish().unwrap();
            }
            let expected = encode_wav_bytes(&batch.samples)[44..].to_vec();
            for chunk in [997usize, 1920, 3840, 100_000] {
                let mut dest = EdgeRampSink::new(Vec::<u8>::new());
                let mut bound_used = false;
                {
                    let mut sink = StretchSink::new(rate, &mut dest);
                    for part in input.chunks(chunk) {
                        sink.write_samples(part).unwrap();
                        bound_used |= sink.guaranteed_ahead() > 0;
                    }
                    sink.finish().unwrap();
                }
                // En audios de menos de un segundo la cota puede no llegar a ser positiva.
                assert!(
                    bound_used || input.len() < SAMPLE_RATE,
                    "rate {rate}, trozos de {chunk}: la cota no llegó a usarse"
                );
                assert_eq!(dest.writer, expected, "rate {rate}, trozos de {chunk}");
            }
        }
    }

    #[test]
    fn stream_edge_ramp_holds_back_only_the_fade_out() {
        let mut sink = EdgeRampSink::new(Vec::<u8>::new());
        sink.write_samples(&vec![0.5f32; 1000]).unwrap();
        assert!(
            sink.writer.is_empty(),
            "con menos de 80 ms no se emite nada"
        );
        sink.write_samples(&vec![0.5f32; 2840]).unwrap();
        let out = &sink.writer;
        // 3 840 muestras recibidas (2 frames): se emiten todas salvo las 960 de la rampa de salida.
        assert_eq!(out.len(), (3840 - 960) * 2);
    }
}
