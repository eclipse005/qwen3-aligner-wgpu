//! CPU text decoder — the runtime for machines with no usable GPU adapter, and
//! the host-side oracle the GPU decoder can be diffed against.
//!
//! * **Activations are stored in f16 between ops, with f32 math.** Linear
//!   weights are converted from their f16-rounded values to f32 once at load.
//!   Projections that read the same activation share its f32 conversion.
//! * **Rayon parallelises every op** (rows of a linear, heads of an attention).
//! * **The f16 rounding points are the contract.**  The GPU stores activations
//!   as f16 between ops (norm output, every linear output, the KV cache, the
//!   attention output); reproducing exactly those roundings is what makes the
//!   transcripts agree.  The *order* of the f32 accumulation inside a dot
//!   product is deliberately different.
//! * **`--dtype` does not reach this path.**  Its f16 is a property of this
//!   implementation, not of the checkpoint, so a `--dtype bf16` run over the CPU
//!   decoder still computes in f16 — `align_inference::Backend::half` is where
//!   that is decided.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, Result};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

use crate::decoder::{TextConfig, KV_INITIAL_CAP, KV_STEP};
use crate::weights::{self, RawTensor};

/// A `[rows, cols]` weight matrix, row-major `[out_features, in_features]` —
/// the layout a GEMV wants to stream.
///
/// The file's f16 is widened to f32 **once, at load**: the per-element software
/// `f16 → f32` conversion cannot be vectorised, so keeping it out of the inner
/// loop leaves a plain FMA chain the compiler vectorises.
struct Mat {
    data: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Mat {
    /// f16 in the file, f32 in memory — the same values the GPU uploads, just
    /// widened before the arithmetic.
    fn load(w: &HashMap<String, RawTensor>, name: &str) -> Result<Self> {
        let (data, shape) = weights::get_f16(w, name)?;
        anyhow::ensure!(shape.len() == 2, "{name}: shape {shape:?}");
        Ok(Self {
            data: data.iter().map(|v| v.to_f32()).collect(),
            rows: shape[0],
            cols: shape[1],
        })
    }

    /// Project a previously widened [rows, cols] batch. Q/K/V and gate/up
    /// share this input, and all projections reuse a single output scratch.
    fn batch_dot(&self, xs: &[f32], rows: usize, out: &mut [f16], scratch: &mut [f32]) {
        let acc = &mut scratch[..rows * self.rows];
        gemm_row_major(acc, xs, &self.data, rows, self.rows, self.cols, 0.0);
        out.par_chunks_mut(self.rows)
            .zip(acc.par_chunks(self.rows))
            .for_each(|(dst, src)| dst.convert_from_f32_slice(src));
    }

    /// Project, then add the old residual in f32 before the same f16 rounding.
    fn batch_dot_acc(
        &self,
        x: &[f16],
        rows: usize,
        h: &mut [f16],
        xs: &mut [f32],
        scratch: &mut [f32],
    ) {
        if rows >= 2 {
            let xs = widen_batch_into(x, self.cols, xs);
            let acc = &mut scratch[..rows * self.rows];
            gemm_row_major(acc, xs, &self.data, rows, self.rows, self.cols, 0.0);
            h.par_iter_mut().zip(acc.par_iter()).for_each(|(y, &z)| {
                *y = f16::from_f32(y.to_f32() + z);
            });
        } else {
            let acc = self.dot_transposed(x, rows);
            h.par_iter_mut().zip(acc.par_iter()).for_each(|(y, &z)| {
                *y = f16::from_f32(y.to_f32() + z);
            });
        }
    }

    /// Keep the existing GEMV path for a one-position call.
    fn project(&self, x: &[f16], xs: &[f32], rows: usize, out: &mut [f16], acc: &mut [f32]) {
        if rows >= 2 {
            self.batch_dot(xs, rows, out, acc);
        } else {
            let acc = self.dot_transposed(x, rows);
            out.convert_from_f32_slice(&acc);
        }
    }

    /// `acc[o][r] = Σ_k w[o,k]·x[r,k]`, parallel over blocks of `o`.
    ///
    /// A block (not one row) per task: with one row the chunk is only `rows`
    /// floats and rayon's per-chunk overhead swamps the dot product itself.
    fn dot_transposed(&self, x: &[f16], rows: usize) -> Vec<f32> {
        const OB: usize = 64;
        let (n_out, cols) = (self.rows, self.cols);
        // Widen the activations **once per op**, not once per output element:
        // the inner loop runs `n_out` times, so leaving `f16 → f32` inside it
        // repeats the (unvectorisable) conversion `n_out` times.
        let mut xs = vec![0.0f32; rows * cols];
        xs.par_chunks_mut(cols)
            .zip(x.par_chunks(cols))
            .for_each(|(dst, src)| {
                for (d, s) in dst.iter_mut().zip(src) {
                    *d = s.to_f32();
                }
            });
        let mut acc = vec![0.0f32; n_out * rows];
        acc.par_chunks_mut(OB * rows).enumerate().for_each(|(bi, block)| {
            let o0 = bi * OB;
            for (oi, orow) in block.chunks_mut(rows).enumerate() {
                let o = o0 + oi;
                let w_row = &self.data[o * cols..(o + 1) * cols];
                for (r, y) in orow.iter_mut().enumerate() {
                    let x_row = &xs[r * cols..(r + 1) * cols];
                    // Four accumulators: a single accumulator serialises the FMA
                    // chain on its latency (~4 cycles).  This changes the
                    // summation order, which the CPU path is allowed to do.
                    let mut a = [0.0f32; 4];
                    let quads = cols / 4;
                    for q in 0..quads {
                        let k = q * 4;
                        a[0] += w_row[k] * x_row[k];
                        a[1] += w_row[k + 1] * x_row[k + 1];
                        a[2] += w_row[k + 2] * x_row[k + 2];
                        a[3] += w_row[k + 3] * x_row[k + 3];
                    }
                    let mut s = (a[0] + a[1]) + (a[2] + a[3]);
                    for k in quads * 4..cols {
                        s += w_row[k] * x_row[k];
                    }
                    *y = s;
                }
            }
        });
        acc
    }
}

struct Layer {
    iln: Vec<f32>,
    pln: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    q_proj: Mat,
    k_proj: Mat,
    v_proj: Mat,
    o_proj: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
}

impl Layer {
    fn load(w: &HashMap<String, RawTensor>, prefix: &str) -> Result<Self> {
        // The norm weights live in the file as f16 and the GPU consumes them as
        // f16; converting once here keeps the per-element arithmetic identical.
        let vec_f32 = |n: &str| -> Result<Vec<f32>> {
            Ok(weights::get_vector(w, &format!("{prefix}.{n}"))?
                .into_iter()
                .map(|v| v.to_f32())
                .collect())
        };
        Ok(Self {
            iln: vec_f32("input_layernorm.weight")?,
            pln: vec_f32("post_attention_layernorm.weight")?,
            qn: vec_f32("self_attn.q_norm.weight")?,
            kn: vec_f32("self_attn.k_norm.weight")?,
            q_proj: Mat::load(w, &format!("{prefix}.self_attn.q_proj.weight"))?,
            k_proj: Mat::load(w, &format!("{prefix}.self_attn.k_proj.weight"))?,
            v_proj: Mat::load(w, &format!("{prefix}.self_attn.v_proj.weight"))?,
            o_proj: Mat::load(w, &format!("{prefix}.self_attn.o_proj.weight"))?,
            gate: Mat::load(w, &format!("{prefix}.mlp.gate_proj.weight"))?,
            up: Mat::load(w, &format!("{prefix}.mlp.up_proj.weight"))?,
            down: Mat::load(w, &format!("{prefix}.mlp.down_proj.weight"))?,
        })
    }
}

/// The host-side decoder.  Its method set mirrors [`crate::decoder::WgpuTextDecoder`]
/// so the caller can switch between them with one enum.
pub struct CpuTextDecoder {
    cfg: TextConfig,
    hs: usize,
    layers: Vec<Layer>,
    /// The ceiling on the sequence length — fixed at load.
    pub max_seq: usize,
    /// KV slots actually allocated: [`KV_INITIAL_CAP`] after load, grown on
    /// demand up to `max_seq`.  Both caches are strided by this, not by the
    /// ceiling.
    pub cap: usize,
    /// f16-rounded RoPE tables, `[position][head_dim]` — the same values the GPU
    /// uploads, so the rounding matches.
    cos: Vec<f32>,
    sin: Vec<f32>,
    /// `[layer][nkvh][cap][hd]` — the GPU caches hold f16; these hold the
    /// **same** values already widened to f32, so the attention loops do not pay
    /// a per-element `f16 → f32` once per query row.  Every store goes through
    /// `f16::from_f32` first, so the numbers are bit-identical to the GPU's
    /// caches.
    k_cache: Vec<f32>,
    v_cache: Vec<f32>,
    /// Milliseconds per phase (norm, projections, rope, attention, mlp) —
    /// filled in by [`Self::forward`] and printed by `QASR_CPU_PROFILE=1`.
    pub profile: [f64; 5],
}

impl CpuTextDecoder {
    pub fn load(
        model_dir: &Path,
        prefix: &str,
        cfg: TextConfig,
        max_seq: usize,
        rope_positions: usize,
    ) -> Result<Self> {
        let w = weights::load_tensors(model_dir)?;
        let hs = cfg.hidden_size;
        let layers = (0..cfg.num_hidden_layers)
            .map(|i| Layer::load(&w, &format!("{prefix}.layers.{i}")))
            .collect::<Result<Vec<_>>>()?;
        let zeros = vec![0.0f32; rope_positions * cfg.head_dim];
        let cap = KV_INITIAL_CAP.min(max_seq);
        let kv = cfg.num_key_value_heads * cap * cfg.head_dim;
        Ok(Self {
            hs,
            layers,
            max_seq,
            cap,
            cos: zeros.clone(),
            sin: zeros,
            k_cache: vec![0.0; cfg.num_hidden_layers * kv],
            v_cache: vec![0.0; cfg.num_hidden_layers * kv],
            profile: [0.0; 5],
            cfg,
        })
    }

    /// The f16-rounded RoPE tables, exactly as the GPU consumes them.
    pub fn set_rope_tables(&mut self, cos: &[f16], sin: &[f16]) {
        let hd = self.cfg.head_dim;
        self.cos = cos.iter().map(|v| v.to_f32()).collect();
        self.sin = sin.iter().map(|v| v.to_f32()).collect();
        debug_assert_eq!(self.cos.len() % hd, 0);
    }

    /// Grow both KV caches so that they hold `need` positions.
    ///
    /// Same contract as the GPU decoder's: grow-only, stepped ([`KV_STEP`]), and
    /// a request that already fits costs one comparison.
    pub fn ensure_capacity(&mut self, need: usize) -> usize {
        let target = (need.div_ceil(KV_STEP) * KV_STEP).min(self.max_seq).max(self.cap);
        if target == self.cap {
            return self.cap;
        }
        let t0 = std::time::Instant::now();
        let prev = self.cap;
        let n = self.cfg.num_hidden_layers * self.cfg.num_key_value_heads * target * self.cfg.head_dim;
        // Release before reallocating: the old contents are dead (every clip
        // writes its KV from position zero), and holding both would double the
        // transient peak of an already large allocation.
        self.k_cache = Vec::new();
        self.v_cache = Vec::new();
        self.k_cache = vec![0.0f32; n];
        self.v_cache = vec![0.0f32; n];
        self.cap = target;
        eprintln!(
            "[kv] cpu capacity {prev} -> {target} slots ({:.0} MiB host) in {:.1} ms",
            (2 * n * 4) as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        self.cap
    }

    /// rms_norm over one row: f32 reduction, f16 output (the GPU writes f16).
    fn rms_norm_row(&self, x: &[f16], w: &[f32], out: &mut [f16]) {
        let n = x.len();
        let mut sum2 = 0.0f32;
        for v in x {
            let f = v.to_f32();
            sum2 += f * f;
        }
        let inv = 1.0f32 / (sum2 / n as f32 + self.cfg.rms_norm_eps).sqrt();
        for i in 0..n {
            out[i] = f16::from_f32(x[i].to_f32() * inv * w[i]);
        }
    }

    /// One attention forward over `rows` query positions starting at `q0`
    /// (the position of the first row), attending to `0..=q` for each row —
    /// the causal mask.  `attn` is `[rows][nqh * hd]`, the layout the o_proj
    /// consumes.
    fn attention(&self, q: &[f16], layer: usize, q0: usize, attn: &mut [f16]) {
        let (nqh, nkvh, hd) = (self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let rep = nqh / nkvh;
        let kv_stride = self.cap * hd;
        let base = layer * nkvh * kv_stride;
        let _cur = (q0 + attn.len() / (nqh * hd)).min(self.max_seq);

        // The caches are already f32 (see the field docs), so no loop here
        // converts anything per element.
        //
        // One task per *(row, head)*: a decode step has a single row, so grouping
        // the heads into one task would run the whole scan on one core.
        // `map_init` gives each rayon worker its own scratch, so this does not
        // allocate per task either.
        let row_elems = nqh * hd;
        attn.par_chunks_mut(hd)
            .enumerate()
            .map_init(
                || {
                    (
                        vec![0.0f32; self.cap],
                        vec![0.0f32; hd],
                        vec![0.0f32; hd],
                    )
                },
                |(scores, acc, qrow), (hi, out)| {
            let (r, h) = (hi / nqh, hi % nqh);
            let pos = q0 + r;
            let valid = (pos + 1).min(self.cap);
            {
                let qh = &q[r * row_elems + h * hd..r * row_elems + (h + 1) * hd];
                // The query head is f16 (it comes out of the rope epilogue), so
                // it is widened once per (row, head) — not per key.
                qh.convert_to_f32_slice(qrow);
                let kh = h / rep;
                let kh_base = base + kh * kv_stride;
                let krow_all = &self.k_cache[kh_base..kh_base + valid * hd];
                let vrow_all = &self.v_cache[kh_base..kh_base + valid * hd];
                // Four accumulators per key row: a single `dot` serialises the
                // FMA chain on ~4-cycle latency, and the decode scan is
                // latency-bound long before it is bandwidth-bound.
                let mut best = f32::NEG_INFINITY;
                let quads = hd / 4;
                for t in 0..valid {
                    let krow = &krow_all[t * hd..(t + 1) * hd];
                    let mut a = [0.0f32; 4];
                    for q in 0..quads {
                        let j = q * 4;
                        a[0] += qrow[j] * krow[j];
                        a[1] += qrow[j + 1] * krow[j + 1];
                        a[2] += qrow[j + 2] * krow[j + 2];
                        a[3] += qrow[j + 3] * krow[j + 3];
                    }
                    let dot = (a[0] + a[1]) + (a[2] + a[3]);
                    let s = dot * scale;
                    scores[t] = s;
                    if s > best {
                        best = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in scores[..valid].iter_mut() {
                    *s = (*s - best).exp();
                    sum += *s;
                }
                let inv = 1.0 / sum;
                for a in acc.iter_mut() {
                    *a = 0.0;
                }
                for (t, sc) in scores[..valid].iter().enumerate() {
                    let w = sc * inv;
                    let vrow = &vrow_all[t * hd..(t + 1) * hd];
                    for j in 0..hd {
                        acc[j] += w * vrow[j];
                    }
                }
                out.convert_from_f32_slice(acc);
            }
        })
        .for_each(|_| {});
    }

    /// One forward over `rows` positions starting at `q0`; `x` is `[rows][hs]`
    /// f16 and is updated in place (residuals included).
    fn forward(&mut self, x: &mut [f16], q0: usize, rows: usize) {
        let hs = self.hs;
        let (nqh, nkvh, hd) = (self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim);
        let (q_dim, kv_dim) = (nqh * hd, nkvh * hd);
        let inter = self.cfg.intermediate_size;
        let kv_stride = self.cap * hd;

        let mut normed = vec![f16::from_f32(0.0); rows * hs];
        let mut q = vec![f16::from_f32(0.0); rows * q_dim];
        let mut k = vec![f16::from_f32(0.0); rows * kv_dim];
        let mut v = vec![f16::from_f32(0.0); rows * kv_dim];
        let mut attn = vec![f16::from_f32(0.0); rows * q_dim];
        let mut norm2 = vec![f16::from_f32(0.0); rows * hs];
        let mut gate = vec![f16::from_f32(0.0); rows * inter];
        let mut up = vec![f16::from_f32(0.0); rows * inter];

        let mut widened = vec![0.0f32; rows * hs.max(q_dim).max(inter)];
        let mut projected = vec![0.0f32; rows * hs.max(q_dim).max(kv_dim).max(inter)];

        let mut timings = [0.0f64; 5];
        let mut mark = std::time::Instant::now();
        for (li, layer) in self.layers.iter().enumerate() {
            // 1. input norm
            x.par_chunks(hs).zip(normed.par_chunks_mut(hs)).for_each(|(src, dst)| {
                self.rms_norm_row(src, &layer.iln, dst);
            });
            timings[0] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();
            // 2. q / k / v projections
            let xs = widen_batch_into(&normed, hs, &mut widened);
            layer.q_proj.project(&normed, xs, rows, &mut q, &mut projected);
            layer.k_proj.project(&normed, xs, rows, &mut k, &mut projected);
            layer.v_proj.project(&normed, xs, rows, &mut v, &mut projected);
            timings[1] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();

            // 3. Keep the reduction order within a head; parallelize only
            // across independent query rows and disjoint K/V head slabs.
            let eps = self.cfg.rms_norm_eps;
            let cos = &self.cos;
            let sin = &self.sin;
            q.par_chunks_mut(q_dim).enumerate().for_each_init(
                || vec![0.0f32; hd],
                |wide, (r, row)| {
                    let pos = q0 + r;
                    let (c, s) = (&cos[pos * hd..][..hd], &sin[pos * hd..][..hd]);
                    for head in row.chunks_mut(hd) {
                        head.convert_to_f32_slice(wide);
                        norm_rope_head(wide, &layer.qn, c, s, eps, head);
                    }
                },
            );
            let cache_start = li * nkvh * kv_stride;
            let cache_end = cache_start + nkvh * kv_stride;
            self.k_cache[cache_start..cache_end].par_chunks_mut(kv_stride)
                .zip(self.v_cache[cache_start..cache_end].par_chunks_mut(kv_stride))
                .enumerate()
                .for_each(|(h, (keys, vals))| {
                    let mut wide = vec![0.0f32; hd];
                    let mut tmp = vec![f16::ZERO; hd];
                    for r in 0..rows {
                        let pos = q0 + r;
                        let off = r * kv_dim + h * hd;
                        let (c, s) = (&cos[pos * hd..][..hd], &sin[pos * hd..][..hd]);
                        k[off..off + hd].convert_to_f32_slice(&mut wide);
                        norm_rope_head(&wide, &layer.kn, c, s, eps, &mut tmp);
                        tmp.convert_to_f32_slice(&mut keys[pos * hd..][..hd]);
                        v[off..off + hd].convert_to_f32_slice(&mut vals[pos * hd..][..hd]);
                    }
                });

            timings[2] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();
            // 4. causal attention
            self.attention(&q, li, q0, &mut attn);
            timings[3] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();

            // 5. o_proj + residual
            layer.o_proj.batch_dot_acc(&attn, rows, x, &mut widened, &mut projected);
            timings[1] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();

            // 6. post-attention norm
            x.par_chunks(hs).zip(norm2.par_chunks_mut(hs)).for_each(|(src, dst)| {
                self.rms_norm_row(src, &layer.pln, dst);
            });

            // 7-9. gate/up, silu, down + residual
            let xs = widen_batch_into(&norm2, hs, &mut widened);
            layer.gate.project(&norm2, xs, rows, &mut gate, &mut projected);
            layer.up.project(&norm2, xs, rows, &mut up, &mut projected);
            gate.par_chunks_mut(inter).zip(up.par_chunks(inter)).for_each(|(gr, ur)| {
                for (g, u) in gr.iter_mut().zip(ur) {
                    let x = g.to_f32();
                    let silu = x / (1.0 + (-x).exp());
                    *g = f16::from_f32(silu * u.to_f32());
                }
            });
            layer.down.batch_dot_acc(&gate, rows, x, &mut widened, &mut projected);
            timings[4] += mark.elapsed().as_secs_f64() * 1000.0;
            mark = std::time::Instant::now();
        }
        for (a, b) in self.profile.iter_mut().zip(timings) {
            *a += b;
        }
    }

    /// Run `s` positions of f16 hidden states (little-endian words, `[s][hs]`)
    /// through every layer and hand back all `s` rows of `[s, hidden]` f16.
    ///
    /// The aligner reads its timestamps off *every* `<timestamp>` row, not just
    /// the last one — the same data the GPU decoder leaves in `debug_prefill_h`.
    pub fn prefill_hidden(
        &mut self,
        hidden_words: &[u8],
        s: usize,
        kv_start: usize,
    ) -> Result<Vec<f16>> {
        let hs = self.hs;
        anyhow::ensure!(hidden_words.len() >= s * hs * 2, "prefill hidden size mismatch");
        anyhow::ensure!(
            kv_start + s <= self.max_seq,
            "prefill needs {} positions, max_seq is {}",
            kv_start + s,
            self.max_seq
        );
        let mut x: Vec<f16> = hidden_words[..s * hs * 2]
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]))
            .collect();
        let t0 = std::time::Instant::now();
        self.forward(&mut x, kv_start, s);
        if std::env::var("QASR_CPU_PROFILE").is_ok() {
            let [norm, proj, rope, attn, mlp] = self.profile;
            eprintln!(
                "[cpu] prefill_hidden {s} rows: norm {norm:.0} / proj {proj:.0} / rope {rope:.0} / attn {attn:.0} / mlp {mlp:.0} ms (forward {:.0} ms)",
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(x)
    }

    /// Decoder shape summary, used by the CLI.
    pub fn describe(&self) -> String {
        format!(
            "cpu decoder: {} layers, hidden {}, {} heads ({} kv), max_seq {}, f16 weights",
            self.cfg.num_hidden_layers,
            self.hs,
            self.cfg.num_attention_heads,
            self.cfg.num_key_value_heads,
            self.max_seq,
        )
    }
}

/// Widen one rounded activation batch, using the half crate's slice conversion
/// on targets with native support. Use only the live span of the reusable buffer.
fn widen_batch_into<'a>(x: &[f16], cols: usize, buffer: &'a mut [f32]) -> &'a [f32] {
    let xs = &mut buffer[..x.len()];
    xs.par_chunks_mut(cols).zip(x.par_chunks(cols)).for_each(|(dst, src)| {
        src.convert_to_f32_slice(dst);
    });
    xs
}

/// Normalize and rotate one head. The f32 sum and per-element association are
/// unchanged; only the f16-to-f32 conversion moves out of the inner loop.
fn norm_rope_head(raw: &[f32], nw: &[f32], cos: &[f32], sin: &[f32], eps: f32, out: &mut [f16]) {
    let hd = raw.len();
    let half = hd / 2;
    let mut sum2 = 0.0f32;
    for &v in raw {
        sum2 += v * v;
    }
    let inv = 1.0f32 / (sum2 / hd as f32 + eps).sqrt();
    for j in 0..hd {
        let xj = raw[j] * inv * nw[j];
        let (pj, sign) = if j < half { (j + half, -1.0f32) } else { (j - half, 1.0f32) };
        let xp = raw[pj] * inv * nw[pj];
        out[j] = f16::from_f32(xj * cos[j] + sign * xp * sin[j]);
    }
}

/// `out[r][o] = Σ_k x[r][k]·w[o][k]` (row-major throughout, `w` = `[n, k]`), via
/// the `gemm` crate's microkernels with every core forced on.
///
/// Two traps: the two scalars before the strides are **`(beta, alpha)`** (a
/// swapped pair is not caught by the crate's own test), and the strides have to
/// be verified at *production* shapes — small shapes take a non-packing path, so
/// the unit test below runs both.
fn gemm_row_major(out: &mut [f32], x: &[f32], w: &[f32], m: usize, n: usize, k: usize, beta: f32) {
    debug_assert_eq!(out.len(), m * n);
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), n * k);
    // Prefill-sized batches: Accelerate's sgemm is materially faster than the
    // portable kernel on Apple Silicon.  `m == 1` (decode) stays on the
    // hand-rolled path, where the per-call thread spawn would dominate.
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        if m >= 16 && n > 0 && k > 0 {
            unsafe {
                crate::cblas::sgemm_rm(
                    m,
                    n,
                    k,
                    1.0,
                    x.as_ptr(),
                    k,
                    true,
                    w.as_ptr(),
                    k,
                    beta,
                    out.as_mut_ptr(),
                    n,
                );
            }
            return;
        }
    }
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,          // dst: column stride (row-major C)
            n as isize, // dst: row stride
            beta != 0.0,
            x.as_ptr(),
            1,          // lhs: column stride
            k as isize, // lhs: row stride
            w.as_ptr(),
            k as isize, // rhs: column stride (B is Wᵀ; j+1 advances by k in W)
            1,          // rhs: row stride (the k axis of W[n][k])
            beta,
            1.0,
            false,
            false,
            false,
            gemm::Parallelism::Rayon(0),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reuse one scratch over different projection widths without changing f16 bits.
    #[test]
    fn shared_widened_batch_preserves_projection_and_residual_bits() {
        let (m, k) = (17, 128);
        let x: Vec<f16> = (0..m * k)
            .map(|i| f16::from_f32((i as i32 % 127 - 63) as f32 / 64.0))
            .collect();
        let mut wide = vec![f32::NAN; (m + 1) * k];
        let mut scratch = vec![f32::NAN; m * 96];
        let mut oracle = vec![0.0f32; m * 96];
        let expected_x: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
        let input = widen_batch_into(&x, k, &mut wide);
        assert_eq!(input, expected_x);
        for n in [96, 32, 64] {
            let mat = Mat {
                data: (0..n * k).map(|i| (i as i32 % 47 - 23) as f32 / 32.0).collect(),
                rows: n,
                cols: k,
            };
            let mut out = vec![f16::ZERO; m * n];
            mat.project(&x, input, m, &mut out, &mut scratch);
            gemm_row_major(&mut oracle[..m * n], &expected_x, &mat.data, m, n, k, 0.0);
            let expect = oracle[..m * n].iter().map(|&v| f16::from_f32(v));
            assert!(out.iter().copied().zip(expect).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        let mat = Mat {
            data: (0..32 * k).map(|i| (i as i32 % 29 - 14) as f32 / 16.0).collect(),
            rows: 32,
            cols: k,
        };
        let mut h = vec![f16::from_f32(0.125); m * mat.rows];
        gemm_row_major(&mut oracle[..h.len()], &expected_x, &mat.data, m, mat.rows, k, 0.0);
        mat.batch_dot_acc(&x, m, &mut h, &mut wide, &mut scratch);
        let expect = oracle[..h.len()].iter().map(|&v| f16::from_f32(0.125 + v));
        assert!(h.iter().copied().zip(expect).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    /// Pin the `gemm` wrapper against a hand-written triple loop — at a toy shape
    /// *and* the production ones, because the crate branches (packing, threading
    /// thresholds) differently there, so a stride right for 3x5x4 can be wrong at
    /// 210x1280x1024.
    #[test]
    fn gemm_row_major_matches_naive() {
        for &(m, n, k) in &[
            (3usize, 5usize, 4usize),
            (8, 8, 8),
            (4, 64, 32),
            (210, 1280, 1024),
            (64, 3072, 1024),
            (64, 1024, 3072),
        ] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 13 % 61) as f32) * 0.03 - 0.9).collect();
            let w: Vec<f32> = (0..n * k).map(|i| ((i * 7 % 53) as f32) * 0.02 - 0.5).collect();
            let mut got = vec![0.0f32; m * n];
            gemm_row_major(&mut got, &x, &w, m, n, k, 0.0);
            let mut worst = 0.0f32;
            for r in 0..m {
                for o in 0..n {
                    let mut s = 0.0f32;
                    for p in 0..k {
                        s += x[r * k + p] * w[o * k + p];
                    }
                    worst = worst.max((got[r * n + o] - s).abs());
                }
            }
            assert!(worst < 1e-3, "shape {m}x{n}x{k}: worst |Δ| = {worst}");
        }
    }
}

/// Reject a config this decoder cannot run, with a legible message rather than
/// an index panic later.  Called from the loader, so a bad config fails before
/// any allocation.
pub fn check_config(cfg: &TextConfig) -> Result<()> {
    if cfg.vocab_size == 0 || cfg.hidden_size == 0 || cfg.num_hidden_layers == 0 {
        return Err(anyhow!("degenerate text config {cfg:?}"));
    }
    if cfg.num_attention_heads % cfg.num_key_value_heads != 0 {
        return Err(anyhow!(
            "{} heads are not a multiple of {} kv heads",
            cfg.num_attention_heads,
            cfg.num_key_value_heads
        ));
    }
    Ok(())
}

