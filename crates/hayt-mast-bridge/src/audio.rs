// Copyright (C) Hayt contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native ARM64 NEON implementations for Mast MBI audio opcodes 13..=14:
// - OP_DSP_CONVOLVE_BLOCK: 2048-point radix-2 FFT + partitioned convolution
// - OP_XMA_OP: native `hayt_formats::xma::Decoder` voice pool

use std::cell::RefCell;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use hayt_formats::xma;

pub const OP_DSP_CONVOLVE_BLOCK: u32 = 13;
pub const OP_XMA_OP: u32 = 14;

pub const XMA_OP_CREATE: u32 = 0;
pub const XMA_OP_DECODE: u32 = 1;
pub const XMA_OP_FLUSH: u32 = 2;
pub const XMA_OP_DROP: u32 = 3;

const N: usize = 2048;
const B: usize = 1024;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct DspConvolveBlockArgs {
    pub x_re_ptr: u64,
    pub x_im_ptr: u64,
    pub h_re_ptr: u64,
    pub h_im_ptr: u64,
    pub input_ptr: u64,
    pub output_ptr: u64,
    pub parts: u32,
    pub head: u32,
    pub gain_bits: u32,
    pub silent: u32,
    pub ok: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct XmaOpArgs {
    pub op: u32,
    pub channels: u32,
    pub rate: u32,
    pub had_err: u32,
    pub handle: u64,
    pub src_ptr: u64,
    pub src_len: u64,
    pub bits: u64,
    pub out_ptr: u64,
    pub out_cap: u64,
    pub out_len: u64,
    pub ok: u64,
}

struct Fft {
    stages_fwd: Vec<(Vec<f32>, Vec<f32>)>,
    stages_inv: Vec<(Vec<f32>, Vec<f32>)>,
    rev: Vec<u16>,
}

fn fft() -> &'static Fft {
    static FFT: OnceLock<Fft> = OnceLock::new();
    FFT.get_or_init(|| {
        let bits = N.trailing_zeros();
        let rev = (0..N)
            .map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16)
            .collect();
        let (cos, sin): (Vec<f32>, Vec<f32>) = (0..N / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / N as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        let mut stages_fwd = Vec::new();
        let mut stages_inv = Vec::new();
        let mut len = 2;
        while len <= N {
            let half = len / 2;
            let step = N / len;
            let wr: Vec<f32> = (0..half).map(|k| cos[k * step]).collect();
            let wi_fwd: Vec<f32> = (0..half).map(|k| sin[k * step]).collect();
            let wi_inv: Vec<f32> = wi_fwd.iter().map(|&v| -v).collect();
            stages_fwd.push((wr.clone(), wi_fwd));
            stages_inv.push((wr, wi_inv));
            len *= 2;
        }
        Fft {
            stages_fwd,
            stages_inv,
            rev,
        }
    })
}

impl Fft {
    fn run(&self, re: &mut [f32; N], im: &mut [f32; N], inverse: bool) {
        for i in 0..N {
            let j = self.rev[i] as usize;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let stages = if inverse {
            &self.stages_inv
        } else {
            &self.stages_fwd
        };
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            fft_stages_neon(re, im, stages);
        }
        #[cfg(not(target_arch = "aarch64"))]
        fft_stages_scalar(re, im, stages);
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn fft_stages_scalar(re: &mut [f32; N], im: &mut [f32; N], stages: &[(Vec<f32>, Vec<f32>)]) {
    for (wr, wi) in stages {
        let half = wr.len();
        let len = half * 2;
        for start in (0..N).step_by(len) {
            for k in 0..half {
                let (c, s) = (wr[k], wi[k]);
                let (a, b) = (start + k, start + k + half);
                let (br, bi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - br;
                im[b] = im[a] - bi;
                re[a] += br;
                im[a] += bi;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_stages_neon(re: &mut [f32; N], im: &mut [f32; N], stages: &[(Vec<f32>, Vec<f32>)]) {
    use std::arch::aarch64::*;
    for (wr, wi) in stages {
        let half = wr.len();
        let len = half * 2;
        if half < 4 {
            for start in (0..N).step_by(len) {
                for k in 0..half {
                    let (c, s) = (wr[k], wi[k]);
                    let (a, b) = (start + k, start + k + half);
                    let (br, bi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                    re[b] = re[a] - br;
                    im[b] = im[a] - bi;
                    re[a] += br;
                    im[a] += bi;
                }
            }
            continue;
        }
        for start in (0..N).step_by(len) {
            let mut k = 0;
            while k < half {
                let a = start + k;
                let b = a + half;
                // SAFETY: `half` is a power of two >= 4 and `b + 4 <= N`.
                unsafe {
                    let c = vld1q_f32(wr.as_ptr().add(k));
                    let s = vld1q_f32(wi.as_ptr().add(k));
                    let ar = vld1q_f32(re.as_ptr().add(a));
                    let ai = vld1q_f32(im.as_ptr().add(a));
                    let br = vld1q_f32(re.as_ptr().add(b));
                    let bi = vld1q_f32(im.as_ptr().add(b));
                    let tr = vfmsq_f32(vmulq_f32(br, c), bi, s);
                    let ti = vfmaq_f32(vmulq_f32(br, s), bi, c);
                    vst1q_f32(re.as_mut_ptr().add(a), vaddq_f32(ar, tr));
                    vst1q_f32(im.as_mut_ptr().add(a), vaddq_f32(ai, ti));
                    vst1q_f32(re.as_mut_ptr().add(b), vsubq_f32(ar, tr));
                    vst1q_f32(im.as_mut_ptr().add(b), vsubq_f32(ai, ti));
                }
                k += 4;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accumulate_neon(
    yr: &mut [f32],
    yi: &mut [f32],
    xr: &[f32],
    xi: &[f32],
    hr: &[f32],
    hi: &[f32],
) {
    use std::arch::aarch64::*;
    let mut bin = 0;
    while bin < B {
        // SAFETY: all slices have length B = 1024, multiple of 4.
        unsafe {
            let vxr = vld1q_f32(xr.as_ptr().add(bin));
            let vxi = vld1q_f32(xi.as_ptr().add(bin));
            let vhr = vld1q_f32(hr.as_ptr().add(bin));
            let vhi = vld1q_f32(hi.as_ptr().add(bin));
            let vyr = vld1q_f32(yr.as_ptr().add(bin));
            let vyi = vld1q_f32(yi.as_ptr().add(bin));
            let nr = vfmsq_f32(vfmaq_f32(vyr, vxr, vhr), vxi, vhi);
            let ni = vfmaq_f32(vfmaq_f32(vyi, vxr, vhi), vxi, vhr);
            vst1q_f32(yr.as_mut_ptr().add(bin), nr);
            vst1q_f32(yi.as_mut_ptr().add(bin), ni);
        }
        bin += 4;
    }
}

#[inline]
fn accumulate(yr: &mut [f32], yi: &mut [f32], xr: &[f32], xi: &[f32], hr: &[f32], hi: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; all slices have length B = 1024.
    unsafe {
        accumulate_neon(yr, yi, xr, xi, hr, hi);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for bin in 0..B {
        yr[bin] += xr[bin] * hr[bin] - xi[bin] * hi[bin];
        yi[bin] += xr[bin] * hi[bin] + xi[bin] * hr[bin];
    }
}

/// Runs one partitioned mono convolution block natively on ARM64 NEON.
///
/// # Safety
/// Caller guarantees `x_re_ptr`, `x_im_ptr`, `h_re_ptr`, `h_im_ptr` point to
/// valid non-aliasing slices of length `parts * 1024`, `output_ptr` points to
/// a writable slice of length `1024`, and when `silent == 0`, `input_ptr`
/// points to a readable slice of length `1024`.
pub unsafe fn run_dsp_convolve_block(a: &mut DspConvolveBlockArgs) -> bool {
    let parts = a.parts as usize;
    let head = a.head as usize;
    if parts == 0 || head >= parts {
        return false;
    }
    if a.x_re_ptr == 0
        || a.x_im_ptr == 0
        || a.h_re_ptr == 0
        || a.h_im_ptr == 0
        || a.output_ptr == 0
    {
        return false;
    }
    if a.silent == 0 && a.input_ptr == 0 {
        return false;
    }
    let Some(total) = parts.checked_mul(B) else {
        return false;
    };
    // SAFETY: validated above and guaranteed by caller.
    let (x_re, x_im, h_re, h_im, output) = unsafe {
        (
            std::slice::from_raw_parts_mut(a.x_re_ptr as *mut f32, total),
            std::slice::from_raw_parts_mut(a.x_im_ptr as *mut f32, total),
            std::slice::from_raw_parts(a.h_re_ptr as *const f32, total),
            std::slice::from_raw_parts(a.h_im_ptr as *const f32, total),
            std::slice::from_raw_parts_mut(a.output_ptr as *mut f32, B),
        )
    };
    let slot = head * B;
    if a.silent != 0 {
        x_re[slot..slot + B].fill(0.0);
        x_im[slot..slot + B].fill(0.0);
    } else {
        // SAFETY: `a.silent == 0 && a.input_ptr != 0` checked above.
        let input = unsafe { std::slice::from_raw_parts(a.input_ptr as *const f32, B) };
        let mut re = [0f32; N];
        let mut im = [0f32; N];
        for (r, &v) in re.iter_mut().zip(input) {
            *r = if v.is_finite() { v } else { 0.0 };
        }
        fft().run(&mut re, &mut im, false);
        x_re[slot..slot + B].copy_from_slice(&re[..B]);
        x_im[slot..slot + B].copy_from_slice(&im[..B]);
    }
    let mut yr = [0f32; N];
    let mut yi = [0f32; N];
    for k in 0..parts {
        let x = ((head + parts - k) % parts) * B;
        let h = k * B;
        accumulate(
            &mut yr[..B],
            &mut yi[..B],
            &x_re[x..x + B],
            &x_im[x..x + B],
            &h_re[h..h + B],
            &h_im[h..h + B],
        );
    }
    for bin in 1..B {
        yr[N - bin] = yr[bin];
        yi[N - bin] = -yi[bin];
    }
    yi[0] = 0.0;
    fft().run(&mut yr, &mut yi, true);
    let scale = f32::from_bits(a.gain_bits) / N as f32;
    for (o, &v) in output.iter_mut().zip(&yr[B..]) {
        *o = v * scale;
    }
    true
}

type VoiceSlot = Arc<Mutex<xma::Decoder>>;

static XMA_SLOTS: RwLock<Vec<Option<VoiceSlot>>> = RwLock::new(Vec::new());
static XMA_FREE: Mutex<Vec<u32>> = Mutex::new(Vec::new());

thread_local! {
    static XMA_SCRATCH: RefCell<Vec<i16>> = const { RefCell::new(Vec::new()) };
}

fn xma_get(handle: u64) -> Option<VoiceSlot> {
    let idx = usize::try_from(handle.checked_sub(1)?).ok()?;
    let slots = XMA_SLOTS.read().unwrap_or_else(|e| e.into_inner());
    slots.get(idx)?.as_ref().map(Arc::clone)
}

/// Manages native ARM64 `hayt_formats::xma::Decoder` instances for guest voices.
///
/// # Safety
/// For `XMA_OP_DECODE`, `src_ptr` must be readable for `src_len` bytes and
/// `out_ptr` writable for `out_cap` `i16` elements. For `XMA_OP_FLUSH`,
/// `out_ptr` must be writable for `out_cap` `i16` elements.
pub unsafe fn run_xma_op(a: &mut XmaOpArgs) -> bool {
    a.had_err = 0;
    a.out_len = 0;
    match a.op {
        XMA_OP_CREATE => {
            if a.channels != 1 && a.channels != 2 {
                return false;
            }
            let voice = Arc::new(Mutex::new(xma::Decoder::new(a.channels as usize, a.rate)));
            let mut slots = XMA_SLOTS.write().unwrap_or_else(|e| e.into_inner());
            let mut free = XMA_FREE.lock().unwrap_or_else(|e| e.into_inner());
            let idx = if let Some(idx) = free.pop() {
                slots[idx as usize] = Some(voice);
                idx
            } else {
                let Ok(idx) = u32::try_from(slots.len()) else {
                    return false;
                };
                slots.push(Some(voice));
                idx
            };
            a.handle = u64::from(idx) + 1;
            true
        }
        XMA_OP_DECODE => {
            let Some(slot) = xma_get(a.handle) else {
                return false;
            };
            let (Ok(src_len), Ok(out_cap), Ok(bits)) = (
                usize::try_from(a.src_len),
                usize::try_from(a.out_cap),
                usize::try_from(a.bits),
            ) else {
                return false;
            };
            if (src_len != 0 && a.src_ptr == 0) || (out_cap != 0 && a.out_ptr == 0) {
                return false;
            }
            // SAFETY: caller guarantees live readable source bytes.
            let src = if src_len == 0 {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(a.src_ptr as *const u8, src_len) }
            };
            let copied = XMA_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                scratch.clear();
                let mut decoder = slot.lock().unwrap_or_else(|e| e.into_inner());
                let res = decoder.decode(src, bits, &mut scratch);
                a.had_err = u32::from(res.is_err());
                if scratch.len() > out_cap {
                    return None;
                }
                if !scratch.is_empty() {
                    // SAFETY: `out_ptr != 0` and `scratch.len() <= out_cap`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            scratch.as_ptr(),
                            a.out_ptr as *mut i16,
                            scratch.len(),
                        );
                    }
                }
                Some(scratch.len())
            });
            match copied {
                Some(n) => {
                    a.out_len = n as u64;
                    true
                }
                None => false,
            }
        }
        XMA_OP_FLUSH => {
            let Some(slot) = xma_get(a.handle) else {
                return false;
            };
            let Ok(out_cap) = usize::try_from(a.out_cap) else {
                return false;
            };
            if out_cap != 0 && a.out_ptr == 0 {
                return false;
            }
            let copied = XMA_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                scratch.clear();
                let mut decoder = slot.lock().unwrap_or_else(|e| e.into_inner());
                decoder.flush(&mut scratch);
                if scratch.len() > out_cap {
                    return None;
                }
                if !scratch.is_empty() {
                    // SAFETY: `out_ptr != 0` and `scratch.len() <= out_cap`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            scratch.as_ptr(),
                            a.out_ptr as *mut i16,
                            scratch.len(),
                        );
                    }
                }
                Some(scratch.len())
            });
            match copied {
                Some(n) => {
                    a.out_len = n as u64;
                    true
                }
                None => false,
            }
        }
        XMA_OP_DROP => {
            let Some(idx) = a.handle.checked_sub(1).and_then(|v| u32::try_from(v).ok()) else {
                return false;
            };
            let mut slots = XMA_SLOTS.write().unwrap_or_else(|e| e.into_inner());
            let Some(entry) = slots.get_mut(idx as usize) else {
                return false;
            };
            if entry.take().is_none() {
                return false;
            }
            XMA_FREE.lock().unwrap_or_else(|e| e.into_inner()).push(idx);
            true
        }
        _ => false,
    }
}

#[cfg(test)]
pub(crate) fn test_layout(ir: &[f32]) -> Vec<f32> {
    const TRAILER: u32 = 0xFFFF_ACE1;
    let blocks = ir.len().div_ceil(B) + 1;
    let mut out = vec![0f32; (blocks + 1) * N];
    for k in 0..blocks {
        let mut re = [0f32; N];
        let mut im = [0f32; N];
        for (i, r) in re.iter_mut().enumerate() {
            let t = (k * B + i) as isize - B as isize;
            if t >= 0 && (t as usize) < ir.len() {
                *r = ir[t as usize];
            }
        }
        fft().run(&mut re, &mut im, false);
        for bin in 0..B {
            out[k * N + 2 * bin] = re[bin];
            out[k * N + 2 * bin + 1] = if bin == 0 { 0.0 } else { im[bin] };
        }
    }
    out[blocks * N] = f32::from_bits(TRAILER);
    out
}
