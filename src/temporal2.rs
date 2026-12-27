//! Round 2: FSR-3.1-*class* history management, original implementation.
//!
//! No FSR/DLSS/XeSS code was copied or ported. These are the classical
//! techniques every temporal upscaler needs around its accumulation core,
//! implemented from first principles on the CPU reference path:
//! reactive masks (depth/motion/transparency), variance (AABB) clipping of
//! history against the current neighbourhood, luminance-disocclusion
//! rejection, and the two artifact metrics that decide whether history
//! management works: ghosting (stale content in vacated regions) and
//! fizzle (temporal instability in static regions).

use crate::{halton_jitter, lanczos_reconstruct, psnr, render_low_res, Image};

/// Per-pixel inputs an engine already has at render time. All slices are
/// display-resolution, row-major, same length.
pub struct ReactiveInputs<'a> {
    pub depth: &'a [f32],
    pub prev_depth: &'a [f32],
    /// Motion-vector magnitude in display pixels.
    pub motion_mag: &'a [f32],
    /// 0 = opaque, 1 = fully transparent/particle (history is unreliable).
    pub transparency: &'a [f32],
}

/// Reactive mask in [0,1]: 1 = trust the current frame only (particles,
/// disocclusion, fast motion), 0 = history is fully trustworthy.
pub fn reactive_mask(inputs: &ReactiveInputs) -> Vec<f32> {
    let n = inputs.depth.len();
    assert_eq!(inputs.prev_depth.len(), n);
    assert_eq!(inputs.motion_mag.len(), n);
    assert_eq!(inputs.transparency.len(), n);
    (0..n)
        .map(|i| {
            let d = inputs.depth[i].max(1e-4);
            let rel_depth_change = ((inputs.prev_depth[i] - d) / d).abs();
            // A surface that got much closer/farther than last frame was
            // occluded or newly revealed: history there is another surface.
            let disocclusion = (rel_depth_change * 4.0).clamp(0.0, 1.0);
            // Fast motion outruns reprojection accuracy.
            let motion = (inputs.motion_mag[i] / 16.0).clamp(0.0, 1.0);
            let transparency = inputs.transparency[i].clamp(0.0, 1.0);
            disocclusion.max(motion * 0.85).max(transparency)
        })
        .collect()
}

/// Variance clipping: clamp a history colour into the AABB spanned by the
/// current frame's 3x3 neighbourhood mean ± gamma*stddev (per channel).
/// History outside the box is, by construction, content that is no longer
/// on screen — the main source of ghost trails.
pub fn variance_clip(
    current: &Image,
    x: usize,
    y: usize,
    history: [f32; 3],
    gamma: f32,
) -> [f32; 3] {
    let mut mean = [0.0f32; 3];
    let mut sq = [0.0f32; 3];
    let mut count = 0.0f32;
    for dy in -1isize..=1 {
        for dx in -1isize..=1 {
            let px = (x as isize + dx).clamp(0, current.width as isize - 1) as usize;
            let py = (y as isize + dy).clamp(0, current.height as isize - 1) as usize;
            let p = current.get(px, py);
            for c in 0..3 {
                mean[c] += p[c];
                sq[c] += p[c] * p[c];
            }
            count += 1.0;
        }
    }
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        mean[c] /= count;
        let var = (sq[c] / count - mean[c] * mean[c]).max(0.0);
        let extent = gamma * var.sqrt() + 1e-4;
        out[c] = history[c].clamp(mean[c] - extent, mean[c] + extent);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum HistoryMode {
    /// Fixed alpha, no clipping, no reactive mask (the naive baseline).
    Fixed,
    /// Reactive mask + variance clipping + disocclusion rejection.
    Reactive,
}

/// Display-resolution history blender sitting after reconstruction
/// (Lanczos here; the splat accumulator in `lib.rs` on the other path).
pub struct HistoryBlender {
    history: Option<Image>,
    pub mode: HistoryMode,
    /// Maximum history weight for a fully trusted pixel.
    pub max_alpha: f32,
    pub clip_gamma: f32,
}

impl HistoryBlender {
    pub fn new(mode: HistoryMode) -> Self {
        HistoryBlender {
            history: None,
            mode,
            max_alpha: 0.9,
            clip_gamma: 1.5,
        }
    }
    pub fn reset(&mut self) {
        self.history = None;
    }
    pub fn step(&mut self, current: &Image, reactive: Option<&[f32]>) -> Image {
        let Some(hist) = self.history.take() else {
            self.history = Some(current.clone());
            return current.clone();
        };
        let mut out = Image::new(current.width, current.height);
        for y in 0..current.height {
            for x in 0..current.width {
                let idx = y * current.width + x;
                let cur = current.get(x, y);
                let raw_hist = hist.get(x, y);
                let (h, alpha) = match self.mode {
                    HistoryMode::Fixed => (raw_hist, self.max_alpha),
                    HistoryMode::Reactive => {
                        let clipped = variance_clip(current, x, y, raw_hist, self.clip_gamma);
                        let react = reactive.map(|r| r[idx]).unwrap_or(0.0).clamp(0.0, 1.0);
                        // Luminance disagreement beyond the clip box also
                        // decays trust (scene cuts, lighting pops).
                        let diff = (0..3)
                            .map(|c| (cur[c] - raw_hist[c]).abs())
                            .fold(0.0f32, f32::max);
                        let reject = if diff < 0.15 {
                            1.0
                        } else {
                            (-(diff - 0.15) * 8.0).exp()
                        };
                        (clipped, self.max_alpha * (1.0 - react) * reject.max(0.05))
                    }
                };
                let mut px = [0.0f32; 3];
                for c in 0..3 {
                    px[c] = cur[c] * (1.0 - alpha) + h[c] * alpha;
                }
                out.set(x, y, px);
            }
        }
        self.history = Some(out.clone());
        out
    }
}

/// Ghosting: mean absolute error against ground truth inside `mask`
/// (pixels that changed occupancy — e.g. where a moving object used to be).
pub fn ghosting_metric(output: &Image, ground_truth: &Image, mask: &[bool]) -> f64 {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for (i, &m) in mask.iter().enumerate() {
        if m {
            for c in 0..3 {
                sum += (output.pixels[i][c] - ground_truth.pixels[i][c]).abs() as f64;
            }
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        sum / (n * 3) as f64
    }
}

/// Fizzle: mean per-pixel temporal standard deviation over a frame
/// sequence. Static content should approach 0; shimmering edges do not.
pub fn fizzle_metric(frames: &[Image]) -> f64 {
    if frames.len() < 2 {
        return 0.0;
    }
    let n = frames[0].pixels.len();
    let mut total = 0.0f64;
    for i in 0..n {
        for c in 0..3 {
            let mean: f64 =
                frames.iter().map(|f| f.pixels[i][c] as f64).sum::<f64>() / frames.len() as f64;
            let var: f64 = frames
                .iter()
                .map(|f| {
                    let d = f.pixels[i][c] as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / frames.len() as f64;
            total += var.sqrt();
        }
    }
    total / (n * 3) as f64
}

/// Fizzle restricted to a mask (e.g. known-static background), so
/// legitimately-moving/transparent content does not count as instability.
pub fn fizzle_metric_masked(frames: &[Image], mask: &[bool]) -> f64 {
    if frames.len() < 2 {
        return 0.0;
    }
    let mut total = 0.0f64;
    let mut n = 0usize;
    for (i, &m) in mask.iter().enumerate() {
        if !m {
            continue;
        }
        n += 1;
        for c in 0..3 {
            let mean: f64 =
                frames.iter().map(|f| f.pixels[i][c] as f64).sum::<f64>() / frames.len() as f64;
            let var: f64 = frames
                .iter()
                .map(|f| {
                    let d = f.pixels[i][c] as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / frames.len() as f64;
            total += var.sqrt();
        }
    }
    if n == 0 {
        0.0
    } else {
        total / (n * 3) as f64
    }
}

#[derive(Clone, Debug)]
pub struct HistoryBench {
    pub psnr_fixed: f64,
    pub psnr_reactive: f64,
    pub ghost_fixed: f64,
    pub ghost_reactive: f64,
    pub fizzle_fixed: f64,
    pub fizzle_reactive: f64,
}

/// Moving-bar benchmark: a bright bar (near depth) translates across a
/// detailed background; a transparent stripe crosses the frame. Both
/// blenders see identical reconstructed frames; only history management
/// differs. Ghosting is measured where the bar was 6 frames ago.
pub fn run_history_benchmark() -> HistoryBench {
    let (w, h) = (128usize, 128usize);
    let frames = 28usize;
    let bar_w = 14isize;
    let bar_x = |f: usize| -> isize { 8 + (f as isize) * 3 };
    let scene = |f: usize| -> (Image, Vec<f32>, Vec<f32>) {
        let mut img = Image::new(w, h);
        let mut depth = vec![1.0f32; w * h];
        let mut transp = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let u = x as f32 / w as f32;
                let v = y as f32 / h as f32;
                let detail = 0.35 + 0.25 * ((u * 60.0).sin() * (v * 45.0).cos());
                let mut px = [detail, 0.3 + 0.3 * v, 0.45];
                if (x as isize) >= bar_x(f) && (x as isize) < bar_x(f) + bar_w && y > 24 && y < 104
                {
                    px = [0.95, 0.9, 0.85];
                    depth[y * w + x] = 0.3;
                }
                if (60..68).contains(&x) {
                    // Transparent particle stripe: colour flickers per frame.
                    let flicker = if (x + y + f) % 2 == 0 { 0.9 } else { 0.2 };
                    px = [flicker, flicker * 0.8, 0.3];
                    transp[y * w + x] = 1.0;
                }
                img.set(x, y, px);
            }
        }
        (img, depth, transp)
    };
    let run = |mode: HistoryMode| -> (Vec<Image>, Image) {
        let mut blender = HistoryBlender::new(mode);
        let mut outs = Vec::new();
        let mut prev_depth: Option<Vec<f32>> = None;
        let mut last_gt = Image::new(w, h);
        for f in 0..frames {
            let (gt, depth, transp) = scene(f);
            last_gt = gt.clone();
            let jitter = halton_jitter(f as u32);
            let low = render_low_res(&gt, w / 2, h / 2, jitter);
            let recon = lanczos_reconstruct(&low, w, h, jitter);
            let mask = prev_depth.as_ref().map(|pd| {
                reactive_mask(&ReactiveInputs {
                    depth: &depth,
                    prev_depth: pd,
                    motion_mag: &vec![3.0f32; w * h],
                    transparency: &transp,
                })
            });
            outs.push(blender.step(&recon, mask.as_deref()));
            prev_depth = Some(depth);
        }
        (outs, last_gt)
    };
    let (fixed, gt) = run(HistoryMode::Fixed);
    let (reactive, _) = run(HistoryMode::Reactive);
    // Vacated region: bar footprint 6 frames before the end, minus current.
    let mut vacated = vec![false; w * h];
    for y in 24..104 {
        for x in 0..w {
            let was = (x as isize) >= bar_x(frames - 7) && (x as isize) < bar_x(frames - 7) + bar_w;
            let now = (x as isize) >= bar_x(frames - 1) && (x as isize) < bar_x(frames - 1) + bar_w;
            vacated[y * w + x] = was && !now;
        }
    }
    // Static background left of the bar's start, away from the stripe.
    let mut static_mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..6 {
            static_mask[y * w + x] = true;
        }
    }
    HistoryBench {
        psnr_fixed: psnr(fixed.last().unwrap(), &gt),
        psnr_reactive: psnr(reactive.last().unwrap(), &gt),
        ghost_fixed: ghosting_metric(fixed.last().unwrap(), &gt, &vacated),
        ghost_reactive: ghosting_metric(reactive.last().unwrap(), &gt, &vacated),
        fizzle_fixed: fizzle_metric_masked(&fixed[frames - 8..], &static_mask),
        fizzle_reactive: fizzle_metric_masked(&reactive[frames - 8..], &static_mask),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reactive_mask_flags_disocclusion_motion_transparency() {
        let depth = [0.3f32, 1.0, 1.0, 1.0];
        let prev = [1.0f32, 1.0, 1.0, 1.0];
        let motion = [0.0f32, 0.0, 16.0, 0.0];
        let transp = [0.0f32, 0.0, 0.0, 1.0];
        let m = reactive_mask(&ReactiveInputs {
            depth: &depth,
            prev_depth: &prev,
            motion_mag: &motion,
            transparency: &transp,
        });
        assert!(m[0] > 0.9, "disoccluded {}", m[0]);
        assert_eq!(m[1], 0.0);
        assert!(m[2] > 0.8, "fast motion {}", m[2]);
        assert_eq!(m[3], 1.0);
    }

    #[test]
    fn variance_clip_bounds_history_to_neighbourhood() {
        let mut img = Image::new(5, 5);
        for p in img.pixels.iter_mut() {
            *p = [0.2, 0.2, 0.2];
        }
        let clipped = variance_clip(&img, 2, 2, [1.0, 0.0, 0.5], 1.0);
        assert!(
            clipped[0] < 0.21 && clipped[1] > 0.19 && clipped[2] < 0.21,
            "{clipped:?}"
        );
    }

    #[test]
    fn reactive_history_beats_fixed_on_ghosting() {
        let b = run_history_benchmark();
        eprintln!("bench: {b:?}");
        assert!(
            b.ghost_reactive < b.ghost_fixed * 0.6,
            "ghost {} vs {}",
            b.ghost_reactive,
            b.ghost_fixed
        );
        assert!(
            b.psnr_reactive >= b.psnr_fixed - 0.5,
            "psnr {} vs {}",
            b.psnr_reactive,
            b.psnr_fixed
        );
    }

    #[test]
    fn fizzle_zero_for_static_and_positive_for_flicker() {
        let a = Image::new(8, 8);
        assert_eq!(fizzle_metric(&[a.clone(), a.clone()]), 0.0);
        let mut b = Image::new(8, 8);
        for p in b.pixels.iter_mut() {
            *p = [1.0, 1.0, 1.0];
        }
        assert!(fizzle_metric(&[a, b]) > 0.4);
    }

    #[test]
    fn scene_cut_rejected_in_one_frame() {
        let mut blender = HistoryBlender::new(HistoryMode::Reactive);
        let mut bright = Image::new(16, 16);
        for p in bright.pixels.iter_mut() {
            *p = [1.0, 1.0, 1.0];
        }
        for _ in 0..10 {
            blender.step(&bright, None);
        }
        let dark = Image::new(16, 16);
        let out = blender.step(&dark, None);
        let mean: f32 = out.pixels.iter().map(|p| p[0]).sum::<f32>() / out.pixels.len() as f32;
        assert!(mean < 0.1, "scene-cut ghost mean {mean}");
    }
}
