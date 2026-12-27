//! Benchmark: temporal accumulation vs naive bilinear vs bicubic at 2x,
//! on the procedural test scene. Run: cargo run --release --example bench
use sevyn_upscaler::*;
use std::time::Instant;

fn main() {
    let gt = test_scene(512, 512);
    let (lw, lh) = (256, 256);
    let lr0 = render_low_res(&gt, lw, lh, (0.0, 0.0));

    let t = Instant::now();
    let naive = bilinear_upscale(&lr0, 512, 512);
    let naive_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let bicubic = bicubic_upscale(&lr0, 512, 512);
    let bicubic_ms = t.elapsed().as_secs_f64() * 1e3;

    let mut up = TemporalUpscaler::new(512, 512);
    let mut last = None;
    let t = Instant::now();
    for f in 0..16 {
        let j = halton_jitter(f);
        let lr = render_low_res(&gt, lw, lh, j);
        last = Some(up.accumulate(&lr, j, None));
    }
    let temporal_ms_per_frame = t.elapsed().as_secs_f64() * 1e3 / 16.0;
    let temporal = last.unwrap();
    let refined = residual_predict(&temporal);

    println!("2x upscale, 256x256 -> 512x512, procedural scene, CPU reference");
    println!(
        "  bilinear (naive)     PSNR {:6.2} dB   {:6.2} ms/frame",
        psnr(&naive, &gt),
        naive_ms
    );
    println!(
        "  bicubic              PSNR {:6.2} dB   {:6.2} ms/frame",
        psnr(&bicubic, &gt),
        bicubic_ms
    );
    println!(
        "  temporal (16 frames) PSNR {:6.2} dB   {:6.2} ms/frame",
        psnr(&temporal, &gt),
        temporal_ms_per_frame
    );
    println!("  temporal + residual  PSNR {:6.2} dB", psnr(&refined, &gt));
    println!("Note: CPU reference numbers. GPU/WGSL path not yet measured;");
    println!("no DLSS-class quality is claimed. See docs/WEIGHTS.md.");
}
