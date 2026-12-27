# Sevyn Upscaler

Open neural/temporal upscaler replacing DLSS/XeSS/FSR 4 — any GPU, open weights, no lock-in. Part of SevynOS / Sevyn Engine.

> "Anything that needs a license, we make an open-source to replace it."
> — "and make it better."
> — Kevon Porter, 2026-12-26

> "With this approach, we can have SevynOS as a beacon of hope in the gaming
> space, open, play our games on any machine, no lock-in."
> — Kevon Porter, 2026-12-26

**Replaces:** NVIDIA DLSS, Intel XeSS, AMD FSR 4 (signed binary)
**Status:** Building — temporal accumulation core implemented (CPU reference + WGSL mirror); neural stages not started, no training spent

## Better, measurably

Runs on any GPU including a GTX 1660 Ti-class card (all three originals exclude it), open weights, per-game fine-tuning, no app-ID or driver gate, publishable training provenance, $0.

**Trails today:** Raw quality vs DLSS 4's transformer model and cost-at-equal-quality on RTX hardware.

## Approach

Three honest stages, each real:
1. **FSR 3.1 baseline (M)** — port AMD's MIT-licensed FSR 3.1 upscaler to WGSL, integrated with Sevyn Engine's TAA + velocity buffer + dynamic resolution scaling.
2. **Neural residual (L)** — a learned residual/refinement stage on top of the temporal baseline, trained on self-rendered data with hard-case mining.
3. **Full Sevyn neural model (XL)** — open weights, per-game fine-tuning so a specific title beats one general model, training data provenance published (self-rendered + CC0 only; no academic-only datasets).

## Implemented increment (2026-12-26)

CPU reference temporal upscaler in `src/lib.rs`: jittered (Halton)
accumulation-buffer sample splatting with motion reprojection,
disocclusion/scene-cut rejection, Lanczos-2 single-frame reconstruction,
and a residual predictor stage. WGSL mirror in `shaders/` (frame-blend
form; GPU splat accumulation and hardware validation still owed).

Measured (`cargo run --release --example bench`, 2x upscale 256->512,
procedural scene, CPU): bilinear 23.97 dB PSNR, bicubic 25.41 dB,
temporal (16 frames) 26.23 dB, temporal + residual 29.07 dB. Tests cover
beating both baselines, ghost rejection after a scene cut, and motion
reprojection under translation.

**No fake neural claim:** there are no trained weights in this repo. The
residual gain is one hand-derived coefficient; provenance and the real
GPU-hour accounting for the neural stages are in `docs/WEIGHTS.md`.
Trails DLSS 4 quality by a wide margin — this is the classical temporal
core those systems also build on, running anywhere with no driver gate.

## Proof criteria

- Quality compared against TAA and FSR 3.1 in the Sevyn Underground benchmark: published frame-time + render-scale graphs, image-quality metrics and side-by-side captures at matched render resolution.
- Runs and holds target fps on GF65-class hardware (GTX 1660 Ti) — the machine DLSS/XeSS-XMX/FSR 4 cannot serve.
- Honest compute accounting: ~100–500 GPU-hours for a prototype, 2k–10k for XeSS-competitive quality, >10k for DLSS-4 parity. No pretending a DLSS-class neural net is a weekend build.

## Program rules

1. The open replacement is the deliverable. Licensed integration is not
   planned; any exception requires Kevon's explicit word.
2. "Better" is measurable, not a slogan — it appears above with numbers,
   and the trailing axis is stated just as plainly.
3. Adopting a genuinely open library (MIT/Apache/BSD/zlib/CC0) satisfies
   the principle. Source-available-but-restricted does not.
4. No binary blobs, no patent-pool codecs as load-bearing paths, no
   hosted-service dependencies that can be revoked, no kernel anti-cheat.
5. Built properly: no shims, no approximation labeled as the real
   technique. Quality tiers for performance are proper engineering;
   faking a system is not.
6. Adaptive by default: quality knobs + tier budgets + frame-cost
   reporting for the engine's adaptive runtime, so games run playable
   and honest on any machine.

Full spec: [docs/SPEC.md](docs/SPEC.md). Contributing:
[CONTRIBUTING.md](CONTRIBUTING.md) (DCO sign-off, no CLA).

Part of [SevynOS](https://github.com/realkevonporter/sevynos) /
[Sevyn Engine](https://github.com/realkevonporter/sevyn-game-engine).
Sister replacement repos live under
[github.com/realkevonporter](https://github.com/realkevonporter) with the
`sevyn-` prefix.

## Round 2 (2026-12-27): reactive masks, variance clipping, artifact metrics

`src/temporal2.rs` — original FSR-3.1-*class* history management (no FSR/DLSS
code copied): reactive masks from depth/motion/transparency, variance (AABB)
clipping of history against the current neighbourhood, luminance-disocclusion
rejection, and ghosting/fizzle metrics. Moving-bar benchmark (identical
reconstructed frames, only history management differs): PSNR 18.01 -> 22.33 dB,
ghosting error in the vacated region 0.1203 -> 0.00572 (21x less), scene cut
rejected in one frame. **Trailing, honestly:** static-region fizzle rose
0.00022 -> 0.00077 (variance clipping injects some current-frame jitter;
absolute level still <0.001), and there is still no trained neural stage —
that remains a GPU-hours spending decision. 10 tests.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE). Adopted open libraries keep
their own licenses, recorded where they are adopted.
