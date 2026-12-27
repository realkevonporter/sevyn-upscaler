# Weights & provenance — honest accounting

**There are no trained neural weights in this repo.** No GPU training has
been run, no dataset has been used, and no DLSS/XeSS/FSR4-class quality is
claimed. Anyone describing this increment as a "neural upscaler" is wrong;
it is the temporal-accumulation core plus a residual predictor stage.

## The one coefficient

`RESIDUAL_GAIN = 0.18` in `src/lib.rs` scales a Laplacian-based residual
prediction. Provenance: hand-derived, sanity-fitted against the procedural
benchmark scene in `examples/bench.rs` (gain swept 0.0–0.4; 0.18 was near
the PSNR optimum without visible ringing on that scene). It is one scalar,
not a network. Training data: none. Compute spent: zero GPU-hours.

## What the neural stages still require (from docs/SPEC.md)

- Stage 2 (learned residual on top of this temporal baseline): self-rendered
  training pairs from Sevyn Engine, ~100–500 GPU-hours for a prototype.
  No spending has been authorized or done.
- Stage 3 (full Sevyn neural model, open weights, per-game fine-tuning):
  2k–10k GPU-hours for XeSS-competitive quality, >10k for DLSS-4 parity.
- Training-data rule when that day comes: self-rendered + CC0 only, with
  provenance published. No academic-only datasets, no licensed weights.

## Better / trailing axes (this increment)

Better, measurably: runs anywhere (CPU reference today, WGSL mirror for any
WebGPU-class GPU including GTX 1660 Ti-class hardware the three originals
exclude), open source, no app-ID/driver gate, deterministic and testable,
temporal PSNR beats naive bilinear and bicubic on the published benchmark.

Trails: raw quality vs DLSS 4's transformer model (not close — this is a
classical temporal method), no GPU validation yet, no engine integration
yet, convergence takes several frames where DLSS is strong on frame one.
