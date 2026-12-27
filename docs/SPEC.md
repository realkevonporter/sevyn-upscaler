# Sevyn Upscaler — Specification

**Replaces:** NVIDIA DLSS, Intel XeSS, AMD FSR 4 (signed binary)
**Status:** Planned — FSR 3.1 (MIT) baseline first, then Sevyn neural model
**Size:** M → L → XL
**Sequence:** With/after Sevyn Engine TAA + dynamic resolution (adaptive runtime).

## Principle

> "Anything that needs a license, we make an open-source to replace it."
> — "and make it better." — Kevon Porter, 2026-12-26

The open replacement is the deliverable, never the licensed integration.
"Better" means measurably better on named axes in the proof criteria,
with the trailing axis stated honestly and a plan to close it.

## Better axis

Runs on any GPU including a GTX 1660 Ti-class card (all three originals exclude it), open weights, per-game fine-tuning, no app-ID or driver gate, publishable training provenance, $0.

## Trailing axis

Raw quality vs DLSS 4's transformer model and cost-at-equal-quality on RTX hardware.

## Approach

Three honest stages, each real:
1. **FSR 3.1 baseline (M)** — port AMD's MIT-licensed FSR 3.1 upscaler to WGSL, integrated with Sevyn Engine's TAA + velocity buffer + dynamic resolution scaling.
2. **Neural residual (L)** — a learned residual/refinement stage on top of the temporal baseline, trained on self-rendered data with hard-case mining.
3. **Full Sevyn neural model (XL)** — open weights, per-game fine-tuning so a specific title beats one general model, training data provenance published (self-rendered + CC0 only; no academic-only datasets).

## Proof criteria

- Quality compared against TAA and FSR 3.1 in the Sevyn Underground benchmark: published frame-time + render-scale graphs, image-quality metrics and side-by-side captures at matched render resolution.
- Runs and holds target fps on GF65-class hardware (GTX 1660 Ti) — the machine DLSS/XeSS-XMX/FSR 4 cannot serve.
- Honest compute accounting: ~100–500 GPU-hours for a prototype, 2k–10k for XeSS-competitive quality, >10k for DLSS-4 parity. No pretending a DLSS-class neural net is a weekend build.

## Refused shortcuts

- No licensed SDK, binary blob, or hosted service as a load-bearing path.
- No approximation labeled as the real technique; honest partials are
  labeled with their limits.
- No silent quality degradation: adaptive tiers are declared, measured,
  and published.
- No copied licensed code, assets, models, weights, or text. Original
  work and genuinely open libraries only, with provenance recorded.

## Relation to Sevyn Engine / SevynOS

This replacement serves the Sevyn Engine AAA roadmap (God of War /
GTA-class capability) and the adaptive-runtime commitment: same game
package, any machine, no lock-in, resolution and quality decided
automatically from measured device capability. A system is not done
until it exposes quality knobs to the adaptive layer and holds its tier
budgets on more than the reference machine.
