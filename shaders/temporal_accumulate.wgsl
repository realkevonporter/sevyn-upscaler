// Sevyn Upscaler — WGSL mirror of the CPU temporal accumulation in src/lib.rs.
// Status: NOT yet validated on GPU hardware or integrated with Sevyn
// Engine's renderer. Note: this shader is the frame-blend form (reproject +
// variance/AABB clip + blend). The tested CPU reference uses accumulation-
// buffer sample splatting, which measured better; the GPU form of that
// needs fp atomic accumulation (not core WGSL) or a gather formulation.
// Porting the splat accumulation to GPU is the next step — do not claim
// GPU performance or parity from this file.

struct Params {
    out_size: vec2<u32>,
    low_size: vec2<u32>,
    jitter: vec2<f32>,      // this frame, low-res pixels
    alpha: f32,             // weight of the new frame
    _pad: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var low_res: texture_2d<f32>;
@group(0) @binding(2) var history: texture_2d<f32>;
@group(0) @binding(3) var motion: texture_2d<f32>; // display px, .xy
@group(0) @binding(4) var output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var linear_sampler: sampler;

fn current_at(px: vec2<i32>) -> vec3<f32> {
    let scale = vec2<f32>(params.out_size) / vec2<f32>(params.low_size);
    let uv = ((vec2<f32>(px) + 0.5) / scale - 0.5 - params.jitter + 0.5)
        / vec2<f32>(params.low_size);
    return textureSampleLevel(low_res, linear_sampler, uv, 0.0).rgb;
}

@compute @workgroup_size(8, 8)
fn accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = vec2<i32>(gid.xy);
    if (any(gid.xy >= params.out_size)) { return; }

    let cur = current_at(px);

    // Reproject history by motion vector.
    let mv = textureLoad(motion, px, 0).xy;
    let hist_uv = (vec2<f32>(px) + 0.5 + mv) / vec2<f32>(params.out_size);
    var hist = textureSampleLevel(history, linear_sampler, hist_uv, 0.0).rgb;

    // AABB clipping against the current 3x3 neighbourhood (anti-ghosting).
    var lo = vec3<f32>(1e30);
    var hi = vec3<f32>(-1e30);
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let p = current_at(px + vec2<i32>(dx, dy));
            lo = min(lo, p);
            hi = max(hi, p);
        }
    }
    hist = clamp(hist, lo, hi);

    let out = mix(hist, cur, params.alpha);
    textureStore(output, px, vec4<f32>(out, 1.0));
}
