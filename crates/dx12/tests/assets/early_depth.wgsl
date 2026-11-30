@group(0) @binding(0) var<storage, read_write> writes: array<u32>;

@fragment
@early_depth_test(force)
fn fragment_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let x = u32(position.x);
    writes[u32(position.y) * 8u + x] = 1u;
    if x < 6u {
        discard;
    }
    return vec4f(1.0, 0.0, 0.0, 1.0);
}
