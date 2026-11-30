enable dual_source_blending;

struct Sources {
    @location(0) @blend_src(0) first: vec4f,
    @location(0) @blend_src(1) second: vec4f,
}

@fragment fn pixel() -> Sources {
    return Sources(vec4f(1, 0, 0.5, 0.5), vec4f(0.75, 0.125, 0.875, 0.25));
}
