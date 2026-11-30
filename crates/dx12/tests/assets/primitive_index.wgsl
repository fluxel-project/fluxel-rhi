@fragment
fn pixel(@builtin(primitive_index) primitive: u32) -> @location(0) vec4f {
    if primitive == 0u {
        return vec4f(1.0, 0.0, 0.0, 1.0);
    }
    if primitive == 1u {
        return vec4f(0.0, 1.0, 0.0, 1.0);
    }
    return vec4f(0.0, 0.0, 1.0, 1.0);
}
