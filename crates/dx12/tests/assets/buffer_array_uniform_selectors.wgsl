struct Value {
    padding: vec4u,
    payload: vec4u,
}

@group(0) @binding(0) var<uniform> parameters: binding_array<Value, 2>;
@group(0) @binding(2) var<storage, read> inputs: binding_array<Value, 2>;
@group(0) @binding(4) var<storage, read_write> output: array<vec4u, 16>;
@group(0) @binding(5) var<uniform> selector: vec4u;

fn selected_pair() -> vec2u {
    let i = selector.x;
    return vec2u(parameters[i].payload.x, inputs[i].payload.x);
}

@compute @workgroup_size(4)
fn main(
    @builtin(workgroup_id) group: vec3u,
    @builtin(local_invocation_index) thread: u32,
) {
    let row = 2u * (group.x * 4u + thread);
    output[row] = vec4u(
        parameters[0u].payload.x,
        inputs[0u].payload.x,
        parameters[group.x].payload.x,
        inputs[group.x].payload.x,
    );
    output[row + 1u] = vec4u(selected_pair(), 0u, 0u);
}
