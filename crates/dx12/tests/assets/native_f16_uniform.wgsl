enable f16;

struct Nested {
    pair: vec2<f16>,
    weight: f32,
}

struct Parameters {
    adjacent: vec2<f16>,
    transform: mat2x3<f16>,
    @align(16) @size(16) nested: Nested,
    tail: f16,
}

@group(0) @binding(0) var<uniform> parameters: Parameters;
@group(0) @binding(1) var<storage, read_write> output: array<u32, 6>;

@compute @workgroup_size(1)
fn main() {
    output[0] = pack2x16float(vec2<f32>(parameters.adjacent));
    output[1] = pack2x16float(vec2<f32>(parameters.transform[0].xy));
    output[2] = pack2x16float(vec2<f32>(f32(parameters.transform[0].z), f32(parameters.transform[1].z)));
    output[3] = pack2x16float(vec2<f32>(parameters.nested.pair));
    output[4] = bitcast<u32>(parameters.nested.weight);
    output[5] = pack2x16float(vec2<f32>(f32(parameters.tail), 0.0));
}

struct ArrayValue { value: vec2<f16>, }
@group(1) @binding(0) var<uniform> values: binding_array<ArrayValue, 2>;
@group(1) @binding(2) var<storage, read_write> array_output: array<u32, 2>;

@compute @workgroup_size(2)
fn array_main(@builtin(local_invocation_index) index: u32) {
    array_output[index] = pack2x16float(vec2<f32>(values[index].value));
}
