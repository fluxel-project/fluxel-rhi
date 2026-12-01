//! Interface capability tests for entry-specific WGSL half-precision lowering.

use super::F16Interfaces;
use crate::backend::shader::numeric::{
    STORAGE_BUFFER16, STORAGE_INPUT_OUTPUT16, UNIFORM_AND_STORAGE_BUFFER16,
};

#[test]
fn f16_storage_capabilities_follow_each_entry_interface() {
    let module = naga::front::wgsl::parse_str(
        r#"
enable f16;
struct Halves { values: vec2<f16> }
@group(0) @binding(0) var<storage, read_write> output: array<Halves>;
@group(0) @binding(1) var<uniform> params: Halves;
@group(0) @binding(2) var<storage, read_write> ordinary: array<f32>;

@compute @workgroup_size(1)
fn local() { ordinary[0] = f32(f16(ordinary[1])); }

@compute @workgroup_size(1)
fn storage() { output[0] = Halves(vec2<f16>(1.0)); }

@compute @workgroup_size(1)
fn uniform_half() { ordinary[0] = f32(params.values.x); }

@compute @workgroup_size(1)
fn uniform_and_storage() { output[0] = params; }

@fragment
fn fragment_half(@location(0) value: vec4<f16>) -> @location(0) vec4f {
    return vec4f(value);
}
"#,
    )
    .unwrap();
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16,
    )
    .validate(&module)
    .unwrap();
    use naga::ShaderStage::{Compute, Fragment};
    for (stage, entry, expected) in [
        (Compute, "local", [false, false, false]),
        (Compute, "storage", [true, false, false]),
        (Compute, "uniform_half", [false, true, false]),
        (Compute, "uniform_and_storage", [true, true, false]),
        (Fragment, "fragment_half", [false, false, true]),
    ] {
        let interfaces = F16Interfaces::for_entry(&module, &info, stage, entry).unwrap();
        assert_eq!(
            [
                STORAGE_BUFFER16,
                UNIFORM_AND_STORAGE_BUFFER16,
                STORAGE_INPUT_OUTPUT16,
            ]
            .map(|capability| interfaces.needs_capability(capability)),
            expected,
            "{entry}",
        );
    }
}
