//! Sample-coverage acceptance cases layered on the shared 4x MSAA capture.

use super::*;

const RED: [u8; 4] = [255, 0, 0, 255];
const CLEAR: [u8; 4] = [0, 0, 0, 0];

const SOURCE: &[u8] = br#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let vertices = array<vec2<f32>, 3>(vec2(-1.0, 1.0), vec2(3.0, 1.0), vec2(-1.0, -3.0));
    return vec4(vertices[i], 0.5, 1.0);
}
@fragment fn fs_opaque() -> @location(0) vec4<f32> {
    return vec4(1.0, 0.0, 0.0, 1.0);
}

struct MaskedOutput {
    @location(0) color: vec4<f32>,
    @builtin(sample_mask) mask: u32,
}
@fragment fn fs_mask() -> MaskedOutput {
    return MaskedOutput(vec4(1.0, 0.0, 0.0, 1.0), 3u);
}
@fragment fn fs_transparent() -> @location(0) vec4<f32> {
    return vec4(1.0, 0.0, 0.0, 0.0);
}
@fragment fn fs_half() -> @location(0) vec4<f32> {
    return vec4(1.0, 0.0, 0.0, 0.5);
}
"#;

#[test]
fn fixed_function_and_shader_sample_masks_intersect() {
    let Some(samples) = capture([
        case("fixed-mask", "fs_opaque", 0b0101, false),
        case("shader-mask", "fs_mask", 0b1111, false),
        case("mask-intersection", "fs_mask", 0b0101, false),
    ]) else {
        return;
    };
    assert_eq!(samples[0], [RED, CLEAR, RED, CLEAR], "fixed sample mask");
    assert_eq!(samples[1], [RED, RED, CLEAR, CLEAR], "shader sample mask");
    assert_eq!(samples[2], [RED, CLEAR, CLEAR, CLEAR], "mask intersection");
}

#[test]
fn alpha_to_coverage_preserves_endpoints_and_has_partial_middle() {
    let all = FULL_COVERAGE.mask;
    let Some(samples) = capture([
        case("atoc-disabled-zero", "fs_transparent", all, false),
        case("atoc-zero", "fs_transparent", all, true),
        case("atoc-half", "fs_half", all, true),
        case("atoc-one", "fs_opaque", all, true),
        case("atoc-one-with-mask", "fs_opaque", 0b0101, true),
    ]) else {
        return;
    };
    assert_eq!(samples[0], [[255, 0, 0, 0]; 4]);
    assert_eq!(samples[1], [CLEAR; 4]);
    assert_eq!(samples[3], [RED; 4]);
    assert_eq!(samples[4], [RED, CLEAR, RED, CLEAR]);
    // The device chooses which samples are covered. The test observes
    // partial coverage and checks that the written samples retain alpha.
    let half_red = [255, 0, 0, 128];
    assert!(
        samples[2]
            .iter()
            .all(|&pixel| pixel == CLEAR || pixel == half_red)
    );
    let middle = samples[2]
        .iter()
        .filter(|&&pixel| pixel == half_red)
        .count();
    assert!(
        (1..4).contains(&middle),
        "alpha 0.5 must produce partial coverage, got {middle} samples"
    );
}

#[test]
fn invalid_multisample_coverage_states_are_rejected_before_pipeline_creation() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let overflow = case(
        "sample-mask-overflow",
        "fs_opaque",
        FULL_COVERAGE.mask + 1,
        false,
    );
    assert_rejected(&device, overflow, Error::InvalidRange);
    let mut single_sample_atoc = case("single-sample-atoc", "fs_opaque", FULL_COVERAGE.mask, true);
    single_sample_atoc.multisample.count = 1;
    assert_rejected(&device, single_sample_atoc, Error::InvalidState);
}

fn assert_rejected(device: &Device<Dx12>, case: Case, expected: Error) {
    let desc = pipeline_desc(device, &case);
    assert_eq!(device.raster_pipeline_support(&desc), Err(expected.clone()));
    assert_eq!(block(device.raster_pipeline(desc)).err(), Some(expected));
}

fn case(label: &'static str, fragment: &'static str, mask: u64, alpha_to_coverage: bool) -> Case {
    Case {
        label,
        format: ShaderFormat::Wgsl,
        source: SOURCE,
        vertex: "vs",
        fragment,
        multisample: MultisampleState {
            count: 4,
            mask,
            alpha_to_coverage_enabled: alpha_to_coverage,
        },
    }
}
