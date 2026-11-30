//! DX12 dual-source alpha blend admission for precompiled pixel programs.
#![cfg(all(windows, feature = "hardware-tests"))]

use std::{
    path::PathBuf,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

#[path = "support/mod.rs"]
mod support;
use support::block;

const COMPLETE_OUTPUT: &str = r#"
struct Output {
    float4 first : SV_Target0;
    float4 second : SV_Target1;
};
Output ps_main() {
    Output output;
    output.first = float4(0.2, 0.4, 0.6, 0.8);
    output.second = float4(0.3, 0.5, 0.7, 0.25);
    return output;
}
"#;

const MISSING_SECOND_OUTPUT: &str = r#"
float4 ps_main() : SV_Target0 {
    return float4(0.2, 0.4, 0.6, 0.8);
}
"#;

const SECOND_OUTPUT_WITHOUT_ALPHA: &str = r#"
struct Output {
    float4 first : SV_Target0;
    float4 second : SV_Target1;
};
Output ps_main() {
    Output output;
    output.first = float4(0.2, 0.4, 0.6, 0.8);
    output.second.rgb = float3(0.3, 0.5, 0.7);
    return output;
}
"#;

const ADDITIONAL_COLOR_OUTPUT: &str = r#"
struct Output {
    float4 first : SV_Target0;
    float4 second : SV_Target1;
    float4 extra : SV_Target2;
};
Output ps_main() {
    Output output;
    output.first = float4(0.2, 0.4, 0.6, 0.8);
    output.second = float4(0.3, 0.5, 0.7, 0.25);
    output.extra = float4(0.1, 0.2, 0.3, 0.4);
    return output;
}
"#;

#[test]
fn secondary_alpha_accepts_complete_precompiled_output_for_both_factors() {
    let device = open_device();
    let vertex = vertex_shader(&device);
    let pixel = pixel_shader(&device, COMPLETE_OUTPUT, "complete");

    for factor in [BlendFactor::Src1Alpha, BlendFactor::OneMinusSrc1Alpha] {
        let desc = pipeline_desc(&device, &vertex, &pixel, one_target(factor));
        assert_eq!(device.raster_pipeline_support(&desc), Ok(()));
        block(device.raster_pipeline(desc)).unwrap();
    }
}

#[test]
fn secondary_alpha_rejects_incomplete_precompiled_outputs_in_support_and_creation() {
    let device = open_device();
    let vertex = vertex_shader(&device);
    let cases = [
        (
            "missing-second",
            MISSING_SECOND_OUTPUT,
            Error::Unsupported("DX12 dual-source blend requires written SV_Target0 and SV_Target1"),
        ),
        (
            "missing-alpha",
            SECOND_OUTPUT_WITHOUT_ALPHA,
            Error::Unsupported(
                "DX12 dual-source fragment outputs omit a component used by blending",
            ),
        ),
        (
            "additional-output",
            ADDITIONAL_COLOR_OUTPUT,
            Error::Unsupported("DX12 dual-source blend permits only color outputs 0 and 1"),
        ),
    ];

    for (name, source, expected) in cases {
        let pixel = pixel_shader(&device, source, name);
        for factor in [BlendFactor::Src1Alpha, BlendFactor::OneMinusSrc1Alpha] {
            assert_rejected(
                &device,
                pipeline_desc(&device, &vertex, &pixel, one_target(factor)),
                expected.clone(),
            );
        }
    }
}

#[test]
fn secondary_alpha_rejects_nonzero_target_slots_and_mrt_in_support_and_creation() {
    let device = open_device();
    let vertex = vertex_shader(&device);
    let pixel = pixel_shader(&device, COMPLETE_OUTPUT, "complete-layout");
    let expected = Error::Unsupported("DX12 dual source blend with multiple targets");

    for factor in [BlendFactor::Src1Alpha, BlendFactor::OneMinusSrc1Alpha] {
        let target = dual_source_target(factor);
        for targets in [
            vec![None, Some(target.clone())],
            vec![Some(target.clone()), None],
            vec![Some(target.clone()), Some(plain_target())],
        ] {
            assert_rejected(
                &device,
                pipeline_desc(&device, &vertex, &pixel, targets),
                expected.clone(),
            );
        }
    }
}

fn open_device() -> Device<Dx12> {
    block(Dx12Instance::new().unwrap().open_default()).unwrap()
}

fn vertex_shader(device: &Device<Dx12>) -> Shader<Dx12> {
    shader(
        device,
        Arc::from(
            include_bytes!("../../rhi/examples/assets/01_triangle/triangle_vs.dxil").as_slice(),
        ),
        "vs_main",
        ShaderStage::Vertex,
    )
}

fn pixel_shader(device: &Device<Dx12>, source: &str, name: &str) -> Shader<Dx12> {
    shader(
        device,
        compile_pixel_shader(source, name),
        "ps_main",
        ShaderStage::Fragment,
    )
}

fn shader(
    device: &Device<Dx12>,
    bytes: Arc<[u8]>,
    entry: &str,
    stage: ShaderStage,
) -> Shader<Dx12> {
    block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Dxil,
        bytes,
        entries: vec![ShaderEntryPoint {
            name: entry.into(),
            stage,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap()
}

fn compile_pixel_shader(source: &str, name: &str) -> Arc<[u8]> {
    let directory = temporary_directory(name);
    std::fs::create_dir_all(&directory).unwrap();
    let source_path = directory.join("shader.hlsl");
    let output_path = directory.join("shader.dxil");
    std::fs::write(&source_path, source).unwrap();
    let result = std::process::Command::new("dxc")
        .args([
            "-T",
            "ps_6_0",
            "-E",
            "ps_main",
            "-Od",
            "-Qstrip_debug",
            "-Qstrip_reflect",
            "-Fo",
        ])
        .arg(&output_path)
        .arg(&source_path)
        .output()
        .expect("hardware test requires dxc in PATH");
    assert!(
        result.status.success(),
        "dxc failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = std::fs::read(&output_path).unwrap();
    let _ = std::fs::remove_dir_all(&directory);
    Arc::from(bytes)
}

fn temporary_directory(name: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "fluxel-dual-source-admission-{}-{}-{nonce}",
        std::process::id(),
        name
    ))
}

fn pipeline_desc(
    device: &Device<Dx12>,
    vertex: &Shader<Dx12>,
    pixel: &Shader<Dx12>,
    color_targets: Vec<Option<ColorTargetState>>,
) -> RasterPipelineDesc<Dx12> {
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: vertex.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: pixel.clone(),
            entry: "ps_main".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![VertexBufferLayout {
            stride: 24,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32(3),
                },
                VertexAttribute {
                    location: 1,
                    offset: 12,
                    format: VertexFormat::Float32(3),
                },
            ],
        }],
        color_targets,
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }
}

fn one_target(factor: BlendFactor) -> Vec<Option<ColorTargetState>> {
    vec![Some(dual_source_target(factor))]
}

fn dual_source_target(factor: BlendFactor) -> ColorTargetState {
    ColorTargetState {
        format: TextureFormat::Rgba8Unorm,
        blend: Some(BlendState {
            color: BlendComponent {
                src_factor: factor,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::Zero,
                operation: BlendOperation::Add,
            },
        }),
        // The second alpha is consumed by RGB even with target alpha masked.
        write_mask: 7,
    }
}

fn plain_target() -> ColorTargetState {
    ColorTargetState {
        format: TextureFormat::Rgba8Unorm,
        blend: None,
        write_mask: 15,
    }
}

fn assert_rejected(device: &Device<Dx12>, desc: RasterPipelineDesc<Dx12>, expected: Error) {
    assert_eq!(device.raster_pipeline_support(&desc), Err(expected.clone()));
    assert_eq!(block(device.raster_pipeline(desc)).err(), Some(expected));
}
