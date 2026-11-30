//! Contrast ordinary raster descriptor admission with the creation-only shader checks.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

fn device() -> Device<Dx12> {
    block(Dx12Instance::new().unwrap().open_default()).unwrap()
}

fn stage(
    device: &Device<Dx12>,
    stage: ShaderStage,
    name: &str,
    format: ShaderFormat,
    bytes: &'static [u8],
) -> PipelineStage<Dx12> {
    let module = block(device.shader(ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: name.into(),
            stage,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    PipelineStage {
        module,
        entry: name.into(),
        constants: vec![],
    }
}

fn descriptor(device: &Device<Dx12>) -> RasterPipelineDesc<Dx12> {
    RasterPipelineDesc {
        label: None,
        layout: device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[],
                push_constants: &[],
            })
            .unwrap(),
        vertex: stage(
            device,
            ShaderStage::Vertex,
            "vs_main",
            ShaderFormat::Dxil,
            include_bytes!("assets/vertex_formats.vs.dxil"),
        ),
        fragment: Some(stage(
            device,
            ShaderStage::Fragment,
            "ps_main",
            ShaderFormat::Dxil,
            include_bytes!("assets/vertex_formats.ps.dxil"),
        )),
        vertex_buffers: vec![VertexBufferLayout {
            stride: 12,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float16(2),
                },
                VertexAttribute {
                    location: 1,
                    offset: 4,
                    format: VertexFormat::Unorm8(4),
                },
                VertexAttribute {
                    location: 2,
                    offset: 8,
                    format: VertexFormat::Uint8(2),
                },
            ],
        }],
        color_targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        })],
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
            mask: u32::MAX.into(),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }
}

fn check(device: &Device<Dx12>, desc: RasterPipelineDesc<Dx12>, expected: Result<()>, label: &str) {
    assert_eq!(
        device.raster_pipeline_support(&desc),
        expected,
        "{label}: support"
    );
    assert_eq!(
        block(device.raster_pipeline(desc)).map(drop),
        expected,
        "{label}: creation"
    );
}

#[test]
fn ordinary_raster_admission_agrees_on_state_provenance_and_entries() {
    let device = device();
    let valid = descriptor(&device);
    check(
        &device,
        valid.clone(),
        Ok(()),
        "same-device linked pipeline",
    );

    let foreign = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let foreign_desc = descriptor(&foreign);
    let mut candidate = valid.clone();
    candidate.layout = foreign_desc.layout;
    check(
        &device,
        candidate,
        Err(Error::WrongDevice),
        "foreign layout",
    );
    let mut candidate = valid.clone();
    candidate.vertex = foreign_desc.vertex;
    check(
        &device,
        candidate,
        Err(Error::WrongDevice),
        "foreign vertex shader",
    );
    let mut candidate = valid.clone();
    candidate.fragment = foreign_desc.fragment;
    check(
        &device,
        candidate,
        Err(Error::WrongDevice),
        "foreign fragment shader",
    );
    let mut candidate = valid.clone();
    candidate.cache = Some(foreign.create_pipeline_cache(None).unwrap());
    check(&device, candidate, Err(Error::WrongDevice), "foreign cache");

    let mut strip = valid.clone();
    strip.primitive.strip_index_format = Some(IndexFormat::Uint16);
    check(
        &device,
        strip.clone(),
        Err(Error::InvalidState),
        "restart on a list",
    );
    strip.primitive.topology = PrimitiveTopology::TriangleStrip;
    check(&device, strip, Ok(()), "restart on a strip");

    let caps = device.capabilities();
    if caps.multiview {
        let mut maximum = valid.clone();
        maximum.multiview = Some(caps.limits.max_multiview_views);
        check(&device, maximum, Ok(()), "maximum view count");
    }
    for views in [0, caps.limits.max_multiview_views + 1] {
        let mut candidate = valid.clone();
        candidate.multiview = Some(views);
        let error = if caps.multiview {
            Error::InvalidRange
        } else {
            Error::Unsupported("multiview")
        };
        check(&device, candidate, Err(error), "invalid view count");
    }

    let mut candidate = valid.clone();
    candidate.vertex_buffers[0].attributes[1].format = VertexFormat::Float64(4);
    let error = device
        .vertex_format_support(VertexFormat::Float64(4))
        .unwrap_err();
    check(&device, candidate, Err(error), "unsupported vertex format");

    for offset in [u64::from(u32::MAX), u64::from(u32::MAX) + 1] {
        let mut candidate = valid.clone();
        candidate.vertex_buffers[0].attributes[1].offset = offset;
        check(
            &device,
            candidate,
            Err(Error::InvalidRange),
            "unrepresentable vertex offset",
        );
    }

    let mut candidate = valid.clone();
    candidate.vertex.entry = "missing".into();
    check(
        &device,
        candidate,
        Err(Error::Shader(
            "DXIL has no requested Vertex entry missing".into(),
        )),
        "missing entry",
    );
    let mut candidate = valid.clone();
    candidate.vertex = candidate.fragment.as_ref().unwrap().clone();
    check(
        &device,
        candidate,
        Err(Error::Shader(
            "DXIL has no requested Vertex entry ps_main".into(),
        )),
        "wrong-stage entry",
    );

    let mut candidate = valid.clone();
    candidate
        .vertex
        .constants
        .push(("constant".into(), SpecializationValue::U32(1)));
    check(
        &device,
        candidate,
        Err(Error::Unsupported("DX12 DXIL specialization")),
        "DXIL specialization",
    );

    if caps.binding_arrays {
        let entry = |binding, count| BindGroupLayoutEntry {
            binding,
            count,
            visibility: vec![ShaderStage::Fragment],
            ty: BindingType::SampledTexture {
                sample: TextureSampleType::Float,
                dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            partially_bound: false,
            nonuniform_indexing: false,
        };
        for (binding, expected) in [
            (2, Ok(())),
            (
                1,
                Err(Error::Unsupported("DX12 DXIL descriptor register overlap")),
            ),
        ] {
            let group = device
                .create_bind_group_layout(&BindGroupLayoutDesc {
                    label: None,
                    entries: vec![
                        entry(0, BindingCount::Fixed(2)),
                        entry(binding, BindingCount::One),
                    ],
                })
                .unwrap();
            let mut candidate = valid.clone();
            candidate.layout = device
                .create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[&group],
                    push_constants: &[],
                })
                .unwrap();
            check(
                &device,
                candidate,
                expected,
                &format!("native SRV binding {binding} after two-slot range"),
            );
        }
    } else {
        eprintln!("SKIP: descriptor arrays unavailable for native register overlap");
    }
    println!(
        "ordinary raster descriptor comparisons passed; multiview: {}; descriptor arrays: {}",
        caps.multiview, caps.binding_arrays
    );
}

#[test]
fn raster_creation_validates_wgsl_override_values_after_admission() {
    let device = device();
    let mut candidate = descriptor(&device);
    let mut fragment = stage(
        &device,
        ShaderStage::Fragment,
        "fs",
        ShaderFormat::Wgsl,
        br#"
override red: f32 = 1.0;
@fragment fn fs() -> @location(0) vec4f { return vec4f(red, 0.0, 0.0, 1.0); }
"#,
    );
    fragment
        .constants
        .push(("red".into(), SpecializationValue::F32(0.5)));
    candidate.fragment = Some(fragment.clone());
    check(&device, candidate.clone(), Ok(()), "valid WGSL override");
    fragment.constants[0].1 = SpecializationValue::U32(1);
    candidate.fragment = Some(fragment);
    assert_eq!(device.raster_pipeline_support(&candidate), Ok(()));
    assert_eq!(
        block(device.raster_pipeline(candidate)).err(),
        Some(Error::Shader("override red type mismatch".into()))
    );
}

#[test]
fn raster_creation_checks_native_shader_linkage() {
    const CHILD: &str = "FLUXEL_DX12_RASTER_LINKAGE_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let device = device();
        let mut mismatched = descriptor(&device);
        // This vertex stage outputs COLOR0. The existing fragment stage
        // consumes LOCATION0, which the descriptor query does not link.
        mismatched.vertex = stage(
            &device,
            ShaderStage::Vertex,
            "main",
            ShaderFormat::Dxil,
            include_bytes!("assets/multi_count/vert.dxil"),
        );
        mismatched.vertex_buffers.clear();
        assert_eq!(device.raster_pipeline_support(&mismatched), Ok(()));
        let error = block(device.raster_pipeline(mismatched)).err();
        assert!(
            matches!(&error, Some(Error::Backend(message)) if message.starts_with("Direct3D 12:")),
            "native linkage must fail at PSO creation: {error:?}"
        );
        return;
    }

    // Isolate the deliberately mismatched PSO and distinguish its expected
    // native linkage diagnostic from any unrelated validation error.
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "raster_creation_checks_native_shader_linkage",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "linkage child failed:\n{stdout}\n{stderr}"
    );
    let errors: Vec<_> = stdout
        .lines()
        .chain(stderr.lines())
        .filter(|line| {
            line.contains("D3D12_MESSAGE_SEVERITY(0)") || line.contains("D3D12_MESSAGE_SEVERITY(1)")
        })
        .collect();
    if std::env::var_os("FLUXEL_DX12_DEBUG").is_some() {
        assert_eq!(errors.len(), 1, "linkage child diagnostics: {errors:?}");
        let id = windows::Win32::Graphics::Direct3D12::D3D12_MESSAGE_ID_CREATEGRAPHICSPIPELINESTATE_SHADER_LINKAGE_SEMANTICNAME_NOT_FOUND.0;
        assert!(
            errors[0].contains(&format!("D3D12_MESSAGE_ID({id})")),
            "{}",
            errors[0]
        );
        println!(
            "native linkage PSO refusal verified by expected diagnostic {id}: {}",
            errors[0].split_once("]: ").unwrap().1
        );
    } else {
        assert!(
            errors.is_empty(),
            "unexpected linkage child diagnostics: {errors:?}"
        );
    }
}
