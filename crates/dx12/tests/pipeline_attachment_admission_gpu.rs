//! Compare attachment qualification with raster and mesh PSO admission.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const MRT_HLSL: &[u8] = br#"
struct Vertex { float4 position : SV_Position; };
Vertex raster_vs(uint index : SV_VertexID) {
    float2 points[3] = { float2(-1, -1), float2(3, -1), float2(-1, 3) };
    Vertex result; result.position = float4(points[index], 0.5, 1); return result;
}
struct Outputs { float4 first : SV_Target0; float4 third : SV_Target2; };
Outputs mrt_fs() {
    Outputs result;
    result.first = float4(1, 0, 0, 1);
    result.third = float4(0, 1, 0, 1);
    return result;
}
"#;

struct Fixture {
    layout: PipelineLayout<Dx12>,
    raster_vertex: PipelineStage<Dx12>,
    raster_fragment: PipelineStage<Dx12>,
    mesh_fragment: PipelineStage<Dx12>,
    mesh: Option<PipelineStage<Dx12>>,
}

#[test]
fn attachment_query_matches_raster_and_mesh_pso_admission() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let fixture = Fixture::new(&device);
    let targets = targets(TextureFormat::Rgba8Unorm, TextureFormat::Rgba16Float, None);
    let depth = Some(depth());

    let second_color_counts = exact_attachment_counts(&device, TextureFormat::Rgba16Float);
    let depth_counts = exact_attachment_counts(&device, TextureFormat::Depth24PlusStencil8);
    let admitted = exact_attachment_counts(&device, TextureFormat::Rgba8Unorm)
        .into_iter()
        .filter(|count| second_color_counts.contains(count) && depth_counts.contains(count))
        .collect::<Vec<_>>();
    assert!(
        admitted.contains(&1),
        "RGBA8 MRT plus D24S8 must admit a single-sample pipeline"
    );
    println!(
        "attachment exact counts: {admitted:?}; mesh: {}",
        fixture.mesh.is_some()
    );
    for count in admitted {
        assert_equivalent(
            &device,
            &fixture,
            &targets,
            depth,
            multisample(count),
            Ok(()),
        );
    }
}

#[test]
fn attachment_rejections_match_raster_and_mesh_pso_admission() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let fixture = Fixture::new(&device);

    if let Some(format) = first_multisample_format_rejecting_32x(&device) {
        let rejected_targets = targets(format, TextureFormat::Rgba8Unorm, None);
        assert_equivalent(
            &device,
            &fixture,
            &rejected_targets,
            None,
            multisample(32),
            Err(Error::Unsupported("DX12 color attachment sample count")),
        );
        println!("{format:?} rejects 32x through the exact color sample-count check");
    } else {
        eprintln!("SKIP: no selected multisample format rejects 32x on this adapter");
    }

    let blend = BlendState {
        color: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::One,
            operation: BlendOperation::Add,
        },
        alpha: BlendComponent {
            src_factor: BlendFactor::One,
            dst_factor: BlendFactor::Zero,
            operation: BlendOperation::Add,
        },
    };
    let unsupported_blend = targets(
        TextureFormat::Rgba8Unorm,
        TextureFormat::Rgba8Uint,
        Some(blend),
    );
    assert_equivalent(
        &device,
        &fixture,
        &unsupported_blend,
        Some(depth()),
        multisample(1),
        Err(Error::Unsupported("DX12 color target format or blending")),
    );

    let mut oversized_mask = multisample(1);
    oversized_mask.mask = u64::from(u32::MAX) + 1;
    assert_equivalent(
        &device,
        &fixture,
        &targets(TextureFormat::Rgba8Unorm, TextureFormat::Rgba16Float, None),
        Some(depth()),
        oversized_mask,
        Err(Error::InvalidRange),
    );

    let mut single_sample_atoc = multisample(1);
    single_sample_atoc.alpha_to_coverage_enabled = true;
    assert_equivalent(
        &device,
        &fixture,
        &targets(TextureFormat::Rgba8Unorm, TextureFormat::Rgba16Float, None),
        Some(depth()),
        single_sample_atoc,
        Err(Error::InvalidState),
    );
    println!(
        "attachment refusals checked: slot 2 integer blend, oversized mask, 1x alpha-to-coverage"
    );
}

impl Fixture {
    fn new(device: &Device<Dx12>) -> Self {
        let shader = block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Hlsl(60),
            bytes: Arc::from(MRT_HLSL),
            entries: vec![
                entry("raster_vs", ShaderStage::Vertex),
                entry("mrt_fs", ShaderStage::Fragment),
            ],
            required_features: vec![],
        }))
        .unwrap();
        let layout = device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[],
                push_constants: &[],
            })
            .unwrap();
        let fragment_dxil = compiled_mrt_fragment();
        let mesh_fragment_shader = block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(fragment_dxil),
            entries: vec![entry("mrt_fs", ShaderStage::Fragment)],
            required_features: vec![],
        }))
        .unwrap();
        let mesh = device.mesh().map(|_| {
            let shader = block(device.shader(ShaderDesc {
                label: None,
                format: ShaderFormat::Dxil,
                bytes: Arc::from(include_bytes!("assets/mesh/mesh.dxil").as_slice()),
                entries: vec![entry("main", ShaderStage::Mesh)],
                required_features: vec![],
            }))
            .unwrap();
            stage(shader, "main")
        });
        Self {
            layout,
            raster_vertex: stage(shader.clone(), "raster_vs"),
            raster_fragment: stage(shader, "mrt_fs"),
            mesh_fragment: stage(mesh_fragment_shader, "mrt_fs"),
            mesh,
        }
    }
}

fn assert_equivalent(
    device: &Device<Dx12>,
    fixture: &Fixture,
    color_targets: &[Option<ColorTargetState>],
    depth_stencil: Option<DepthStencilState>,
    samples: MultisampleState,
    expected: Result<()>,
) {
    assert_eq!(
        device.pipeline_attachment_support(color_targets, depth_stencil, samples),
        expected.clone(),
        "attachment query"
    );
    let raster = raster_desc(fixture, color_targets.to_vec(), depth_stencil, samples);
    assert_eq!(
        device.raster_pipeline_support(&raster),
        expected,
        "raster support"
    );
    assert_eq!(
        block(device.raster_pipeline(raster)).map(|_| ()),
        expected,
        "raster creation"
    );
    let Some(mesh_stage) = &fixture.mesh else {
        eprintln!("SKIP: mesh shader tier unavailable");
        return;
    };
    let mesh = mesh_desc(
        fixture,
        mesh_stage.clone(),
        color_targets.to_vec(),
        depth_stencil,
        samples,
    );
    let domain = device.mesh().unwrap();
    assert_eq!(domain.pipeline_support(&mesh), expected, "mesh support");
    assert_eq!(
        block(domain.create_pipeline(mesh)).map(|_| ()),
        expected,
        "mesh creation"
    );
}

fn exact_attachment_counts(device: &Device<Dx12>, format: TextureFormat) -> Vec<u32> {
    match device.texture_support(&texture(format, 1)) {
        Support::Supported(facts) => facts.sample_counts,
        Support::Unsupported(reason) => panic!("{format:?} render attachment probe: {reason}"),
    }
}

fn compiled_mrt_fragment() -> Vec<u8> {
    static DXIL: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    DXIL.get_or_init(compile_mrt_fragment).clone()
}

fn compile_mrt_fragment() -> Vec<u8> {
    static NEXT_TEMP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "fluxel-pipeline-attachment-admission-{}-{}",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    ));
    std::fs::create_dir_all(&root).unwrap();
    let source = root.join("mrt.hlsl");
    let output = root.join("mrt.dxil");
    std::fs::write(&source, MRT_HLSL).unwrap();
    let result = std::process::Command::new("dxc")
        .args(["-T", "ps_6_0", "-E", "mrt_fs", "-Fo"])
        .arg(&output)
        .arg(&source)
        .output()
        .expect("hardware test requires dxc in PATH");
    assert!(
        result.status.success(),
        "dxc: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let bytes = std::fs::read(&output).unwrap();
    std::fs::remove_file(&source).unwrap();
    std::fs::remove_file(&output).unwrap();
    std::fs::remove_dir(&root).unwrap();
    bytes
}

fn first_multisample_format_rejecting_32x(device: &Device<Dx12>) -> Option<TextureFormat> {
    [
        TextureFormat::Rgba32Float,
        TextureFormat::Rgba32Uint,
        TextureFormat::Rgba16Float,
        TextureFormat::Rgba8Uint,
        TextureFormat::Rgba8Unorm,
    ]
    .into_iter()
    .find(|&format| {
        matches!(
            device.texture_support(&texture(format, 1)),
            Support::Supported(facts)
                if facts.sample_counts.iter().any(|&count| count > 1)
                    && !facts.sample_counts.contains(&32)
        )
    })
}

fn texture(format: TextureFormat, samples: u32) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format,
        mip_levels: 1,
        samples,
        usage: TextureUsage::RENDER_ATTACHMENT,
        view_formats: vec![],
    }
}

fn raster_desc(
    fixture: &Fixture,
    color_targets: Vec<Option<ColorTargetState>>,
    depth_stencil: Option<DepthStencilState>,
    multisample: MultisampleState,
) -> RasterPipelineDesc<Dx12> {
    RasterPipelineDesc {
        label: None,
        layout: fixture.layout.clone(),
        vertex: fixture.raster_vertex.clone(),
        fragment: Some(fixture.raster_fragment.clone()),
        vertex_buffers: vec![],
        color_targets,
        primitive: primitive(),
        depth_stencil,
        multisample,
        multiview: None,
        cache: None,
    }
}

fn mesh_desc(
    fixture: &Fixture,
    mesh: PipelineStage<Dx12>,
    targets: Vec<Option<ColorTargetState>>,
    depth_stencil: Option<DepthStencilState>,
    multisample: MultisampleState,
) -> MeshPipelineDesc<Dx12> {
    MeshPipelineDesc {
        layout: fixture.layout.clone(),
        task: None,
        mesh,
        fragment: Some(fixture.mesh_fragment.clone()),
        primitive: primitive(),
        targets,
        depth_stencil,
        multisample,
        cache: None,
    }
}

fn stage(module: Shader<Dx12>, entry_name: &str) -> PipelineStage<Dx12> {
    PipelineStage {
        module,
        entry: entry_name.into(),
        constants: vec![],
    }
}

fn entry(name: &str, stage: ShaderStage) -> ShaderEntryPoint {
    ShaderEntryPoint {
        name: name.into(),
        stage,
        workgroup_size: None,
    }
}

fn targets(
    first: TextureFormat,
    third: TextureFormat,
    third_blend: Option<BlendState>,
) -> Vec<Option<ColorTargetState>> {
    vec![
        Some(ColorTargetState {
            format: first,
            blend: None,
            write_mask: 15,
        }),
        None,
        Some(ColorTargetState {
            format: third,
            blend: third_blend,
            write_mask: 15,
        }),
    ]
}

fn depth() -> DepthStencilState {
    let face = StencilFaceState {
        compare: CompareFunction::Always,
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
    };
    DepthStencilState {
        format: TextureFormat::Depth24PlusStencil8,
        depth_write_enabled: true,
        depth_compare: CompareFunction::Less,
        stencil_front: face,
        stencil_back: face,
        stencil_read_mask: 255,
        stencil_write_mask: 255,
        depth_bias_constant: 0,
        depth_bias_slope_scale: 0.0,
        depth_bias_clamp: 0.0,
    }
}

fn primitive() -> PrimitiveState {
    PrimitiveState {
        topology: PrimitiveTopology::TriangleList,
        strip_index_format: None,
        front_face: FrontFace::Ccw,
        cull_mode: CullMode::None,
        unclipped_depth: false,
        polygon_mode: PolygonMode::Fill,
        conservative: false,
    }
}

fn multisample(count: u32) -> MultisampleState {
    MultisampleState {
        count,
        mask: u64::from(u32::MAX),
        alpha_to_coverage_enabled: false,
    }
}
