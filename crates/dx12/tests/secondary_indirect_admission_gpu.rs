//! DX12 bundle indirect admission through the public secondary encoder.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn secondary_indirect_rejects_invalid_buffers_records_and_index_state() {
    let instance = Dx12Instance::new().unwrap();
    let device = block(instance.open_default()).unwrap();
    let foreign = block(instance.open_default()).unwrap();
    let secondary = device.secondary().unwrap();
    assert!(secondary.supports_indirect_draw());
    assert!(secondary.supports_multi_draw());
    let signature = signature();
    let pipeline = strip_pipeline(
        &device,
        ShaderFormat::Dxil,
        include_bytes!("assets/multi_count/vert.dxil"),
    );
    let begin = || {
        let mut encoder = secondary.begin(&signature).unwrap();
        encoder.set_pipeline(&pipeline).unwrap();
        encoder
    };
    let foreign_args = buffer(&foreign, BufferUsage::INDIRECT);
    let args = buffer(&device, BufferUsage::INDIRECT);
    let copy_only = buffer(&device, BufferUsage::COPY_DST);
    let index = buffer(&device, BufferUsage::INDEX);

    for (buffer, offset, count, stride, expected) in [
        (&foreign_args, 0, 1, 16, Error::WrongDevice),
        (&copy_only, 0, 1, 16, Error::InvalidRange),
        (&args, 2, 1, 16, Error::InvalidRange),
        (&args, 0, 1, 12, Error::InvalidRange),
        (&args, 0, 1, 18, Error::InvalidRange),
        (&args, 20, 2, 24, Error::InvalidRange),
        (&args, u64::MAX - 3, 1, 16, Error::InvalidRange),
    ] {
        let actual = begin().multi_draw(buffer, offset, count, stride, false);
        assert_eq!(actual.unwrap_err(), expected);
    }

    assert!(matches!(
        begin().draw_indirect(&args, 0, true),
        Err(Error::InvalidState)
    ));
    let mut mismatched = begin();
    mismatched
        .set_index_buffer(&index, 0..64, IndexFormat::Uint32)
        .unwrap();
    assert!(matches!(
        mismatched.draw_indirect(&args, 0, true),
        Err(Error::InvalidState)
    ));

    let mut valid = begin();
    // A zero count can use an empty span and does not require an index buffer.
    valid.multi_draw(&args, 64, 0, 0, true).unwrap();
    valid
        .set_index_buffer(&index, 0..64, IndexFormat::Uint16)
        .unwrap();
    valid.draw_indirect(&args, 44, true).unwrap();
    secondary.finish(valid).unwrap();
}

#[test]
fn secondary_indirect_checks_the_opened_devices_wgsl_index_route() {
    const VERTEX: &[u8] = br#"
struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
}
@vertex fn main(@builtin(vertex_index) id: u32) -> VertexOut {
    let x = f32(id & 1u) - 0.5;
    let y = f32((id >> 1u) & 1u) - 0.5;
    return VertexOut(vec4f(x, y, 0., 1.), vec4f(1., 0., 0., 1.));
}
@fragment fn fragment(@location(0) color: vec4f) -> @location(0) vec4f { return color; }
"#;
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapters = instance.enumerate().unwrap();
    assert!(!adapters.is_empty());
    let mut adjusted = false;
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();
        let pipeline = strip_pipeline(&device, ShaderFormat::Wgsl, VERTEX);
        let route = device
            .multi_draw_count_route(&pipeline, 1)
            .unwrap()
            .unwrap();
        let args = buffer(&device, BufferUsage::INDIRECT);
        let secondary = device.secondary().unwrap();
        let mut bundle = secondary.begin(&signature()).unwrap();
        bundle.set_pipeline(&pipeline).unwrap();
        let result = bundle.draw_indirect(&args, 0, false);
        if route.preprocess == IndirectCountPreprocess::None {
            result.unwrap();
            secondary.finish(bundle).unwrap();
        } else {
            adjusted = true;
            assert!(matches!(
                result,
                Err(Error::Unsupported(
                    "secondary indirect vertex index adjustment"
                ))
            ));
        }
        println!("{} WGSL index route: {:?}", adapter.name, route.preprocess);
    }
    if !adjusted {
        println!("Legacy WGSL lowering unavailable on enumerated devices");
    }
}

fn signature() -> SecondaryRasterDesc {
    SecondaryRasterDesc {
        color_formats: vec![Some(TextureFormat::Rgba8Unorm)],
        depth_stencil_format: None,
        samples: 1,
        multiview_mask: None,
    }
}

fn buffer(device: &Device<Dx12>, usage: BufferUsage) -> Buffer<Dx12> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size: 64,
            usage,
            memory: MemoryClass::Device,
        })
        .unwrap()
}

fn strip_pipeline(
    device: &Device<Dx12>,
    vertex_format: ShaderFormat,
    vertex_bytes: &'static [u8],
) -> RasterPipeline<Dx12> {
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let stage = |bytes: &'static [u8], name: &str, stage, format| {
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
    };
    let fragment = if vertex_format == ShaderFormat::Wgsl {
        stage(
            vertex_bytes,
            "fragment",
            ShaderStage::Fragment,
            vertex_format,
        )
    } else {
        stage(
            include_bytes!("assets/multi_count/pixel.dxil"),
            "main",
            ShaderStage::Fragment,
            ShaderFormat::Dxil,
        )
    };
    block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: stage(vertex_bytes, "main", ShaderStage::Vertex, vertex_format),
        fragment: Some(fragment),
        vertex_buffers: vec![],
        color_targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        })],
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleStrip,
            strip_index_format: Some(IndexFormat::Uint16),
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
    }))
    .unwrap()
}
