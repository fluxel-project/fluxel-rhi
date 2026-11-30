//! DX12 conservative coverage versus ordinary center-tested coverage.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "conservative_raster_gpu/coverage.rs"]
mod coverage;
#[path = "support/mod.rs"]
mod support;
use support::block;

const SOURCE: &[u8] = br#"
@vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let vertices = array<vec2<f32>, 3>(vec2(1.125, 1.125), vec2(3.25, 1.125), vec2(1.125, 3.25));
    let pixel = vertices[index];
    return vec4<f32>(pixel.x / 4.0 - 1.0, 1.0 - pixel.y / 4.0, 0.5, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

#[test]
fn conservative_raster_covers_a_pixel_missed_by_ordinary_raster() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let desc = pipeline_desc(&device);
    let supported = device.capabilities().conservative_raster.unwrap();
    println!("default adapter conservative rasterization: {supported}");
    if !supported {
        assert_rejected(&device, desc, "conservative rasterization");
        eprintln!("SKIP: hardware conservative coverage unavailable on the default adapter");
        return;
    }
    coverage::assert_coverage(&device, &desc);
}

#[test]
fn conservative_raster_requires_filled_triangle_topology() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if device.capabilities().conservative_raster != Some(true) {
        eprintln!("SKIP: filled-triangle restriction requires a supporting adapter");
        return;
    }
    let desc = pipeline_desc(&device);
    for (topology, polygon_mode) in [
        (PrimitiveTopology::PointList, PolygonMode::Fill),
        (PrimitiveTopology::LineList, PolygonMode::Fill),
        (PrimitiveTopology::LineStrip, PolygonMode::Fill),
        (PrimitiveTopology::TriangleList, PolygonMode::Line),
    ] {
        let mut invalid = desc.clone();
        invalid.primitive.topology = topology;
        invalid.primitive.polygon_mode = polygon_mode;
        assert_rejected(
            &device,
            invalid,
            "DX12 conservative rasterization requires filled triangles",
        );
    }
}

#[test]
fn conservative_raster_rejects_a_filled_triangle_when_capability_is_absent() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let mut adapters = instance.enumerate().unwrap();
    let software_enumerated = adapters.iter().any(|adapter| {
        instance
            .adapter_properties(adapter.id)
            .is_ok_and(|properties| properties.is_software == Some(true))
    });
    if !software_enumerated {
        adapters.extend(instance.request_adapter(AdapterPreference::Software).ok());
    }
    for adapter in adapters {
        let Ok(device) = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: Vec::new(),
        })) else {
            continue;
        };
        let supported = device.capabilities().conservative_raster.unwrap();
        println!("{}: conservative rasterization {supported}", adapter.name);
        if !supported {
            let desc = pipeline_desc(&device);
            let mut ordinary = desc.clone();
            ordinary.primitive.conservative = false;
            assert_eq!(device.raster_pipeline_support(&ordinary), Ok(()));
            assert_rejected(&device, desc, "conservative rasterization");
            return;
        }
    }
    eprintln!("SKIP: no available DX12 adapter reports conservative rasterization unavailable");
}

fn assert_rejected(device: &Device<Dx12>, desc: RasterPipelineDesc<Dx12>, reason: &'static str) {
    let expected = Error::Unsupported(reason);
    assert_eq!(device.raster_pipeline_support(&desc), Err(expected.clone()));
    assert_eq!(block(device.raster_pipeline(desc)).err(), Some(expected));
}

fn pipeline_desc(device: &Device<Dx12>) -> RasterPipelineDesc<Dx12> {
    let shader = block(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(SOURCE),
            entries: [("vs", ShaderStage::Vertex), ("fs", ShaderStage::Fragment)]
                .into_iter()
                .map(|(name, stage)| ShaderEntryPoint {
                    name: name.into(),
                    stage,
                    workgroup_size: None,
                })
                .collect(),
            required_features: vec![],
        }),
    )
    .unwrap();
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
            module: shader.clone(),
            entry: "vs".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader,
            entry: "fs".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![],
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
            conservative: true,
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
