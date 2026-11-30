//! HLSL selected-entry binding visibility and explicit view layout admission.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const SOURCE: &[u8] = include_bytes!("assets/binding_visibility/stages.hlsl");

#[test]
fn selected_hlsl_entries_enforce_explicit_stage_visibility_with_cached_pso() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(60),
        bytes: Arc::from(SOURCE),
        entries: vec![
            ShaderEntryPoint {
                name: "cs_main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([1, 1, 1]),
            },
            ShaderEntryPoint {
                name: "vs_main".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            },
            ShaderEntryPoint {
                name: "fs_main".into(),
                stage: ShaderStage::Fragment,
                workgroup_size: None,
            },
        ],
        required_features: vec![],
    }))
    .unwrap();
    let cache = device.create_pipeline_cache(None).unwrap();
    let empty = device.serialize_pipeline_cache(&cache).unwrap();

    let visible = layout(&device, ShaderStage::Compute, ShaderStage::Vertex, false);
    let compute = compute_desc(&shader, visible.clone(), Some(cache.clone()));
    block(device.compute().unwrap().create_pipeline(compute)).unwrap();
    let vertex = raster_stage(shader.clone(), "vs_main");
    let fragment = raster_stage(shader.clone(), "fs_main");
    let raster = raster_desc(&vertex, &fragment, visible, Some(cache.clone()));
    let inferred = device.infer_pipeline_layout(
        &[(ShaderStage::Fragment, raster.fragment.as_ref().unwrap())],
        &[],
        &[],
    );
    assert!(matches!(
        inferred,
        Err(Error::Unsupported(
            "DXIL sampled resource requires an explicit sample type"
        ))
    ));
    block(device.raster_pipeline(raster)).unwrap();
    assert!(device.serialize_pipeline_cache(&cache).unwrap().len() > empty.len());

    let compute_hidden = layout(&device, ShaderStage::Vertex, ShaderStage::Vertex, false);
    let result = block(device.compute().unwrap().create_pipeline(compute_desc(
        &shader,
        compute_hidden,
        Some(cache.clone()),
    )));
    let Err(error) = result else {
        panic!("compute entry ignored restricted visibility")
    };
    assert!(
        matches!(error, Error::Shader(message) if message == "DX12 binding 0:0 is not visible to Compute")
    );

    reject_raster_visibility(&device, &vertex, &fragment, &cache);
}

#[test]
fn stripped_dxil_raster_entries_enforce_explicit_stage_visibility() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let stage = |entry: &str, stage, bytes: &'static [u8]| {
        let shader = block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: entry.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap();
        raster_stage(shader, entry)
    };
    let vertex = stage(
        "vs_main",
        ShaderStage::Vertex,
        include_bytes!("assets/binding_visibility/vertex.dxil"),
    );
    let fragment = stage(
        "fs_main",
        ShaderStage::Fragment,
        include_bytes!("assets/binding_visibility/fragment.dxil"),
    );
    let cache = device.create_pipeline_cache(None).unwrap();
    let empty = device.serialize_pipeline_cache(&cache).unwrap();
    let visible = layout(&device, ShaderStage::Compute, ShaderStage::Vertex, false);
    block(device.raster_pipeline(raster_desc(
        &vertex,
        &fragment,
        visible,
        Some(cache.clone()),
    )))
    .unwrap();
    assert!(device.serialize_pipeline_cache(&cache).unwrap().len() > empty.len());
    reject_raster_visibility(&device, &vertex, &fragment, &cache);

    let wrong_kind = stage(
        "vs_main",
        ShaderStage::Vertex,
        include_bytes!("assets/binding_visibility/fragment.dxil"),
    );
    let visible = layout(&device, ShaderStage::Compute, ShaderStage::Vertex, false);
    assert!(matches!(
        block(device.raster_pipeline(raster_desc(&wrong_kind, &fragment, visible, Some(cache)))),
        Err(Error::Shader(message)) if message == "DXIL program kind disagrees with the selected stage"
    ));
}

fn reject_raster_visibility(
    device: &Device<Dx12>,
    vertex: &PipelineStage<Dx12>,
    fragment: &PipelineStage<Dx12>,
    cache: &PipelineCache<Dx12>,
) {
    let vertex_hidden = layout(device, ShaderStage::Compute, ShaderStage::Fragment, false);
    let result = block(device.raster_pipeline(raster_desc(
        vertex,
        fragment,
        vertex_hidden,
        Some(cache.clone()),
    )));
    let Err(error) = result else {
        panic!("vertex entry ignored restricted visibility")
    };
    assert!(
        matches!(error, Error::Shader(message) if message == "DX12 binding 0:3 is not visible to Vertex")
    );

    // The native array overlaps two entries. Only its inclusive upper
    // register is hidden, so checking just the first register would pass.
    let fragment_hidden = layout(device, ShaderStage::Compute, ShaderStage::Vertex, true);
    let result = block(device.raster_pipeline(raster_desc(
        vertex,
        fragment,
        fragment_hidden,
        Some(cache.clone()),
    )));
    let Err(error) = result else {
        panic!("fragment entry ignored restricted visibility")
    };
    assert!(
        matches!(error, Error::Shader(message) if message == "DX12 binding 0:4 is not visible to Fragment")
    );
}

fn layout(
    device: &Device<Dx12>,
    output_visibility: ShaderStage,
    uniform_visibility: ShaderStage,
    hide_upper: bool,
) -> PipelineLayout<Dx12> {
    let sampled_texture = BindingType::SampledTexture {
        sample: TextureSampleType::Float,
        dimension: TextureViewDimension::D2,
        multisampled: false,
    };
    let mut entries = vec![
        BindGroupLayoutEntry {
            binding: 0,
            visibility: vec![output_visibility],
            ty: BindingType::StorageBuffer {
                dynamic_offset: false,
                min_size: 4,
                access: StorageAccess::ReadWrite,
            },
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        },
        BindGroupLayoutEntry {
            binding: 1,
            visibility: vec![ShaderStage::Fragment],
            ty: sampled_texture.clone(),
            count: if hide_upper {
                BindingCount::One
            } else {
                BindingCount::Fixed(2)
            },
            partially_bound: false,
            nonuniform_indexing: false,
        },
        BindGroupLayoutEntry {
            binding: 2,
            visibility: vec![ShaderStage::Fragment],
            ty: BindingType::Sampler {
                filtering: true,
                comparison: false,
            },
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        },
        BindGroupLayoutEntry {
            binding: 3,
            visibility: vec![uniform_visibility],
            ty: BindingType::UniformBuffer {
                dynamic_offset: false,
                min_size: 4,
            },
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        },
    ];
    if hide_upper {
        entries.push(BindGroupLayoutEntry {
            binding: 4,
            visibility: vec![ShaderStage::Vertex],
            ty: sampled_texture,
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        });
    }
    let group = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries,
        })
        .unwrap();
    let mut registers = vec![
        NativeBindingRegister {
            group: 0,
            binding: 0,
            register: 3,
        },
        NativeBindingRegister {
            group: 0,
            binding: 1,
            register: 5,
        },
        NativeBindingRegister {
            group: 0,
            binding: 2,
            register: 7,
        },
        NativeBindingRegister {
            group: 0,
            binding: 3,
            register: 9,
        },
    ];
    if hide_upper {
        registers.push(NativeBindingRegister {
            group: 0,
            binding: 4,
            register: 6,
        });
    }
    device
        .create_pipeline_layout_with_native_registers(
            &PipelineLayoutDesc {
                label: None,
                groups: &[&group],
                push_constants: &[],
            },
            &registers,
        )
        .unwrap()
}

fn compute_desc(
    shader: &Shader<Dx12>,
    layout: PipelineLayout<Dx12>,
    cache: Option<PipelineCache<Dx12>>,
) -> ComputePipelineDesc<Dx12> {
    ComputePipelineDesc {
        label: None,
        layout,
        compute: PipelineStage {
            module: shader.clone(),
            entry: "cs_main".into(),
            constants: vec![],
        },
        cache,
        required_subgroup_size: None,
    }
}

fn raster_stage(module: Shader<Dx12>, entry: &str) -> PipelineStage<Dx12> {
    PipelineStage {
        module,
        entry: entry.into(),
        constants: vec![],
    }
}

fn raster_desc(
    vertex: &PipelineStage<Dx12>,
    fragment: &PipelineStage<Dx12>,
    layout: PipelineLayout<Dx12>,
    cache: Option<PipelineCache<Dx12>>,
) -> RasterPipelineDesc<Dx12> {
    RasterPipelineDesc {
        label: None,
        layout,
        vertex: vertex.clone(),
        fragment: Some(fragment.clone()),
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
            conservative: false,
        },
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache,
    }
}
