//! WGSL pipeline admission for stage-visible bindings on DX12.
//!
//! These fixtures open a real device and create native PSOs, but deliberately
//! do not submit work. The shader compiler must inspect the selected WGSL entry
//! on every creation, including when a populated native pipeline cache is used.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const COMPUTE: &[u8] = br#"
struct Value { value: u32, }
@group(0) @binding(0) var scalar_texture: texture_2d<f32>;
@group(0) @binding(1) var scalar_sampler: sampler;
@group(0) @binding(2) var<storage, read_write> scalar_storage: array<u32>;
@group(0) @binding(3) var texture_array: binding_array<texture_2d<f32>, 2>;
@group(0) @binding(4) var sampler_array: binding_array<sampler, 2>;
@group(0) @binding(5) var<storage, read_write> storage_array: binding_array<Value, 2>;

@compute @workgroup_size(1)
fn main() {
    let scalar = textureSampleLevel(scalar_texture, scalar_sampler, vec2f(0.5), 0.0).x;
    let sampled_array = textureSampleLevel(texture_array[1], sampler_array[1], vec2f(0.5), 0.0).x;
    storage_array[1].value = u32(scalar + sampled_array);
    scalar_storage[0] = storage_array[1].value;
}
"#;

const RASTER: &[u8] = br#"
@group(0) @binding(0) var<uniform> vertex_value: vec4f;
@group(0) @binding(1) var<uniform> fragment_value: vec4f;

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    let position = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(position[vertex], vertex_value.x, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4f {
    return fragment_value;
}
"#;

#[test]
fn compute_wgsl_visibility_checks_scalar_and_array_bindings_with_cached_pso() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().binding_arrays {
        eprintln!("SKIP: binding arrays unavailable");
        return;
    }
    let module = shader(
        &device,
        COMPUTE,
        vec![entry("main", ShaderStage::Compute, Some([1, 1, 1]))],
    );
    let cache = device.create_pipeline_cache(None).unwrap();
    let empty = device.serialize_pipeline_cache(&cache).unwrap();
    let visible = compute_layout(&device, None);
    create_compute(&device, visible, module.clone(), Some(cache.clone())).unwrap();
    let populated = device.serialize_pipeline_cache(&cache).unwrap();
    assert!(populated.len() > empty.len());

    for binding in 0..6 {
        let hidden = compute_layout(&device, Some(binding));
        let result = create_compute(&device, hidden, module.clone(), Some(cache.clone()));
        let Err(error) = result else {
            panic!("selected compute entry accepted hidden binding {binding}");
        };
        if binding == 5 {
            // WGSL buffer arrays have a stricter compute-only layout gate.
            assert!(matches!(
                error,
                Error::Unsupported(
                    "DX12 WGSL buffer array requires matching fixed fully-bound compute layout"
                )
            ));
        } else {
            assert!(matches!(error, Error::Shader(message) if message ==
                format!("WGSL binding 0:{binding} is not visible to Compute")));
        }
    }

    // An entry-only resource can remain fragment-only while the selected
    // compute entry uses an unrelated visible storage binding.
    let inactive_group = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                layout_entry(
                    0,
                    vec![ShaderStage::Compute],
                    BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 4,
                        access: StorageAccess::ReadWrite,
                    },
                    BindingCount::One,
                ),
                layout_entry(
                    1,
                    vec![ShaderStage::Fragment],
                    BindingType::UniformBuffer {
                        dynamic_offset: false,
                        min_size: 16,
                    },
                    BindingCount::One,
                ),
            ],
        })
        .unwrap();
    let inactive = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&inactive_group],
            push_constants: &[],
        })
        .unwrap();
    let inactive_module = shader(
        &device,
        br#"
@group(0) @binding(0) var<storage, read_write> output: array<u32>;
@group(0) @binding(1) var<uniform> fragment_only: vec4u;
@compute @workgroup_size(1) fn main() { output[0] = 7u; }
"#,
        vec![entry("main", ShaderStage::Compute, Some([1, 1, 1]))],
    );
    create_compute(&device, inactive, inactive_module, Some(cache)).unwrap();
}

#[test]
fn raster_wgsl_visibility_uses_the_selected_vertex_and_fragment_entries() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let module = shader(
        &device,
        RASTER,
        vec![
            entry("vs_main", ShaderStage::Vertex, None),
            entry("fs_main", ShaderStage::Fragment, None),
        ],
    );
    let cache = device.create_pipeline_cache(None).unwrap();
    let empty = device.serialize_pipeline_cache(&cache).unwrap();
    let visible = raster_layout(&device, false, false);
    create_raster(&device, visible, module.clone(), Some(cache.clone())).unwrap();
    let populated = device.serialize_pipeline_cache(&cache).unwrap();
    assert!(populated.len() > empty.len());

    for (hide_vertex, hide_fragment, expected) in [
        (true, false, "WGSL binding 0:0 is not visible to Vertex"),
        (false, true, "WGSL binding 0:1 is not visible to Fragment"),
    ] {
        let result = create_raster(
            &device,
            raster_layout(&device, hide_vertex, hide_fragment),
            module.clone(),
            Some(cache.clone()),
        );
        assert!(
            matches!(result, Err(Error::Shader(message)) if message == expected),
            "selected raster entry must reject hidden binding"
        );
    }
}

fn entry(name: &str, stage: ShaderStage, workgroup_size: Option<[u32; 3]>) -> ShaderEntryPoint {
    ShaderEntryPoint {
        name: name.into(),
        stage,
        workgroup_size,
    }
}

fn shader(
    device: &Device<Dx12>,
    bytes: &'static [u8],
    entries: Vec<ShaderEntryPoint>,
) -> Shader<Dx12> {
    block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(bytes),
        entries,
        required_features: vec![],
    }))
    .unwrap()
}

fn layout_entry(
    binding: u32,
    visibility: Vec<ShaderStage>,
    ty: BindingType,
    count: BindingCount,
) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count,
        partially_bound: false,
        nonuniform_indexing: false,
    }
}

fn compute_layout(device: &Device<Dx12>, hidden: Option<u32>) -> PipelineLayout<Dx12> {
    let visible = |binding| {
        if hidden == Some(binding) {
            vec![ShaderStage::Fragment]
        } else {
            vec![ShaderStage::Compute]
        }
    };
    let sampled = |binding, count| {
        layout_entry(
            binding,
            visible(binding),
            BindingType::SampledTexture {
                sample: TextureSampleType::Float,
                dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            count,
        )
    };
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                sampled(0, BindingCount::One),
                layout_entry(
                    1,
                    visible(1),
                    BindingType::Sampler {
                        filtering: true,
                        comparison: false,
                    },
                    BindingCount::One,
                ),
                layout_entry(
                    2,
                    visible(2),
                    BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 4,
                        access: StorageAccess::ReadWrite,
                    },
                    BindingCount::One,
                ),
                sampled(3, BindingCount::Fixed(2)),
                layout_entry(
                    4,
                    visible(4),
                    BindingType::Sampler {
                        filtering: true,
                        comparison: false,
                    },
                    BindingCount::Fixed(2),
                ),
                layout_entry(
                    5,
                    visible(5),
                    BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 4,
                        access: StorageAccess::ReadWrite,
                    },
                    BindingCount::Fixed(2),
                ),
            ],
        })
        .unwrap();
    device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap()
}

fn create_compute(
    device: &Device<Dx12>,
    layout: PipelineLayout<Dx12>,
    shader: Shader<Dx12>,
    cache: Option<PipelineCache<Dx12>>,
) -> Result<ComputePipeline<Dx12>> {
    block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                cache,
                required_subgroup_size: None,
            }),
    )
}

fn raster_layout(
    device: &Device<Dx12>,
    hide_vertex: bool,
    hide_fragment: bool,
) -> PipelineLayout<Dx12> {
    let visibility = |hidden, stage| {
        if hidden {
            vec![if stage == ShaderStage::Vertex {
                ShaderStage::Fragment
            } else {
                ShaderStage::Vertex
            }]
        } else {
            vec![stage]
        }
    };
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                layout_entry(
                    0,
                    visibility(hide_vertex, ShaderStage::Vertex),
                    BindingType::UniformBuffer {
                        dynamic_offset: false,
                        min_size: 16,
                    },
                    BindingCount::One,
                ),
                layout_entry(
                    1,
                    visibility(hide_fragment, ShaderStage::Fragment),
                    BindingType::UniformBuffer {
                        dynamic_offset: false,
                        min_size: 16,
                    },
                    BindingCount::One,
                ),
            ],
        })
        .unwrap();
    device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap()
}

fn create_raster(
    device: &Device<Dx12>,
    layout: PipelineLayout<Dx12>,
    shader: Shader<Dx12>,
    cache: Option<PipelineCache<Dx12>>,
) -> Result<RasterPipeline<Dx12>> {
    block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: shader.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader,
            entry: "fs_main".into(),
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
    }))
}
