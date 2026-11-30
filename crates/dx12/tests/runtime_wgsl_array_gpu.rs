//! Public Core execution of bounded WGSL runtime descriptor arrays on DX12.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 49_162,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(mut receipt) => receipt.checkpoints.remove(0).point,
        SubmitOutcome::Rejected { error, .. } => panic!("runtime-array submit rejected: {error:?}"),
        SubmitOutcome::PartiallyAccepted { error, .. } => {
            panic!("runtime-array submit partially accepted: {error:?}")
        }
        SubmitOutcome::Indeterminate { error, .. } => {
            panic!("runtime-array submit indeterminate: {error:?}")
        }
    }
}

fn texture(device: &Device<Dx12>) -> Texture<Dx12> {
    device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST | TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .unwrap()
}

fn sampled_view(device: &Device<Dx12>, texture: &Texture<Dx12>) -> TextureView<Dx12> {
    device
        .create_view(
            texture,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap()
}

#[test]
fn runtime_texture_sampler_arrays_select_nonzero_dynamic_element() {
    check_runtime_arrays(false);
}

#[test]
fn inferred_runtime_layout_rebuilds_bind_groups_and_executes() {
    check_runtime_arrays(true);
}

#[test]
fn inference_refuses_cross_stage_type_and_count_conflicts() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let stage = |source: &str, stage| PipelineStage {
        module: block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(source.as_bytes()),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap(),
        entry: "main".into(),
        constants: vec![],
    };
    let vertex = stage(
        "@group(0) @binding(0) var images: binding_array<texture_2d<f32>, 2>;
         @vertex fn main() -> @builtin(position) vec4f {
             return textureLoad(images[0], vec2i(0), 0);
         }",
        ShaderStage::Vertex,
    );
    for (sample, count, message) in [
        ("u32", 2, "conflicting inferred binding types"),
        ("f32", 3, "conflicting inferred binding counts"),
    ] {
        let fragment = stage(
            &format!(
                "@group(0) @binding(0) var images: binding_array<texture_2d<{sample}>, {count}>;
                 @fragment fn main() -> @location(0) vec4f {{
                     return vec4f(textureLoad(images[0], vec2i(0), 0));
                 }}"
            ),
            ShaderStage::Fragment,
        );
        let result = device.infer_pipeline_layout(
            &[
                (ShaderStage::Vertex, &vertex),
                (ShaderStage::Fragment, &fragment),
            ],
            &[],
            &[],
        );
        assert_eq!(result.err(), Some(Error::Shader(message.into())));
    }
}

fn check_runtime_arrays(inferred: bool) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().runtime_sized_binding_arrays
        || !device.capabilities().nonuniform_sampled_texture_indexing
        || !device.capabilities().nonuniform_sampler_indexing
    {
        eprintln!("SKIP: runtime sampled texture/sampler arrays unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let a = texture(&device);
    let b = texture(&device);
    let a_view = sampled_view(&device, &a);
    let b_view = sampled_view(&device, &b);
    let sampler = device
        .create_sampler(&SamplerDesc {
            label: None,
            address: [AddressMode::ClampToEdge; 3],
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mip_filter: FilterMode::Nearest,
            lod: 0.0..1.0,
            anisotropy: 1,
            compare: None,
            border: None,
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let shader = block(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(
                &br#"
@group(0) @binding(0) var images: binding_array<texture_2d<f32>>;
@group(1) @binding(0) var samplers: binding_array<sampler>;
@group(2) @binding(0) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(2) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let color = textureSampleLevel(images[id.x], samplers[id.x], vec2f(0.5), 0.0);
    if id.x == 1u { out[0] = u32(round(color.r * 255.0)); }
}
@compute @workgroup_size(2) fn load_only(@builtin(global_invocation_id) id: vec3<u32>) {
    let color = textureLoad(images[id.x], vec2i(0), 0);
    if id.x == 1u { out[0] = u32(round(color.r * 255.0)); }
}
"#[..],
            ),
            entries: ["main", "load_only"]
                .into_iter()
                .map(|name| ShaderEntryPoint {
                    name: name.into(),
                    stage: ShaderStage::Compute,
                    workgroup_size: Some([2, 1, 1]),
                })
                .collect(),
            required_features: vec![],
        }),
    )
    .unwrap();
    let stage = |entry: &str| PipelineStage {
        module: shader.clone(),
        entry: entry.into(),
        constants: vec![],
    };
    let main = stage("main");
    let pipeline_layout = if inferred {
        infer_runtime_layout(&device, &main, &stage("load_only"))
    } else {
        explicit_runtime_layout(&device)
    };
    let compute = device.compute().unwrap();
    let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pipeline_layout,
        compute: main,
        required_subgroup_size: None,
        cache: None,
    }))
    .unwrap()
    .clone();
    let inspected = pipeline.layout().unwrap();
    let image_layout = inspected.bind_group_layout(0).unwrap();
    let sampler_layout = inspected.bind_group_layout(1).unwrap();
    let output_layout = inspected.bind_group_layout(2).unwrap();
    assert!(inspected.bind_group_layout(3).is_none());
    if inferred {
        let bind_images = |views| {
            device.create_bind_group(&BindGroupDesc {
                label: None,
                layout: image_layout,
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Array(views),
                }],
            })
        };
        let view = || Some(BindingResource::TextureView(&a_view));
        assert!(matches!(
            bind_images(vec![view(), view(), view()]),
            Err(Error::InvalidRange)
        ));
        assert!(matches!(
            bind_images(vec![view(), None]),
            Err(Error::InvalidState)
        ));
    }
    let image_group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: image_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Array(vec![
                    Some(BindingResource::TextureView(&a_view)),
                    Some(BindingResource::TextureView(&b_view)),
                ]),
            }],
        })
        .unwrap();
    let sampler_group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: sampler_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Array(vec![
                    Some(BindingResource::Sampler(&sampler)),
                    Some(BindingResource::Sampler(&sampler)),
                ]),
            }],
        })
        .unwrap();
    let output_group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: output_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &output,
                    range: 0..4,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut encoder = device.encoder(lane).unwrap();
    for (texture, pixel) in [&a, &b].into_iter().zip([[2, 0, 0, 255], [79, 0, 0, 255]]) {
        encoder
            .write_texture(
                TextureRegion {
                    texture,
                    mip: 0,
                    origin: [0, 0, 0],
                    extent: [1, 1, 1],
                    aspect: TextureAspects::COLOR,
                },
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: 4,
                    rows_per_image: 1,
                },
                &pixel,
            )
            .unwrap();
        encoder
            .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition {
                    from: TextureUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: TextureUses {
                        stages: StageMask::COMPUTE,
                        accesses: AccessMask::SHADER_READ,
                    },
                },
                layout: Some((ImageLayout::Undefined, ImageLayout::ShaderReadOnly)),
                ownership: None,
            })])
            .unwrap();
    }
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..4,
            },
            usage: StateTransition {
                from: empty,
                to: write,
            },
            ownership: None,
        })])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    for (index, group) in [&image_group, &sampler_group, &output_group]
        .into_iter()
        .enumerate()
    {
        pass.set_bind_group(index as u32, group, &[]).unwrap();
    }
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..4,
            },
            usage: StateTransition {
                from: write,
                to: copy,
            },
            ownership: None,
        })])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 4).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..4).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    assert_eq!(
        unsafe { block(device.read_after(ticket, &point)).unwrap().bytes },
        79u32.to_le_bytes()
    );
    println!("runtime array inferred={inferred}: read back 79 from element 1");
}

fn explicit_runtime_layout(device: &Device<Dx12>) -> PipelineLayout<Dx12> {
    let runtime_array = |ty| BindGroupLayoutEntry {
        binding: 0,
        visibility: vec![ShaderStage::Compute],
        ty,
        count: BindingCount::RuntimeSized { max_count: 3 },
        partially_bound: true,
        nonuniform_indexing: true,
    };
    let image_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![runtime_array(BindingType::SampledTexture {
                sample: TextureSampleType::Float,
                dimension: TextureViewDimension::D2,
                multisampled: false,
            })],
        })
        .unwrap();
    let sampler_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![runtime_array(BindingType::Sampler {
                filtering: false,
                comparison: false,
            })],
        })
        .unwrap();
    let output_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 4,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&image_layout, &sampler_layout, &output_layout],
            push_constants: &[],
        })
        .unwrap()
}

fn infer_runtime_layout(
    device: &Device<Dx12>,
    main: &PipelineStage<Dx12>,
    load_only: &PipelineStage<Dx12>,
) -> PipelineLayout<Dx12> {
    let stages = [(ShaderStage::Compute, main)];
    let capacities = [
        RuntimeBindingCapacity {
            group: 0,
            binding: 0,
            max_count: 2,
        },
        RuntimeBindingCapacity {
            group: 1,
            binding: 0,
            max_count: 2,
        },
    ];
    assert!(matches!(
        device.infer_pipeline_layout(&stages, &capacities[..1], &[]),
        Err(Error::Unsupported(
            "runtime array layout inference requires a capacity"
        ))
    ));
    assert!(matches!(
        device.infer_pipeline_layout(&stages, &[capacities[0], capacities[0]], &[]),
        Err(Error::InvalidState)
    ));
    let load_stages = [(ShaderStage::Compute, load_only)];
    assert!(matches!(
        device.infer_pipeline_layout(&load_stages, &capacities, &[]),
        Err(Error::InvalidState)
    ));
    let load_layout = device
        .infer_pipeline_layout(&load_stages, &capacities[..1], &[])
        .unwrap();
    let texture_binding = |sample| BindingType::SampledTexture {
        sample,
        dimension: TextureViewDimension::D2,
        multisampled: false,
    };
    assert_eq!(
        load_layout.bind_group_layout(0).unwrap().entries()[0].ty,
        texture_binding(TextureSampleType::UnfilterableFloat)
    );
    assert!(
        load_layout
            .bind_group_layout(1)
            .unwrap()
            .entries()
            .is_empty()
    );
    let layout = device
        .infer_pipeline_layout(&stages, &capacities, &[])
        .unwrap();
    let [image] = layout.bind_group_layout(0).unwrap().entries() else {
        panic!("one image array expected")
    };
    let [sampler] = layout.bind_group_layout(1).unwrap().entries() else {
        panic!("one sampler array expected")
    };
    assert_eq!(image.ty, texture_binding(TextureSampleType::Float));
    assert_eq!(
        sampler.ty,
        BindingType::Sampler {
            filtering: true,
            comparison: false
        }
    );
    for binding in [image, sampler] {
        assert_eq!(binding.count, BindingCount::RuntimeSized { max_count: 2 });
        assert!(!binding.partially_bound);
        assert!(binding.nonuniform_indexing);
    }
    layout
}
