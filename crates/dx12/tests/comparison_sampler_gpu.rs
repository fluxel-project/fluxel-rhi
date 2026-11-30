//! Real GPU readback for scalar depth comparison samplers.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[path = "comparison_sampler_gpu/partial_array.rs"]
mod partial_array;

fn sampler(compare: Option<CompareFunction>, filter: FilterMode, anisotropy: u16) -> SamplerDesc {
    sampler_filters(compare, filter, filter, filter, anisotropy)
}

fn sampler_filters(
    compare: Option<CompareFunction>,
    min_filter: FilterMode,
    mag_filter: FilterMode,
    mip_filter: FilterMode,
    anisotropy: u16,
) -> SamplerDesc {
    SamplerDesc {
        label: None,
        address: [AddressMode::ClampToEdge; 3],
        mag_filter,
        min_filter,
        mip_filter,
        lod: 0.0..1.0,
        anisotropy,
        compare,
        border: None,
    }
}

fn sampler_layout(
    count: BindingCount,
    partially_bound: bool,
    filtering: bool,
    comparison: bool,
) -> BindGroupLayoutDesc {
    BindGroupLayoutDesc {
        label: None,
        entries: vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: vec![ShaderStage::Compute],
            ty: BindingType::Sampler {
                filtering,
                comparison,
            },
            count,
            partially_bound,
            nonuniform_indexing: false,
        }],
    }
}

fn sampler_array_group<'a>(
    device: &'a Device<Dx12>,
    layout: &'a BindGroupLayout<Dx12>,
    samplers: &[Option<&'a Sampler<Dx12>>],
) -> Result<()> {
    let entries = [BindGroupEntry {
        binding: 0,
        resource: BindingResource::Array(
            samplers
                .iter()
                .map(|sampler| sampler.map(BindingResource::Sampler))
                .collect(),
        ),
    }];
    device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &entries,
        })
        .map(|_| ())
}

fn sampler_group(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    sampler: &Sampler<Dx12>,
) -> Result<()> {
    let entries = [BindGroupEntry {
        binding: 0,
        resource: BindingResource::Sampler(sampler),
    }];
    device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &entries,
        })
        .map(|_| ())
}

fn layout(comparison: bool) -> BindGroupLayoutDesc {
    BindGroupLayoutDesc {
        label: None,
        entries: vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::SampledTexture {
                    sample: TextureSampleType::Depth,
                    dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::Sampler {
                    filtering: false,
                    comparison,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 8,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            },
        ],
    }
}

fn comparison_array_layout() -> BindGroupLayoutDesc {
    let mut desc = layout(true);
    desc.entries[1].count = BindingCount::Fixed(2);
    desc.entries[1].partially_bound = true;
    desc
}

#[test]
fn comparison_sampler_reads_passing_and_failing_references() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Depth32Float,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &texture,
            &TextureViewDesc {
                format: TextureFormat::Depth32Float,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::DEPTH,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let comparison_sampler = device
        .create_sampler(&sampler(
            Some(CompareFunction::Less),
            FilterMode::Nearest,
            1,
        ))
        .unwrap();
    let regular_sampler = device
        .create_sampler(&sampler(None, FilterMode::Nearest, 1))
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 8,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 8,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let bind_layout = device.create_bind_group_layout(&layout(true)).unwrap();
    let entries = [
        BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(&view),
        },
        BindGroupEntry {
            binding: 1,
            resource: BindingResource::Sampler(&comparison_sampler),
        },
        BindGroupEntry {
            binding: 2,
            resource: BindingResource::StorageBufferView {
                buffer: &output,
                range: 0..8,
                view: StorageBufferView::Raw,
            },
        },
    ];
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &bind_layout,
            entries: &entries,
        })
        .unwrap();

    // Native sampler modes are immutable facts. Reject both mismatch directions
    // before descriptor copying or any driver call.
    let bad_comparison_entries = [
        BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(&view),
        },
        BindGroupEntry {
            binding: 1,
            resource: BindingResource::Sampler(&regular_sampler),
        },
        BindGroupEntry {
            binding: 2,
            resource: BindingResource::StorageBufferView {
                buffer: &output,
                range: 0..8,
                view: StorageBufferView::Raw,
            },
        },
    ];
    assert!(
        device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &bind_layout,
                entries: &bad_comparison_entries
            })
            .is_err()
    );
    let regular_layout = device.create_bind_group_layout(&layout(false)).unwrap();
    let bad_regular_entries = [
        BindGroupEntry {
            binding: 0,
            resource: BindingResource::TextureView(&view),
        },
        BindGroupEntry {
            binding: 1,
            resource: BindingResource::Sampler(&comparison_sampler),
        },
        BindGroupEntry {
            binding: 2,
            resource: BindingResource::StorageBufferView {
                buffer: &output,
                range: 0..8,
                view: StorageBufferView::Raw,
            },
        },
    ];
    assert!(
        device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &regular_layout,
                entries: &bad_regular_entries
            })
            .is_err()
    );

    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&bind_layout],
            push_constants: &[],
        })
        .unwrap();
    let source = b"@group(0) @binding(0) var depth_texture: texture_depth_2d; @group(0) @binding(1) var depth_sampler: sampler_comparison; @group(0) @binding(2) var<storage, read_write> output: array<u32>; @compute @workgroup_size(1) fn main() { output[0] = u32(textureSampleCompareLevel(depth_texture, depth_sampler, vec2<f32>(0.5), 0.25)); output[1] = u32(textureSampleCompareLevel(depth_texture, depth_sampler, vec2<f32>(0.5), 0.75)); }";
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(&source[..]),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: pipeline_layout,
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                required_subgroup_size: None,
                cache: None,
            }),
    )
    .unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::DEPTH,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: TextureUses {
                    stages: StageMask::FRAGMENT,
                    accesses: AccessMask::DEPTH_WRITE,
                },
            },
            layout: Some((ImageLayout::Undefined, ImageLayout::DepthStencilAttachment)),
            ownership: None,
        })])
        .unwrap();
    encoder
        .clear_texture(&texture, 0..1, 0..1, TextureClearValue::Depth(0.5))
        .unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &texture,
                    aspects: TextureAspects::DEPTH,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition {
                    from: TextureUses {
                        stages: StageMask::FRAGMENT,
                        accesses: AccessMask::DEPTH_WRITE,
                    },
                    to: TextureUses {
                        stages: StageMask::COMPUTE,
                        accesses: AccessMask::SHADER_READ,
                    },
                },
                layout: Some((
                    ImageLayout::DepthStencilAttachment,
                    ImageLayout::ShaderReadOnly,
                )),
                ownership: None,
            }),
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &output,
                    range: 0..8,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::EMPTY,
                        accesses: AccessMask::EMPTY,
                    },
                    to: BufferUses {
                        stages: StageMask::COMPUTE,
                        accesses: AccessMask::SHADER_WRITE,
                    },
                },
                ownership: None,
            }),
        ])
        .unwrap();
    {
        let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..8,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::COMPUTE,
                    accesses: AccessMask::SHADER_WRITE,
                },
                to: BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 8).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..8).unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 99610,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let point = match outcome {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("comparison sampler submission rejected"),
    };
    block(device.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let values: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(
        values,
        [1, 0],
        "reference 0.25 must pass and 0.75 must fail against depth 0.5"
    );
}

#[test]
fn sampler_modes_filters_and_descriptor_arrays_match_the_declared_layout() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let point = device
        .create_sampler(&sampler(None, FilterMode::Nearest, 1))
        .unwrap();
    let linear = device
        .create_sampler(&sampler(None, FilterMode::Linear, 1))
        .unwrap();
    let min_linear = device
        .create_sampler(&sampler_filters(
            None,
            FilterMode::Linear,
            FilterMode::Nearest,
            FilterMode::Nearest,
            1,
        ))
        .unwrap();
    let mag_linear = device
        .create_sampler(&sampler_filters(
            None,
            FilterMode::Nearest,
            FilterMode::Linear,
            FilterMode::Nearest,
            1,
        ))
        .unwrap();
    let mip_linear = device
        .create_sampler(&sampler_filters(
            None,
            FilterMode::Nearest,
            FilterMode::Nearest,
            FilterMode::Linear,
            1,
        ))
        .unwrap();
    let anisotropic = device
        .create_sampler(&sampler(None, FilterMode::Linear, 4))
        .unwrap();
    let comparison_point = device
        .create_sampler(&sampler(
            Some(CompareFunction::Less),
            FilterMode::Nearest,
            1,
        ))
        .unwrap();
    let comparison_linear = device
        .create_sampler(&sampler(Some(CompareFunction::Less), FilterMode::Linear, 1))
        .unwrap();

    let nonfiltering = device
        .create_bind_group_layout(&sampler_layout(BindingCount::One, false, false, false))
        .unwrap();
    let filtering = device
        .create_bind_group_layout(&sampler_layout(BindingCount::One, false, true, false))
        .unwrap();
    let comparison = device
        .create_bind_group_layout(&sampler_layout(BindingCount::One, false, false, true))
        .unwrap();

    assert!(sampler_group(&device, &nonfiltering, &point).is_ok());
    assert!(sampler_group(&device, &nonfiltering, &linear).is_err());
    assert!(sampler_group(&device, &nonfiltering, &min_linear).is_err());
    assert!(sampler_group(&device, &nonfiltering, &mag_linear).is_err());
    assert!(sampler_group(&device, &nonfiltering, &mip_linear).is_err());
    assert!(sampler_group(&device, &nonfiltering, &anisotropic).is_err());
    assert!(sampler_group(&device, &nonfiltering, &comparison_point).is_err());
    assert!(sampler_group(&device, &filtering, &point).is_ok());
    assert!(sampler_group(&device, &filtering, &linear).is_ok());
    assert!(sampler_group(&device, &filtering, &anisotropic).is_ok());
    assert!(sampler_group(&device, &comparison, &comparison_point).is_ok());
    assert!(sampler_group(&device, &comparison, &comparison_linear).is_ok());
    assert!(sampler_group(&device, &comparison, &point).is_err());

    if device.capabilities().binding_arrays {
        let fixed_nonfiltering = device
            .create_bind_group_layout(&sampler_layout(BindingCount::Fixed(2), false, false, false))
            .unwrap();
        assert!(
            sampler_array_group(&device, &fixed_nonfiltering, &[Some(&point), Some(&point)],)
                .is_ok()
        );
        assert!(
            sampler_array_group(&device, &fixed_nonfiltering, &[Some(&point), Some(&linear)],)
                .is_err()
        );

        let partial_comparison = device
            .create_bind_group_layout(&sampler_layout(BindingCount::Fixed(2), true, false, true))
            .unwrap();
        assert!(
            sampler_array_group(
                &device,
                &partial_comparison,
                &[Some(&comparison_linear), None],
            )
            .is_ok()
        );
        assert!(sampler_array_group(&device, &partial_comparison, &[Some(&point), None],).is_err());
    }

    if device.capabilities().runtime_sized_binding_arrays {
        let runtime_comparison = device
            .create_bind_group_layout(&sampler_layout(
                BindingCount::RuntimeSized { max_count: 2 },
                true,
                false,
                true,
            ))
            .unwrap();
        assert!(
            sampler_array_group(
                &device,
                &runtime_comparison,
                &[Some(&comparison_point), None],
            )
            .is_ok()
        );
        assert!(
            sampler_array_group(&device, &runtime_comparison, &[Some(&linear), None],).is_err()
        );
    }
}
