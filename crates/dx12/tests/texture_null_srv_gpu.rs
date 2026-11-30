//! Real GPU coverage for null sampled-SRV descriptors in descriptor arrays.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/gpu_validation.rs"]
mod gpu_validation;
#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn sampled_texture_holes_and_short_runtime_tails_keep_live_neighbors() {
    gpu_validation::enable_gpu_validation();
    run(BindingCount::Fixed(3));
    run(BindingCount::RuntimeSized { max_count: 4 });
}

fn run(sampled_count: BindingCount) {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !d.capabilities().binding_arrays {
        eprintln!("SKIP: binding arrays unavailable");
        return;
    }
    if matches!(sampled_count, BindingCount::RuntimeSized { .. })
        && !d.capabilities().runtime_sized_binding_arrays
    {
        eprintln!("SKIP: runtime-sized binding arrays unavailable");
        return;
    }
    let lane = d
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let sampled_texture = |format, array_layers, samples, usage| {
        d.create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
            array_layers,
            format,
            mip_levels: 1,
            samples,
            usage,
            view_formats: vec![],
        })
        .unwrap()
    };
    let float_textures = [
        sampled_texture(
            TextureFormat::Rgba8Unorm,
            1,
            1,
            TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
        ),
        sampled_texture(
            TextureFormat::Rgba8Unorm,
            1,
            1,
            TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
        ),
    ];
    let uint_textures = [
        sampled_texture(TextureFormat::R8Uint, 2, 1, TextureUsage::TEXTURE_BINDING),
        sampled_texture(TextureFormat::R8Uint, 2, 1, TextureUsage::TEXTURE_BINDING),
    ];
    let sint_textures = [
        sampled_texture(TextureFormat::R8Sint, 6, 1, TextureUsage::TEXTURE_BINDING),
        sampled_texture(TextureFormat::R8Sint, 6, 1, TextureUsage::TEXTURE_BINDING),
    ];
    let msaa_texture = sampled_texture(
        TextureFormat::Rgba8Unorm,
        1,
        4,
        TextureUsage::TEXTURE_BINDING,
    );
    let view = |texture, format, dimension, layers| {
        d.create_view(
            texture,
            &TextureViewDesc {
                format,
                dimension,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers,
            },
        )
        .unwrap()
    };
    let float_views = [
        view(
            &float_textures[0],
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
            0..1,
        ),
        view(
            &float_textures[1],
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
            0..1,
        ),
    ];
    let uint_views = [
        view(
            &uint_textures[0],
            TextureFormat::R8Uint,
            TextureViewDimension::D2Array,
            0..2,
        ),
        view(
            &uint_textures[1],
            TextureFormat::R8Uint,
            TextureViewDimension::D2Array,
            0..2,
        ),
    ];
    let sint_views = [
        view(
            &sint_textures[0],
            TextureFormat::R8Sint,
            TextureViewDimension::Cube,
            0..6,
        ),
        view(
            &sint_textures[1],
            TextureFormat::R8Sint,
            TextureViewDimension::Cube,
            0..6,
        ),
    ];
    let msaa_view = view(
        &msaa_texture,
        TextureFormat::Rgba8Unorm,
        TextureViewDimension::D2,
        0..1,
    );
    let outputs = [
        d.create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::STORAGE_BINDING | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap(),
        d.create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::STORAGE_BINDING | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap(),
    ];
    let output_views = [
        view(
            &outputs[0],
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
            0..1,
        ),
        view(
            &outputs[1],
            TextureFormat::Rgba8Unorm,
            TextureViewDimension::D2,
            0..1,
        ),
    ];
    let samplers = [
        d.create_sampler(&SamplerDesc {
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
        .unwrap(),
        d.create_sampler(&SamplerDesc {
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
        .unwrap(),
    ];
    let sampled = |binding, sample, dimension, multisampled, count| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty: BindingType::SampledTexture {
            sample,
            dimension,
            multisampled,
        },
        count,
        partially_bound: true,
        nonuniform_indexing: false,
    };
    let layout = d
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::Sampler {
                        filtering: false,
                        comparison: false,
                    },
                    count: BindingCount::Fixed(2),
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageTexture {
                        format: TextureFormat::Rgba8Unorm,
                        dimension: TextureViewDimension::D2,
                        access: StorageAccess::Write,
                    },
                    count: BindingCount::Fixed(2),
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                sampled(
                    8,
                    TextureSampleType::Uint,
                    TextureViewDimension::D2Array,
                    false,
                    BindingCount::Fixed(3),
                ),
                sampled(
                    12,
                    TextureSampleType::Sint,
                    TextureViewDimension::Cube,
                    false,
                    BindingCount::Fixed(3),
                ),
                sampled(
                    16,
                    TextureSampleType::Float,
                    TextureViewDimension::D2,
                    true,
                    BindingCount::Fixed(3),
                ),
                sampled(
                    20,
                    TextureSampleType::Float,
                    TextureViewDimension::D2,
                    false,
                    sampled_count,
                ),
            ],
        })
        .unwrap();
    let with_hole = |first, second| {
        BindingResource::Array(vec![
            Some(BindingResource::TextureView(first)),
            None,
            Some(BindingResource::TextureView(second)),
        ])
    };
    let group = d
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Array(vec![
                        Some(BindingResource::Sampler(&samplers[0])),
                        Some(BindingResource::Sampler(&samplers[1])),
                    ]),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Array(vec![
                        Some(BindingResource::TextureView(&output_views[0])),
                        Some(BindingResource::TextureView(&output_views[1])),
                    ]),
                },
                BindGroupEntry {
                    binding: 8,
                    resource: with_hole(&uint_views[0], &uint_views[1]),
                },
                BindGroupEntry {
                    binding: 12,
                    resource: with_hole(&sint_views[0], &sint_views[1]),
                },
                BindGroupEntry {
                    binding: 16,
                    resource: with_hole(&msaa_view, &msaa_view),
                },
                BindGroupEntry {
                    binding: 20,
                    // Both layouts have a hole at slot 1. The runtime tail also omits slot 3.
                    resource: with_hole(&float_views[0], &float_views[1]),
                },
            ],
        })
        .unwrap();
    let pipeline_layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(d.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(60),
        bytes: Arc::from(include_bytes!("assets/texture_null_srv.hlsl").as_slice()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    let pipeline = block(d.compute().unwrap().create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pipeline_layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    }))
    .unwrap();
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let read = TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ,
    };
    let write = TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let transition = |texture, from, to, old_layout, new_layout| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some((old_layout, new_layout)),
            ownership: None,
        })
    };
    let expected = match sampled_count {
        BindingCount::Fixed(_) => [[255, 0, 0, 255], [0, 255, 0, 255]],
        BindingCount::RuntimeSized { .. } => [[0, 0, 255, 255], [255, 255, 0, 255]],
        BindingCount::One => unreachable!("sampled descriptor arrays require a count"),
    };
    // Complete initialization separately so the dispatch recording has no
    // sampled-texture references other than those from its bind group.
    let mut initialize = d.encoder(lane).unwrap();
    for (index, texture) in float_textures.iter().enumerate() {
        initialize
            .transition_resources(&[transition(
                texture,
                empty,
                render,
                ImageLayout::Undefined,
                ImageLayout::ColorAttachment,
            )])
            .unwrap();
        initialize
            .clear_texture(
                texture,
                0..1,
                0..1,
                TextureClearValue::Color(ClearColor::Float(
                    expected[index].map(|v| f32::from(v) / 255.0),
                )),
            )
            .unwrap();
        initialize
            .transition_resources(&[transition(
                texture,
                render,
                read,
                ImageLayout::ColorAttachment,
                ImageLayout::ShaderReadOnly,
            )])
            .unwrap();
    }
    let initialized = submit(&d, lane, initialize.finish().unwrap(), 1);
    block(d.wait_completion(&initialized)).unwrap();
    let mut encoder = d.encoder(lane).unwrap();
    for texture in &outputs {
        encoder
            .transition_resources(&[transition(
                texture,
                empty,
                write,
                ImageLayout::Undefined,
                ImageLayout::General,
            )])
            .unwrap();
    }
    {
        let mut pass = d.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    for (index, texture) in outputs.iter().enumerate() {
        encoder
            .transition_resources(&[transition(
                texture,
                write,
                copy,
                ImageLayout::General,
                ImageLayout::CopySrc,
            )])
            .unwrap();
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture,
                    mip: 0,
                    origin: [0, 0, 0],
                    extent: [1, 1, 1],
                    aspect: TextureAspects::COLOR,
                },
                &dst,
                TexelCopyBufferLayout {
                    offset: index as u64 * 512,
                    bytes_per_row: 256,
                    rows_per_image: 1,
                },
            )
            .unwrap();
    }
    let ticket = encoder.readback_buffer(&dst, 0..1024).unwrap();
    let commands = encoder.finish().unwrap();

    // The encoded work retains the group and its resources through submission.
    drop(group);
    drop(float_views);
    drop(uint_views);
    drop(sint_views);
    drop(msaa_view);
    drop(output_views);
    drop(float_textures);
    drop(uint_textures);
    drop(sint_textures);
    drop(msaa_texture);
    drop(outputs);
    drop(samplers);

    let point = submit(&d, lane, commands, 2);
    block(d.wait_completion(&point)).unwrap();
    // SAFETY: the returned checkpoint covers the recorded copies and ticket.
    let bytes = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(&bytes[0..4], expected[0], "{sampled_count:?} descriptor 0");
    assert_eq!(
        &bytes[512..516],
        expected[1],
        "{sampled_count:?} live descriptor after hole or tail"
    );
    println!("{sampled_count:?} sampled-texture readback complete: {expected:?}");
}

fn submit(
    d: &Device<Dx12>,
    lane: LaneId,
    commands: RecordedWork<Dx12>,
    ordinal: u64,
) -> CompletionPoint<Dx12> {
    // SAFETY: the single step runs on the encoder's lane and has no external dependencies.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: d.id(),
                ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: this packet supplies the recorded work for the plan's only step.
    let outcome = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![commands]),
            }],
            completion: CompletionRequest::End,
        })
    };
    match outcome {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("submission rejected"),
    }
}
