//! Real GPU coverage for null storage-texture UAV descriptors in arrays.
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
fn fixed_storage_texture_array_keeps_d2_slot_after_hole_live() {
    gpu_validation::enable_gpu_validation();
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().binding_arrays {
        eprintln!("SKIP: binding arrays unavailable");
        return;
    }

    let lane = graphics_lane(&device);
    let texture = storage_texture(&device, 1);
    let target = storage_texture(&device, 1);
    let texture_view = d2_view(&device, &texture);
    let target_view = d2_view(&device, &target);
    let layout = storage_layout(
        &device,
        BindingCount::Fixed(4),
        TextureViewDimension::D2,
        TextureFormat::R32Uint,
    );
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            // Slots one and three are holes. The shader only accesses slot
            // two, proving a populated slot after a null UAV remains valid.
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Array(vec![
                    Some(BindingResource::TextureView(&texture_view)),
                    None,
                    Some(BindingResource::TextureView(&target_view)),
                    None,
                ]),
            }],
        })
        .unwrap();
    let pipeline = pipeline(
        &device,
        &layout,
        b"@group(0) @binding(0) var images: binding_array<texture_storage_2d<r32uint, write>, 4>; @compute @workgroup_size(1) fn main() { textureStore(images[2u], vec2i(0, 0), vec4u(0x13579bdfu, 0u, 0u, 0u)); }",
    );
    let readback = readback(&device);
    let mut encoder = device.encoder(lane).unwrap();
    transition_texture(
        &mut encoder,
        &target,
        0..1,
        empty_uses(),
        shader_write_uses(),
    );
    dispatch(&device, &mut encoder, &pipeline, &group);
    transition_texture(
        &mut encoder,
        &target,
        0..1,
        shader_write_uses(),
        copy_read_uses(),
    );
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &target,
                mip: 0,
                origin: [0, 0, 0],
                extent: [1, 1, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            copy_layout(),
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..256).unwrap();
    let commands = encoder.finish().unwrap();

    // Recording owns the native descriptor references and resources from this
    // point onward; caller-owned handles must not be required through submit.
    drop(group);
    drop(target_view);
    drop(texture_view);
    drop(target);
    drop(texture);

    let point = submit(&device, lane, commands, 99120);
    // SAFETY: the returned checkpoint covers the recorded copy and ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        0x1357_9bdf
    );
    println!("fixed D2 storage-texture hole readback complete: 0x13579bdf");
}

#[test]
fn runtime_storage_texture_array_short_tail_keeps_d2array_slot_after_hole_live() {
    gpu_validation::enable_gpu_validation();
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().binding_arrays || !device.capabilities().runtime_sized_binding_arrays
    {
        eprintln!("SKIP: runtime-sized binding arrays unavailable");
        return;
    }

    let lane = graphics_lane(&device);
    let target = storage_texture(&device, 2);
    let target_view = d2_array_view(&device, &target);
    let layout = storage_layout(
        &device,
        BindingCount::RuntimeSized { max_count: 4 },
        TextureViewDimension::D2Array,
        TextureFormat::R32Uint,
    );
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            // The two omitted capacity entries form the short runtime tail.
            // The shader must not access the hole or that tail.
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Array(vec![
                    None,
                    Some(BindingResource::TextureView(&target_view)),
                ]),
            }],
        })
        .unwrap();
    let pipeline = pipeline(
        &device,
        &layout,
        b"@group(0) @binding(0) var images: binding_array<texture_storage_2d_array<r32uint, write> >; @compute @workgroup_size(1) fn main() { textureStore(images[1u], vec2i(0, 0), 1i, vec4u(0x2468ace0u, 0u, 0u, 0u)); }",
    );
    let readback = readback(&device);
    let mut encoder = device.encoder(lane).unwrap();
    transition_texture(
        &mut encoder,
        &target,
        0..2,
        empty_uses(),
        shader_write_uses(),
    );
    dispatch(&device, &mut encoder, &pipeline, &group);
    transition_texture(
        &mut encoder,
        &target,
        0..2,
        shader_write_uses(),
        copy_read_uses(),
    );
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &target,
                mip: 0,
                origin: [0, 0, 1],
                extent: [1, 1, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            copy_layout(),
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..256).unwrap();
    let commands = encoder.finish().unwrap();
    drop(group);
    drop(target_view);
    drop(target);

    let point = submit(&device, lane, commands, 99121);
    // SAFETY: the returned checkpoint covers the recorded copy and ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(
        u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
        0x2468_ace0
    );
    println!("runtime D2Array storage-texture hole readback complete: 0x2468ace0");
}

fn graphics_lane(device: &Device<Dx12>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 graphics lane")
        .id
}

fn storage_texture(device: &Device<Dx12>, array_layers: u32) -> Texture<Dx12> {
    device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
            array_layers,
            format: TextureFormat::R32Uint,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::STORAGE_BINDING | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap()
}

fn d2_view(device: &Device<Dx12>, texture: &Texture<Dx12>) -> TextureView<Dx12> {
    device
        .create_view(
            texture,
            &TextureViewDesc {
                format: TextureFormat::R32Uint,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap()
}

fn d2_array_view(device: &Device<Dx12>, texture: &Texture<Dx12>) -> TextureView<Dx12> {
    device
        .create_view(
            texture,
            &TextureViewDesc {
                format: TextureFormat::R32Uint,
                dimension: TextureViewDimension::D2Array,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..2,
            },
        )
        .unwrap()
}

fn storage_layout(
    device: &Device<Dx12>,
    count: BindingCount,
    dimension: TextureViewDimension,
    format: TextureFormat,
) -> BindGroupLayout<Dx12> {
    device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageTexture {
                    format,
                    dimension,
                    access: StorageAccess::Write,
                },
                count,
                partially_bound: true,
                nonuniform_indexing: false,
            }],
        })
        .unwrap()
}

fn pipeline(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    source: &'static [u8],
) -> ComputePipeline<Dx12> {
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(source),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    block(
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
    .unwrap()
}

fn readback(device: &Device<Dx12>) -> Buffer<Dx12> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size: 256,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap()
}

fn dispatch(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    pipeline: &ComputePipeline<Dx12>,
    group: &BindGroup<Dx12>,
) {
    let mut pass = device.compute().unwrap().begin(encoder).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.set_bind_group(0, group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
}

fn transition_texture(
    encoder: &mut CommandEncoder<Dx12>,
    texture: &Texture<Dx12>,
    layers: std::ops::Range<u32>,
    from: TextureUses,
    to: TextureUses,
) {
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers,
            },
            usage: StateTransition { from, to },
            layout: Some((layout_for(from), layout_for(to))),
            ownership: None,
        })])
        .unwrap();
}

fn empty_uses() -> TextureUses {
    TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    }
}

fn shader_write_uses() -> TextureUses {
    TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    }
}

fn copy_read_uses() -> TextureUses {
    TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    }
}

fn layout_for(uses: TextureUses) -> ImageLayout {
    if uses.stages == StageMask::EMPTY {
        ImageLayout::Undefined
    } else if uses.stages == StageMask::COPY {
        ImageLayout::CopySrc
    } else {
        ImageLayout::General
    }
}

fn copy_layout() -> TexelCopyBufferLayout {
    TexelCopyBufferLayout {
        offset: 0,
        bytes_per_row: 256,
        rows_per_image: 1,
    }
}

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    commands: RecordedWork<Dx12>,
    ordinal: u64,
) -> CompletionPoint<Dx12> {
    // SAFETY: the single step runs on the encoder's lane and has no external dependencies.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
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
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![commands]),
            }],
            completion: CompletionRequest::End,
        })
    };
    match outcome {
        SubmitOutcome::Accepted(result) => result.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("submit rejected"),
    }
}
