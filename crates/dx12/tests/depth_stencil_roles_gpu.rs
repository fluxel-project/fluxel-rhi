//! One depth/stencil allocation used first as an attachment and then through both sampled planes.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const SAMPLE_BOTH_PLANES: &[u8] = br#"
@group(0) @binding(0) var depth_plane: texture_depth_2d;
@group(0) @binding(1) var stencil_plane: texture_2d<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<u32>;

@compute @workgroup_size(1)
fn main() {
    output[0] = bitcast<u32>(textureLoad(depth_plane, vec2<i32>(1, 1), 0));
    output[1] = textureLoad(stencil_plane, vec2<i32>(1, 1), 0).x;
}
"#;

#[test]
fn combined_attachment_then_separate_sampled_depth_and_stencil_planes() {
    for (ordinal, format) in [
        TextureFormat::Depth24PlusStencil8,
        TextureFormat::Depth32FloatStencil8,
    ]
    .into_iter()
    .enumerate()
    {
        run(format, 182_016 + ordinal as u64);
    }
}

fn run(format: TextureFormat, ordinal: u64) {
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
            extent: [8, 8, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .unwrap();
    let view = |aspects| TextureViewDesc {
        format,
        dimension: TextureViewDimension::D2,
        aspects,
        mips: 0..1,
        layers: 0..1,
    };
    let attachment_desc = view(TextureAspects::DEPTH | TextureAspects::STENCIL);
    assert_eq!(
        device.texture_view_usage_support(
            &texture,
            &attachment_desc,
            TextureUsage::RENDER_ATTACHMENT,
        ),
        Ok(())
    );
    let attachment = device
        .create_texture_view_with_usage(&texture, &attachment_desc, TextureUsage::RENDER_ATTACHMENT)
        .unwrap();
    let depth_desc = view(TextureAspects::DEPTH);
    assert_eq!(
        device.texture_view_usage_support(&texture, &depth_desc, TextureUsage::TEXTURE_BINDING),
        Ok(())
    );
    let depth = device
        .create_texture_view_with_usage(&texture, &depth_desc, TextureUsage::TEXTURE_BINDING)
        .unwrap();
    let stencil_desc = view(TextureAspects::STENCIL);
    assert_eq!(
        device.texture_view_usage_support(&texture, &stencil_desc, TextureUsage::TEXTURE_BINDING),
        Ok(())
    );
    let stencil = device
        .create_texture_view_with_usage(&texture, &stencil_desc, TextureUsage::TEXTURE_BINDING)
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 8,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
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
                    ty: BindingType::SampledTexture {
                        sample: TextureSampleType::Uint,
                        dimension: TextureViewDimension::D2,
                        multisampled: false,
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
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&depth),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&stencil),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..8,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SAMPLE_BOTH_PLANES),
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
                cache: None,
                required_subgroup_size: None,
            }),
    )
    .unwrap();

    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let attachment_write = TextureUses {
        stages: StageMask::FRAGMENT,
        accesses: AccessMask::DEPTH_WRITE | AccessMask::STENCIL_WRITE,
    };
    let sampled_read = TextureUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ,
    };
    let buffer_write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &texture,
                    aspects: TextureAspects::DEPTH | TextureAspects::STENCIL,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition {
                    from: empty,
                    to: attachment_write,
                },
                layout: Some((ImageLayout::Undefined, ImageLayout::DepthStencilAttachment)),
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
                    to: buffer_write,
                },
                ownership: None,
            }),
        ])
        .unwrap();
    encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &[],
            depth_stencil: Some(DepthStencilAttachment {
                view: AttachmentView::Texture(&attachment),
                depth: Some((LoadOp::Clear(0.25), StoreOp::Store)),
                stencil: Some((LoadOp::Clear(37), StoreOp::Store)),
                depth_read_only: false,
                stencil_read_only: false,
            }),
            render_area: Rect {
                x: 0,
                y: 0,
                width: 8,
                height: 8,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap()
        .finish()
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::DEPTH | TextureAspects::STENCIL,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition {
                from: attachment_write,
                to: sampled_read,
            },
            layout: Some((
                ImageLayout::DepthStencilAttachment,
                ImageLayout::ShaderReadOnly,
            )),
            ownership: None,
        })])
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
                from: buffer_write,
                to: BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..8).unwrap();
    // SAFETY: the sole completed step consumes this encoder exactly once.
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
    // SAFETY: the completed encoder belongs to the planned graphics step.
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("{format:?} depth/stencil plane submission rejected");
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion point covers this ticket's copy.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let actual = bytes
        .chunks_exact(4)
        .map(|bytes| u32::from_ne_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    println!("{format:?} combined attachment depth/stencil sample {actual:?}");
    assert_eq!(actual, vec![0.25f32.to_bits(), 37], "{format:?}");
}
