//! Explicit disjoint mip roles exercised by raster and compute on one texture.

use super::*;
use std::ops::Range;

#[test]
fn explicit_sampled_chain_observes_single_mip_storage_and_attachment_writes() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let format = TextureFormat::R32Uint;
    let dim = TextureViewDimension::D2;
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 8, 1],
            array_layers: 1,
            format,
            mip_levels: 3,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING
                | TextureUsage::STORAGE_BINDING
                | TextureUsage::RENDER_ATTACHMENT,
            view_formats: vec![],
        })
        .unwrap();
    let desc = |mips| TextureViewDesc {
        format,
        dimension: dim,
        aspects: TextureAspects::COLOR,
        mips,
        layers: 0..1,
    };
    let view = |mips, usage| {
        let desc = desc(mips);
        device
            .texture_view_usage_support(&texture, &desc, usage)
            .unwrap();
        device
            .create_texture_view_with_usage(&texture, &desc, usage)
            .unwrap()
    };
    let attachment = view(0..1, TextureUsage::RENDER_ATTACHMENT);
    let storage1 = view(1..2, TextureUsage::STORAGE_BINDING);
    let storage2 = view(2..3, TextureUsage::STORAGE_BINDING);
    let sampled = view(0..3, TextureUsage::TEXTURE_BINDING);
    check_view(
        &device,
        &texture,
        &desc(0..3),
        TextureUsage::STORAGE_BINDING,
        false,
    );

    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 24,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let storage = BindingType::StorageTexture {
        format,
        dimension: dim,
        access: StorageAccess::Write,
    };
    let sampled_type = BindingType::SampledTexture {
        sample: TextureSampleType::Uint,
        dimension: dim,
        multisampled: false,
    };
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty,
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let write_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![entry(0, storage.clone()), entry(1, storage)],
        })
        .unwrap();
    let read_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                entry(0, sampled_type),
                entry(
                    1,
                    BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 24,
                        access: StorageAccess::ReadWrite,
                    },
                ),
            ],
        })
        .unwrap();
    let write_group = |first, second| {
        device.create_bind_group(&BindGroupDesc {
            label: None,
            layout: &write_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(first),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(second),
                },
            ],
        })
    };
    let read_group = |sampled_view| {
        device.create_bind_group(&BindGroupDesc {
            label: None,
            layout: &read_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(sampled_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..24,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
    };
    assert_eq!(
        write_group(&sampled, &storage2).err(),
        Some(Error::Unsupported("DX12 storage texture without UAV"))
    );
    assert_eq!(
        read_group(&storage1).err(),
        Some(Error::Unsupported("DX12 sampled texture without SRV"))
    );
    let write = write_group(&storage1, &storage2).unwrap();
    let read = read_group(&sampled).unwrap();
    let compute = device.compute().unwrap();
    let pipeline = |group: &BindGroupLayout<Dx12>, source: &'static [u8]| {
        let layout = device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[group],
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
        block(compute.create_pipeline(ComputePipelineDesc {
            label: None,
            layout,
            compute: PipelineStage {
                module: shader,
                entry: "main".into(),
                constants: vec![],
            },
            cache: None,
            required_subgroup_size: None,
        }))
        .unwrap()
    };
    let write_pipeline = pipeline(
        &write_layout,
        br#"
@group(0) @binding(0) var mip1: texture_storage_2d<r32uint, write>;
@group(0) @binding(1) var mip2: texture_storage_2d<r32uint, write>;
@compute @workgroup_size(1) fn main() {
    textureStore(mip1, vec2i(3, 3), vec4u(0x11223344u));
    textureStore(mip2, vec2i(1, 1), vec4u(0x55667788u));
}
"#,
    );
    let read_pipeline = pipeline(
        &read_layout,
        br#"
@group(0) @binding(0) var chain: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;
@compute @workgroup_size(1) fn main() {
    for (var level = 0u; level < 3u; level++) {
        let dims = textureDimensions(chain, level);
        output[level * 2u] = dims.x;
        output[level * 2u + 1u] = textureLoad(chain, vec2i(dims - vec2u(1)), level).x;
    }
}
"#,
    );

    let uses = |stages, accesses| TextureUses { stages, accesses };
    let empty = uses(StageMask::EMPTY, AccessMask::EMPTY);
    let color_write = uses(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE);
    let compute_write = uses(StageMask::COMPUTE, AccessMask::SHADER_WRITE);
    let compute_read = uses(StageMask::COMPUTE, AccessMask::SHADER_READ);
    let texture_barrier = |mips: Range<u32>, layouts, from, to| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    let buffer_barrier = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &output,
                range: 0..24,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let output_write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[
            texture_barrier(
                0..1,
                (ImageLayout::Undefined, ImageLayout::ColorAttachment),
                empty,
                color_write,
            ),
            texture_barrier(
                1..3,
                (ImageLayout::Undefined, ImageLayout::General),
                empty,
                compute_write,
            ),
        ])
        .unwrap();
    encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &[Some(ColorAttachment {
                view: AttachmentView::Texture(&attachment),
                resolve_target: None,
                load: LoadOp::Clear(ClearColor::Uint([29; 4])),
                store: StoreOp::Store,
            })],
            depth_stencil: None,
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
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&write_pipeline).unwrap();
        pass.set_bind_group(0, &write, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[
            texture_barrier(
                0..1,
                (ImageLayout::ColorAttachment, ImageLayout::ShaderReadOnly),
                color_write,
                compute_read,
            ),
            texture_barrier(
                1..3,
                (ImageLayout::General, ImageLayout::ShaderReadOnly),
                compute_write,
                compute_read,
            ),
            buffer_barrier(
                BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                output_write,
            ),
        ])
        .unwrap();
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&read_pipeline).unwrap();
        pass.set_bind_group(0, &read, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[buffer_barrier(
            output_write,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..24).unwrap();

    // SAFETY: the packet contains one graphics list with explicitly ordered accesses.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 182_206,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the packet binds the finished list to its own lane exactly once.
    let result = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = result else {
        panic!("view role submission rejected");
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion covers the readback issued on the same list.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let actual: Vec<_> = bytes
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(actual, [8, 29, 4, 0x11223344, 2, 0x55667788]);
    println!("sampled mip widths and texels: {actual:?}");
}
