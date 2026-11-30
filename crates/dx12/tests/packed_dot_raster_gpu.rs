//! Raster-stage GPU coverage for the WGSL packed four-by-eight integer dots.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const WIDTH: u32 = 4;
const HEIGHT: u32 = 2;
const OUTPUT_SIZE: u64 = 64;
const PACKED_DOT_RASTER: &[u8] = br#"
requires packed_4x8_integer_dot_product;

@group(0) @binding(0) var<storage, read_write> output: array<u32>;

@vertex fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let vertices = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(vertices[index], 0.0, 1.0);
}

@fragment fn fragment_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let index = u32(position.y) * 4u + u32(position.x);
    if (position.x < 2.0) {
        output[index] = dot4U8Packed(output[8u], output[9u]);
        return vec4<f32>(1.0, 0.0, 0.0, 1.0);
    }
    output[index] = bitcast<u32>(dot4I8Packed(output[10u], output[11u]));
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
"#;

#[test]
fn wgsl_packed_4x8_dots_execute_in_the_fragment_stage() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let module = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(PACKED_DOT_RASTER),
        entries: vec![
            ShaderEntryPoint {
                name: "vertex_main".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            },
            ShaderEntryPoint {
                name: "fragment_main".into(),
                stage: ShaderStage::Fragment,
                workgroup_size: None,
            },
        ],
        required_features: vec![],
    }))
    .unwrap();
    let group_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Fragment],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: OUTPUT_SIZE,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: OUTPUT_SIZE,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &output,
                    range: 0..OUTPUT_SIZE,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&group_layout],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: module.clone(),
            entry: "vertex_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module,
            entry: "fragment_main".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![],
        color_targets: vec![Some(ColorTargetState {
            format: FORMAT,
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
        cache: None,
    }))
    .unwrap();

    let (packed, colors) = render(&device, lane, &pipeline, &group, &output);
    let signed = (-15_752_i32).cast_unsigned();
    assert_eq!(
        packed[..8],
        [
            65_081, 65_081, signed, signed, 65_081, 65_081, signed, signed
        ]
    );
    assert_eq!(
        packed[8..12],
        [0x0403_02ff, 0x0706_05ff, 0x7f02_ff80, 0x04fd_fe7f]
    );
    assert_eq!(
        colors,
        [
            [255, 0, 0, 255],
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 255, 0, 255]
        ]
    );
}

fn render(
    device: &Device<Dx12>,
    lane: LaneId,
    pipeline: &RasterPipeline<Dx12>,
    group: &BindGroup<Dx12>,
    output: &Buffer<Dx12>,
) -> ([u32; 16], [[u8; 4]; 4]) {
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [WIDTH, HEIGHT, 1],
            array_layers: 1,
            format: FORMAT,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &texture,
            &TextureViewDesc {
                format: FORMAT,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let output_readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: OUTPUT_SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let color_readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 512,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let buffer_uses = |stages, accesses| BufferUses { stages, accesses };
    let texture_uses = |stages, accesses| TextureUses { stages, accesses };
    let mut encoder = device.encoder(lane).unwrap();
    let mut inputs = [0u8; OUTPUT_SIZE as usize];
    for (index, value) in [0x0403_02ffu32, 0x0706_05ff, 0x7f02_ff80, 0x04fd_fe7f]
        .into_iter()
        .enumerate()
    {
        inputs[(index + 8) * 4..(index + 9) * 4].copy_from_slice(&value.to_le_bytes());
    }
    encoder.write_buffer(output, 0, &inputs).unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: output,
                    range: 0..OUTPUT_SIZE,
                },
                usage: StateTransition {
                    from: buffer_uses(StageMask::COPY, AccessMask::COPY_WRITE),
                    to: buffer_uses(
                        StageMask::FRAGMENT,
                        AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
                    ),
                },
                ownership: None,
            }),
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &texture,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition {
                    from: texture_uses(StageMask::EMPTY, AccessMask::EMPTY),
                    to: texture_uses(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE),
                },
                layout: Some((ImageLayout::Undefined, ImageLayout::ColorAttachment)),
                ownership: None,
            }),
        ])
        .unwrap();
    let area = Rect {
        x: 0,
        y: 0,
        width: WIDTH,
        height: HEIGHT,
    };
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: None,
            render_area: area,
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: WIDTH as f32,
        height: HEIGHT as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(area).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.set_bind_group(0, group, &[]).unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: output,
                    range: 0..OUTPUT_SIZE,
                },
                usage: StateTransition {
                    from: buffer_uses(
                        StageMask::FRAGMENT,
                        AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
                    ),
                    to: buffer_uses(StageMask::COPY, AccessMask::COPY_READ),
                },
                ownership: None,
            }),
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &texture,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition {
                    from: texture_uses(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE),
                    to: texture_uses(StageMask::COPY, AccessMask::COPY_READ),
                },
                layout: Some((ImageLayout::ColorAttachment, ImageLayout::CopySrc)),
                ownership: None,
            }),
        ])
        .unwrap();
    encoder
        .copy_buffer(output, 0, &output_readback, 0, OUTPUT_SIZE)
        .unwrap();
    let packed_ticket = encoder
        .readback_buffer(&output_readback, 0..OUTPUT_SIZE)
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [WIDTH, HEIGHT, 1],
                aspect: TextureAspects::COLOR,
            },
            &color_readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: HEIGHT,
            },
        )
        .unwrap();
    let color_ticket = encoder.readback_buffer(&color_readback, 0..512).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: the single plan step owns this one-shot recording.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 6202,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the plan step exclusively owns the submitted recording.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("packed-dot raster submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: completion covers both copies into their staging allocations.
    let packed_bytes = unsafe {
        block(device.read_after(packed_ticket, point))
            .unwrap()
            .bytes
    };
    // SAFETY: completion covers both copies into their staging allocations.
    let color_bytes = unsafe { block(device.read_after(color_ticket, point)).unwrap().bytes };
    let packed = std::array::from_fn(|index| {
        u32::from_le_bytes(packed_bytes[index * 4..index * 4 + 4].try_into().unwrap())
    });
    let colors = std::array::from_fn(|x| color_bytes[x * 4..x * 4 + 4].try_into().unwrap());
    (packed, colors)
}
