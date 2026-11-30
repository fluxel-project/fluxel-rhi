//! Fragment-stage DX12 subgroup execution coverage with headless readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const WIDTH: u32 = 4;
const HEIGHT: u32 = 4;

const SUBGROUP_FRAGMENT: &[u8] = br#"
enable subgroups;

@vertex fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let vertices = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(vertices[index], 0.0, 1.0);
}

@fragment fn fragment_main(
    @builtin(position) position: vec4<f32>,
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_size) width: u32,
) -> @location(0) vec4<f32> {
    let active_count = subgroupAdd(1u);
    let ballot = subgroupBallot(true);
    let population = countOneBits(ballot.x) + countOneBits(ballot.y) +
        countOneBits(ballot.z) + countOneBits(ballot.w);
    let votes_ok = subgroupAll(lane < width) && subgroupAny(lane < width) &&
        !subgroupAny(lane >= width);
    let broadcast_zero = subgroupBroadcast(lane + 1u, 0u);
    let shuffled_zero = subgroupShuffle(lane + 1u, 0u);
    // Reads from inactive lanes have no defined value.
    let zero_ok = (ballot.x & 1u) == 0u || (broadcast_zero == 1u && shuffled_zero == 1u);
    let gathers_ok = zero_ok && subgroupBroadcastFirst(lane) == subgroupMin(lane);
    let quad_x = quadSwapX(u32(position.x) % 2u);
    let valid = votes_ok && gathers_ok && lane < width && active_count > 0u &&
        active_count <= width && population == active_count;
    return vec4<f32>(select(0.0, 1.0, valid), f32(active_count) / 64.0,
        f32(population) / 64.0, f32(quad_x));
}
"#;

#[test]
fn wgsl_subgroup_fragment_operations_execute_with_headless_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if device.capabilities().subgroup_widths.is_none() {
        println!("SKIP: default adapter does not expose subgroups");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let module = match block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SUBGROUP_FRAGMENT),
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
        required_features: vec!["subgroups".into()],
    })) {
        Ok(module) => module,
        Err(Error::Unsupported(reason)) => {
            println!("SKIP: fragment subgroup shader is unsupported: {reason}");
            return;
        }
        Err(error) => panic!("DX12 fragment subgroup shader creation failed: {error:?}"),
    };
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = match block(device.raster_pipeline(RasterPipelineDesc {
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
    })) {
        Ok(pipeline) => pipeline,
        Err(Error::Unsupported(reason)) => {
            println!("SKIP: fragment subgroup pipeline is unsupported: {reason}");
            return;
        }
        Err(error) => panic!("DX12 fragment subgroup pipeline creation failed: {error:?}"),
    };
    let pixels = render(&device, lane, &pipeline);
    for (index, pixel) in pixels.iter().enumerate() {
        assert_eq!(
            pixel[0], 255,
            "subgroup vote/gather invariant failed at pixel {index}"
        );
        assert!(
            pixel[1] > 0,
            "subgroup active count was zero at pixel {index}"
        );
        assert_eq!(
            pixel[1], pixel[2],
            "ballot population differs from active count at pixel {index}"
        );
        let expected_quad_x = if (index as u32 % WIDTH) % 2 == 0 {
            255
        } else {
            0
        };
        assert_eq!(
            pixel[3], expected_quad_x,
            "quadSwapX result failed at pixel {index}"
        );
    }
}

fn render(
    device: &Device<Dx12>,
    lane: LaneId,
    pipeline: &RasterPipeline<Dx12>,
) -> [[u8; 4]; (WIDTH * HEIGHT) as usize] {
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
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let texture_uses = |stages, accesses| TextureUses { stages, accesses };
    let empty = texture_uses(StageMask::EMPTY, AccessMask::EMPTY);
    let render = texture_uses(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE);
    let copy = texture_uses(StageMask::COPY, AccessMask::COPY_READ);
    let transition = |from, to, layouts| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[transition(
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )])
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
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            render,
            copy,
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )])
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
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: HEIGHT,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..1024).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: this recording is submitted exactly once on its sole plan step.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 62_103,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the plan step exclusively owns this submitted recording.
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
        panic!("fragment subgroup submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: completion covers the texture copy into this ticket's staging allocation.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    std::array::from_fn(|index| {
        let x = index % WIDTH as usize;
        let y = index / WIDTH as usize;
        bytes[y * 256 + x * 4..y * 256 + x * 4 + 4]
            .try_into()
            .unwrap()
    })
}
