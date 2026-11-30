//! Shader view ordinals, sparse attachment layers, and secondary state restoration.

use super::*;
use fluxel_rhi_dx12::Dx12;

const LAYERS: u32 = 6;
const WIDTH: u32 = 16;
const HEIGHT: u32 = 8;
const PITCH: u32 = 256;
const LAYER_BYTES: u64 = PITCH as u64 * HEIGHT as u64;
const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const SHADER: &[u8] = br#"
struct VertexOutput {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) view: i32,
}
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(view_index) view: i32) -> VertexOutput {
    let points = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
    return VertexOutput(vec4f(points[i], 0.0, 1.0), view);
}
struct FragmentInput {
    @location(0) @interpolate(flat) vertex_view: i32,
    @builtin(view_index) fragment_view: i32,
}
@fragment fn fs(input: FragmentInput) -> @location(0) vec4f {
    let signed_branch = select(192, 128, input.fragment_view - 1i < 0i);
    return vec4f(f32(input.vertex_view + 32), f32(input.fragment_view + 64), f32(signed_branch), 255.0) / 255.0;
}
"#;

#[test]
fn wgsl_view_index_reads_relative_ordinals_and_restores_primary_state() {
    let d = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let mut desc = ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SHADER),
        entries: vec![
            ShaderEntryPoint {
                name: "vs".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            },
            ShaderEntryPoint {
                name: "fs".into(),
                stage: ShaderStage::Fragment,
                workgroup_size: None,
            },
        ],
        required_features: vec![SHADER_FEATURE_VIEW_INDEX.into()],
    };
    let supported = d.capabilities().shader_view_index;
    assert_eq!(
        matches!(d.shader_route(&desc), ShaderRoute::Naga(_)),
        supported
    );
    if !supported {
        assert!(matches!(
            block_on(d.shader(desc)),
            Err(Error::Unsupported(_))
        ));
        eprintln!("SKIP: DX12 adapter lacks shader view index");
        return;
    }
    let module = block_on(d.shader(desc.clone())).unwrap();
    desc.required_features.clear();
    assert!(matches!(
        block_on(d.shader(desc)),
        Err(Error::ShaderCompilation(_))
    ));
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let stage = |entry: &str| PipelineStage {
        module: module.clone(),
        entry: entry.into(),
        constants: vec![],
    };
    let pipeline = block_on(d.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: stage("vs"),
        fragment: Some(stage("fs")),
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
        multiview: Some(4),
        cache: None,
    }))
    .unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    for mask in [0b0011, 0b1010] {
        let bytes = record_and_read(&d, lane, &pipeline, mask);
        for layer in 0..LAYERS {
            let ordinal = layer.checked_sub(2);
            let active = ordinal.is_some_and(|index| mask & (1 << index) != 0);
            let expected = if active {
                let index = ordinal.unwrap() as u8;
                [
                    32 + index,
                    64 + index,
                    if index == 0 { 128 } else { 192 },
                    255,
                ]
            } else {
                [0; 4]
            };
            let pixel = |x, y| {
                let offset =
                    layer as u64 * LAYER_BYTES + u64::from(y) * PITCH as u64 + u64::from(x) * 4;
                &bytes[offset as usize..offset as usize + 4]
            };
            assert_eq!(
                pixel(4u32, 6u32),
                expected,
                "bundle mask {mask:04b}, layer {layer}"
            );
            assert_eq!(
                pixel(12u32, 2u32),
                expected,
                "primary mask {mask:04b}, layer {layer}"
            );
            assert_eq!(pixel(4u32, 2u32), [0; 4], "upper left layer {layer}");
            assert_eq!(pixel(12u32, 6u32), [0; 4], "lower right layer {layer}");
            println!("mask {mask:04b}, physical layer {layer}: bundle and primary {expected:?}");
        }
    }
}

fn record_and_read(
    d: &Device<Dx12>,
    lane: LaneId,
    pipeline: &RasterPipeline<Dx12>,
    mask: u32,
) -> Vec<u8> {
    let texture = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [WIDTH, HEIGHT, 1],
            array_layers: LAYERS,
            format: FORMAT,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let view = d
        .create_view(
            &texture,
            &TextureViewDesc {
                format: FORMAT,
                dimension: TextureViewDimension::D2Array,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 2..6,
            },
        )
        .unwrap();
    let area = Rect {
        x: 0,
        y: 0,
        width: WIDTH,
        height: HEIGHT,
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: 8.0,
        height: HEIGHT as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let signature = SecondaryRasterDesc {
        color_formats: vec![Some(FORMAT)],
        depth_stencil_format: None,
        samples: 1,
        multiview_mask: Some(mask),
    };
    let domain = d.secondary().unwrap();
    let mut bundle = domain.begin(&signature).unwrap();
    bundle.set_pipeline(pipeline).unwrap();
    bundle.viewport(viewport).unwrap();
    bundle
        .scissor(Rect {
            x: 0,
            y: 4,
            width: 8,
            height: 4,
        })
        .unwrap();
    bundle.draw(0..3, 0..1).unwrap();
    let work = domain.finish(bundle).unwrap();

    let mut e = d.encoder(lane).unwrap();
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let transition = |from, to, old, new| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..LAYERS,
            },
            usage: StateTransition { from, to },
            layout: Some((old, new)),
            ownership: None,
        })
    };
    e.transition_resources(&[transition(
        empty,
        render,
        ImageLayout::Undefined,
        ImageLayout::ColorAttachment,
    )])
    .unwrap();
    e.clear_texture(
        &texture,
        0..1,
        0..LAYERS,
        TextureClearValue::Color(ClearColor::Float([0.0; 4])),
    )
    .unwrap();
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Load,
        store: StoreOp::Store,
    })];
    let mut pass = e
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: None,
            render_area: area,
            multiview_mask: Some(mask),
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: Some(signature),
        })
        .unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.viewport(Viewport { x: 8.0, ..viewport }).unwrap();
    pass.scissor(Rect {
        x: 8,
        y: 0,
        width: 8,
        height: 4,
    })
    .unwrap();
    domain.execute(&mut pass, &work).unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    e.transition_resources(&[transition(
        render,
        copy,
        ImageLayout::ColorAttachment,
        ImageLayout::CopySrc,
    )])
    .unwrap();
    let size = LAYER_BYTES * LAYERS as u64;
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    for layer in 0..LAYERS {
        e.texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, layer],
                extent: [WIDTH, HEIGHT, 1],
                aspect: TextureAspects::COLOR,
            },
            &dst,
            TexelCopyBufferLayout {
                offset: u64::from(layer) * LAYER_BYTES,
                bytes_per_row: PITCH,
                rows_per_image: HEIGHT,
            },
        )
        .unwrap();
    }
    let ticket = e.readback_buffer(&dst, 0..size).unwrap();
    let id = PlanId {
        device: d.id(),
        ordinal: 0x7100 + u64::from(mask),
    };
    // SAFETY: this plan has one command step on the recording lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let work = e.finish().unwrap();
    // SAFETY: this work is consumed once, on its recording lane, and all resources stay live.
    let out = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = out else {
        panic!("view-index submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block_on(d.wait_completion(point)).unwrap();
    // SAFETY: the awaited completion covers the readback copy.
    unsafe { block_on(d.read_after(ticket, point)).unwrap().bytes }
}
