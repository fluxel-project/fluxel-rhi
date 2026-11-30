//! Independent RGB and alpha readback with DX12's second blend source.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;

#[test]
fn wgsl_dual_source_alpha_readback() {
    check(
        ShaderFormat::Wgsl,
        include_bytes!("assets/dual_source_alpha.wgsl"),
    );
}

#[test]
fn hlsl_dual_source_alpha_readback() {
    check(
        ShaderFormat::Hlsl(60),
        include_bytes!("assets/dual_source_alpha.hlsl"),
    );
}

#[test]
fn stripped_dxil_dual_source_alpha_readback() {
    check(
        ShaderFormat::Dxil,
        include_bytes!("assets/dual_source_alpha.dxil"),
    );
}

fn check(format: ShaderFormat, fragment_bytes: &'static [u8]) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let make_stage = |format, bytes: &'static [u8], stage, name: &str| {
        let module = block(device.shader(ShaderDesc {
            label: None,
            format,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: name.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap();
        PipelineStage {
            module,
            entry: name.into(),
            constants: vec![],
        }
    };
    let vertex = make_stage(
        ShaderFormat::Dxil,
        include_bytes!("assets/dual_source_alpha_vertex.dxil"),
        ShaderStage::Vertex,
        "vertex",
    );
    let fragment = make_stage(format, fragment_bytes, ShaderStage::Fragment, "pixel");
    let add = |src_factor, dst_factor| BlendComponent {
        src_factor,
        dst_factor,
        operation: BlendOperation::Add,
    };
    let source = add(BlendFactor::Src1Alpha, BlendFactor::OneMinusSrc1Alpha);
    let inverse = add(BlendFactor::OneMinusSrc1Alpha, BlendFactor::Src1Alpha);
    let one = add(BlendFactor::One, BlendFactor::One);
    let desc = |color, alpha| RasterPipelineDesc {
        label: None,
        layout: layout.clone(),
        vertex: vertex.clone(),
        fragment: Some(fragment.clone()),
        vertex_buffers: vec![],
        color_targets: vec![Some(ColorTargetState {
            format: FORMAT,
            blend: Some(BlendState { color, alpha }),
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
    };

    // Source 0 = (1, 0, 0.5, 0.5), destination = (0, 1, 0, 0).
    // Source 1 alpha is 0.25 and distinct from every source 1 color channel.
    // RGB and alpha intentionally use opposite factor directions.
    let min = BlendComponent {
        operation: BlendOperation::Min,
        ..one
    };
    let max = BlendComponent {
        operation: BlendOperation::Max,
        ..one
    };
    for (ordinal, (name, color, alpha, expected)) in [
        ("Src1Alpha", source, inverse, [64, 191, 32, 96]),
        ("OneMinusSrc1Alpha", inverse, source, [191, 64, 96, 32]),
        ("RGB Min, dual-source alpha", min, inverse, [0, 0, 0, 96]),
        (
            "dual-source RGB, alpha Max",
            source,
            max,
            [64, 191, 32, 128],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let candidate = desc(color, alpha);
        device.raster_pipeline_support(&candidate).unwrap();
        let pipeline = block(device.raster_pipeline(candidate)).unwrap();
        let actual = render(&device, lane, &pipeline, ordinal as u64 + 1);
        assert_eq!(actual, expected, "{format:?} with {name}");
        println!("{format:?} with {name}: {actual:?}");
    }

    for operation in [BlendOperation::Min, BlendOperation::Max] {
        let invalid = BlendComponent {
            operation,
            ..source
        };
        for (color, alpha) in [(invalid, one), (one, invalid)] {
            let candidate = desc(color, alpha);
            assert!(matches!(
                device.raster_pipeline_support(&candidate),
                Err(Error::Unsupported(
                    "DX12 dual source blend min/max operation"
                ))
            ));
            assert!(matches!(
                block(device.raster_pipeline(candidate)),
                Err(Error::Unsupported(
                    "DX12 dual source blend min/max operation"
                ))
            ));
        }
    }
}

fn render(
    device: &Device<Dx12>,
    lane: LaneId,
    pipeline: &RasterPipeline<Dx12>,
    ordinal: u64,
) -> [u8; 4] {
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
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
            size: 256,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let usage = |stages, accesses| TextureUses { stages, accesses };
    let empty = usage(StageMask::EMPTY, AccessMask::EMPTY);
    let render = usage(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE);
    let copy = usage(StageMask::COPY, AccessMask::COPY_READ);
    let transition = |from, to, layout| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layout),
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
    let attachments = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0, 1.0, 0.0, 0.0])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &attachments,
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: 1,
                height: 1,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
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
                extent: [1, 1, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 1,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..256).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: a single step executes on the graphics lane used for recording.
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
    // SAFETY: the recorded pass and copy are submitted once on that lane.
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
        panic!("dual-source submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: the checkpoint covers the copy and its readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    bytes[..4].try_into().unwrap()
}
