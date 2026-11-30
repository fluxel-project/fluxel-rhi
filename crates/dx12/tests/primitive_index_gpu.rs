//! Rasterizer primitive-index coverage for standard and native shader routes.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const PRIMITIVE_INDEX: &str = SHADER_FEATURE_PRIMITIVE_INDEX;

#[test]
fn wgsl_raster_primitive_index_readback() {
    check_raster(
        ShaderFormat::Wgsl,
        include_bytes!("assets/primitive_index.wgsl"),
    );
}

#[test]
fn hlsl_raster_primitive_index_readback() {
    check_raster(
        ShaderFormat::Hlsl(60),
        include_bytes!("assets/primitive_index.hlsl"),
    );
}

#[test]
fn dxil_raster_primitive_index_readback() {
    check_raster(
        ShaderFormat::Dxil,
        include_bytes!("assets/primitive_index.dxil"),
    );
}

#[test]
fn mesh_pipeline_rejects_rasterizer_primitive_index() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(mesh) = device.mesh() else {
        println!("SKIP: DX12 mesh shader tier unavailable");
        return;
    };
    let shader = |bytes: &'static [u8], stage, primitive_index: bool| {
        block(
            device.shader(ShaderDesc {
                label: None,
                format: ShaderFormat::Dxil,
                bytes: Arc::from(bytes),
                entries: vec![ShaderEntryPoint {
                    name: "main".into(),
                    stage,
                    workgroup_size: None,
                }],
                required_features: primitive_index
                    .then(|| PRIMITIVE_INDEX.into())
                    .into_iter()
                    .collect(),
            }),
        )
        .unwrap()
    };
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let candidate = MeshPipelineDesc {
        layout,
        task: None,
        mesh: PipelineStage {
            module: shader(
                include_bytes!("assets/mesh/mesh.dxil"),
                ShaderStage::Mesh,
                false,
            ),
            entry: "main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader(
                include_bytes!("assets/primitive_index.dxil"),
                ShaderStage::Fragment,
                true,
            ),
            entry: "pixel".into(),
            constants: vec![],
        }),
        primitive: primitive_state(),
        targets: vec![Some(color_target())],
        depth_stencil: None,
        multisample: multisample(),
        cache: None,
    };
    let expected =
        Error::Unsupported("DX12 mesh shader cannot supply the rasterizer primitive index");
    assert_eq!(mesh.pipeline_support(&candidate), Err(expected.clone()));
    assert_eq!(block(mesh.create_pipeline(candidate)).err(), Some(expected));
}

fn check_raster(format: ShaderFormat, fragment_bytes: &'static [u8]) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().shader_primitive_index);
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
    let shader = |format, bytes: &'static [u8], name: &str, stage, required_features| {
        block(device.shader(ShaderDesc {
            label: None,
            format,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: name.into(),
                stage,
                workgroup_size: None,
            }],
            required_features,
        }))
        .unwrap()
    };
    let vertex = shader(
        ShaderFormat::Dxil,
        include_bytes!("assets/primitive_index_vertex.dxil"),
        "vertex",
        ShaderStage::Vertex,
        vec![],
    );
    let fragment = shader(
        format,
        fragment_bytes,
        "pixel",
        ShaderStage::Fragment,
        vec![PRIMITIVE_INDEX.into()],
    );
    let candidate = RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: vertex,
            entry: "vertex".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: fragment,
            entry: "pixel".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![],
        color_targets: vec![Some(color_target())],
        primitive: primitive_state(),
        depth_stencil: None,
        multisample: multisample(),
        multiview: None,
        cache: None,
    };
    device.raster_pipeline_support(&candidate).unwrap();
    let pipeline = block(device.raster_pipeline(candidate)).unwrap();
    let bytes = render(&device, lane, &pipeline, format_ordinal(format));
    let pixel = |x: usize, y: usize| {
        let offset = y * 256 + x * 4;
        &bytes[offset..offset + 4]
    };
    // Native DXIL positions put the wide bases on the bottom of the viewport.
    assert_eq!(pixel(2, 6), &[255, 0, 0, 255], "{format:?} left primitive");
    assert_eq!(pixel(6, 6), &[0, 255, 0, 255], "{format:?} right primitive");
    assert_eq!(pixel(2, 1), &[0, 0, 0, 255], "{format:?} clear pixel");
}

fn color_target() -> ColorTargetState {
    ColorTargetState {
        format: FORMAT,
        blend: None,
        write_mask: 15,
    }
}

fn primitive_state() -> PrimitiveState {
    PrimitiveState {
        topology: PrimitiveTopology::TriangleList,
        strip_index_format: None,
        front_face: FrontFace::Ccw,
        cull_mode: CullMode::None,
        unclipped_depth: false,
        polygon_mode: PolygonMode::Fill,
        conservative: false,
    }
}

fn multisample() -> MultisampleState {
    MultisampleState {
        count: 1,
        mask: u64::from(u32::MAX),
        alpha_to_coverage_enabled: false,
    }
}

fn format_ordinal(format: ShaderFormat) -> u64 {
    match format {
        ShaderFormat::Wgsl => 6101,
        ShaderFormat::Hlsl(_) => 6102,
        ShaderFormat::Dxil => 6103,
        _ => unreachable!("only portable or native raster formats are tested"),
    }
}

fn render(
    device: &Device<Dx12>,
    lane: LaneId,
    pipeline: &RasterPipeline<Dx12>,
    ordinal: u64,
) -> Vec<u8> {
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [8, 8, 1],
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
            size: 2048,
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
        load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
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
                width: 8,
                height: 8,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.draw(0..6, 0..1).unwrap();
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
                extent: [8, 8, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 8,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..2048).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: one compiled step executes the recorded commands on their graphics lane.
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
    // SAFETY: the command buffer is submitted exactly once with its originating plan step.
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
        panic!("primitive-index submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: the completed point covers the texture copy and its readback ticket.
    unsafe { block(device.read_after(ticket, point)).unwrap().bytes }
}
