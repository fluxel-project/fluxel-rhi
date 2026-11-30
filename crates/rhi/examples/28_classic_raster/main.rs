//! Headless DX12 native-classic-raster demonstration.
//!
//! A three-control-point patch is tessellated, passed through a geometry stage,
//! and copied back. The center pixel proves that both optional classic stages
//! contributed to the final fragment value.

#[cfg(windows)]
#[path = "../utils/mod.rs"]
mod utils;

#[cfg(windows)]
const HLSL: &[u8] = include_bytes!("../assets/28_classic_raster/stages.hlsl");

#[cfg(windows)]
fn run() -> fluxel_rhi::api::Result<()> {
    use fluxel_rhi::api::*;
    use fluxel_rhi::dx12::Dx12Instance;
    use std::sync::Arc;

    let device = utils::block_on(Dx12Instance::new()?.open_default())?;
    let caps = device.capabilities();
    if !caps.geometry_shader || caps.max_tessellation_patch_control_points.unwrap_or(0) < 3 {
        println!("SKIP: DX12 geometry or tessellation stages are unsupported");
        return Ok(());
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .ok_or(Error::WrongLane)?
        .id;
    let shader = |entry: &str, stage| {
        utils::block_on(device.shader(ShaderDesc {
            label: Some(format!("28 classic {entry}")),
            format: ShaderFormat::Hlsl(60),
            bytes: Arc::from(HLSL),
            entries: vec![ShaderEntryPoint {
                name: entry.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
    };
    let layout = device.create_pipeline_layout(&PipelineLayoutDesc {
        label: None,
        groups: &[],
        push_constants: &[],
    })?;
    let pipeline = utils::block_on(device.raster_pipeline_with_stages(
        RasterPipelineWithStagesDesc {
            raster: RasterPipelineDesc {
                label: Some("28 tessellation and geometry".into()),
                layout,
                vertex: PipelineStage {
                    module: shader("vs", ShaderStage::Vertex)?,
                    entry: "vs".into(),
                    constants: vec![],
                },
                fragment: Some(PipelineStage {
                    module: shader("ps", ShaderStage::Fragment)?,
                    entry: "ps".into(),
                    constants: vec![],
                }),
                vertex_buffers: vec![],
                color_targets: vec![Some(ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: 15,
                })],
                primitive: PrimitiveState {
                    topology: PrimitiveTopology::PatchList(3),
                    strip_index_format: None,
                    front_face: FrontFace::Ccw,
                    cull_mode: CullMode::None,
                    polygon_mode: PolygonMode::Fill,
                    unclipped_depth: false,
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
            },
            geometry: Some(PipelineStage {
                module: shader("gs", ShaderStage::Geometry)?,
                entry: "gs".into(),
                constants: vec![],
            }),
            tessellation: Some(TessellationStages {
                control: PipelineStage {
                    module: shader("hs", ShaderStage::TessellationControl)?,
                    entry: "hs".into(),
                    constants: vec![("TESS_FACTOR".into(), SpecializationValue::U32(4))],
                },
                evaluation: PipelineStage {
                    module: shader("ds", ShaderStage::TessellationEvaluation)?,
                    entry: "ds".into(),
                    constants: vec![],
                },
            }),
            dynamic_depth_bias: None,
            stencil_masks: None,
        },
    ))?;
    let color = device.create_texture(&TextureDesc {
        label: Some("28 output".into()),
        dimension: TextureDimension::D2,
        extent: [32, 32, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
        view_formats: vec![],
    })?;
    let view = device.create_view(
        &color,
        &TextureViewDesc {
            format: TextureFormat::Rgba8Unorm,
            dimension: TextureViewDimension::D2,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers: 0..1,
        },
    )?;
    let readback = device.create_buffer(&BufferDesc {
        label: Some("28 readback".into()),
        size: 8192,
        usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        memory: MemoryClass::Readback,
    })?;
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
    let transition = |from, to, layout| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layout),
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane)?;
    encoder.transition_resources(&[transition(
        empty,
        render,
        (ImageLayout::Undefined, ImageLayout::ColorAttachment),
    )])?;
    let area = Rect {
        x: 0,
        y: 0,
        width: 32,
        height: 32,
    };
    let mut pass = encoder.begin_raster(&RasterPassDesc {
        label: Some("28 classic stages"),
        colors: &[Some(ColorAttachment {
            view: AttachmentView::Texture(&view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
            store: StoreOp::Store,
        })],
        depth_stencil: None,
        render_area: area,
        multiview_mask: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        secondary_inheritance: None,
    })?;
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 32.0,
        height: 32.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })?;
    pass.scissor(area)?;
    pass.set_pipeline(&pipeline)?;
    pass.draw(0..3, 0..1)?;
    pass.finish()?;
    encoder.transition_resources(&[transition(
        render,
        copy,
        (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
    )])?;
    encoder.texture_to_buffer(
        TextureRegion {
            texture: &color,
            mip: 0,
            origin: [0; 3],
            extent: [32, 32, 1],
            aspect: TextureAspects::COLOR,
        },
        &readback,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: 256,
            rows_per_image: 32,
        },
    )?;
    let ticket = encoder.readback_buffer(&readback, 0..8192)?;
    let work = encoder.finish()?;
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 28,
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
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        return Err(Error::InvalidState);
    };
    let point = receipt
        .checkpoints
        .into_iter()
        .find(|checkpoint| checkpoint.covers.lane_frontiers == vec![(lane, step)])
        .ok_or(Error::InvalidState)?
        .point;
    utils::block_on(device.wait_completion(&point))?;
    let bytes = unsafe { utils::block_on(device.read_after(ticket, &point))?.bytes };
    let pixel = &bytes[16 * 256 + 16 * 4..16 * 256 + 16 * 4 + 4];
    // The domain interpolation produces approximately 194 before the geometry
    // stage halves it. Bound both sides to distinguish that transform.
    if !(90..=104).contains(&pixel[0]) || pixel[1..] != [64, 0, 255] {
        return Err(Error::Backend(format!(
            "classic-stage readback mismatch: {pixel:?}"
        )));
    }
    println!("classic tessellation+geometry readback: {pixel:?}");
    Ok(())
}

#[cfg(windows)]
fn main() {
    if let Err(error) = run() {
        eprintln!("28_classic_raster: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("28_classic_raster requires DX12 on Windows");
    std::process::exit(1);
}
