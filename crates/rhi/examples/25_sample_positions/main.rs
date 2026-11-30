//! Headless DX12 proof that programmable sample positions alter 4× MSAA coverage.
//!
//! The same narrow WGSL triangle is rendered twice on one device.  The first
//! sample pattern puts one location on its covered side, while the second puts
//! two there.  Resolving the two MSAA targets therefore produces red values
//! 64 and 128 at the tested pixel.  The example owns all transitions and waits
//! only for the completion point covering its one explicit submission.

#[cfg(windows)]
#[path = "../utils/mod.rs"]
mod utils;

#[cfg(windows)]
const SHADER: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let vertices = array<vec2<f32>, 6>(
        vec2(-1.0, 1.0), vec2(-0.75, 1.0), vec2(-1.0, -1.0),
        vec2(-1.0, -1.0), vec2(-0.75, 1.0), vec2(-0.75, -1.0),
    );
    return vec4(vertices[index], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4(1.0, 0.0, 0.0, 1.0);
}
"#;

#[cfg(windows)]
fn run() -> fluxel_rhi::api::Result<()> {
    use fluxel_rhi::api::*;
    use fluxel_rhi::dx12::Dx12Instance;
    use std::sync::Arc;

    let device = utils::block_on(Dx12Instance::new()?.open_default())?;
    let Some(positions) = device.programmable_sample_positions() else {
        println!("SKIP: programmable sample positions are unsupported on this DX12 device");
        return Ok(());
    };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .ok_or(Error::WrongLane)?
        .id;
    let shader = utils::block_on(device.shader(ShaderDesc {
        label: Some("25_sample_positions WGSL".into()),
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SHADER.as_bytes()),
        entries: vec![
            ShaderEntryPoint {
                name: "vs_main".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            },
            ShaderEntryPoint {
                name: "fs_main".into(),
                stage: ShaderStage::Fragment,
                workgroup_size: None,
            },
        ],
        required_features: vec![],
    }))?;
    let format = TextureFormat::Rgba8Unorm;
    let pipeline = utils::block_on(device.raster_pipeline(RasterPipelineDesc {
        label: Some("25_sample_positions coverage pipeline".into()),
        layout: device.create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })?,
        vertex: PipelineStage {
            module: shader.clone(),
            entry: "vs_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader,
            entry: "fs_main".into(),
            constants: vec![],
        }),
        vertex_buffers: vec![],
        color_targets: vec![Some(ColorTargetState {
            format,
            blend: None,
            write_mask: 15,
        })],
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            polygon_mode: PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: None,
        multisample: MultisampleState {
            count: 4,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }))?;
    let make_texture = |label: &str, samples, usage| {
        device.create_texture(&TextureDesc {
            label: Some(label.into()),
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples,
            usage,
            view_formats: vec![],
        })
    };
    let make_view = |texture: &Texture<_>| {
        device.create_view(
            texture,
            &TextureViewDesc {
                format,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
    };
    let low_msaa = make_texture("25 low-pattern MSAA", 4, TextureUsage::RENDER_ATTACHMENT)?;
    let high_msaa = make_texture("25 high-pattern MSAA", 4, TextureUsage::RENDER_ATTACHMENT)?;
    let low_resolve = make_texture(
        "25 low-pattern resolve",
        1,
        TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
    )?;
    let high_resolve = make_texture(
        "25 high-pattern resolve",
        1,
        TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
    )?;
    let low_view = make_view(&low_msaa)?;
    let high_view = make_view(&high_msaa)?;
    let low_resolve_view = make_view(&low_resolve)?;
    let high_resolve_view = make_view(&high_resolve)?;
    let readback = device.create_buffer(&BufferDesc {
        label: Some("25 sample-position resolves".into()),
        // Each 4×4 RGBA8 copy uses four 256-byte rows. Keep the two native
        // footprints disjoint rather than treating their 16 texels as packed.
        size: 2048,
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
    let copy_read = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut encoder = device.encoder(lane)?;
    let transition = |encoder: &mut CommandEncoder<_>, texture: &Texture<_>, from, to, layouts| {
        encoder.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })])
    };
    for (msaa, resolved) in [(&low_msaa, &low_resolve), (&high_msaa, &high_resolve)] {
        transition(
            &mut encoder,
            msaa,
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )?;
        transition(
            &mut encoder,
            resolved,
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )?;
        transition(
            &mut encoder,
            resolved,
            render,
            render,
            (ImageLayout::ColorAttachment, ImageLayout::ResolveDst),
        )?;
    }
    let low_pattern = [
        SamplePosition { x: -4, y: -4 },
        SamplePosition { x: 1, y: -4 },
        SamplePosition { x: 3, y: 2 },
        SamplePosition { x: 6, y: 5 },
    ];
    let high_pattern = [
        SamplePosition { x: -6, y: -4 },
        SamplePosition { x: -2, y: -1 },
        SamplePosition { x: 2, y: 2 },
        SamplePosition { x: 6, y: 5 },
    ];
    let draw = |encoder: &mut CommandEncoder<_>, pattern, color, resolve| -> Result<()> {
        positions.set(
            encoder,
            Some(SamplePositionPattern {
                samples_per_pixel: 4,
                pixel_count: 1,
                positions: pattern,
            }),
        )?;
        let mut pass = encoder.begin_raster(&RasterPassDesc {
            label: Some("25 programmable-coverage draw".into()),
            colors: &[Some(ColorAttachment {
                view: AttachmentView::Texture(color),
                resolve_target: Some(AttachmentView::Texture(resolve)),
                load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
                store: StoreOp::Store,
            })],
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: 4,
                height: 4,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })?;
        pass.set_pipeline(&pipeline)?;
        pass.draw(0..6, 0..1)?;
        pass.finish()
    };
    draw(&mut encoder, &low_pattern, &low_view, &low_resolve_view)?;
    draw(&mut encoder, &high_pattern, &high_view, &high_resolve_view)?;
    positions.set(&mut encoder, None)?;
    for (resolved, offset) in [(&low_resolve, 0), (&high_resolve, 1024)] {
        transition(
            &mut encoder,
            resolved,
            render,
            copy_read,
            (ImageLayout::ResolveDst, ImageLayout::CopySrc),
        )?;
        encoder.texture_to_buffer(
            TextureRegion {
                texture: resolved,
                mip: 0,
                origin: [0, 0, 0],
                extent: [4, 4, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset,
                bytes_per_row: 256,
                rows_per_image: 4,
            },
        )?;
    }
    let ticket = encoder.readback_buffer(&readback, 0..2048)?;
    let work = encoder.finish()?;
    // SAFETY: the plan contains one graphics command step and the work is
    // consumed exactly once by the matching concrete DX12 queue.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 25,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: this packet consumes only the work recorded for `step` above.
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
        let _ = utils::block_on(device.wait_idle());
        return Err(Error::InvalidState);
    };
    let point = &receipt
        .checkpoints
        .into_iter()
        .find(|checkpoint| checkpoint.covers.lane_frontiers == vec![(lane, step)])
        .ok_or(Error::InvalidState)?
        .point;
    utils::block_on(device.wait_completion(point))?;
    // SAFETY: `point` covers the single command step that wrote `ticket`.
    let bytes = unsafe { utils::block_on(device.read_after(ticket, point))?.bytes };
    let low_red = bytes[0];
    let high_red = bytes[1024];
    if (low_red, high_red) != (64, 128) {
        return Err(Error::Backend(format!(
            "programmed sample coverage mismatch: low={low_red}, high={high_red}, expected 64/128"
        )));
    }
    println!(
        "4x MSAA programmed sample coverage resolved to low={low_red}, high={high_red} on {:?}",
        positions.tier()
    );
    Ok(())
}

#[cfg(windows)]
fn main() {
    if let Err(error) = run() {
        eprintln!("25_sample_positions: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("25_sample_positions requires DX12 on Windows");
    std::process::exit(1);
}
