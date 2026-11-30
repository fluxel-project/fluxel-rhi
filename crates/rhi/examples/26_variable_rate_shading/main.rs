//! Headless DX12 variable-rate-shading readback proof.
//!
//! A WGSL fragment shader colors every pixel from `@builtin(position)`.  The
//! fine draw therefore has distinct neighboring values.  The same draw with
//! an explicit 2×2 shading rate replicates one coarse invocation over its
//! first 2×2 block, which is observed directly through a readback buffer.
//! This is a bounded per-draw VRS operation; it neither owns a rate-image
//! policy nor performs automatic synchronization.

#[cfg(windows)]
#[path = "../utils/mod.rs"]
mod utils;

#[cfg(windows)]
const SHADER: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let vertices = array<vec2<f32>, 3>(
        vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0),
    );
    return vec4(vertices[index], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4(position.x / 4.0, position.y / 4.0, 0.0, 1.0);
}
"#;

#[cfg(windows)]
fn run() -> fluxel_rhi::api::Result<()> {
    use fluxel_rhi::api::*;
    use fluxel_rhi::dx12::Dx12Instance;
    use std::sync::Arc;

    let device = utils::block_on(Dx12Instance::new()?.open_default())?;
    let Some(shading_rate) = device.shading_rate() else {
        println!("SKIP: variable rate shading is unsupported on this DX12 device");
        return Ok(());
    };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .ok_or(Error::WrongLane)?
        .id;
    let shader = utils::block_on(device.shader(ShaderDesc {
        label: Some("26_variable_rate_shading WGSL".into()),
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
        label: Some("26_variable_rate_shading position pipeline".into()),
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
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }))?;
    let make_texture = |label: &str| {
        device.create_texture(&TextureDesc {
            label: Some(label.into()),
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
    };
    let fine = make_texture("26 fine shading output")?;
    let coarse = make_texture("26 coarse shading output")?;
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
    let fine_view = make_view(&fine)?;
    let coarse_view = make_view(&coarse)?;
    // A 4×4 RGBA8 copy has four 256-byte rows on DX12, so the two footprints
    // occupy 1024 bytes each despite carrying only 16 texels.
    let readback = device.create_buffer(&BufferDesc {
        label: Some("26 variable-rate-shading readback".into()),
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
    for texture in [&fine, &coarse] {
        transition(
            &mut encoder,
            texture,
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )?;
    }
    let draw = |encoder: &mut CommandEncoder<_>, view: &TextureView<_>, rate| -> Result<()> {
        let colors = [Some(ColorAttachment {
            view: AttachmentView::Texture(view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
            store: StoreOp::Store,
        })];
        let mut pass = encoder.begin_raster(&RasterPassDesc {
            label: Some("26 VRS position draw".into()),
            colors: &colors,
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
        if let Some(rate) = rate {
            shading_rate.set_rate(&mut pass, rate)?;
        }
        pass.draw(0..3, 0..1)?;
        pass.finish()
    };
    draw(&mut encoder, &fine_view, None)?;
    draw(&mut encoder, &coarse_view, Some(ShadingRate::X2Y2))?;
    for (texture, offset) in [(&fine, 0), (&coarse, 1024)] {
        transition(
            &mut encoder,
            texture,
            render,
            copy_read,
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )?;
        encoder.texture_to_buffer(
            TextureRegion {
                texture,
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
    // SAFETY: this plan contains the sole graphics command step and consumes
    // the work recorded for it exactly once.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 26,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: `work` belongs to `step` and this is its only submission.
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
    // SAFETY: `point` covers the texture copies that wrote this ticket.
    let bytes = unsafe { utils::block_on(device.read_after(ticket, point))?.bytes };
    let block = |base| {
        [base, base + 4, base + 256, base + 260].map(|offset| {
            [
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]
        })
    };
    let fine_block = block(0);
    let coarse_block = block(1024);
    if fine_block.iter().all(|pixel| pixel == &fine_block[0]) {
        return Err(Error::Backend(
            "fine shading unexpectedly produced a uniform 2x2 position block".into(),
        ));
    }
    if coarse_block.iter().any(|pixel| pixel != &coarse_block[0]) {
        return Err(Error::Backend(format!(
            "2x2 shading rate did not replicate its first coarse block: {coarse_block:?}"
        )));
    }
    if fine_block == coarse_block {
        return Err(Error::Backend(
            "fine and 2x2 shading-rate readbacks are indistinguishable".into(),
        ));
    }
    println!("VRS fine 2x2={fine_block:?}; X2Y2 coarse 2x2={coarse_block:?}");
    Ok(())
}

#[cfg(windows)]
fn main() {
    if let Err(error) = run() {
        eprintln!("26_variable_rate_shading: {error}");
        std::process::exit(1);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("26_variable_rate_shading requires DX12 on Windows");
    std::process::exit(1);
}
