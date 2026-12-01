//! Real-GPU coverage for independently masked front and back stencil faces.

use super::face_references::{
    FACE_SHADER_WGSL, FORMAT, HEIGHT, PITCH, SIZE, WIDTH, stencil_pipeline_desc,
};
use super::*;

#[test]
fn stencil_masks_apply_independent_read_and_write_masks_to_both_faces() {
    let device = block_on(VulkanInstance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().stencil_masks_per_face);
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let shader = block_on(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(FACE_SHADER_WGSL),
            entries: [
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
            ]
            .into(),
            required_features: vec![],
        }),
    )
    .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let face = StencilFaceState {
        compare: CompareFunction::Always,
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Replace,
    };
    let desc = |read_mask, write_mask, compare| {
        stencil_pipeline_desc(
            layout.clone(),
            shader.clone(),
            StencilFaceState { compare, ..face },
            StencilFaceState { compare, ..face },
            read_mask,
            write_mask,
        )
    };
    let seed = block_on(device.raster_pipeline(desc(0xff, 0xff, CompareFunction::Always))).unwrap();
    // The legacy masks are deliberately zero. The explicit masks below must
    // override them, otherwise neither face can pass or replace any bits.
    let masked = block_on(device.raster_pipeline_with_stencil_masks(
        desc(0, 0, CompareFunction::Equal),
        StencilMasks {
            front_read: 0xf0,
            front_write: 0x0f,
            back_read: 0x0f,
            back_write: 0xf0,
        },
        None,
    ))
    .unwrap();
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
                aspects: TextureAspects::STENCIL,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let scope = |stages, accesses| TextureUses { stages, accesses };
    let render = scope(
        StageMask::FRAGMENT,
        AccessMask::STENCIL_READ | AccessMask::STENCIL_WRITE,
    );
    let transition = |from, to, layouts| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::STENCIL,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[transition(
            scope(StageMask::EMPTY, AccessMask::EMPTY),
            render,
            (ImageLayout::Undefined, ImageLayout::DepthStencilAttachment),
        )])
        .unwrap();
    let half = |side| Rect {
        x: side * WIDTH / 2,
        y: 0,
        width: WIDTH / 2,
        height: HEIGHT,
    };
    let viewport = Viewport {
        x: 0.0,
        y: 0.0,
        width: WIDTH as f32,
        height: HEIGHT as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let pass_desc = |stencil_read_only| RasterPassDesc {
        label: None,
        colors: &[],
        depth_stencil: Some(DepthStencilAttachment {
            view: AttachmentView::Texture(&view),
            depth: None,
            stencil: Some((
                if stencil_read_only {
                    LoadOp::Load
                } else {
                    LoadOp::Clear(0)
                },
                StoreOp::Store,
            )),
            depth_read_only: false,
            stencil_read_only,
        }),
        render_area: Rect {
            x: 0,
            y: 0,
            width: WIDTH,
            height: HEIGHT,
        },
        multiview_mask: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        secondary_inheritance: None,
    };
    {
        // The explicit masks make this pipeline writable despite both legacy masks being zero.
        let mut rejected = device.encoder(lane).unwrap();
        let mut pass = rejected.begin_raster(&pass_desc(true)).unwrap();
        assert_eq!(pass.set_pipeline(&masked), Err(Error::InvalidState));
    }
    let mut pass = encoder.begin_raster(&pass_desc(false)).unwrap();
    pass.viewport(viewport).unwrap();
    pass.set_pipeline(&seed).unwrap();
    pass.stencil_reference_faces(0x12, 0x34).unwrap();
    for side in 0..2 {
        pass.scissor(half(side)).unwrap();
        pass.draw(side * 3..(side + 1) * 3, 0..1).unwrap();
    }
    pass.set_pipeline(&masked).unwrap();
    pass.stencil_reference_faces(0x1f, 0xb4).unwrap();
    for side in 0..2 {
        pass.scissor(half(side)).unwrap();
        pass.draw(side * 3..(side + 1) * 3, 0..1).unwrap();
    }
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            render,
            scope(StageMask::COPY, AccessMask::COPY_READ),
            (ImageLayout::DepthStencilAttachment, ImageLayout::CopySrc),
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [WIDTH, HEIGHT, 1],
                aspect: TextureAspects::STENCIL,
            },
            &output,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: PITCH,
                rows_per_image: HEIGHT,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..SIZE).unwrap();
    // SAFETY: the one command step is recorded for this graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 755326,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: this submission consumes the encoder exactly once.
    let submitted = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = submitted else {
        panic!("submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block_on(device.wait_completion(point)).unwrap();
    // SAFETY: the completed graphics step covers the readback ticket.
    let bytes = unsafe { block_on(device.read_after(ticket, point)).unwrap().bytes };
    for row in 0..HEIGHT as usize {
        let row = &bytes[row * PITCH as usize..row * PITCH as usize + WIDTH as usize];
        assert_eq!(row[..WIDTH as usize / 2], [0x1f; WIDTH as usize / 2]);
        assert_eq!(row[WIDTH as usize / 2..], [0xb4; WIDTH as usize / 2]);
    }
}
