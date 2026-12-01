//! Native front and back stencil references in inline and secondary draws.

use super::*;
use fluxel_rhi_vulkan::Vulkan;

pub(crate) const WIDTH: u32 = 16;
pub(crate) const HEIGHT: u32 = 8;
pub(crate) const PITCH: u32 = 256;
pub(crate) const SIZE: u64 = (PITCH * HEIGHT) as u64;
pub(crate) const FORMAT: TextureFormat = TextureFormat::Stencil8;
pub(crate) const FACE_SHADER_WGSL: &[u8] = br#"
@vertex fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    let positions = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
    let reverse = array(0u, 2u, 1u);
    let index = select(vertex % 3u, reverse[vertex % 3u], vertex >= 3u);
    return vec4f(positions[index], 0, 1);
}
@fragment fn fs() {}
"#;

pub(crate) fn stencil_pipeline_desc(
    layout: PipelineLayout<Vulkan>,
    shader: Shader<Vulkan>,
    front: StencilFaceState,
    back: StencilFaceState,
    read_mask: u32,
    write_mask: u32,
) -> RasterPipelineDesc<Vulkan> {
    let stage = |entry: &str| PipelineStage {
        module: shader.clone(),
        entry: entry.into(),
        constants: vec![],
    };
    RasterPipelineDesc {
        label: None,
        layout,
        vertex: stage("vs"),
        fragment: Some(stage("fs")),
        vertex_buffers: vec![],
        color_targets: vec![],
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(DepthStencilState {
            format: FORMAT,
            depth_write_enabled: false,
            depth_compare: CompareFunction::Always,
            stencil_front: front,
            stencil_back: back,
            stencil_read_mask: read_mask,
            stencil_write_mask: write_mask,
            depth_bias_constant: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        }),
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }
}

#[test]
fn inline_and_secondary_stencil_references_preserve_both_faces() {
    let device = block_on(VulkanInstance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let stages = [("vs", ShaderStage::Vertex), ("fs", ShaderStage::Fragment)];
    let shader = block_on(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(FACE_SHADER_WGSL),
            entries: stages
                .iter()
                .map(|&(name, stage)| ShaderEntryPoint {
                    name: name.into(),
                    stage,
                    workgroup_size: None,
                })
                .collect(),
            required_features: vec![],
        }),
    )
    .unwrap();
    let stencil = StencilFaceState {
        compare: CompareFunction::Always,
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Replace,
    };
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = block_on(device.raster_pipeline(stencil_pipeline_desc(
        layout, shader, stencil, stencil, 0xff, 0xff,
    )))
    .unwrap();

    let rect = |x, width| Rect {
        x,
        y: 0,
        width,
        height: HEIGHT,
    };
    let domain = device.secondary().unwrap();
    assert!(device.capabilities().stencil_reference_per_face);
    assert!(domain.supports_stencil_reference_per_face());
    let signature = SecondaryRasterDesc {
        color_formats: vec![],
        depth_stencil_format: Some(FORMAT),
        samples: 1,
        multiview_mask: None,
    };
    let viewport = Viewport {
        x: 0.,
        y: 0.,
        width: WIDTH as f32,
        height: HEIGHT as f32,
        min_depth: 0.,
        max_depth: 1.,
    };
    let record_secondary = |per_face| {
        let mut secondary = domain.begin(&signature).unwrap();
        secondary.set_pipeline(&pipeline).unwrap();
        secondary.viewport(viewport).unwrap();
        if per_face {
            secondary.stencil_reference_faces(0x3001b, 0x600a4).unwrap();
        } else {
            secondary.stencil_reference(0x90033).unwrap();
        }
        for side in 0..2 {
            secondary
                .scissor(rect(side * WIDTH / 2, WIDTH / 2))
                .unwrap();
            secondary.draw(3 * side..3 * (side + 1), 0..1).unwrap();
        }
        domain.finish(secondary).unwrap()
    };
    let per_face = record_secondary(true);
    let shared = record_secondary(false);
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE * 3,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    for (index, secondary) in [None, Some(&per_face), Some(&shared)]
        .into_iter()
        .enumerate()
    {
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
        let scope = |stages, accesses| TextureUses { stages, accesses };
        let render = scope(StageMask::FRAGMENT, AccessMask::STENCIL_WRITE);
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
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &[],
                depth_stencil: Some(DepthStencilAttachment {
                    view: AttachmentView::Texture(&view),
                    depth: None,
                    stencil: Some((LoadOp::Clear(0), StoreOp::Store)),
                    depth_read_only: false,
                    stencil_read_only: false,
                }),
                render_area: rect(0, WIDTH),
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: secondary.map(|_| signature.clone()),
            })
            .unwrap();
        if let Some(work) = secondary {
            domain.execute(&mut pass, work).unwrap();
        } else {
            pass.set_pipeline(&pipeline).unwrap();
            pass.viewport(viewport).unwrap();
            pass.stencil_reference_faces(0x10043, 0x20095).unwrap();
            for side in 0..2 {
                pass.scissor(rect(side * WIDTH / 2, WIDTH / 2)).unwrap();
                pass.draw(3 * side..3 * (side + 1), 0..1).unwrap();
            }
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
                    offset: index as u64 * SIZE,
                    bytes_per_row: PITCH,
                    rows_per_image: HEIGHT,
                },
            )
            .unwrap();
    }
    let ticket = encoder.readback_buffer(&output, 0..SIZE * 3).unwrap();
    // SAFETY: the single command step uses the same graphics lane as the encoder.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 755322,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the one-shot work is bound to its recording lane.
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
    // SAFETY: the graphics checkpoint covers the readback ticket.
    let bytes = unsafe { block_on(device.read_after(ticket, point)).unwrap().bytes };
    for (index, values) in [[0x43, 0x95], [0x1b, 0xa4], [0x33, 0x33]]
        .into_iter()
        .enumerate()
    {
        for row in 0..HEIGHT as usize {
            let offset = index * SIZE as usize + row * PITCH as usize;
            let data = &bytes[offset..offset + WIDTH as usize];
            assert_eq!(data[..WIDTH as usize / 2], [values[0]; WIDTH as usize / 2]);
            assert_eq!(data[WIDTH as usize / 2..], [values[1]; WIDTH as usize / 2]);
        }
    }
}
