//! Native mesh-pipeline front and back stencil-mask readback regression.

use super::support::block_on;
use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::VulkanInstance;
use std::sync::Arc;

const WIDTH: u32 = 16;
const HEIGHT: u32 = 8;
const PITCH: u32 = 256;
const STENCIL_SIZE: u64 = (PITCH * HEIGHT) as u64;
const COLOR_OFFSET: u64 = STENCIL_SIZE;
const FORMAT: TextureFormat = TextureFormat::Stencil8;

#[test]
fn mesh_stencil_masks_preserve_independent_front_and_back_reads_and_writes() {
    let device = block_on(VulkanInstance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.mesh {
        eprintln!("SKIP: mesh shader tier unavailable");
        return;
    }
    assert!(
        caps.stencil_masks_per_face,
        "a mesh-capable Vulkan adapter must publish independent stencil masks"
    );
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
    let mesh_shader = shader(
        &device,
        include_bytes!("../assets/mesh/per_face_stencil.spv").to_vec(),
        "main",
        ShaderStage::Mesh,
    );
    let fragment_shader = shader(
        &device,
        include_bytes!("../assets/mesh/pixel.spv").to_vec(),
        "main",
        ShaderStage::Fragment,
    );
    let stage = |module| PipelineStage {
        module,
        entry: "main".into(),
        constants: vec![],
    };
    let stencil_write = StencilFaceState {
        compare: CompareFunction::Always,
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Replace,
    };
    let stencil_compare = StencilFaceState {
        compare: CompareFunction::Equal,
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        // Zero per-face write masks make this a logical read-only pass even
        // though the legacy operation requests Replace.
        pass: StencilOperation::Replace,
    };
    let descriptor = |face: StencilFaceState, color: bool| MeshPipelineDesc {
        layout: layout.clone(),
        task: None,
        mesh: stage(mesh_shader.clone()),
        fragment: color.then(|| stage(fragment_shader.clone())),
        targets: color
            .then(|| {
                vec![Some(ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: 15,
                })]
            })
            .unwrap_or_default(),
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
            stencil_front: face,
            stencil_back: face,
            stencil_read_mask: 0xff,
            stencil_write_mask: 0xff,
            depth_bias_constant: 0,
            depth_bias_slope_scale: 0.,
            depth_bias_clamp: 0.,
        }),
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        cache: None,
    };
    let mesh = device.mesh().unwrap();
    let writer = block_on(mesh.create_pipeline_with_stencil_masks(
        descriptor(stencil_write, false),
        StencilMasks {
            front_read: 0xff,
            front_write: 0x0f,
            back_read: 0xff,
            back_write: 0xf0,
        },
    ))
    .unwrap();
    let reader = block_on(mesh.create_pipeline_with_stencil_masks(
        descriptor(stencil_compare, true),
        StencilMasks {
            front_read: 0x0f,
            front_write: 0,
            back_read: 0xf0,
            back_write: 0,
        },
    ))
    .unwrap();
    let stencil = texture(
        &device,
        FORMAT,
        TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
    );
    let stencil_view = device
        .create_view(
            &stencil,
            &TextureViewDesc {
                format: FORMAT,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::STENCIL,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let color = texture(
        &device,
        TextureFormat::Rgba8Unorm,
        TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
    );
    let color_view = device
        .create_view(
            &color,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: COLOR_OFFSET + STENCIL_SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let scope = |stages, accesses| TextureUses { stages, accesses };
    let stencil_write_use = scope(StageMask::FRAGMENT, AccessMask::STENCIL_WRITE);
    let stencil_read_store_use = scope(
        StageMask::FRAGMENT,
        AccessMask::STENCIL_READ | AccessMask::STENCIL_WRITE,
    );
    let color_write = scope(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE);
    let copy = scope(StageMask::COPY, AccessMask::COPY_READ);
    let viewport = Viewport {
        x: 0.,
        y: 0.,
        width: WIDTH as f32,
        height: HEIGHT as f32,
        min_depth: 0.,
        max_depth: 1.,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[
            transition(
                &stencil,
                TextureAspects::STENCIL,
                scope(StageMask::EMPTY, AccessMask::EMPTY),
                stencil_write_use,
                (ImageLayout::Undefined, ImageLayout::DepthStencilAttachment),
            ),
            transition(
                &color,
                TextureAspects::COLOR,
                scope(StageMask::EMPTY, AccessMask::EMPTY),
                color_write,
                (ImageLayout::Undefined, ImageLayout::ColorAttachment),
            ),
        ])
        .unwrap();
    {
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &[],
                depth_stencil: Some(DepthStencilAttachment {
                    view: AttachmentView::Texture(&stencil_view),
                    depth: None,
                    stencil: Some((LoadOp::Clear(0), StoreOp::Store)),
                    depth_read_only: false,
                    stencil_read_only: false,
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
            })
            .unwrap();
        pass.viewport(viewport).unwrap();
        pass.scissor(Rect {
            x: 0,
            y: 0,
            width: WIDTH,
            height: HEIGHT,
        })
        .unwrap();
        mesh.bind_pipeline(&mut pass, &writer).unwrap();
        pass.stencil_reference_faces(0x5a, 0xa5).unwrap();
        mesh.dispatch(&mut pass, [1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[transition(
            &stencil,
            TextureAspects::STENCIL,
            stencil_write_use,
            stencil_read_store_use,
            (
                ImageLayout::DepthStencilAttachment,
                ImageLayout::DepthReadOnly,
            ),
        )])
        .unwrap();
    {
        let colors = [Some(ColorAttachment {
            view: AttachmentView::Texture(&color_view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0., 0., 0., 1.])),
            store: StoreOp::Store,
        })];
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &colors,
                depth_stencil: Some(DepthStencilAttachment {
                    view: AttachmentView::Texture(&stencil_view),
                    depth: None,
                    stencil: Some((LoadOp::Load, StoreOp::Store)),
                    depth_read_only: false,
                    stencil_read_only: true,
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
            })
            .unwrap();
        pass.viewport(viewport).unwrap();
        pass.scissor(Rect {
            x: 0,
            y: 0,
            width: WIDTH,
            height: HEIGHT,
        })
        .unwrap();
        mesh.bind_pipeline(&mut pass, &reader).unwrap();
        // The ignored bits differ from the stored values. A shared or full
        // read mask would reject at least one face.
        pass.stencil_reference_faces(0xba, 0xa7).unwrap();
        mesh.dispatch(&mut pass, [1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[
            transition(
                &stencil,
                TextureAspects::STENCIL,
                stencil_read_store_use,
                copy,
                (ImageLayout::DepthReadOnly, ImageLayout::CopySrc),
            ),
            transition(
                &color,
                TextureAspects::COLOR,
                color_write,
                copy,
                (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
            ),
        ])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &stencil,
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
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &color,
                mip: 0,
                origin: [0, 0, 0],
                extent: [WIDTH, HEIGHT, 1],
                aspect: TextureAspects::COLOR,
            },
            &output,
            TexelCopyBufferLayout {
                offset: COLOR_OFFSET,
                bytes_per_row: PITCH,
                rows_per_image: HEIGHT,
            },
        )
        .unwrap();
    let ticket = encoder
        .readback_buffer(&output, 0..COLOR_OFFSET + STENCIL_SIZE)
        .unwrap();
    // SAFETY: the one-step plan consumes this graphics-lane recording once.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 755_328,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the submission uses its recording lane and plan exactly once.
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
    // SAFETY: the completed graphics point covers the readback ticket.
    let bytes = unsafe { block_on(device.read_after(ticket, point)).unwrap().bytes };
    for row in 0..HEIGHT as usize {
        let stencil_row = &bytes[row * PITCH as usize..row * PITCH as usize + WIDTH as usize];
        assert_eq!(
            stencil_row[..WIDTH as usize / 2],
            [0x0a; WIDTH as usize / 2]
        );
        assert_eq!(
            stencil_row[WIDTH as usize / 2..],
            [0xa0; WIDTH as usize / 2]
        );
        let color_row = COLOR_OFFSET as usize + row * PITCH as usize;
        for pixel in 0..WIDTH as usize {
            assert_eq!(
                &bytes[color_row + pixel * 4..color_row + pixel * 4 + 4],
                &[255, 0, 0, 255]
            );
        }
    }
}

fn texture(
    device: &Device<fluxel_rhi_vulkan::Vulkan>,
    format: TextureFormat,
    usage: TextureUsage,
) -> Texture<fluxel_rhi_vulkan::Vulkan> {
    device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [WIDTH, HEIGHT, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples: 1,
            usage,
            view_formats: vec![],
        })
        .unwrap()
}

fn transition<'a>(
    texture: &'a Texture<fluxel_rhi_vulkan::Vulkan>,
    aspects: TextureAspects,
    from: TextureUses,
    to: TextureUses,
    layouts: (ImageLayout, ImageLayout),
) -> ResourceTransition<'a, fluxel_rhi_vulkan::Vulkan> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects,
            mips: 0..1,
            layers: 0..1,
        },
        usage: StateTransition { from, to },
        layout: Some(layouts),
        ownership: None,
    })
}

fn shader(
    device: &Device<fluxel_rhi_vulkan::Vulkan>,
    bytes: Vec<u8>,
    entry: &str,
    stage: ShaderStage,
) -> Shader<fluxel_rhi_vulkan::Vulkan> {
    block_on(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::SpirV,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: entry.into(),
            stage,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap()
}
