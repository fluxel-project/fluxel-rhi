//! Verify forced early depth/stencil tests through fragment side effects and plane readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const WIDTH: u32 = 8;
const HEIGHT: u32 = 4;
const WRITE_BYTES: u64 = (WIDTH * HEIGHT * 4) as u64;
// Leave room for the combined depth/stencil format's native plane row pitch.
const ROW: u64 = 512;
const PLANE_BYTES: u64 = ROW * HEIGHT as u64;
const COLOR: TextureFormat = TextureFormat::Rgba8Unorm;
const DEPTH_STENCIL: TextureFormat = TextureFormat::Depth32FloatStencil8;
const VERTEX: &[u8] = br#"
@vertex
fn vertex_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[index], 0.25, 1.0);
}
"#;

#[test]
fn forced_early_depth_and_stencil_reject_before_shader_and_update_before_discard() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().shader_early_depth_test);
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let vertex_desc = shader(
        ShaderFormat::Wgsl,
        VERTEX,
        ShaderStage::Vertex,
        "vertex_main",
        false,
    );
    let mut invalid_vertex = vertex_desc.clone();
    invalid_vertex
        .required_features
        .push(SHADER_FEATURE_EARLY_DEPTH_TEST.into());
    assert!(matches!(
        device.shader_route(&invalid_vertex),
        ShaderRoute::Unsupported
    ));
    assert!(matches!(
        block(device.shader(invalid_vertex)),
        Err(Error::Unsupported(_))
    ));
    let vertex = block(device.shader(vertex_desc)).unwrap();

    let bindings = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Fragment],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: WRITE_BYTES,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&bindings],
            push_constants: &[],
        })
        .unwrap();

    let wgsl = include_bytes!("assets/early_depth.wgsl");
    assert!(matches!(
        block(device.shader(shader(
            ShaderFormat::Wgsl,
            wgsl,
            ShaderStage::Fragment,
            "fragment_main",
            false
        ))),
        Err(Error::ShaderCompilation(_))
    ));
    let conservative = br#"
@fragment
@early_depth_test(less_equal)
fn fragment_main() -> @builtin(frag_depth) f32 {
    return 0.25;
}
"#;
    assert!(matches!(
        block(device.shader(shader(
            ShaderFormat::Wgsl,
            conservative,
            ShaderStage::Fragment,
            "fragment_main",
            true
        ))),
        Err(Error::Unsupported("DX12 WGSL conservative fragment depth"))
    ));
    for (ordinal, (format, bytes)) in [
        (ShaderFormat::Wgsl, wgsl.as_slice()),
        (
            ShaderFormat::Hlsl(60),
            include_bytes!("assets/early_depth.hlsl").as_slice(),
        ),
        (
            ShaderFormat::Dxil,
            include_bytes!("assets/early_depth.dxil").as_slice(),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let fragment = block(device.shader(shader(
            format,
            bytes,
            ShaderStage::Fragment,
            "fragment_main",
            true,
        )))
        .unwrap();
        let pipeline = |depth_compare, stencil_compare| {
            let face = StencilFaceState {
                compare: stencil_compare,
                fail: StencilOperation::Keep,
                depth_fail: StencilOperation::Keep,
                pass: StencilOperation::Replace,
            };
            let desc = RasterPipelineDesc {
                label: None,
                layout: layout.clone(),
                vertex: PipelineStage {
                    module: vertex.clone(),
                    entry: "vertex_main".into(),
                    constants: vec![],
                },
                fragment: Some(PipelineStage {
                    module: fragment.clone(),
                    entry: "fragment_main".into(),
                    constants: vec![],
                }),
                vertex_buffers: vec![],
                color_targets: vec![Some(ColorTargetState {
                    format: COLOR,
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
                depth_stencil: Some(DepthStencilState {
                    format: DEPTH_STENCIL,
                    depth_write_enabled: true,
                    depth_compare,
                    stencil_front: face,
                    stencil_back: face,
                    stencil_read_mask: 0xff,
                    stencil_write_mask: 0xff,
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
            };
            device.raster_pipeline_support(&desc).unwrap();
            block(device.raster_pipeline(desc)).unwrap()
        };
        let depth_failure = pipeline(CompareFunction::Greater, CompareFunction::Always);
        let stencil_failure = pipeline(CompareFunction::Less, CompareFunction::Equal);
        let passing = pipeline(CompareFunction::Less, CompareFunction::Always);
        let actual = capture(
            &device,
            lane,
            ordinal as u64,
            &bindings,
            [&depth_failure, &stencil_failure, &passing],
        );
        for y in 0..HEIGHT as usize {
            for x in 0..WIDTH as usize {
                let offset = y * ROW as usize + x * 4;
                let depths = f32::from_le_bytes(
                    actual[offset + PLANE_BYTES as usize..offset + PLANE_BYTES as usize + 4]
                        .try_into()
                        .unwrap(),
                );
                let stencil = actual[2 * PLANE_BYTES as usize + y * ROW as usize + x];
                let write_offset = 3 * PLANE_BYTES as usize + 4 * (y * WIDTH as usize + x);
                let writes =
                    u32::from_le_bytes(actual[write_offset..write_offset + 4].try_into().unwrap());
                let color = &actual[offset..offset + 4];
                let passed = x >= 4;
                assert_eq!(
                    writes,
                    u32::from(passed),
                    "{format:?} storage at ({x}, {y})"
                );
                assert_eq!(
                    depths,
                    if passed { 0.25 } else { 0.5 },
                    "{format:?} depth at ({x}, {y})"
                );
                assert_eq!(
                    stencil,
                    if passed { 7 } else { 0 },
                    "{format:?} stencil at ({x}, {y})"
                );
                assert_eq!(
                    color,
                    if x >= 6 {
                        &[255, 0, 0, 255]
                    } else {
                        &[0, 0, 255, 255]
                    },
                    "{format:?} color at ({x}, {y})"
                );
            }
        }
        println!(
            "{format:?}: depth-fail, stencil-fail, pass/discard, and pass/color match all four planes"
        );
    }
}

fn shader(
    format: ShaderFormat,
    bytes: &'static [u8],
    stage: ShaderStage,
    name: &str,
    early: bool,
) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: name.into(),
            stage,
            workgroup_size: None,
        }],
        required_features: early
            .then(|| SHADER_FEATURE_EARLY_DEPTH_TEST.into())
            .into_iter()
            .collect(),
    }
}

fn capture(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    bindings: &BindGroupLayout<Dx12>,
    pipelines: [&RasterPipeline<Dx12>; 3],
) -> Vec<u8> {
    let texture = |format, aspects| {
        let texture = device
            .create_texture(&TextureDesc {
                label: None,
                dimension: TextureDimension::D2,
                extent: [WIDTH, HEIGHT, 1],
                array_layers: 1,
                format,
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
                    format,
                    dimension: TextureViewDimension::D2,
                    aspects,
                    mips: 0..1,
                    layers: 0..1,
                },
            )
            .unwrap();
        (texture, view)
    };
    let (color, color_view) = texture(COLOR, TextureAspects::COLOR);
    let both = TextureAspects::DEPTH | TextureAspects::STENCIL;
    let (depth, depth_view) = texture(DEPTH_STENCIL, both);
    let storage = device
        .create_buffer(&BufferDesc {
            label: None,
            size: WRITE_BYTES,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let output_size = 3 * PLANE_BYTES + WRITE_BYTES;
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: output_size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: bindings,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &storage,
                    range: 0..WRITE_BYTES,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();

    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let attachment_color = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let attachment_depth = TextureUses {
        stages: StageMask::FRAGMENT,
        accesses: AccessMask::DEPTH_READ
            | AccessMask::DEPTH_WRITE
            | AccessMask::STENCIL_READ
            | AccessMask::STENCIL_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let texture_transition = |texture, aspects, from, to, layouts| {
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
    };
    let buffer_transition = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &storage,
                range: 0..WRITE_BYTES,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let shader_write = BufferUses {
        stages: StageMask::FRAGMENT,
        accesses: AccessMask::SHADER_WRITE,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&storage, 0, &[0; WRITE_BYTES as usize])
        .unwrap();
    encoder
        .transition_resources(&[
            texture_transition(
                &color,
                TextureAspects::COLOR,
                empty,
                attachment_color,
                (ImageLayout::Undefined, ImageLayout::ColorAttachment),
            ),
            texture_transition(
                &depth,
                both,
                empty,
                attachment_depth,
                (ImageLayout::Undefined, ImageLayout::DepthStencilAttachment),
            ),
            buffer_transition(
                BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
                shader_write,
            ),
        ])
        .unwrap();
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&color_view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 1.0, 1.0])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: Some(DepthStencilAttachment {
                view: AttachmentView::Texture(&depth_view),
                depth: Some((LoadOp::Clear(0.5), StoreOp::Store)),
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
    for (pipeline, (x, width)) in pipelines.into_iter().zip([(0, 2), (2, 2), (4, 4)]) {
        pass.set_pipeline(pipeline).unwrap();
        pass.scissor(Rect {
            x,
            y: 0,
            width,
            height: HEIGHT,
        })
        .unwrap();
        pass.stencil_reference(7).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.draw(0..3, 0..1).unwrap();
    }
    pass.finish().unwrap();

    encoder
        .transition_resources(&[
            texture_transition(
                &color,
                TextureAspects::COLOR,
                attachment_color,
                copy,
                (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
            ),
            texture_transition(
                &depth,
                both,
                attachment_depth,
                copy,
                (ImageLayout::DepthStencilAttachment, ImageLayout::CopySrc),
            ),
            buffer_transition(
                shader_write,
                BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            ),
        ])
        .unwrap();
    for (index, (texture, aspect)) in [
        (&color, TextureAspects::COLOR),
        (&depth, TextureAspects::DEPTH),
        (&depth, TextureAspects::STENCIL),
    ]
    .into_iter()
    .enumerate()
    {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture,
                    mip: 0,
                    origin: [0, 0, 0],
                    extent: [WIDTH, HEIGHT, 1],
                    aspect,
                },
                &output,
                TexelCopyBufferLayout {
                    offset: index as u64 * PLANE_BYTES,
                    bytes_per_row: ROW as u32,
                    rows_per_image: HEIGHT,
                },
            )
            .unwrap_or_else(|error| panic!("{aspect:?} readback copy: {error:?}"));
    }
    encoder
        .copy_buffer(&storage, 0, &output, 3 * PLANE_BYTES, WRITE_BYTES)
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..output_size).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: One commands step on the graphics lane that recorded the work.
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
    // SAFETY: The recorded command buffer belongs to this device and is submitted once.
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
        panic!("early-depth submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: The readback ticket is covered by the completed submission.
    unsafe { block(device.read_after(ticket, point)).unwrap().bytes }
}
