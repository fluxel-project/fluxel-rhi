//! Readback for independent stencil faces and secondary raster state.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;
#[path = "per_face_stencil_gpu/mesh.rs"]
mod mesh;
#[path = "per_face_stencil_gpu/readback.rs"]
mod readback;

const WIDTH: u32 = 16;
const HEIGHT: u32 = 10;
const PITCH: u32 = 256;
const SIZE: u64 = PITCH as u64 * HEIGHT as u64;
const COLOR: TextureFormat = TextureFormat::Rgba8Unorm;
const INTEGER: TextureFormat = TextureFormat::Rgba8Uint;
const STENCIL: TextureFormat = TextureFormat::Stencil8;
const AREA: Rect = Rect {
    x: 0,
    y: 0,
    width: WIDTH,
    height: HEIGHT,
};

const SHADER: &[u8] = br#"
@vertex fn vs(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4f {
    let positions = array(vec2f(-1, -1), vec2f(3, -1), vec2f(-1, 3));
    let reverse = array(0u, 2u, 1u);
    let index = select(vertex % 3u, reverse[vertex % 3u], vertex >= 3u);
    return vec4f(positions[index], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }
"#;

fn half(y: u32, height: u32, side: u32) -> Rect {
    Rect {
        x: side * WIDTH / 2,
        y,
        width: WIDTH / 2,
        height,
    }
}

fn draw_faces(pass: &mut RasterPass<'_, Dx12>, row: u32, height: u32) {
    for side in 0..2 {
        pass.scissor(half(row, height, side)).unwrap();
        pass.draw(3 * side..3 * (side + 1), 0..1).unwrap();
    }
}

fn attachment(
    d: &Device<Dx12>,
    format: TextureFormat,
    aspects: TextureAspects,
    layers: u32,
) -> (Texture<Dx12>, TextureView<Dx12>) {
    let usage = TextureUsage::RENDER_ATTACHMENT
        | if aspects == TextureAspects::COLOR {
            TextureUsage::COPY_SRC
        } else {
            TextureUsage(0)
        };
    let texture = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [WIDTH, HEIGHT, 1],
            array_layers: layers,
            format,
            mip_levels: 1,
            samples: 1,
            usage,
            view_formats: vec![],
        })
        .unwrap();
    let view = d
        .create_view(
            &texture,
            &TextureViewDesc {
                format,
                dimension: if layers == 1 {
                    TextureViewDimension::D2
                } else {
                    TextureViewDimension::D2Array
                },
                aspects,
                mips: 0..1,
                layers: 0..layers,
            },
        )
        .unwrap();
    (texture, view)
}

fn transition<'a>(
    texture: &'a Texture<Dx12>,
    (aspects, layers): (TextureAspects, u32),
    from: TextureUses,
    to: TextureUses,
    old: ImageLayout,
    new: ImageLayout,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects,
            mips: 0..1,
            layers: 0..layers,
        },
        usage: StateTransition { from, to },
        layout: Some((old, new)),
        ownership: None,
    })
}

#[test]
fn stencil_masks_and_secondary_raster_state_read_back_for_both_faces() {
    check_stencil_faces(1);
}

#[test]
fn multiview_stencil_faces_read_back_in_each_active_layer() {
    check_stencil_faces(2);
}

fn check_stencil_faces(layers: u32) {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = d
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let domain = d.secondary().unwrap();
    let caps = d.capabilities();
    let multiview = (layers > 1).then_some(layers);
    if multiview.is_some() && !caps.multiview {
        eprintln!("SKIP: adapter lacks DX12 multiview");
        return;
    }
    let view_mask = multiview.map(|count| (1 << count) - 1);
    assert_eq!(
        domain.supports_stencil_reference_per_face(),
        caps.stencil_reference_per_face
    );
    assert_eq!(caps.stencil_reference_per_face, caps.stencil_masks_per_face);
    let sig = SecondaryRasterDesc {
        color_formats: vec![Some(COLOR), Some(INTEGER)],
        depth_stencil_format: Some(STENCIL),
        samples: 1,
        multiview_mask: view_mask,
    };
    if !caps.stencil_reference_per_face {
        let mut encoder = domain.begin(&sig).unwrap();
        assert_eq!(
            encoder.stencil_reference_faces(1, 2),
            Err(Error::Unsupported("secondary per-face stencil reference"))
        );
        eprintln!("SKIP: DX12 adapter lacks independent stencil faces");
        return;
    }

    let (color, color_view) = attachment(&d, COLOR, TextureAspects::COLOR, layers);
    let (integer, integer_view) = attachment(&d, INTEGER, TextureAspects::COLOR, layers);
    let (stencil, stencil_view) = attachment(&d, STENCIL, TextureAspects::STENCIL, layers);
    let module = block(d.shader(ShaderDesc {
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
        required_features: vec![],
    }))
    .unwrap();
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let cache = d.create_pipeline_cache(None).unwrap();
    let stage = |entry: &str| PipelineStage {
        module: module.clone(),
        entry: entry.into(),
        constants: vec![],
    };
    let descriptor = |write| {
        let face = StencilFaceState {
            compare: if write {
                CompareFunction::Always
            } else {
                CompareFunction::Equal
            },
            fail: StencilOperation::Keep,
            depth_fail: StencilOperation::Keep,
            pass: if write {
                StencilOperation::Replace
            } else {
                StencilOperation::Keep
            },
        };
        RasterPipelineDesc {
            label: None,
            layout: layout.clone(),
            vertex: stage("vs"),
            fragment: Some(stage("fs")),
            vertex_buffers: vec![],
            color_targets: vec![
                Some(ColorTargetState {
                    format: COLOR,
                    blend: Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::Constant,
                            dst_factor: BlendFactor::Zero,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::Zero,
                            operation: BlendOperation::Add,
                        },
                    }),
                    write_mask: if write { 0 } else { 15 },
                }),
                Some(ColorTargetState {
                    format: INTEGER,
                    blend: None,
                    write_mask: 0,
                }),
            ],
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
                format: STENCIL,
                depth_write_enabled: false,
                depth_compare: CompareFunction::Always,
                stencil_front: face,
                stencil_back: face,
                stencil_read_mask: 0xff,
                stencil_write_mask: 0,
                depth_bias_constant: 0,
                depth_bias_slope_scale: 0.0,
                depth_bias_clamp: 0.0,
            }),
            multisample: MultisampleState {
                count: 1,
                mask: u64::from(u32::MAX),
                alpha_to_coverage_enabled: false,
            },
            multiview,
            cache: Some(cache.clone()),
        }
    };
    let write = block(d.raster_pipeline_with_stencil_masks(
        descriptor(true),
        StencilMasks {
            front_read: 0xff,
            front_write: 0x0f,
            back_read: 0xff,
            back_write: 0xf0,
        },
        None,
    ))
    .unwrap();
    let masks = StencilMasks {
        front_read: 0x0f,
        front_write: 0,
        back_read: 0xf0,
        back_write: 0,
    };
    let compare =
        block(d.raster_pipeline_with_stencil_masks(descriptor(false), masks, None)).unwrap();
    let swapped = block(d.raster_pipeline_with_stencil_masks(
        descriptor(false),
        StencilMasks {
            front_read: masks.back_read,
            back_read: masks.front_read,
            ..masks
        },
        None,
    ))
    .unwrap();
    let full = block(d.raster_pipeline(descriptor(false))).unwrap();
    let mesh_pipeline = if multiview.is_none() {
        d.mesh()
            .map(|mesh| mesh::pipeline(&d, mesh, descriptor(false), masks))
    } else {
        None
    };

    let mut bundle = domain.begin(&sig).unwrap();
    bundle.set_pipeline(&compare).unwrap();
    assert_eq!(
        bundle.blend_constant([f32::NAN, 0.0, 0.0, 1.0]),
        Err(Error::InvalidRange)
    );
    // Command-state changes precede the first segment, and persist through the next segment.
    bundle.blend_constant([1.0, 0.0, 0.0, 1.0]).unwrap();
    bundle.stencil_reference_faces(0x1e3, 0x27f).unwrap();
    for side in 0..2 {
        bundle.scissor(half(4, 1, side)).unwrap();
        bundle.draw(3 * side..3 * (side + 1), 0..1).unwrap();
    }
    // A shared reference must overwrite both fields after writing split references.
    bundle.blend_constant([1.0, 1.0, 0.0, 1.0]).unwrap();
    bundle.stencil_reference(0x173).unwrap();
    for side in 0..2 {
        bundle.scissor(half(5, 1, side)).unwrap();
        bundle.draw(3 * side..3 * (side + 1), 0..1).unwrap();
    }
    let work = domain.finish(bundle).unwrap();

    let mut e = d.encoder(lane).unwrap();
    let initial = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let stencil_write = TextureUses {
        stages: StageMask::FRAGMENT,
        accesses: AccessMask::STENCIL_WRITE,
    };
    let stencil_read = TextureUses {
        stages: StageMask::FRAGMENT,
        accesses: AccessMask::STENCIL_READ,
    };
    e.transition_resources(&[
        transition(
            &color,
            (TextureAspects::COLOR, layers),
            initial,
            render,
            ImageLayout::Undefined,
            ImageLayout::ColorAttachment,
        ),
        transition(
            &stencil,
            (TextureAspects::STENCIL, layers),
            initial,
            stencil_write,
            ImageLayout::Undefined,
            ImageLayout::DepthStencilAttachment,
        ),
        transition(
            &integer,
            (TextureAspects::COLOR, layers),
            initial,
            render,
            ImageLayout::Undefined,
            ImageLayout::ColorAttachment,
        ),
    ])
    .unwrap();
    let colors = [
        Some(ColorAttachment {
            view: AttachmentView::Texture(&color_view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
            store: StoreOp::Store,
        }),
        Some(ColorAttachment {
            view: AttachmentView::Texture(&integer_view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Uint([0; 4])),
            store: StoreOp::Store,
        }),
    ];
    let writable = RasterPassDesc {
        label: None,
        colors: &colors,
        depth_stencil: Some(DepthStencilAttachment {
            view: AttachmentView::Texture(&stencil_view),
            depth: None,
            stencil: Some((LoadOp::Clear(0), StoreOp::Store)),
            depth_read_only: false,
            stencil_read_only: false,
        }),
        render_area: AREA,
        multiview_mask: view_mask,
        timestamp_writes: None,
        occlusion_query_set: None,
        secondary_inheritance: None,
    };
    let mut pass = e.begin_raster(&writable).unwrap();
    pass.set_pipeline(&write).unwrap();
    pass.stencil_reference_faces(0xb3, 0x72).unwrap();
    draw_faces(&mut pass, 1, HEIGHT - 1);
    pass.finish().unwrap();
    e.transition_resources(&[transition(
        &stencil,
        (TextureAspects::STENCIL, layers),
        stencil_write,
        stencil_read,
        ImageLayout::DepthStencilAttachment,
        ImageLayout::DepthReadOnly,
    )])
    .unwrap();
    let initialize = e.finish().unwrap();

    let mut rejected = d.encoder(lane).unwrap();
    let read_only = RasterPassDesc {
        depth_stencil: Some(DepthStencilAttachment {
            view: AttachmentView::Texture(&stencil_view),
            depth: None,
            stencil: Some((LoadOp::Load, StoreOp::Store)),
            depth_read_only: false,
            stencil_read_only: true,
        }),
        secondary_inheritance: Some(sig),
        ..writable
    };
    // Use a discarded encoder because an SPI-level pipeline rejection poisons it.
    assert_eq!(
        rejected
            .begin_raster(&read_only)
            .unwrap()
            .set_pipeline(&write),
        Err(Error::InvalidState)
    );
    drop(rejected);

    let mut e = d.encoder(lane).unwrap();
    let mut pass = e.begin_raster(&read_only).unwrap();
    pass.set_pipeline(&compare).unwrap();
    domain.execute(&mut pass, &work).unwrap();
    draw_faces(&mut pass, 0, 1);
    pass.stencil_reference_faces(0xe3, 0x7f).unwrap();
    pass.blend_constant([0.0, 1.0, 0.0, 1.0]).unwrap();
    domain.execute(&mut pass, &work).unwrap();
    // Clearing an integer target uses an internal draw on DX12.
    if multiview.is_none() {
        pass.clear_rect(
            half(1, 1, 0),
            &[ColorAttachmentClear {
                attachment: 1,
                value: ClearColor::Uint([5, 9, 17, 255]),
            }],
            None,
            None,
        )
        .unwrap();
    }
    draw_faces(&mut pass, 1, 1);
    pass.stencil_reference(0x73).unwrap();
    pass.blend_constant([0.0, 0.0, 1.0, 1.0]).unwrap();
    draw_faces(&mut pass, 2, 1);
    pass.stencil_reference_faces(0x7f, 0xe3).unwrap();
    draw_faces(&mut pass, 3, 1);
    pass.set_pipeline(&swapped).unwrap();
    pass.stencil_reference_faces(0xe3, 0x7f).unwrap();
    draw_faces(&mut pass, 6, 1);
    pass.set_pipeline(&full).unwrap();
    pass.stencil_reference_faces(0x03, 0x70).unwrap();
    pass.blend_constant([1.0; 4]).unwrap();
    draw_faces(&mut pass, 7, 1);
    if let Some(pipeline) = &mesh_pipeline {
        let mesh = d.mesh().unwrap();
        mesh.bind_pipeline(&mut pass, pipeline).unwrap();
        pass.scissor(Rect {
            y: 8,
            height: 1,
            ..AREA
        })
        .unwrap();
        pass.stencil_reference_faces(0xe3, 0x7f).unwrap();
        pass.blend_constant([1.0; 4]).unwrap();
        mesh.dispatch(&mut pass, [1, 1, 1]).unwrap();
    }
    pass.finish().unwrap();

    let bytes = readback::read_color(&d, lane, initialize, e, &color, render, layers);
    for (row, expected) in [
        [255, 255, 255, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
        [0; 4],
        [255, 0, 0, 255],
        [255, 255, 0, 255],
        [0; 4],
        [255, 255, 255, 255],
        if mesh_pipeline.is_some() {
            [255, 0, 0, 255]
        } else {
            [0; 4]
        },
        [0; 4],
    ]
    .iter()
    .enumerate()
    {
        for layer in 0..layers {
            for col in [4, 12] {
                let offset = layer as usize * SIZE as usize + row * PITCH as usize + col * 4;
                assert_eq!(
                    &bytes[offset..offset + 4],
                    expected,
                    "pixel ({col}, {row}), layer {layer}"
                );
            }
        }
        println!("stencil row {row}, layers {layers}: {expected:?}");
    }
    if multiview.is_none() && mesh_pipeline.is_none() {
        eprintln!("SKIP: adapter lacks DX12 mesh shaders");
    }
}
