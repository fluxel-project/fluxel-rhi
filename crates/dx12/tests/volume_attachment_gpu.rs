//! Draw and clear a single slice of a nonzero volume attachment mip.

#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "volume_attachment_gpu/resolve.rs"]
mod resolve;
#[path = "support/mod.rs"]
mod support;
use support::block;

const SIZE: u32 = 4;
const MIP: u32 = 1;
const SLICE: u32 = 2;
const ROW_PITCH: usize = 256;
const READBACK_BYTES: u64 = (ROW_PITCH * SIZE as usize * SIZE as usize) as u64;

#[test]
fn nonzero_volume_attachment_slice_draw() {
    verify_slice(TextureFormat::Rgba8Unorm, None, [255, 0, 0, 255], 182_230);
}

#[test]
fn nonzero_volume_attachment_slice_float_clear() {
    verify_slice(
        TextureFormat::Rgba8Unorm,
        Some(ClearColor::Float([0.0, 1.0, 0.0, 1.0])),
        [0, 255, 0, 255],
        182_231,
    );
}

#[test]
fn nonzero_volume_attachment_slice_integer_clear() {
    let value = 0xfedc_ba98u32;
    verify_slice(
        TextureFormat::R32Uint,
        Some(ClearColor::Uint([value, 0, 0, 0])),
        value.to_le_bytes(),
        182_232,
    );
}

fn verify_slice(
    format: TextureFormat,
    clear: Option<ClearColor>,
    replacement: [u8; 4],
    ordinal: u64,
) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D3,
            extent: [SIZE * 2; 3],
            array_layers: 1,
            format,
            mip_levels: 2,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    device
        .texture_3d_attachment_slice_support(&texture, format, MIP, SLICE)
        .unwrap();
    let attachment = device
        .create_texture_3d_attachment_slice(&texture, format, MIP, SLICE)
        .unwrap();
    assert_eq!(
        device.texture_3d_attachment_slice_support(&texture, format, MIP, SIZE),
        Err(Error::InvalidRange)
    );
    assert_eq!(
        device
            .create_texture_3d_attachment_slice(&texture, format, MIP, SIZE)
            .err(),
        Some(Error::InvalidRange)
    );
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: READBACK_BYTES,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();

    let region = || TextureRegion {
        texture: &texture,
        mip: MIP,
        origin: [0, 0, 0],
        extent: [SIZE; 3],
        aspect: TextureAspects::COLOR,
    };
    let sentinel = |x: u32, y: u32, z: u32| [11 + x as u8, 23 + y as u8, 71 + z as u8, 133];
    let mut seed = Vec::new();
    for z in 0..SIZE {
        for y in 0..SIZE {
            for x in 0..SIZE {
                seed.extend_from_slice(&sentinel(x, y, z));
            }
        }
    }

    let scope = |stages, accesses| TextureUses { stages, accesses };
    let empty = scope(StageMask::EMPTY, AccessMask::EMPTY);
    let color = scope(
        StageMask::COLOR_OUTPUT,
        AccessMask::COLOR_READ | AccessMask::COLOR_WRITE,
    );
    let copy = scope(StageMask::COPY, AccessMask::COPY_READ);
    let transition = |layouts, from, to| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: MIP..MIP + 1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    let draw = clear.is_none().then(|| draw_pipeline(&device, format));
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_texture(
            region(),
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: SIZE * 4,
                rows_per_image: SIZE,
            },
            &seed,
        )
        .unwrap();
    encoder
        .transition_resources(&[transition(
            (ImageLayout::Common, ImageLayout::ColorAttachment),
            empty,
            color,
        )])
        .unwrap();

    {
        let colors = [Some(ColorAttachment {
            view: AttachmentView::Texture(&attachment),
            resolve_target: None,
            load: clear.map_or(LoadOp::Load, LoadOp::Clear),
            store: StoreOp::Store,
        })];
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &colors,
                depth_stencil: None,
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: SIZE,
                    height: SIZE,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        if let Some(pipeline) = &draw {
            pass.set_pipeline(pipeline).unwrap();
            pass.draw(0..3, 0..1).unwrap();
        }
        pass.finish().unwrap();
    }

    encoder
        .transition_resources(&[transition(
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
            color,
            copy,
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            region(),
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: ROW_PITCH as u32,
                rows_per_image: SIZE,
            },
        )
        .unwrap();
    let ticket = encoder
        .readback_buffer(&readback, 0..READBACK_BYTES)
        .unwrap();

    // SAFETY: one graphics command list owns the ordered upload, attachment and copy accesses.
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
    // SAFETY: the packet submits the recorded work once on its own lane.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("volume slice submission rejected");
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the point covers the list containing the readback of the entire mip.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    for z in 0..SIZE {
        for y in 0..SIZE {
            for x in 0..SIZE {
                let start = ROW_PITCH * (z * SIZE + y) as usize + x as usize * 4;
                let expected = if z == SLICE {
                    replacement
                } else {
                    sentinel(x, y, z)
                };
                assert_eq!(
                    bytes[start..start + 4],
                    expected,
                    "{format:?} mip {MIP}, texel ({x}, {y}, {z})"
                );
            }
        }
    }
    println!(
        "{format:?} mip {MIP}: slice {SLICE} replaced with {replacement:?}; all three other slices retained"
    );
}

fn draw_pipeline(device: &Device<Dx12>, format: TextureFormat) -> RasterPipeline<Dx12> {
    let shader = block(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(
                br#"
@vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let positions = array(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    return vec4f(positions[index], 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4f {
    return vec4f(1.0, 0.0, 0.0, 1.0);
}
"#
                .as_slice(),
            ),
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
    block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: shader.clone(),
            entry: "vs".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader,
            entry: "fs".into(),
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
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u32::MAX.into(),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }))
    .unwrap()
}
