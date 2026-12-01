//! Real-GPU variable-rate shading state, image override, and reset readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "shading_rate_gpu/admission.rs"]
mod admission;
#[path = "shading_rate_gpu/msaa.rs"]
mod msaa;
#[path = "shading_rate_gpu/primitive.rs"]
mod primitive;
#[path = "support/mod.rs"]
mod support;
use support::block;

const WIDTH: u32 = 32;
const HEIGHT: u32 = 16;
const ROW_PITCH: u32 = 256;
const LAYER_BYTES: u64 = (HEIGHT * ROW_PITCH) as u64;
const SOURCE: &[u8] = br#"
@vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let vertices = array<vec2<f32>, 3>(vec2<f32>(-1, -1), vec2<f32>(3, -1), vec2<f32>(-1, 3));
    return vec4<f32>(vertices[index], 0.5, 1.0);
}
@fragment fn fs(@builtin(position) position: vec4<f32>) -> @location(0) f32 {
    return position.x + 16.0 * position.y;
}
"#;

#[derive(Clone, Copy, Debug)]
enum Case {
    SetRate,
    FineAfterRate,
    ImageOverride,
    FineAfterImage,
    ImageUnbound,
    PrimitiveIgnored,
    PrimitiveOverride,
    AdditionalRate(ShadingRate, usize, usize),
    ImageCombiner(ShadingRateCombiner),
}

#[test]
fn shading_rate_draw_image_and_reset_are_observable() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    draw_image_and_reset(&device);
}

#[test]
fn software_adapter_executes_reported_additional_shading_rates() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let Ok(adapter) = instance.request_adapter(AdapterPreference::Software) else {
        eprintln!("SKIP: no DX12 software adapter");
        return;
    };
    let device = block(instance.open(DeviceRequest {
        adapter: adapter.id,
        required_features: vec![],
    }))
    .unwrap();
    if !device
        .capabilities()
        .shading_rate
        .is_some_and(|caps| caps.additional_rates)
    {
        eprintln!("SKIP: DX12 software adapter has no additional shading rates");
        return;
    }
    println!("software additional-rate witness: {}", adapter.name);
    draw_image_and_reset(&device);
    msaa::check_additional_rate(&device);
}

fn draw_image_and_reset(device: &Device<Dx12>) {
    let Some(domain) = device.shading_rate() else {
        eprintln!("SKIP: VRS unavailable");
        return;
    };
    let caps = device.capabilities().shading_rate.unwrap();
    let image_caps = caps.image;
    println!("VRS capabilities: {caps:?}");
    let mut cases = vec![Case::SetRate, Case::FineAfterRate];
    if image_caps.is_some() {
        cases.extend([
            Case::ImageOverride,
            Case::FineAfterImage,
            Case::ImageUnbound,
            Case::PrimitiveIgnored,
            Case::PrimitiveOverride,
            Case::ImageCombiner(ShadingRateCombiner::Min),
            Case::ImageCombiner(ShadingRateCombiner::Max),
        ]);
    }
    if caps.additional_rates {
        cases.extend([
            Case::AdditionalRate(ShadingRate::X2Y4, 2, 4),
            Case::AdditionalRate(ShadingRate::X4Y2, 4, 2),
            Case::AdditionalRate(ShadingRate::X4Y4, 4, 4),
        ]);
    }
    let supports_sum = image_caps.is_some_and(|image| image.sum_combiner);
    if supports_sum {
        cases.push(Case::ImageCombiner(ShadingRateCombiner::Sum));
    }
    let layers = cases.len() as u32;
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let desc = pipeline_desc(device, 1);
    let pipeline = block(device.raster_pipeline(desc.clone())).unwrap();
    let primitive_pipeline = image_caps.map(|_| {
        let (vertex, fragment) = primitive::stages(device);
        block(device.raster_pipeline(RasterPipelineDesc {
            vertex,
            fragment: Some(fragment),
            ..desc
        }))
        .unwrap()
    });
    let color = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [WIDTH, HEIGHT, 1],
            array_layers: layers,
            format: TextureFormat::R32Float,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let views = (0..layers)
        .map(|layer| {
            device
                .create_view(
                    &color,
                    &TextureViewDesc {
                        format: TextureFormat::R32Float,
                        dimension: TextureViewDimension::D2Array,
                        aspects: TextureAspects::COLOR,
                        mips: 0..1,
                        layers: layer..layer + 1,
                    },
                )
                .unwrap()
        })
        .collect::<Vec<_>>();
    let readback_size = u64::from(layers) * LAYER_BYTES;
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: readback_size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let image = image_caps.map(|_| {
        let texel = domain.image_texel(ShadingRate::X2Y2).unwrap();
        create_rate_image(device, &mut encoder, texel)
    });
    let orthogonal_image = image_caps.map(|_| {
        let texel = domain.image_texel(ShadingRate::X1Y2).unwrap();
        create_rate_image(device, &mut encoder, texel)
    });
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    encoder
        .transition_resources(&[tex_barrier(
            &color,
            0..layers,
            empty,
            render,
            ImageLayout::Undefined,
            ImageLayout::ColorAttachment,
        )])
        .unwrap();
    let override_image = [
        ShadingRateCombiner::Passthrough,
        ShadingRateCombiner::Override,
    ];
    for (&case, view) in cases.iter().zip(&views) {
        let colors = [Some(ColorAttachment {
            view: AttachmentView::Texture(view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.; 4])),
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
                    width: WIDTH,
                    height: HEIGHT,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        pass.viewport(Viewport {
            x: 0.,
            y: 0.,
            width: WIDTH as f32,
            height: HEIGHT as f32,
            min_depth: 0.,
            max_depth: 1.,
        })
        .unwrap();
        pass.scissor(Rect {
            x: 0,
            y: 0,
            width: WIDTH,
            height: HEIGHT,
        })
        .unwrap();
        pass.set_pipeline(
            if matches!(case, Case::PrimitiveIgnored | Case::PrimitiveOverride) {
                primitive_pipeline.as_ref().unwrap()
            } else {
                &pipeline
            },
        )
        .unwrap();
        match case {
            Case::SetRate => {
                admission::check(device, &mut pass, &color);
                domain.set_rate(&mut pass, ShadingRate::X2Y2).unwrap();
            }
            Case::ImageOverride | Case::ImageUnbound => {
                domain
                    .set_state(&mut pass, ShadingRate::X1Y1, override_image, image.as_ref())
                    .unwrap();
                if matches!(case, Case::ImageUnbound) {
                    domain
                        .set_state(&mut pass, ShadingRate::X1Y1, override_image, None)
                        .unwrap();
                }
            }
            Case::PrimitiveOverride => primitive::enable(device, &mut pass),
            Case::AdditionalRate(rate, ..) => domain.set_rate(&mut pass, rate).unwrap(),
            Case::ImageCombiner(combiner) => domain
                .set_state(
                    &mut pass,
                    ShadingRate::X2Y1,
                    [ShadingRateCombiner::Passthrough, combiner],
                    orthogonal_image.as_ref(),
                )
                .unwrap(),
            Case::FineAfterRate | Case::FineAfterImage | Case::PrimitiveIgnored => {}
        }
        pass.draw(0..3, 0..1).unwrap();
        pass.finish().unwrap();
    }
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    encoder
        .transition_resources(&[tex_barrier(
            &color,
            0..layers,
            render,
            copy,
            ImageLayout::ColorAttachment,
            ImageLayout::CopySrc,
        )])
        .unwrap();
    for layer in 0..layers {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture: &color,
                    mip: 0,
                    origin: [0, 0, layer],
                    extent: [WIDTH, HEIGHT, 1],
                    aspect: TextureAspects::COLOR,
                },
                &readback,
                TexelCopyBufferLayout {
                    offset: u64::from(layer) * LAYER_BYTES,
                    bytes_per_row: ROW_PITCH,
                    rows_per_image: HEIGHT,
                },
            )
            .unwrap();
    }
    let ticket = encoder
        .readback_buffer(&readback, 0..readback_size)
        .unwrap();
    let work = encoder.finish().unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_924,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let SubmitOutcome::Accepted(receipt) = (unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    }) else {
        panic!("VRS submission rejected")
    };
    let point = receipt.checkpoints.into_iter().next().unwrap().point;
    block(device.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let px = |layer: usize, x: usize, y: usize| {
        let offset = layer * LAYER_BYTES as usize + y * ROW_PITCH as usize + x * 4;
        f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
    };
    let block4 = |layer, x, y| {
        [
            px(layer, x, y),
            px(layer, x + 1, y),
            px(layer, x, y + 1),
            px(layer, x + 1, y + 1),
        ]
    };
    let assert_coarse = |layer, x, y, width, height| {
        let sample = px(layer, x, y);
        let first = x as f32 + 16.0 * y as f32;
        assert!((first..=first + width as f32 + 16.0 * height as f32).contains(&sample));
        for row in y..y + height {
            for column in x..x + width {
                assert_eq!(px(layer, column, row), sample);
            }
        }
        assert_ne!(px(layer, x + width, y), sample);
        assert_ne!(px(layer, x, y + height), sample);
        println!("VRS layer {layer} coarse {width}x{height} block at ({x}, {y}): {sample}");
    };
    let assert_fine = |layer, x, y| {
        let values = block4(layer, x, y);
        let first = x as f32 + 0.5 + 16.0 * (y as f32 + 0.5);
        println!("VRS layer {layer} fine block at ({x}, {y}): {values:?}");
        assert_eq!(values, [first, first + 1., first + 16., first + 17.]);
    };
    for (layer, case) in cases.into_iter().enumerate() {
        println!("VRS case {case:?}");
        match case {
            Case::ImageOverride => {
                assert_coarse(layer, 4, 4, 2, 2);
                assert_fine(layer, image_caps.unwrap().tile_size as usize, 4);
            }
            Case::ImageCombiner(ShadingRateCombiner::Min) => {
                assert_fine(layer, 4, 4);
                assert_fine(layer, image_caps.unwrap().tile_size as usize, 4);
            }
            Case::ImageCombiner(ShadingRateCombiner::Max | ShadingRateCombiner::Sum) => {
                assert_coarse(layer, 4, 4, 2, 2);
                let outside = block4(layer, image_caps.unwrap().tile_size as usize, 4);
                println!("VRS layer {layer} retains base 2x1 outside image: {outside:?}");
                assert_eq!(outside[0], outside[1]);
                assert_eq!(outside[2], outside[3]);
                assert_eq!(outside[0] + 16.0, outside[2]);
            }
            Case::SetRate | Case::PrimitiveOverride => assert_coarse(layer, 4, 4, 2, 2),
            Case::AdditionalRate(_, width, height) => assert_coarse(layer, 4, 4, width, height),
            _ => assert_fine(layer, 4, 4),
        }
    }
    if image_caps.is_none() {
        eprintln!("SKIP: Tier 2 rate image and primitive-rate coverage unavailable");
    }
    if !caps.additional_rates {
        eprintln!("SKIP: additional shading rates unavailable");
    }
    if !supports_sum {
        eprintln!("SKIP: SUM shading-rate combiner unavailable");
    }
}

fn pipeline_desc(device: &Device<Dx12>, samples: u32) -> RasterPipelineDesc<Dx12> {
    let shader = block(
        device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(SOURCE),
            entries: [("vs", ShaderStage::Vertex), ("fs", ShaderStage::Fragment)]
                .into_iter()
                .map(|(name, stage)| ShaderEntryPoint {
                    name: name.into(),
                    stage,
                    workgroup_size: None,
                })
                .collect(),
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
    RasterPipelineDesc {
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
            format: TextureFormat::R32Float,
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
            count: samples,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }
}

fn create_rate_image(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    texel: u8,
) -> Texture<Dx12> {
    let image = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 2, 1],
            array_layers: 1,
            format: TextureFormat::R8Uint,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::COPY_DST,
            view_formats: vec![],
        })
        .unwrap();
    let mut texels = [0u8; 512];
    texels[0] = texel;
    texels[256] = texel;
    encoder
        .write_texture(
            TextureRegion {
                texture: &image,
                mip: 0,
                origin: [0, 0, 0],
                extent: [1, 2, 1],
                aspect: TextureAspects::COLOR,
            },
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: ROW_PITCH,
                rows_per_image: 2,
            },
            &texels,
        )
        .unwrap();
    encoder
        .transition_resources(&[tex_barrier(
            &image,
            0..1,
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            TextureUses {
                stages: StageMask::FRAGMENT,
                accesses: AccessMask::SHADING_RATE_READ,
            },
            ImageLayout::Common,
            ImageLayout::ShadingRateSource,
        )])
        .unwrap();
    image
}

fn tex_barrier<'a>(
    texture: &'a Texture<fluxel_rhi_dx12::Dx12>,
    layers: std::ops::Range<u32>,
    from: TextureUses,
    to: TextureUses,
    old: ImageLayout,
    new: ImageLayout,
) -> ResourceTransition<'a, fluxel_rhi_dx12::Dx12> {
    ResourceTransition::Texture(TextureBarrier {
        target: Subresources {
            texture,
            aspects: TextureAspects::COLOR,
            mips: 0..1,
            layers,
        },
        usage: StateTransition { from, to },
        layout: Some((old, new)),
        ownership: None,
    })
}
