//! DX12 geometry and tessellation readback with native shader linkage.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "classic_raster_gpu/stage_resources.rs"]
mod stage_resources;

#[path = "support/mod.rs"]
mod support;
use support::block;

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    let id = PlanId {
        device: device.id(),
        ordinal,
    };
    // SAFETY: this plan describes one command step on the recording lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the work belongs to this device and is consumed once on its lane.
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
    match outcome {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("classic raster workload submission failed"),
    }
}

#[test]
fn classic_raster_stages_preserve_topology_and_signature_linkage() {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = d.capabilities();
    if !caps.geometry_shader || caps.max_tessellation_patch_control_points.is_none() {
        return;
    }
    assert_eq!(caps.max_tessellation_patch_control_points, Some(32));
    let lane = d
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let program = |name: &str, stage: ShaderStage, factor: u32| {
        let (format, bytes): (_, Arc<[u8]>) = match name {
            "gs" => (
                ShaderFormat::Dxil,
                Arc::from(&include_bytes!("assets/classic_raster/geometry.dxil")[..]),
            ),
            "ds" => (
                ShaderFormat::Dxil,
                Arc::from(&include_bytes!("assets/classic_raster/domain.dxil")[..]),
            ),
            _ => (
                ShaderFormat::Hlsl(60),
                Arc::from(&include_bytes!("assets/classic_raster/stages.hlsl")[..]),
            ),
        };
        let module = block(d.shader(ShaderDesc {
            label: None,
            format,
            bytes,
            entries: vec![ShaderEntryPoint {
                name: name.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap();
        let constants = if stage == ShaderStage::TessellationControl {
            vec![("TESS_FACTOR".into(), SpecializationValue::U32(factor))]
        } else {
            vec![]
        };
        PipelineStage {
            module,
            entry: name.into(),
            constants,
        }
    };
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let run = |topology,
               geometry,
               tessellation,
               draw_vertices,
               points: [(usize, usize); 3],
               serial: u64| {
        let desc = RasterPipelineWithStagesDesc {
            raster: raster_desc(
                layout.clone(),
                program("vs", ShaderStage::Vertex, 4),
                program("ps", ShaderStage::Fragment, 4),
                topology,
            ),
            geometry,
            tessellation,
            dynamic_depth_bias: None,
            stencil_masks: None,
        };
        let mut invalid = desc.clone();
        invalid.raster.primitive.topology = if matches!(topology, PrimitiveTopology::PatchList(_)) {
            PrimitiveTopology::PatchList(4)
        } else {
            PrimitiveTopology::TriangleList
        };
        assert!(matches!(
            d.raster_pipeline_with_stages_support(&invalid),
            Err(Error::Shader(_))
        ));
        d.raster_pipeline_with_stages_support(&desc).unwrap();
        let pipeline = block(d.raster_pipeline_with_stages(desc)).unwrap();
        let bytes = draw_and_readback(
            &d,
            lane,
            &pipeline,
            d.encoder(lane).unwrap(),
            Draw {
                vertices: draw_vertices,
                serial: 74_900 + serial,
                group: None,
                multiview: None,
            },
        );
        points.map(|(x, y)| pixel(&bytes, 0, x, y))
    };
    let amplified = run(
        PrimitiveTopology::PointList,
        Some(program("gs", ShaderStage::Geometry, 4)),
        None,
        1,
        [(8, 16), (24, 16), (16, 16)],
        0,
    );
    assert_eq!(amplified, [[128, 64, 0, 255], [255, 64, 0, 255], [0; 4]]);
    let adjacent = run(
        PrimitiveTopology::LineListAdjacency,
        Some(program("gs_adjacency", ShaderStage::Geometry, 4)),
        None,
        4,
        [(16, 16), (1, 1), (30, 30)],
        3,
    );
    assert_eq!(adjacent, [[255, 64, 0, 255], [0; 4], [0; 4]]);
    let tess = |factor, geometry, serial| {
        run(
            PrimitiveTopology::PatchList(3),
            geometry,
            Some(TessellationStages {
                control: program("hs", ShaderStage::TessellationControl, factor),
                evaluation: program("ds", ShaderStage::TessellationEvaluation, 4),
            }),
            3,
            [(16, 20), (16, 16), (0, 0)],
            serial,
        )
    };
    let single = tess(1, None, 1);
    let subdivided = tess(4, None, 2);
    assert_eq!(single, [[0, 64, 0, 255], [0, 64, 0, 255], [0; 4]]);
    assert!(subdivided[0][0] > 170 && subdivided[1][0] > 130 && subdivided[2] == [0; 4]);
    let combined = tess(4, Some(program("gs_triangle", ShaderStage::Geometry, 4)), 4);
    for i in 0..2 {
        assert!((2 * i32::from(combined[i][0]) - i32::from(subdivided[i][0])).abs() <= 2);
        assert_eq!(&combined[i][1..], &subdivided[i][1..]);
    }
    assert_eq!(combined[2], [0; 4]);
}

fn raster_desc(
    layout: PipelineLayout<Dx12>,
    vertex: PipelineStage<Dx12>,
    fragment: PipelineStage<Dx12>,
    topology: PrimitiveTopology,
) -> RasterPipelineDesc<Dx12> {
    RasterPipelineDesc {
        label: None,
        layout,
        vertex,
        fragment: Some(fragment),
        vertex_buffers: vec![],
        color_targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        })],
        primitive: PrimitiveState {
            topology,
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
    }
}

const LAYER_BYTES: u64 = 32 * 256;

struct Draw<'a> {
    vertices: u32,
    serial: u64,
    group: Option<&'a BindGroup<Dx12>>,
    multiview: Option<u32>,
}

fn draw_and_readback(
    d: &Device<Dx12>,
    lane: LaneId,
    pipeline: &RasterPipeline<Dx12>,
    mut encoder: CommandEncoder<Dx12>,
    draw: Draw<'_>,
) -> Vec<u8> {
    let layers = draw.multiview.unwrap_or(1);
    let size = u64::from(layers) * LAYER_BYTES;
    let color = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [32, 32, 1],
            array_layers: layers,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let view = d
        .create_view(
            &color,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: if draw.multiview.is_some() {
                    TextureViewDimension::D2Array
                } else {
                    TextureViewDimension::D2
                },
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..layers,
            },
        )
        .unwrap();
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size,
            memory: MemoryClass::Readback,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        })
        .unwrap();
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let barrier = |from, to, layouts| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                mips: 0..1,
                layers: 0..layers,
                aspects: TextureAspects::COLOR,
            },
            ownership: None,
            layout: Some(layouts),
            usage: StateTransition { from, to },
        })
    };
    encoder
        .transition_resources(&[barrier(
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )])
        .unwrap();
    let area = Rect {
        x: 0,
        y: 0,
        width: 32,
        height: 32,
    };
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &[Some(ColorAttachment {
                view: AttachmentView::Texture(&view),
                resolve_target: None,
                load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
                store: StoreOp::Store,
            })],
            depth_stencil: None,
            render_area: area,
            multiview_mask: draw.multiview.map(|layers| (1 << layers) - 1),
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 32.0,
        height: 32.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(area).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    if let Some(group) = draw.group {
        pass.set_bind_group(0, group, &[]).unwrap();
    }
    pass.draw(0..draw.vertices, 0..1).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[barrier(
            render,
            copy,
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )])
        .unwrap();
    for layer in 0..layers {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture: &color,
                    mip: 0,
                    origin: [0, 0, layer],
                    extent: [32, 32, 1],
                    aspect: TextureAspects::COLOR,
                },
                &dst,
                TexelCopyBufferLayout {
                    offset: u64::from(layer) * LAYER_BYTES,
                    bytes_per_row: 256,
                    rows_per_image: 32,
                },
            )
            .unwrap();
    }
    let ticket = encoder.readback_buffer(&dst, 0..size).unwrap();
    let point = submit(d, lane, draw.serial, encoder.finish().unwrap());
    block(d.wait_completion(&point)).unwrap();
    // SAFETY: the waited completion point covers the copy to this ticket.
    unsafe { block(d.read_after(ticket, &point)).unwrap().bytes }
}

fn pixel(bytes: &[u8], layer: usize, x: usize, y: usize) -> [u8; 4] {
    let offset = layer * LAYER_BYTES as usize + y * 256 + x * 4;
    bytes[offset..offset + 4].try_into().unwrap()
}
