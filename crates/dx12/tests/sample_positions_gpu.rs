//! GPU coverage and native resolves for programmable sample locations.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "sample_positions_gpu/combined.rs"]
mod combined;
#[path = "support/mod.rs"]
mod support;
#[path = "sample_positions_gpu/tier.rs"]
mod tier;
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
        _ => panic!("sample positions submission failed"),
    }
}

#[test]
fn programmed_coverage_survives_depth_copy_and_resolve() {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(positions) = d.programmable_sample_positions() else {
        eprintln!("SKIP: DX12 programmable sample positions unsupported");
        return;
    };
    let lane = d
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let module = block(d.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(60),
        bytes: Arc::from(&b"
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 v[6]={float2(-1,1),float2(-0.75,1),float2(-1,-1),float2(-1,-1),float2(-0.75,1),float2(-0.75,-1)};
    return float4(v[id], 0.25, 1);
}
float4 ps() : SV_Target { return float4(1,0,0,1); }
"[..]),
        entries: vec![ShaderEntryPoint { name: "vs".into(), stage: ShaderStage::Vertex, workgroup_size: None },
            ShaderEntryPoint { name: "ps".into(), stage: ShaderStage::Fragment, workgroup_size: None }],
        required_features: vec![],
    })).unwrap();
    let format = TextureFormat::Rgba8Unorm;
    let depth_format = TextureFormat::Depth32Float;
    let stencil = StencilFaceState {
        compare: CompareFunction::Always,
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: StencilOperation::Keep,
    };
    let pipeline = block(
        d.raster_pipeline(RasterPipelineDesc {
            label: None,
            layout: d
                .create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[],
                    push_constants: &[],
                })
                .unwrap(),
            vertex: PipelineStage {
                module: module.clone(),
                entry: "vs".into(),
                constants: vec![],
            },
            fragment: Some(PipelineStage {
                module: module.clone(),
                entry: "ps".into(),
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
            depth_stencil: Some(DepthStencilState {
                format: depth_format,
                depth_write_enabled: true,
                depth_compare: CompareFunction::Less,
                stencil_front: stencil,
                stencil_back: stencil,
                stencil_read_mask: 0,
                stencil_write_mask: 0,
                depth_bias_constant: 0,
                depth_bias_slope_scale: 0.0,
                depth_bias_clamp: 0.0,
            }),
            multisample: MultisampleState {
                count: 4,
                mask: u64::from(u32::MAX),
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        }),
    )
    .unwrap();
    let make = |format, samples| {
        d.create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format,
            mip_levels: 1,
            samples,
            usage: TextureUsage::RENDER_ATTACHMENT
                | TextureUsage::COPY_SRC
                | TextureUsage::COPY_DST
                | if format == depth_format {
                    TextureUsage::TEXTURE_BINDING
                } else {
                    TextureUsage(0)
                },
            view_formats: vec![],
        })
        .unwrap()
    };
    let view = |texture: &Texture<_>, format, aspects| {
        d.create_view(
            texture,
            &TextureViewDesc {
                format,
                dimension: TextureViewDimension::D2,
                aspects,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap()
    };
    let draw = |pixel_count: u32, serial: u64| {
        let color = make(format, 4);
        let color_out = make(format, 1);
        let depth = make(depth_format, 4);
        let depth_copy = make(depth_format, 4);
        let min = make(depth_format, 1);
        let max = make(depth_format, 1);
        let color_view = view(&color, format, TextureAspects::COLOR);
        let color_out_view = view(&color_out, format, TextureAspects::COLOR);
        let depth_view = view(&depth, depth_format, TextureAspects::DEPTH);
        let output = d
            .create_buffer(&BufferDesc {
                label: None,
                size: 3072,
                memory: MemoryClass::Readback,
                usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            })
            .unwrap();
        let mut e = d.encoder(lane).unwrap();
        let offsets = [
            [-4, -4],
            [1, -4],
            [3, 2],
            [6, 5],
            [-4, -4],
            [1, -4],
            [3, 2],
            [6, 5],
            [-4, -4],
            [-1, -1],
            [3, 2],
            [6, 5],
            [-4, -4],
            [-1, -1],
            [3, 2],
            [6, 5],
        ]
        .map(|[x, y]| SamplePosition { x, y });
        let pattern = SamplePositionPattern {
            samples_per_pixel: 4,
            pixel_count,
            positions: &offsets[..(4 * pixel_count) as usize],
        };
        assert!(matches!(
            positions.set(
                &mut e,
                Some(SamplePositionPattern {
                    positions: &offsets[..2],
                    ..pattern
                })
            ),
            Err(Error::InvalidRange)
        ));
        let usage = |stages, accesses| TextureUses { stages, accesses };
        let empty = usage(StageMask::EMPTY, AccessMask::EMPTY);
        let render = usage(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE);
        let depth_write = usage(StageMask::FRAGMENT, AccessMask::DEPTH_WRITE);
        let resolve_read = usage(StageMask::COLOR_OUTPUT, AccessMask::DEPTH_READ);
        let resolve_write = usage(StageMask::COLOR_OUTPUT, AccessMask::DEPTH_WRITE);
        let copy_read = usage(StageMask::COPY, AccessMask::COPY_READ);
        let copy_write = usage(StageMask::COPY, AccessMask::COPY_WRITE);
        let transition =
            |e: &mut CommandEncoder<_>, texture: &Texture<_>, aspects, from, to, layouts| {
                e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
                    target: Subresources {
                        texture,
                        aspects,
                        mips: 0..1,
                        layers: 0..1,
                    },
                    ownership: None,
                    layout: Some(layouts),
                    usage: StateTransition { from, to },
                })])
                .unwrap();
            };
        transition(
            &mut e,
            &color,
            TextureAspects::COLOR,
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        );
        transition(
            &mut e,
            &color_out,
            TextureAspects::COLOR,
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        );
        transition(
            &mut e,
            &color_out,
            TextureAspects::COLOR,
            render,
            render,
            (ImageLayout::ColorAttachment, ImageLayout::ResolveDst),
        );
        let da = TextureAspects::DEPTH;
        transition(
            &mut e,
            &min,
            da,
            empty,
            resolve_write,
            (ImageLayout::Undefined, ImageLayout::ResolveDst),
        );
        transition(
            &mut e,
            &max,
            da,
            empty,
            depth_write,
            (ImageLayout::Undefined, ImageLayout::DepthStencilAttachment),
        );
        e.clear_texture(&max, 0..1, 0..1, TextureClearValue::Depth(1.0))
            .unwrap();
        transition(
            &mut e,
            &max,
            da,
            depth_write,
            resolve_write,
            (ImageLayout::DepthStencilAttachment, ImageLayout::ResolveDst),
        );
        positions.set(&mut e, Some(pattern)).unwrap();
        transition(
            &mut e,
            &depth,
            da,
            empty,
            depth_write,
            (ImageLayout::Undefined, ImageLayout::DepthStencilAttachment),
        );
        let mut pass = e
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &[Some(ColorAttachment {
                    view: AttachmentView::Texture(&color_view),
                    resolve_target: Some(AttachmentView::Texture(&color_out_view)),
                    load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
                    store: StoreOp::Store,
                })],
                depth_stencil: Some(DepthStencilAttachment {
                    view: AttachmentView::Texture(&depth_view),
                    depth: Some((LoadOp::Clear(1.0), StoreOp::Store)),
                    stencil: None,
                    depth_read_only: false,
                    stencil_read_only: false,
                }),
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
            })
            .unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.draw(0..6, 0..1).unwrap();
        pass.finish().unwrap();
        let region = |texture, aspect| TextureRegion {
            texture,
            mip: 0,
            origin: [0; 3],
            extent: [4, 4, 1],
            aspect,
        };
        transition(
            &mut e,
            &depth,
            da,
            depth_write,
            copy_read,
            (ImageLayout::DepthStencilAttachment, ImageLayout::CopySrc),
        );
        transition(
            &mut e,
            &depth_copy,
            da,
            empty,
            copy_write,
            (ImageLayout::Undefined, ImageLayout::CopyDst),
        );
        e.copy_texture(region(&depth, da), region(&depth_copy, da))
            .unwrap();
        transition(
            &mut e,
            &depth_copy,
            da,
            copy_write,
            resolve_read,
            (ImageLayout::CopyDst, ImageLayout::ResolveSrc),
        );
        for (out, mode) in [(&min, DepthResolveMode::Min), (&max, DepthResolveMode::Max)] {
            e.resolve_depth_support(&region(&depth_copy, da), &region(out, da), mode)
                .unwrap();
            e.resolve_depth(region(&depth_copy, da), region(out, da), mode)
                .unwrap();
        }
        transition(
            &mut e,
            &color_out,
            TextureAspects::COLOR,
            usage(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE),
            copy_read,
            (ImageLayout::ResolveDst, ImageLayout::CopySrc),
        );
        for (index, (out, aspect, from, layout)) in [
            (
                &color_out,
                TextureAspects::COLOR,
                render,
                ImageLayout::ColorAttachment,
            ),
            (&min, da, resolve_write, ImageLayout::ResolveDst),
            (&max, da, resolve_write, ImageLayout::ResolveDst),
        ]
        .into_iter()
        .enumerate()
        {
            if index != 0 {
                transition(
                    &mut e,
                    out,
                    aspect,
                    from,
                    copy_read,
                    (layout, ImageLayout::CopySrc),
                );
            }
            e.texture_to_buffer(
                region(out, aspect),
                &output,
                TexelCopyBufferLayout {
                    offset: (index * 1024) as u64,
                    bytes_per_row: 256,
                    rows_per_image: 4,
                },
            )
            .unwrap();
        }
        positions.set(&mut e, None).unwrap();
        let ticket = e.readback_buffer(&output, 0..3072).unwrap();
        let work = e.finish().unwrap();
        let point = submit(&d, lane, 83_900 + serial, work);
        block(d.wait_completion(&point)).unwrap();
        // SAFETY: the completion point covers the recorded copy to the readback buffer.
        let read = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
        let reds = [read[0], read[256], read[512], read[768]];
        let depth_values = [1024, 2048, 1280, 2304]
            .map(|offset| f32::from_le_bytes(read[offset..offset + 4].try_into().unwrap()));
        assert_eq!(
            reds,
            if pixel_count == 1 {
                [64; 4]
            } else {
                [64, 128, 64, 128]
            }
        );
        assert_eq!(depth_values, [0.25, 1.0, 0.25, 1.0]);
        for row in 0..4 {
            let row_offset = row * 256;
            assert_eq!(&read[row_offset + 4..row_offset + 16], &[0; 12]);
            for texel in read[1024 + row_offset + 4..1024 + row_offset + 16].chunks_exact(4) {
                assert_eq!(f32::from_le_bytes(texel.try_into().unwrap()), 1.0);
            }
        }
    };
    draw(1, 0);
    if positions.tier() == SamplePositionTier::Tier2 {
        draw(4, 1);
    } else {
        eprintln!("SKIP: 2×2 sample grid requires Tier 2");
    }
}
