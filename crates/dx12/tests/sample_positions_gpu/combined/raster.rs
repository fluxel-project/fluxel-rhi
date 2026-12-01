//! Raster oracles for programmed depth/stencil coverage.

use super::*;

pub(super) const SHADER: &[u8] = br#"
float4 edge(uint vertex : SV_VertexID) : SV_Position {
    float2 p[6] = {float2(-1,1), float2(-0.75,1), float2(-1,-1),
                   float2(-1,-1), float2(-0.75,1), float2(-0.75,-1)};
    return float4(p[vertex], 0.25, 1);
}
float4 full(uint vertex : SV_VertexID) : SV_Position {
    float2 p[3] = {float2(-1,-1), float2(-1,3), float2(3,-1)};
    return float4(p[vertex], 0.5, 1);
}
float4 red() : SV_Target { return float4(1,0,0,1); }
"#;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DrawKind {
    Clear,
    Write,
    Depth,
    ResolvedDepth,
    Stencil,
}

pub(super) fn pipeline(
    device: &Device<Dx12>,
    module: &Shader<Dx12>,
    format: TextureFormat,
    count: u32,
    kind: DrawKind,
) -> RasterPipeline<Dx12> {
    let write = kind == DrawKind::Write;
    let stencil = StencilFaceState {
        compare: if kind == DrawKind::Stencil {
            CompareFunction::Equal
        } else {
            CompareFunction::Always
        },
        fail: StencilOperation::Keep,
        depth_fail: StencilOperation::Keep,
        pass: if write {
            StencilOperation::Replace
        } else {
            StencilOperation::Keep
        },
    };
    let stage = |entry: &str| PipelineStage {
        module: module.clone(),
        entry: entry.into(),
        constants: vec![],
    };
    block(
        device.raster_pipeline(RasterPipelineDesc {
            label: None,
            layout: device
                .create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[],
                    push_constants: &[],
                })
                .unwrap(),
            vertex: stage(if write { "edge" } else { "full" }),
            fragment: (!write).then(|| stage("red")),
            vertex_buffers: vec![],
            color_targets: if write {
                vec![]
            } else {
                vec![Some(ColorTargetState {
                    format: COLOR,
                    blend: None,
                    write_mask: 15,
                })]
            },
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
                format,
                depth_write_enabled: write,
                depth_compare: match kind {
                    DrawKind::Clear | DrawKind::Write => CompareFunction::Less,
                    DrawKind::Depth | DrawKind::ResolvedDepth => CompareFunction::Greater,
                    DrawKind::Stencil => CompareFunction::Always,
                },
                stencil_front: stencil,
                stencil_back: stencil,
                stencil_read_mask: if kind == DrawKind::Stencil { 255 } else { 0 },
                stencil_write_mask: if write { 255 } else { 0 },
                depth_bias_constant: 0,
                depth_bias_slope_scale: 0.0,
                depth_bias_clamp: 0.0,
            }),
            multisample: MultisampleState {
                count,
                mask: u64::from(u32::MAX),
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        }),
    )
    .unwrap()
}

pub(super) fn draw(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    depth: &Texture<Dx12>,
    pipeline: &RasterPipeline<Dx12>,
    kind: DrawKind,
) -> Option<Texture<Dx12>> {
    let write = matches!(kind, DrawKind::Clear | DrawKind::Write);
    let desc = depth.descriptor().unwrap();
    let format = desc.format;
    let samples = desc.samples;
    let view = |texture, format, aspects| {
        device
            .create_view(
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
    let depth_view = view(depth, format, BOTH);
    let make_color = |samples| {
        device
            .create_texture(&TextureDesc {
                label: None,
                dimension: TextureDimension::D2,
                extent: EXTENT,
                array_layers: 1,
                format: COLOR,
                mip_levels: 1,
                samples,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
                view_formats: vec![],
            })
            .unwrap()
    };
    let color = (!write).then(|| make_color(samples));
    let output = (!write && samples > 1).then(|| make_color(1));
    let color_view = color.as_ref().map(|color| {
        transition(
            encoder,
            color,
            TextureAspects::COLOR,
            ImageLayout::Undefined,
            ImageLayout::ColorAttachment,
        );
        view(color, COLOR, TextureAspects::COLOR)
    });
    let output_view = output.as_ref().map(|output| {
        transition(
            encoder,
            output,
            TextureAspects::COLOR,
            ImageLayout::Undefined,
            ImageLayout::ResolveDst,
        );
        view(output, COLOR, TextureAspects::COLOR)
    });
    let colors: Vec<_> = color_view
        .as_ref()
        .into_iter()
        .map(|c| {
            Some(ColorAttachment {
                view: AttachmentView::Texture(c),
                resolve_target: output_view.as_ref().map(AttachmentView::Texture),
                load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
                store: StoreOp::Store,
            })
        })
        .collect();
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: Some(DepthStencilAttachment {
                view: AttachmentView::Texture(&depth_view),
                depth: Some((
                    if write {
                        LoadOp::Clear(1.0)
                    } else {
                        LoadOp::Load
                    },
                    StoreOp::Store,
                )),
                stencil: Some((
                    match kind {
                        DrawKind::Clear | DrawKind::Write | DrawKind::ResolvedDepth => {
                            LoadOp::Clear(0)
                        }
                        _ => LoadOp::Load,
                    },
                    StoreOp::Store,
                )),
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
    if kind != DrawKind::Clear {
        pass.set_pipeline(pipeline).unwrap();
        pass.stencil_reference(STENCIL_REFERENCE).unwrap();
        pass.draw(0..if write { 6 } else { 3 }, 0..1).unwrap();
    }
    pass.finish().unwrap();
    output.or(color).inspect(|output| {
        transition(
            encoder,
            output,
            TextureAspects::COLOR,
            if samples > 1 {
                ImageLayout::ResolveDst
            } else {
                ImageLayout::ColorAttachment
            },
            ImageLayout::CopySrc,
        );
    })
}
