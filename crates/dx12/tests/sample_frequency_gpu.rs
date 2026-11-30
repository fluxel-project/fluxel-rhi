//! DX12 4× MSAA per-sample shading and coverage readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "sample_frequency_gpu/coverage.rs"]
mod coverage;
#[path = "sample_frequency_gpu/readback.rs"]
mod readback;
#[path = "support/mod.rs"]
mod support;
use support::block;

const SIZE: u32 = 4;
const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const FULL_COVERAGE: MultisampleState = MultisampleState {
    count: 4,
    mask: u32::MAX as u64,
    alpha_to_coverage_enabled: false,
};

struct Case {
    label: &'static str,
    format: ShaderFormat,
    source: &'static [u8],
    vertex: &'static str,
    fragment: &'static str,
    multisample: MultisampleState,
}
const WGSL: &[u8] = br#"
fn position(index: u32) -> vec4<f32> {
    let vertices = array<vec2<f32>, 3>(vec2<f32>(-1, 1), vec2<f32>(3, 1), vec2<f32>(-1, -3));
    return vec4<f32>(vertices[index], 0.5, 1.0);
}

fn encoded_pixel_position(clip: vec4<f32>) -> vec2<f32> {
    // Sixteen UNORM code values per framebuffer pixel, with y increasing down.
    return vec2<f32>(clip.x + 1.0, 1.0 - clip.y) * (32.0 / 255.0);
}

@vertex fn vs_index(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    return position(index);
}

@fragment fn fs_index(@builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    return vec4<f32>(f32(32u * (sample + 1u)) / 255.0, 0.0, 0.0, 1.0);
}

struct CenterVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(linear, center) xy: vec2<f32>,
}

@vertex fn vs_center(@builtin(vertex_index) index: u32) -> CenterVertex {
    let clip = position(index);
    return CenterVertex(clip, encoded_pixel_position(clip));
}

@fragment fn fs_center(@location(0) @interpolate(linear, center) xy: vec2<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(xy, 0.0, 1.0);
}

struct SampleVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(linear, sample) xy: vec2<f32>,
}

@vertex fn vs_sample(@builtin(vertex_index) index: u32) -> SampleVertex {
    let clip = position(index);
    return SampleVertex(clip, encoded_pixel_position(clip));
}

@fragment fn fs_sample(@location(0) @interpolate(linear, sample) xy: vec2<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(xy, 0.0, 1.0);
}
"#;

const NATIVE_REFERENCE: &[u8] = br#"
struct Vertex {
    float4 clip : SV_Position;
    noperspective float2 xy : TEXCOORD0;
};

Vertex vs_main(uint index : SV_VertexID) {
    float2 vertices[3] = { float2(-1, 1), float2(3, 1), float2(-1, -3) };
    float2 clip = vertices[index];
    Vertex result;
    result.clip = float4(clip, 0.5, 1.0);
    result.xy = float2(clip.x + 1.0, 1.0 - clip.y) * (32.0 / 255.0);
    return result;
}

float4 ps_main(Vertex input, uint index : SV_SampleIndex) : SV_Target0 {
    return float4(EvaluateAttributeAtSample(input.xy, index), 0.0, 1.0);
}
"#;

#[test]
fn wgsl_sample_index_and_interpolation_select_independent_sample_frequency_paths() {
    let wgsl = |label, vertex, fragment| Case {
        label,
        format: ShaderFormat::Wgsl,
        source: WGSL,
        vertex,
        fragment,
        multisample: FULL_COVERAGE,
    };
    let Some([index, center, interpolated, native]) = capture([
        wgsl("sample index", "vs_index", "fs_index"),
        wgsl("center interpolation", "vs_center", "fs_center"),
        wgsl("sample interpolation", "vs_sample", "fs_sample"),
        Case {
            label: "native explicit sample location",
            format: ShaderFormat::Hlsl(60),
            source: NATIVE_REFERENCE,
            vertex: "vs_main",
            fragment: "ps_main",
            multisample: FULL_COVERAGE,
        },
    ]) else {
        return;
    };
    assert_eq!(
        index,
        [
            [32, 0, 0, 255],
            [64, 0, 0, 255],
            [96, 0, 0, 255],
            [128, 0, 0, 255]
        ]
    );
    assert_eq!(center, [[24, 24, 0, 255]; 4]);
    assert_eq!(interpolated, native);
    for (sample, pixel) in interpolated.iter().enumerate() {
        let [x, y, blue, alpha] = *pixel;
        assert!((16..=32).contains(&x) && (16..=32).contains(&y));
        assert_eq!([blue, alpha], [0, 255]);
        assert_ne!(*pixel, center[sample]);
        assert!(!interpolated[..sample].contains(pixel));
    }
}

fn capture<const N: usize>(cases: [Case; N]) -> Option<[[[u8; 4]; 4]; N]> {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let desc = TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [SIZE, SIZE, 1],
        array_layers: 1,
        format: FORMAT,
        mip_levels: 1,
        samples: 4,
        usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
        view_formats: vec![],
    };
    if let Support::Unsupported(reason) = device.texture_support(&desc) {
        eprintln!("SKIP: 4× RGBA8 render-and-sample route unavailable: {reason}");
        return None;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(lane).unwrap();
    let tickets = cases.map(|case| {
        let pipeline = block(device.raster_pipeline(pipeline_desc(&device, &case)))
            .unwrap_or_else(|error| panic!("pipeline {}: {error:?}", case.label));
        let texture = device.create_texture(&desc).unwrap();
        let view = device
            .create_view(
                &texture,
                &TextureViewDesc {
                    format: FORMAT,
                    dimension: TextureViewDimension::D2,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
            )
            .unwrap();
        draw(&mut encoder, &texture, &view, &pipeline);
        (case.label, readback::record(&device, &mut encoder, &view))
    });
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    Some(tickets.map(|(label, ticket)| {
        // SAFETY: this completion covers all draws, compute reads, and readbacks in the packet.
        let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
        let pixels = std::array::from_fn::<[u8; 4], 4, _>(|sample| {
            bytes[sample * 4..sample * 4 + 4].try_into().unwrap()
        });
        println!("{label}: {pixels:?}");
        pixels
    }))
}

fn pipeline_desc(device: &Device<Dx12>, case: &Case) -> RasterPipelineDesc<Dx12> {
    let (vs, fs) = (case.vertex, case.fragment);
    let shader = block(
        device.shader(ShaderDesc {
            label: None,
            format: case.format,
            bytes: Arc::from(case.source),
            entries: [(vs, ShaderStage::Vertex), (fs, ShaderStage::Fragment)]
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
            entry: vs.into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader,
            entry: fs.into(),
            constants: vec![],
        }),
        vertex_buffers: vec![],
        color_targets: vec![Some(ColorTargetState {
            format: FORMAT,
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
        multisample: case.multisample,
        multiview: None,
        cache: None,
    }
}

fn draw(
    encoder: &mut CommandEncoder<Dx12>,
    texture: &Texture<Dx12>,
    view: &TextureView<Dx12>,
    pipeline: &RasterPipeline<Dx12>,
) {
    let transition = |from, to, old, new| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some((old, new)),
            ownership: None,
        })
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    encoder
        .transition_resources(&[transition(
            TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            render,
            ImageLayout::Undefined,
            ImageLayout::ColorAttachment,
        )])
        .unwrap();
    let area = Rect {
        x: 0,
        y: 0,
        width: SIZE,
        height: SIZE,
    };
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: None,
            render_area: area,
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: SIZE as f32,
        height: SIZE as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(area).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            render,
            TextureUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_READ,
            },
            ImageLayout::ColorAttachment,
            ImageLayout::ShaderReadOnly,
        )])
        .unwrap();
}

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    // SAFETY: the plan has one commands step for the lane that recorded this work.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 54_746,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the single recording is bound once to the step on its own lane.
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
        panic!("sample frequency submission rejected")
    };
    receipt.checkpoints.into_iter().next().unwrap().point
}
