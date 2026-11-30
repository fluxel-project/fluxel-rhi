//! Native DX12 half-precision WGSL raster-interface admission and readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const FORMAT: TextureFormat = TextureFormat::Rgba8Unorm;
const F16_RASTER: &[u8] = br#"
enable f16;

struct RasterOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) flat_half: f16,
    @location(1) @interpolate(linear) smooth_half: f16,
}

@vertex fn vertex_main(@builtin(vertex_index) index: u32) -> RasterOut {
    let vertices = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var output: RasterOut;
    output.position = vec4<f32>(vertices[index], 0.0, 1.0);
    // `flat_half` is constant, while `smooth_half` deliberately has three
    // distinct, exactly representable half values. The readback samples below
    // therefore exercise both f16 interface forms across the stage boundary.
    output.flat_half = f16(0.5);
    output.smooth_half = array<f16, 3>(f16(0.0), f16(0.5), f16(1.0))[index];
    return output;
}

@fragment fn fragment_main(input: RasterOut) -> @location(0) vec4<f32> {
    let flat = f32(input.flat_half);
    let interpolated = f32(input.smooth_half);
    return vec4<f32>(flat, interpolated, flat + interpolated, 1.0);
}
"#;

fn shader(required_features: Vec<String>) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(F16_RASTER),
        entries: vec![
            ShaderEntryPoint {
                name: "vertex_main".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            },
            ShaderEntryPoint {
                name: "fragment_main".into(),
                stage: ShaderStage::Fragment,
                workgroup_size: None,
            },
        ],
        required_features,
    }
}

#[test]
fn wgsl_f16_raster_interface_requires_the_declared_device_feature() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let omitted = block(device.shader(shader(vec![])));
    assert!(
        matches!(
            omitted,
            Err(Error::ShaderCompilation(ref diagnostic))
                if diagnostic.source == ShaderDiagnosticSource::Wgsl
        ),
        "WGSL f16 interface was admitted without shader-f16"
    );

    let declared = shader(vec![SHADER_FEATURE_F16.into()]);
    if device.capabilities().shader_f16 {
        assert!(matches!(
            device.shader_route(&declared),
            ShaderRoute::Naga(_)
        ));
        block(device.shader(declared)).unwrap();
    } else {
        assert!(matches!(
            device.shader_route(&declared),
            ShaderRoute::Unsupported
        ));
        assert!(matches!(
            block(device.shader(declared)),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn wgsl_f16_vertex_to_fragment_interface_has_exact_raster_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_f16 {
        println!("SKIP: default adapter does not expose shader-f16");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let module = block(device.shader(shader(vec![SHADER_FEATURE_F16.into()]))).unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let pipeline = block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: module.clone(),
            entry: "vertex_main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module,
            entry: "fragment_main".into(),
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
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    }))
    .unwrap();
    let [left, right] = render(&device, lane, &pipeline);
    // The fixed half is 0.5. At (1, 1) and (2, 1), the smooth values are
    // respectively 0.40625 and 0.46875 from the three distinct vertex halves.
    assert_eq!(left, [128, 104, 231, 255]);
    assert_eq!(right, [128, 120, 247, 255]);
}

fn render(device: &Device<Dx12>, lane: LaneId, pipeline: &RasterPipeline<Dx12>) -> [[u8; 4]; 2] {
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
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
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let uses = |stages, accesses| TextureUses { stages, accesses };
    let empty = uses(StageMask::EMPTY, AccessMask::EMPTY);
    let render = uses(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE);
    let copy = uses(StageMask::COPY, AccessMask::COPY_READ);
    let transition = |from, to, layouts| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layouts),
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[transition(
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )])
        .unwrap();
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
        store: StoreOp::Store,
    })];
    let area = Rect {
        x: 0,
        y: 0,
        width: 4,
        height: 4,
    };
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
        width: 4.0,
        height: 4.0,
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
            copy,
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [4, 4, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 4,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..1024).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: this recording is submitted once on the single plan step for its lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 6201,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the plan step owns the command recording for this submission.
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
        panic!("f16 raster submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: the completion covers the copy into the ticket's staging allocation.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    [
        bytes[256 + 4..256 + 8].try_into().unwrap(),
        bytes[256 + 8..256 + 12].try_into().unwrap(),
    ]
}
