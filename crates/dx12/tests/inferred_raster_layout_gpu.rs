//! DX12 inferred WGSL raster-layout conformance through an offscreen readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn inferred_wgsl_raster_layout_merges_stages_omits_inactive_groups_and_draws() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let source = br#"
struct Shared {
    shift: f32,
    color: vec4<f32>,
}
struct Tint {
    color: vec4<f32>,
}
@group(0) @binding(0) var<uniform> shared_uniform: Shared;
@group(1) @binding(0) var<uniform> inactive: vec4<f32>;
@group(2) @binding(0) var<uniform> tint: Tint;

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    let position = positions[index] + vec2<f32>(shared_uniform.shift, 0.0);
    return vec4<f32>(position, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return shared_uniform.color * tint.color;
}
"#;
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(&source[..]),
        entries: vec![
            ShaderEntryPoint {
                name: "vs_main".into(),
                stage: ShaderStage::Vertex,
                workgroup_size: None,
            },
            ShaderEntryPoint {
                name: "fs_main".into(),
                stage: ShaderStage::Fragment,
                workgroup_size: None,
            },
        ],
        required_features: vec![],
    }))
    .unwrap();
    let vertex = PipelineStage {
        module: shader.clone(),
        entry: "vs_main".into(),
        constants: vec![],
    };
    let fragment = PipelineStage {
        module: shader,
        entry: "fs_main".into(),
        constants: vec![],
    };
    let layout = device
        .infer_pipeline_layout(
            &[
                (ShaderStage::Vertex, &vertex),
                (ShaderStage::Fragment, &fragment),
            ],
            &[],
            &[],
        )
        .unwrap();

    let group_zero = layout.bind_group_layout(0).unwrap();
    assert_eq!(group_zero.entries().len(), 1);
    assert_eq!(group_zero.entries()[0].binding, 0);
    assert_eq!(
        group_zero.entries()[0].visibility,
        vec![ShaderStage::Vertex, ShaderStage::Fragment]
    );
    assert_eq!(
        group_zero.entries()[0].ty,
        BindingType::UniformBuffer {
            dynamic_offset: false,
            min_size: 32,
        }
    );
    // The selected entry points do not use this declaration. Core retains the
    // index so group 2 stays stable, but the group itself is intentionally empty.
    assert!(layout.bind_group_layout(1).unwrap().entries().is_empty());
    let group_two = layout.bind_group_layout(2).unwrap();
    assert_eq!(group_two.entries().len(), 1);
    assert_eq!(group_two.entries()[0].binding, 0);
    assert_eq!(
        group_two.entries()[0].visibility,
        vec![ShaderStage::Fragment]
    );

    let pipeline = block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout: layout.clone(),
        vertex,
        fragment: Some(fragment),
        vertex_buffers: vec![],
        color_targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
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
    let cloned = pipeline.clone();
    let captured_layout = cloned.layout().unwrap();
    let captured_zero = captured_layout.bind_group_layout(0).unwrap();
    assert_eq!(captured_zero.entries().len(), 1);
    assert_eq!(captured_zero.entries()[0].binding, 0);
    assert_eq!(
        captured_zero.entries()[0].visibility,
        vec![ShaderStage::Vertex, ShaderStage::Fragment]
    );
    assert!(
        captured_layout
            .bind_group_layout(1)
            .unwrap()
            .entries()
            .is_empty()
    );
    let captured_two = captured_layout.bind_group_layout(2).unwrap();
    assert_eq!(captured_two.entries().len(), 1);
    assert_eq!(captured_two.entries()[0].binding, 0);
    assert_eq!(
        captured_two.entries()[0].visibility,
        vec![ShaderStage::Fragment]
    );

    let shared = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 32,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let tint = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let shared_group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: captured_layout.bind_group_layout(0).unwrap(),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: &shared,
                    range: 0..32,
                },
            }],
        })
        .unwrap();
    let tint_group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: captured_layout.bind_group_layout(2).unwrap(),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: &tint,
                    range: 0..16,
                },
            }],
        })
        .unwrap();
    let color = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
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
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    let mut shared_bytes = vec![0; 32];
    for (index, value) in [0.0f32, 1.0, 0.0, 1.0].into_iter().enumerate() {
        shared_bytes[16 + index * 4..20 + index * 4].copy_from_slice(&value.to_ne_bytes());
    }
    encoder.write_buffer(&shared, 0, &shared_bytes).unwrap();
    encoder
        .write_buffer(
            &tint,
            0,
            &[1.0f32, 1.0, 1.0, 1.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let barrier = |from, to, layout| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layout),
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[barrier(
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )])
        .unwrap();
    let attachments = [Some(ColorAttachment {
        view: AttachmentView::Texture(&color_view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
        store: StoreOp::Store,
    })];
    let mut pass = encoder
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &attachments,
            depth_stencil: None,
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
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 4.0,
        height: 4.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(Rect {
        x: 0,
        y: 0,
        width: 4,
        height: 4,
    })
    .unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &shared_group, &[]).unwrap();
    pass.set_bind_group(2, &tint_group, &[]).unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[barrier(
            render,
            copy,
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &color,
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
    // SAFETY: the one command step belongs to the graphics lane used for recording.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 922_001,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the finished encoder is submitted once in its planned command step.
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
    let point = match outcome {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("submission rejected"),
    };
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion point covers the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let center = &bytes[2 * 256 + 2 * 4..2 * 256 + 2 * 4 + 4];
    assert_eq!(center, &[0, 255, 0, 255]);
    println!("inferred raster layout center pixel {center:?}");
}
