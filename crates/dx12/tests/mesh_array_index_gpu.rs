//! Mesh render-target array-index GPU conformance.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block as block_on;

const MESH: &[u8] = include_bytes!("assets/mesh_array_index/mesh.dxil");
const BASELINE_MESH: &[u8] = include_bytes!("assets/mesh_array_index/mesh_baseline.dxil");
const PIXEL: &[u8] = include_bytes!("assets/mesh_array_index/pixel.dxil");
const WIDTH: u32 = 4;
const COPY_BYTES_PER_LAYER: u64 = 1024;

#[test]
fn mesh_shader_writes_layer_seven_and_checks_full_range_admission() {
    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().mesh {
        eprintln!("SKIP: mesh shader tier unavailable");
        return;
    }
    let max_layers = device
        .capabilities()
        .limits
        .mesh_shader_limits
        .expect("mesh devices publish mesh limits")
        .max_mesh_output_layers;
    let mut mesh_desc = ShaderDesc {
        label: Some("mesh-array-index".into()),
        format: ShaderFormat::Dxil,
        bytes: Arc::from(MESH),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Mesh,
            workgroup_size: None,
        }],
        required_features: vec![SHADER_FEATURE_DX12_MESH_FULL_ARRAY_INDEX.into()],
    };
    let full_range = max_layers == 2048;
    let layers = if full_range {
        9
    } else {
        assert_eq!(max_layers, 8);
        assert!(matches!(
            device.shader_route(&mesh_desc),
            ShaderRoute::Unsupported
        ));
        assert!(matches!(
            block_on(device.shader(mesh_desc.clone())),
            Err(Error::Unsupported(_))
        ));
        println!("mesh full array index rejected at published {max_layers}-layer bound");
        mesh_desc.bytes = Arc::from(BASELINE_MESH);
        mesh_desc.required_features.clear();
        8
    };
    let mesh_stage = block_on(device.shader(mesh_desc)).unwrap();
    let pixel_stage = block_on(device.shader(ShaderDesc {
        label: Some("mesh-array-index-pixel".into()),
        format: ShaderFormat::Dxil,
        bytes: Arc::from(PIXEL),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Fragment,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let mesh = device.mesh().unwrap();
    let pipeline = block_on(mesh.create_pipeline(MeshPipelineDesc {
        layout,
        task: None,
        mesh: PipelineStage {
            module: mesh_stage,
            entry: "main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: pixel_stage,
            entry: "main".into(),
            constants: vec![],
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        })],
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        cache: None,
    }))
    .unwrap();
    let color = device
        .create_texture(&TextureDesc {
            label: Some("mesh-array-index-color".into()),
            dimension: TextureDimension::D2,
            extent: [WIDTH, WIDTH, 1],
            array_layers: layers,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &color,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2Array,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..layers,
            },
        )
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: Some("mesh-array-index-readback".into()),
            size: COPY_BYTES_PER_LAYER * 3,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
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
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..layers,
            },
            usage: StateTransition {
                from: empty,
                to: render,
            },
            layout: Some((ImageLayout::Undefined, ImageLayout::ColorAttachment)),
            ownership: None,
        })])
        .unwrap();
    {
        let colors = [Some(ColorAttachment {
            view: AttachmentView::Texture(&view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            store: StoreOp::Store,
        })];
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: Some("mesh-array-index".into()),
                colors: &colors,
                depth_stencil: None,
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: WIDTH,
                    height: WIDTH,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        mesh.bind_pipeline(&mut pass, &pipeline).unwrap();
        mesh.dispatch(&mut pass, [1 + u32::from(full_range), 1, 1])
            .unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..layers,
            },
            usage: StateTransition {
                from: render,
                to: copy,
            },
            layout: Some((ImageLayout::ColorAttachment, ImageLayout::CopySrc)),
            ownership: None,
        })])
        .unwrap();
    let copied_layers: &[u32] = if full_range { &[0, 7, 8] } else { &[0, 7] };
    for (copy_index, &layer) in copied_layers.iter().enumerate() {
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture: &color,
                    mip: 0,
                    origin: [0, 0, layer],
                    extent: [WIDTH, WIDTH, 1],
                    aspect: TextureAspects::COLOR,
                },
                &readback,
                TexelCopyBufferLayout {
                    offset: COPY_BYTES_PER_LAYER * copy_index as u64,
                    bytes_per_row: 256,
                    rows_per_image: WIDTH,
                },
            )
            .unwrap();
    }
    let ticket = encoder
        .readback_buffer(&readback, 0..COPY_BYTES_PER_LAYER * 3)
        .unwrap();
    let work = encoder.finish().unwrap();
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 4113,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let receipt = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = receipt else {
        panic!("mesh array-index submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block_on(device.wait_completion(point)).unwrap();
    let bytes = unsafe { block_on(device.read_after(ticket, point)).unwrap().bytes };
    let center = 2 * 256 + 2 * 4;
    assert_eq!(&bytes[center..center + 4], &[0, 0, 0, 255]);
    let layer_seven = COPY_BYTES_PER_LAYER as usize + center;
    assert_eq!(&bytes[layer_seven..layer_seven + 4], &[255, 0, 0, 255]);
    if full_range {
        let layer_eight = COPY_BYTES_PER_LAYER as usize * 2 + center;
        assert_eq!(&bytes[layer_eight..layer_eight + 4], &[0, 255, 0, 255]);
        println!("mesh array index read back clear, layer 7 red, layer 8 green");
    } else {
        println!("mesh array index read back clear and layer 7 red at the baseline bound");
    }
}
