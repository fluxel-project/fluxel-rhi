//! Standard WGSL immediate-address-space admission and GPU readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const LEGAL: &[u8] = br#"
struct Nested { weight: f32, _padding: f32, pair: vec2<u32>, }
struct Data { transform: mat3x2<f32>, nested: Nested, tail: u32, }
var<immediate> data: Data;
@group(0) @binding(0) var<storage, read_write> output: array<u32, 4>;
@compute @workgroup_size(1) fn main() {
  output[0] = bitcast<u32>(data.transform[2][1]);
  output[1] = bitcast<u32>(data.nested.weight);
  output[2] = data.nested.pair.y;
  output[3] = data.tail;
}
"#;

const RASTER_VERTEX: &[u8] = br#"
var<immediate> red: u32;
struct VertexOut { @builtin(position) position: vec4<f32>, @location(0) color: f32, }
@vertex fn main(@builtin(vertex_index) index: u32) -> VertexOut {
  let positions = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var out: VertexOut;
  out.position = vec4<f32>(positions[index], 0.0, 1.0);
  out.color = f32(red) / 255.0;
  return out;
}
"#;

const RASTER_FRAGMENT: &[u8] = br#"
struct Channels { blue: u32, green: u32, }
var<immediate> channels: Channels;
@fragment fn main(@location(0) red: f32) -> @location(0) vec4<f32> {
  return vec4<f32>(red, f32(channels.green) / 255.0, f32(channels.blue) / 255.0, 1.0);
}
"#;

#[test]
fn standard_wgsl_immediate_matrix_and_nested_struct_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().wgsl_immediate_data {
        eprintln!("SKIP: standard WGSL immediate address space unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 16,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 16,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &group_layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &output,
                    range: 0..16,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let shader = shader(&device, LEGAL).unwrap();
    let layout = pipeline_layout(&device, &group_layout, 0..44).unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: layout.clone(),
                compute: PipelineStage {
                    module: shader,
                    entry: "main".into(),
                    constants: vec![],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )
    .unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let transition = |buffer, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..16,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[transition(&output, empty, write)])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    // WGSL offsets: matrix columns occupy 0, 8, and 16; nested members are
    // at 24, 32/36, and the outer tail is at 40.  Start cleared, then update
    // only the four words read below to prove partial DWORD writes.
    pass.push_constants(0, &[0; 44]).unwrap();
    pass.push_constants(20, &6.25f32.to_ne_bytes()).unwrap();
    pass.push_constants(24, &3.5f32.to_ne_bytes()).unwrap();
    pass.push_constants(36, &0x1122_3344u32.to_ne_bytes())
        .unwrap();
    pass.push_constants(40, &0x5566_7788u32.to_ne_bytes())
        .unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(&output, write, copy)])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 16).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..16).unwrap();
    let work = encoder.finish().unwrap();
    let point = submit(&device, lane, work);
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the submitted completion covers the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let words: Vec<_> = bytes[..16]
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(
        words,
        vec![
            6.25f32.to_bits(),
            3.5f32.to_bits(),
            0x1122_3344,
            0x5566_7788,
        ]
    );
}

#[test]
fn standard_wgsl_immediate_rejects_arrays_and_missing_range() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().wgsl_immediate_data {
        return;
    }
    for source in [
        b"var<immediate> data: array<u32, 2>; @compute @workgroup_size(1) fn main() {}"
            .as_slice(),
        b"struct Bad { values: array<u32, 2>, } var<immediate> data: Bad; @compute @workgroup_size(1) fn main() {}"
            .as_slice(),
        b"struct Inner { values: array<u32, 2>, } struct Bad { inner: Inner, } var<immediate> data: Bad; @compute @workgroup_size(1) fn main() {}"
            .as_slice(),
    ] {
        assert!(matches!(shader(&device, source), Err(Error::Shader(_))));
    }
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 16,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let legal_shader = shader(&device, LEGAL).unwrap();
    let insufficient = pipeline_layout(&device, &layout, 0..4).unwrap();
    assert!(matches!(
        block(
            device
                .compute()
                .unwrap()
                .create_pipeline(ComputePipelineDesc {
                    label: None,
                    layout: insufficient,
                    compute: PipelineStage {
                        module: legal_shader,
                        entry: "main".into(),
                        constants: vec![],
                    },
                    cache: None,
                    required_subgroup_size: None,
                })
        ),
        Err(Error::Shader(_))
    ));
    assert!(matches!(
        shader(
            &device,
            b"struct TooLarge { a0:u32, a1:u32, a2:u32, a3:u32, a4:u32, a5:u32, a6:u32, a7:u32, a8:u32, a9:u32, a10:u32, a11:u32, a12:u32, a13:u32, a14:u32, a15:u32, a16:u32, } var<immediate> data: TooLarge; @compute @workgroup_size(1) fn main() {}",
        ),
        Err(Error::InvalidRange)
    ));
    // Each graphics stage gets 32 DWORDs. A storage table adds the 65th.
    let full_root_ranges = [PushConstantRange {
        stages: vec![ShaderStage::Vertex, ShaderStage::Fragment],
        range: 0..128,
    }];
    let full_root_desc = PipelineLayoutDesc {
        label: None,
        groups: &[],
        push_constants: &full_root_ranges,
    };
    assert!(device.create_pipeline_layout(&full_root_desc).is_ok());
    assert!(matches!(
        device.create_pipeline_layout(&PipelineLayoutDesc {
            groups: &[&layout],
            ..full_root_desc
        }),
        Err(Error::Unsupported("DX12 root signature DWORD budget"))
    ));
    let reserved_uniform = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                // DX12's default group-0 CBV register is b1, which is the
                // fixed standard-immediate CBV register.  The collision must
                // be rejected while creating the public pipeline layout.
                binding: 1,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::UniformBuffer {
                    dynamic_offset: false,
                    min_size: 4,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    assert!(matches!(
        device.create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&reserved_uniform],
            push_constants: &[PushConstantRange {
                stages: vec![ShaderStage::Compute],
                range: 0..4,
            }],
        }),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn standard_wgsl_immediate_raster_stage_ranges_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().wgsl_immediate_data {
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[
                PushConstantRange {
                    stages: vec![ShaderStage::Vertex],
                    range: 0..4,
                },
                PushConstantRange {
                    stages: vec![ShaderStage::Fragment],
                    range: 0..8,
                },
            ],
        })
        .unwrap();
    let pipeline = block(device.raster_pipeline(RasterPipelineDesc {
        label: None,
        layout,
        vertex: PipelineStage {
            module: shader_stage(&device, RASTER_VERTEX, "main", ShaderStage::Vertex).unwrap(),
            entry: "main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: shader_stage(&device, RASTER_FRAGMENT, "main", ShaderStage::Fragment).unwrap(),
            entry: "main".into(),
            constants: vec![],
        }),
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
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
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
            size: 256,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let range = || Subresources {
        texture: &texture,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    };
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: range(),
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: TextureUses {
                    stages: StageMask::COLOR_OUTPUT,
                    accesses: AccessMask::COLOR_WRITE,
                },
            },
            layout: Some((ImageLayout::Undefined, ImageLayout::ColorAttachment)),
            ownership: None,
        })])
        .unwrap();
    let colors = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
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
                width: 1,
                height: 1,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.viewport(Viewport {
        x: 0.0,
        y: 0.0,
        width: 1.0,
        height: 1.0,
        min_depth: 0.0,
        max_depth: 1.0,
    })
    .unwrap();
    pass.scissor(Rect {
        x: 0,
        y: 0,
        width: 1,
        height: 1,
    })
    .unwrap();
    let extras = device.raster_extras().unwrap();
    extras
        .push_constants(&mut pass, StageMask::VERTEX, 0, &17u32.to_ne_bytes())
        .unwrap();
    extras
        .push_constants(&mut pass, StageMask::FRAGMENT, 0, &187u32.to_ne_bytes())
        .unwrap();
    extras
        .push_constants(&mut pass, StageMask::FRAGMENT, 4, &93u32.to_ne_bytes())
        .unwrap();
    pass.draw(0..3, 0..1).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: range(),
            usage: StateTransition {
                from: TextureUses {
                    stages: StageMask::COLOR_OUTPUT,
                    accesses: AccessMask::COLOR_WRITE,
                },
                to: TextureUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            layout: Some((ImageLayout::ColorAttachment, ImageLayout::CopySrc)),
            ownership: None,
        })])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [1, 1, 1],
                aspect: TextureAspects::COLOR,
            },
            &readback,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 1,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..256).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the submitted completion covers the raster readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(&bytes[..4], &[17, 93, 187, 255]);
}

fn shader(device: &Device<Dx12>, bytes: &[u8]) -> Result<Shader<Dx12>> {
    shader_stage(device, bytes, "main", ShaderStage::Compute)
}

fn shader_stage(
    device: &Device<Dx12>,
    bytes: &[u8],
    entry: &str,
    stage: ShaderStage,
) -> Result<Shader<Dx12>> {
    block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: entry.into(),
            stage,
            workgroup_size: (stage == ShaderStage::Compute).then_some([1, 1, 1]),
        }],
        required_features: vec![SHADER_FEATURE_IMMEDIATE_DATA.into()],
    }))
}

fn pipeline_layout(
    device: &Device<Dx12>,
    group: &BindGroupLayout<Dx12>,
    range: std::ops::Range<u32>,
) -> Result<PipelineLayout<Dx12>> {
    device.create_pipeline_layout(&PipelineLayoutDesc {
        label: None,
        groups: &[group],
        push_constants: &[PushConstantRange {
            stages: vec![ShaderStage::Compute],
            range,
        }],
    })
}

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 68_412,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("immediate fixture submit rejected"),
    }
}
