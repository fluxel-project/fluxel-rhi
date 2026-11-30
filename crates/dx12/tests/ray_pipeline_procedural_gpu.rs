//! Procedural-AABB DXR pipeline construction and dispatch readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const RESULT_BYTES: u64 = 8;
const HLSL: &[u8] = br#"
RWByteAddressBuffer result : register(u0);
RaytracingAccelerationStructure scene : register(t1);

struct Payload { uint value; };
struct Attributes { float2 uv; };

[shader("raygeneration")]
void raygen() {
    uint index = DispatchRaysIndex().x;
    RayDesc ray;
    ray.Origin = index == 0 ? float3(0.0, 0.0, -2.0) : float3(2.0, 0.0, -2.0);
    ray.Direction = float3(0.0, 0.0, 1.0);
    ray.TMin = 0.0;
    ray.TMax = 10.0;
    Payload payload;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    result.Store(4 * index, payload.value);
}

[shader("miss")]
void miss(inout Payload payload) {
    payload.value = 0xdead;
}

[shader("intersection")]
void procedural_intersection() {
    Attributes attributes;
    attributes.uv = float2(0.25, 0.75);
    ReportHit(2.0, 0, attributes);
}

[shader("closesthit")]
void closest_hit(inout Payload payload, in Attributes attributes) {
    payload.value = attributes.uv.x == 0.25 && attributes.uv.y == 0.75 ? 0xcafe : 0xbad;
}
"#;

#[test]
fn procedural_aabb_pipeline_queries_creates_identifiers_and_traces() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray {
        eprintln!("SKIP: DXR pipelines unavailable on the default adapter");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let ray = device.ray().unwrap();
    let group_layout = bind_group_layout(&device);
    let library = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(63),
        bytes: Arc::from(HLSL),
        entries: vec![
            entry("raygen", ShaderStage::RayGeneration),
            entry("miss", ShaderStage::Miss),
            entry("procedural_intersection", ShaderStage::Intersection),
            entry("closest_hit", ShaderStage::ClosestHit),
        ],
        required_features: vec![],
    }))
    .unwrap();
    let descriptor = pipeline_descriptor(&device, &group_layout, library);
    ray.pipeline_support(&descriptor).unwrap();
    let pipeline = block(ray.create_pipeline(descriptor)).unwrap();
    let properties = ray.shader_table_properties().unwrap();
    let identifiers = (0..3)
        .map(|group| ray.shader_group_identifier(&pipeline, group).unwrap())
        .collect::<Vec<_>>();
    assert!(
        identifiers
            .iter()
            .all(|identifier| identifier.len() == properties.identifier_size as usize)
    );
    assert_ne!(identifiers[0], identifiers[1]);
    assert_ne!(identifiers[1], identifiers[2]);

    let mut encoder = device.encoder(lane).unwrap();
    let scene = build_procedural_scene(&device, &mut encoder);
    let output = buffer(
        &device,
        RESULT_BYTES,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    );
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..RESULT_BYTES,
                        view: StorageBufferView::Raw,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Acceleration(&scene),
                },
            ],
        })
        .unwrap();
    let table = shader_table(&device, &mut encoder, &identifiers, properties);
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let write = BufferUses {
        stages: StageMask::RAY,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    encoder
        .transition_resources(&[
            buffer_barrier(&output, RESULT_BYTES, empty, write),
            buffer_barrier(
                &table.raygen.buffer,
                table.raygen.buffer.properties().unwrap().size,
                empty,
                BufferUses {
                    stages: StageMask::RAY,
                    accesses: AccessMask::RAY_TRACING_SHADER_DATA_READ,
                },
            ),
        ])
        .unwrap();
    ray.set_pipeline(&mut encoder, &pipeline).unwrap();
    ray.set_bind_group(&mut encoder, 0, &group, &[]).unwrap();
    ray.trace_support(&pipeline, &table, [2, 1, 1]).unwrap();
    ray.trace(&mut encoder, &pipeline, &table, [2, 1, 1])
        .unwrap();
    encoder
        .transition_resources(&[buffer_barrier(&output, RESULT_BYTES, write, copy)])
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..RESULT_BYTES).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());
    drop((group, output, scene));
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the waited submission point covers the trace and the readback copy.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let actual = [
        u32::from_le_bytes(bytes[..4].try_into().unwrap()),
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
    ];
    println!("procedural AABB trace hit/miss witnesses {actual:?}");
    assert_eq!(actual, [0xcafe, 0xdead]);
}

fn entry(name: &str, stage: ShaderStage) -> ShaderEntryPoint {
    ShaderEntryPoint {
        name: name.into(),
        stage,
        workgroup_size: None,
    }
}

fn bind_group_layout(device: &Device<Dx12>) -> BindGroupLayout<Dx12> {
    device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vec![ShaderStage::RayGeneration],
                    ty: BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: RESULT_BYTES,
                        access: StorageAccess::ReadWrite,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vec![ShaderStage::RayGeneration],
                    ty: BindingType::AccelerationStructure,
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
            ],
        })
        .unwrap()
}

fn pipeline_descriptor(
    device: &Device<Dx12>,
    group_layout: &BindGroupLayout<Dx12>,
    library: Shader<Dx12>,
) -> RayPipelineDesc<Dx12> {
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[group_layout],
            push_constants: &[],
        })
        .unwrap();
    RayPipelineDesc {
        layout,
        shaders: ["raygen", "miss", "procedural_intersection", "closest_hit"]
            .into_iter()
            .map(|entry| PipelineStage {
                module: library.clone(),
                entry: entry.into(),
                constants: vec![],
            })
            .collect(),
        groups: vec![
            RayGroup {
                general: Some(0),
                closest_hit: None,
                any_hit: None,
                intersection: None,
                local_constants: None,
            },
            RayGroup {
                general: Some(1),
                closest_hit: None,
                any_hit: None,
                intersection: None,
                local_constants: None,
            },
            RayGroup {
                general: None,
                closest_hit: Some(3),
                any_hit: None,
                intersection: Some(2),
                local_constants: None,
            },
        ],
        max_recursion: 1,
        payload_bytes: 4,
        hit_attribute_bytes: 8,
        cache: None,
    }
}

fn build_procedural_scene(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
) -> AccelerationStructure<Dx12> {
    let ray = device.ray().unwrap();
    let aabb = buffer(
        device,
        24,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    );
    let bounds = [-0.5f32, -0.5, 0.0, 0.5, 0.5, 1.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    encoder.write_buffer(&aabb, 0, &bounds).unwrap();
    let blas_desc = AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::Aabbs {
            data: aabb.clone(),
            offset: 0,
            stride: 24,
            count: 1,
            opaque: false,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let blas = ray.create_acceleration(&blas_desc).unwrap();
    let tlas_desc = AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            transform: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
            mask: 255,
            custom_index: 0,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::NONE,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let blas_sizes = ray.sizes(&blas_desc).unwrap();
    let tlas_sizes = ray.sizes(&tlas_desc).unwrap();
    let blas_scratch = buffer(device, blas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let tlas_scratch = buffer(device, tlas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let accel_read = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    };
    let accel_write = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    };
    encoder
        .transition_resources(&[
            buffer_barrier(&aabb, 24, empty, accel_read),
            buffer_barrier(&blas_scratch, blas_sizes.scratch_bytes, empty, accel_write),
            buffer_barrier(&tlas_scratch, tlas_sizes.scratch_bytes, empty, accel_write),
        ])
        .unwrap();
    ray.build(encoder, &blas, &blas_scratch, &blas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &blas,
            before: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_WRITE,
            },
            after: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_READ,
            },
        }])
        .unwrap();
    ray.build(encoder, &tlas, &tlas_scratch, &tlas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_WRITE,
            },
            after: AccessScope {
                stages: StageMask::RAY,
                accesses: AccessMask::ACCEL_READ,
            },
        }])
        .unwrap();
    drop((aabb, blas, blas_scratch, tlas_scratch, blas_desc, tlas_desc));
    tlas
}

fn shader_table(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    identifiers: &[Vec<u8>],
    properties: ShaderTableProperties,
) -> ShaderTable<Dx12> {
    let stride = align(
        u64::from(properties.identifier_size),
        u64::from(properties.record_alignment),
    );
    let section = align(stride, u64::from(properties.table_alignment));
    let size = section * 3;
    let table_buffer = buffer(
        device,
        size,
        BufferUsage::SHADER_TABLE | BufferUsage::COPY_DST,
    );
    let mut bytes = vec![0; size as usize];
    for (index, identifier) in identifiers.iter().enumerate() {
        let offset = index * section as usize;
        bytes[offset..offset + identifier.len()].copy_from_slice(identifier);
    }
    encoder.write_buffer(&table_buffer, 0, &bytes).unwrap();
    let region = |offset| ShaderTableRegion {
        buffer: table_buffer.clone(),
        offset,
        size: stride,
        stride,
    };
    ShaderTable {
        raygen: region(0),
        miss: Some(region(section)),
        hit: Some(region(section * 2)),
        callable: None,
    }
}

fn buffer(device: &Device<Dx12>, size: u64, usage: BufferUsage) -> Buffer<Dx12> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage,
            memory: MemoryClass::Device,
        })
        .unwrap()
}

fn buffer_barrier(
    buffer: &Buffer<Dx12>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..size,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}

fn align(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    // SAFETY: the plan binds its sole command step to the encoder's graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 63_411,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the recorded work was produced by this device on the selected lane.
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
        _ => panic!("procedural DXR submission rejected"),
    }
}
