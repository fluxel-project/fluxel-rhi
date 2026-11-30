//! DXR library export admission and real TraceRay through sparse TLAS arrays.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "dxr_tlas_array_gpu/scene.rs"]
mod scene;
#[path = "support/mod.rs"]
mod support;
use support::block;

const SOURCE: &[u8] = include_bytes!("assets/dxr_tlas_array.hlsl");
const STRIPPED_LIBRARY: &[u8] = include_bytes!("assets/dxr_tlas_array.dxil");
const RESULT_BYTES: u64 = 12;

#[test]
fn dxr_library_traces_distinct_slots_and_null_descriptors() {
    let Some(device) = device() else { return };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(lane).unwrap();
    let instances = scene::build(&device, &mut encoder);
    let hole = [Some(&instances[0]), None, Some(&instances[1])];
    let short = [Some(&instances[0]), Some(&instances[1])];
    let slots = [
        (hole.as_slice(), [17, 253, 29]),
        (short.as_slice(), [17, 29, 253]),
    ];
    let runtime_layout = layout(&device, BindingCount::RuntimeSized { max_count: 3 });
    let fixed_layout = layout(&device, BindingCount::Fixed(3));
    let tickets = [ShaderFormat::Hlsl(63), ShaderFormat::Dxil].map(|format| {
        let runtime = create_pipeline(&device, &runtime_layout, format, "runtime_raygen", Some(4));
        let fixed = create_pipeline(&device, &fixed_layout, format, "fixed_raygen", None);
        let runtime_tickets = slots.map(|(entries, expected)| {
            (
                record(&device, &mut encoder, &runtime_layout, &runtime, entries),
                expected,
            )
        });
        let (entries, expected) = slots[0];
        let fixed_ticket = record(&device, &mut encoder, &fixed_layout, &fixed, entries);
        (format, runtime_tickets, (fixed_ticket, expected))
    });
    let work = encoder.finish().unwrap();
    drop(instances);
    let point = submit(&device, lane, work);
    block(device.wait_completion(&point)).unwrap();
    for (format, [hole, tail], fixed) in tickets {
        for (route, (ticket, expected)) in [
            ("runtime hole", hole),
            ("runtime short tail", tail),
            ("fixed hole", fixed),
        ] {
            // SAFETY: the completion covers every DispatchRays and readback on the list.
            let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
            let actual = std::array::from_fn::<u32, 3, _>(|index| {
                u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
            });
            println!("{format:?} {route}: {actual:?}");
            assert_eq!(actual, expected, "{format:?} {route}");
        }
    }
}

#[test]
fn dxr_library_rejects_incompatible_selected_export_spans_and_oversized_arrays() {
    let Some(device) = device() else { return };
    let ray = device.ray().unwrap();
    let fixed = layout(&device, BindingCount::Fixed(2));
    let runtime = layout(&device, BindingCount::RuntimeSized { max_count: 3 });
    // The precompiled library retains RDAT for both exports, but only the
    // selected export's register and binding span may qualify the pipeline.
    for (group, export, register) in [
        (&fixed, "fixed_raygen", None),
        (&fixed, "runtime_raygen", Some(4)),
        (&runtime, "runtime_raygen", Some(5)),
        (&runtime, "fixed_raygen", Some(4)),
    ] {
        let desc = pipeline_desc(&device, group, ShaderFormat::Dxil, export, register);
        let query = ray
            .pipeline_support(&desc)
            .expect_err("wrong DXIL export span accepted by query");
        let result = block(ray.create_pipeline(desc))
            .err()
            .expect("wrong DXIL export span accepted by creation");
        println!("DXIL {export}, explicit register {register:?}: {result:?}");
        assert_eq!(result, query);
        assert!(
            matches!(&result, Error::Shader(message) if message.contains("acceleration register range"))
        );
        // HLSL export spans are known after the source has been linked.
        let source_desc = pipeline_desc(&device, group, ShaderFormat::Hlsl(63), export, register);
        assert_eq!(block(ray.create_pipeline(source_desc)).err(), Some(result));
    }
    let output = buffer(&device, RESULT_BYTES, BufferUsage::STORAGE);
    let oversized = [None; 4];
    assert_eq!(
        group(&device, &runtime, &output, &oversized).err(),
        Some(Error::InvalidRange)
    );
    assert_eq!(
        group(&device, &fixed, &output, &oversized).err(),
        Some(Error::InvalidState)
    );
}

fn device() -> Option<Device<Dx12>> {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let c = device.capabilities();
    if !(c.ray
        && c.acceleration_structure_binding_arrays
        && c.runtime_sized_acceleration_structure_binding_arrays
        && c.partially_bound_acceleration_structure_binding_arrays
        && c.nonuniform_acceleration_structure_indexing
        && c.native_binding_registers)
    {
        eprintln!("SKIP: DXR runtime, partial or nonuniform AS binding unavailable");
        return None;
    }
    Some(device)
}

fn layout(device: &Device<Dx12>, count: BindingCount) -> BindGroupLayout<Dx12> {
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
                    count,
                    partially_bound: true,
                    nonuniform_indexing: true,
                },
            ],
        })
        .unwrap()
}

fn group(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    output: &Buffer<Dx12>,
    instances: &[Option<&AccelerationStructure<Dx12>>],
) -> Result<BindGroup<Dx12>> {
    device.create_bind_group(&BindGroupDesc {
        label: None,
        layout,
        entries: &[
            BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: output,
                    range: 0..RESULT_BYTES,
                    view: StorageBufferView::Structured { stride: 4 },
                },
            },
            BindGroupEntry {
                binding: 1,
                resource: BindingResource::Array(
                    instances
                        .iter()
                        .map(|value| value.map(BindingResource::Acceleration))
                        .collect(),
                ),
            },
        ],
    })
}

fn pipeline_desc(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    format: ShaderFormat,
    raygen: &str,
    register: Option<u32>,
) -> RayPipelineDesc<Dx12> {
    let layout_desc = PipelineLayoutDesc {
        label: None,
        groups: &[layout],
        push_constants: &[],
    };
    let layout = if let Some(register) = register {
        device
            .create_pipeline_layout_with_native_registers(
                &layout_desc,
                &[
                    NativeBindingRegister {
                        group: 0,
                        binding: 0,
                        register: 0,
                    },
                    NativeBindingRegister {
                        group: 0,
                        binding: 1,
                        register,
                    },
                ],
            )
            .unwrap()
    } else {
        device.create_pipeline_layout(&layout_desc).unwrap()
    };
    let entries = [
        ("runtime_raygen", ShaderStage::RayGeneration),
        ("fixed_raygen", ShaderStage::RayGeneration),
        ("miss", ShaderStage::Miss),
        ("closest_hit", ShaderStage::ClosestHit),
    ];
    let shader = block(
        device.shader(ShaderDesc {
            label: None,
            format,
            bytes: Arc::from(match format {
                ShaderFormat::Dxil => STRIPPED_LIBRARY,
                _ => SOURCE,
            }),
            entries: entries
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
    let group = |general, closest_hit| RayGroup {
        general,
        closest_hit,
        any_hit: None,
        intersection: None,
        local_constants: None,
    };
    RayPipelineDesc {
        layout,
        shaders: [raygen, "miss", "closest_hit"]
            .into_iter()
            .map(|entry| PipelineStage {
                module: shader.clone(),
                entry: entry.into(),
                constants: vec![],
            })
            .collect(),
        groups: vec![
            group(Some(0), None),
            group(Some(1), None),
            group(None, Some(2)),
        ],
        max_recursion: 1,
        payload_bytes: 4,
        hit_attribute_bytes: 8,
        cache: None,
    }
}

fn create_pipeline(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    format: ShaderFormat,
    raygen: &str,
    register: Option<u32>,
) -> RayPipeline<Dx12> {
    let ray = device.ray().unwrap();
    let desc = pipeline_desc(device, layout, format, raygen, register);
    ray.pipeline_support(&desc)
        .unwrap_or_else(|error| panic!("{format:?} {raygen} query: {error:?}"));
    block(ray.create_pipeline(desc))
        .unwrap_or_else(|error| panic!("{format:?} {raygen} pipeline: {error:?}"))
}

fn record(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    pipeline: &RayPipeline<Dx12>,
    entries: &[Option<&AccelerationStructure<Dx12>>],
) -> ReadbackTicket<Dx12> {
    let output = buffer(
        device,
        RESULT_BYTES,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
    );
    let group = group(device, layout, &output, entries).unwrap();
    let ray = device.ray().unwrap();
    let properties = ray.shader_table_properties().unwrap();
    let identifier_bytes = properties.identifier_size as u64;
    let stride = identifier_bytes.div_ceil(properties.record_alignment as u64)
        * properties.record_alignment as u64;
    let section =
        stride.div_ceil(properties.table_alignment as u64) * properties.table_alignment as u64;
    let table_bytes = section * 3;
    let table_buffer = buffer(
        device,
        table_bytes,
        BufferUsage::SHADER_TABLE | BufferUsage::COPY_DST,
    );
    let mut data = vec![0; table_bytes as usize];
    for index in 0..3 {
        let offset = (section * u64::from(index)) as usize;
        let identifier = ray.shader_group_identifier(pipeline, index).unwrap();
        data[offset..offset + identifier.len()].copy_from_slice(&identifier);
    }
    encoder.write_buffer(&table_buffer, 0, &data).unwrap();
    let region = |offset| ShaderTableRegion {
        buffer: table_buffer.clone(),
        offset,
        size: stride,
        stride,
    };
    let table = ShaderTable {
        raygen: region(0),
        miss: Some(region(section)),
        hit: Some(region(section * 2)),
        callable: None,
    };
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let write = BufferUses {
        stages: StageMask::RAY,
        accesses: AccessMask::SHADER_WRITE,
    };
    encoder
        .transition_resources(&[
            barrier(&output, RESULT_BYTES, empty, write),
            barrier(
                &table_buffer,
                table_bytes,
                empty,
                BufferUses {
                    stages: StageMask::RAY,
                    accesses: AccessMask::RAY_TRACING_SHADER_DATA_READ,
                },
            ),
        ])
        .unwrap();
    ray.set_pipeline(encoder, pipeline).unwrap();
    ray.set_bind_group(encoder, 0, &group, &[]).unwrap();
    ray.trace(encoder, pipeline, &table, [3, 1, 1]).unwrap();
    encoder
        .transition_resources(&[barrier(
            &output,
            RESULT_BYTES,
            write,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.readback_buffer(&output, 0..RESULT_BYTES).unwrap()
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

fn barrier(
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

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    // SAFETY: the plan describes one command step on this list's recording lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 61_403,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: this recording is bound once to its matching step on the same device.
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
        panic!("DXR array work rejected")
    };
    receipt.checkpoints.into_iter().next().unwrap().point
}
