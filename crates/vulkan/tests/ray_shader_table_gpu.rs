//! Real Vulkan hit, miss and callable shader-table selection.
#![cfg(feature = "hardware-tests")]

#[path = "support/mod.rs"]
mod support;

use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::{Vulkan, VulkanInstance};
use std::sync::Arc;
use support::block;

const COPY_WRITE: BufferUses = buffer_uses(StageMask::COPY, AccessMask::COPY_WRITE);
const COPY_READ: BufferUses = buffer_uses(StageMask::COPY, AccessMask::COPY_READ);
const RAY_WRITE: BufferUses = buffer_uses(StageMask::RAY, AccessMask::SHADER_WRITE);
const BUILD_READ: AccessScope = scope(StageMask::ACCELERATION, AccessMask::ACCEL_READ);
const BUILD_WRITE: AccessScope = scope(StageMask::ACCELERATION, AccessMask::ACCEL_WRITE);
const TABLE_READ: BufferUses =
    buffer_uses(StageMask::RAY, AccessMask::RAY_TRACING_SHADER_DATA_READ);
const NO_ACCESS: BufferUses = buffer_uses(StageMask::EMPTY, AccessMask::EMPTY);
const OUTPUT_BYTES: u64 = 16;
const DIMS: [u32; 3] = [1, 1, 1];

#[test]
fn trace_selects_native_hit_miss_and_callable_records() {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray {
        eprintln!("SKIP: Vulkan ray pipelines unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(lane).unwrap();
    let scene = build_scene(&device, &ray, &mut encoder);
    let output = buffer(
        &device,
        OUTPUT_BYTES,
        BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
    );
    let entries = [
        BindingType::AccelerationStructure,
        BindingType::StorageBuffer {
            dynamic_offset: false,
            min_size: OUTPUT_BYTES,
            access: StorageAccess::ReadWrite,
        },
    ];
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: entries
                .into_iter()
                .enumerate()
                .map(|(binding, ty)| BindGroupLayoutEntry {
                    binding: binding as u32,
                    visibility: vec![ShaderStage::RayGeneration],
                    ty,
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                })
                .collect(),
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Acceleration(&scene),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..OUTPUT_BYTES,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap();
    let pipeline = pipeline(&device, &ray, &layout);
    let indexed = make_table(&device, &ray, &pipeline, &mut encoder);
    let mut broadcast = indexed.clone();
    for section in [
        &mut broadcast.hit,
        &mut broadcast.miss,
        &mut broadcast.callable,
    ] {
        let section = section.as_mut().unwrap();
        section.size = section.stride;
        section.stride = 0;
    }
    let mut empty = broadcast.clone();
    empty.miss.as_mut().unwrap().size = 0;
    let mut short = broadcast.clone();
    short.hit.as_mut().unwrap().size =
        u64::from(ray.shader_table_properties().unwrap().identifier_size) - 1;
    let mut invalid_raygen = broadcast.clone();
    invalid_raygen.raygen.stride = 0;
    for invalid in [empty, short, invalid_raygen] {
        assert_eq!(
            ray.trace_support(&pipeline, &invalid, DIMS),
            Err(Error::InvalidRange)
        );
        let mut rejected = device.encoder(lane).unwrap();
        ray.set_pipeline(&mut rejected, &pipeline).unwrap();
        assert_eq!(
            ray.trace(&mut rejected, &pipeline, &invalid, DIMS),
            Err(Error::InvalidRange)
        );
    }
    ray.set_pipeline(&mut encoder, &pipeline).unwrap();
    ray.set_bind_group(&mut encoder, 0, &group, &[]).unwrap();
    encoder
        .write_buffer(&output, 0, &[0xff; OUTPUT_BYTES as usize])
        .unwrap();
    transition(&mut encoder, &output, OUTPUT_BYTES, COPY_WRITE, RAY_WRITE);
    let mut results = Vec::new();
    for table in [&indexed, &broadcast] {
        ray.trace_support(&pipeline, table, DIMS).unwrap();
        ray.trace(&mut encoder, &pipeline, table, DIMS).unwrap();
        transition(&mut encoder, &output, OUTPUT_BYTES, RAY_WRITE, COPY_READ);
        results.push(encoder.readback_buffer(&output, 0..OUTPUT_BYTES).unwrap());
        transition(&mut encoder, &output, OUTPUT_BYTES, COPY_READ, RAY_WRITE);
    }
    let point = submit(&device, lane, encoder);
    block(device.wait_completion(&point)).unwrap();
    let actual: Vec<Vec<u32>> = results
        .into_iter()
        .map(|readback| {
            // SAFETY: this readback belongs to the step covered by the point.
            let result = unsafe { block(device.read_after(readback, &point)).unwrap() };
            result
                .bytes
                .chunks_exact(4)
                .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
                .collect()
        })
        .collect();
    eprintln!("Vulkan indexed and zero-stride shader table readback: {actual:x?}");
    assert_eq!(actual[0], [0x102, 0x302, 0x202, 0x302]);
    assert_eq!(actual[1], [0x101, 0x301, 0x201, 0x301]);
}

fn pipeline(
    device: &Device<Vulkan>,
    ray: &RayDomain<'_, Vulkan>,
    group: &BindGroupLayout<Vulkan>,
) -> RayPipeline<Vulkan> {
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[group],
            push_constants: &[],
        })
        .unwrap();
    let stages: [(ShaderStage, &[u8]); 4] = [
        (
            ShaderStage::RayGeneration,
            include_bytes!("assets/ray_shader_table/zero_stride.rgen.spv"),
        ),
        (
            ShaderStage::Miss,
            include_bytes!("assets/ray_shader_table/zero_stride.rmiss.spv"),
        ),
        (
            ShaderStage::ClosestHit,
            include_bytes!("assets/ray_shader_table/zero_stride.rchit.spv"),
        ),
        (
            ShaderStage::Callable,
            include_bytes!("assets/ray_shader_table/zero_stride.rcall.spv"),
        ),
    ];
    let shaders = stages
        .into_iter()
        .map(|(stage, bytes)| PipelineStage {
            module: block(device.shader(ShaderDesc {
                label: None,
                format: ShaderFormat::SpirV,
                bytes: Arc::from(bytes),
                entries: vec![ShaderEntryPoint {
                    name: "main".into(),
                    stage,
                    workgroup_size: None,
                }],
                required_features: vec![],
            }))
            .unwrap(),
            entry: "main".into(),
            constants: vec![],
        })
        .collect();
    let groups = (0..4)
        .map(|index| RayGroup {
            general: (index != 2).then_some(index),
            closest_hit: (index == 2).then_some(index),
            any_hit: None,
            intersection: None,
            local_constants: (index != 0).then_some(RayLocalConstants {
                group: 1,
                binding: 0,
                size_bytes: 4,
            }),
        })
        .collect();
    let desc = RayPipelineDesc {
        layout,
        shaders,
        groups,
        max_recursion: 1,
        payload_bytes: 4,
        hit_attribute_bytes: 8,
        cache: None,
    };
    ray.pipeline_support(&desc).unwrap();
    block(ray.create_pipeline(desc)).unwrap()
}

fn make_table(
    device: &Device<Vulkan>,
    ray: &RayDomain<'_, Vulkan>,
    pipeline: &RayPipeline<Vulkan>,
    encoder: &mut CommandEncoder<Vulkan>,
) -> ShaderTable<Vulkan> {
    let props = ray.shader_table_properties().unwrap();
    let record_align = u64::from(props.record_alignment);
    let table_align = u64::from(props.table_alignment);
    let record_size = u64::from(props.identifier_size);
    let stride = (record_size + 4).div_ceil(record_align) * record_align;
    let section_pitch = (stride * 2).div_ceil(table_align) * table_align;
    let table_buffer = buffer(
        device,
        section_pitch * 4,
        BufferUsage::SHADER_TABLE | BufferUsage::COPY_DST,
    );
    let mut bytes = vec![0u8; (section_pitch * 4) as usize];
    for (section, records) in [
        (0, &[0u32][..]),
        (1, &[0x201, 0x202]),
        (2, &[0x101, 0x102]),
        (3, &[0x301, 0x302]),
    ] {
        let handle = ray.shader_group_identifier(pipeline, section).unwrap();
        assert_eq!(handle.len(), record_size as usize);
        for (record, data) in records.iter().enumerate() {
            let offset = (u64::from(section) * section_pitch + record as u64 * stride) as usize;
            bytes[offset..offset + handle.len()].copy_from_slice(&handle);
            let after_handle = offset + handle.len();
            bytes[after_handle..after_handle + 4].copy_from_slice(&data.to_ne_bytes());
        }
    }
    encoder.write_buffer(&table_buffer, 0, &bytes).unwrap();
    transition(
        encoder,
        &table_buffer,
        section_pitch * 4,
        COPY_WRITE,
        TABLE_READ,
    );
    let region = |section, count| ShaderTableRegion {
        buffer: table_buffer.clone(),
        offset: section * section_pitch,
        size: count * stride,
        stride,
    };
    ShaderTable {
        raygen: region(0, 1),
        miss: Some(region(1, 2)),
        hit: Some(region(2, 2)),
        callable: Some(region(3, 2)),
    }
}

fn build_scene(
    device: &Device<Vulkan>,
    ray: &RayDomain<'_, Vulkan>,
    encoder: &mut CommandEncoder<Vulkan>,
) -> AccelerationStructure<Vulkan> {
    let vertices = buffer(
        device,
        36,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    );
    let data: Vec<_> = [-0.8, -0.8, 0.0, 0.8, -0.8, 0.0, 0.0, 0.8, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    encoder.write_buffer(&vertices, 0, &data).unwrap();
    transition(
        encoder,
        &vertices,
        36,
        COPY_WRITE,
        buffer_uses(BUILD_READ.stages, BUILD_READ.accesses),
    );
    let blas = build(
        device,
        ray,
        encoder,
        AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
            vertices,
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: None,
            opaque: true,
        }]),
        BUILD_READ,
    );
    build(
        device,
        ray,
        encoder,
        AccelerationInput::Tlas(vec![AccelerationInstance {
            blas,
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            mask: 255,
            custom_index: 0,
            shader_table_offset: 1,
            flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
        }]),
        scope(StageMask::RAY, AccessMask::ACCEL_READ),
    )
}

fn build(
    device: &Device<Vulkan>,
    ray: &RayDomain<'_, Vulkan>,
    encoder: &mut CommandEncoder<Vulkan>,
    input: AccelerationInput<Vulkan>,
    after: AccessScope,
) -> AccelerationStructure<Vulkan> {
    let desc = AccelerationDesc {
        input,
        fast_trace: true,
        allow_update: false,
    };
    let acceleration = ray.create_acceleration(&desc).unwrap();
    let scratch_size = ray.sizes(&desc).unwrap().scratch_bytes;
    let scratch = buffer(device, scratch_size, BufferUsage::ACCEL_SCRATCH);
    transition(
        encoder,
        &scratch,
        scratch_size,
        NO_ACCESS,
        buffer_uses(BUILD_WRITE.stages, BUILD_WRITE.accesses),
    );
    ray.build(encoder, &acceleration, &scratch, &desc).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &acceleration,
            before: BUILD_WRITE,
            after,
        }])
        .unwrap();
    acceleration
}

fn buffer(device: &Device<Vulkan>, size: u64, usage: BufferUsage) -> Buffer<Vulkan> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage,
            memory: MemoryClass::Device,
        })
        .unwrap()
}

fn transition(
    encoder: &mut CommandEncoder<Vulkan>,
    buffer: &Buffer<Vulkan>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) {
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })])
        .unwrap();
}

const fn scope(stages: StageMask, accesses: AccessMask) -> AccessScope {
    AccessScope { stages, accesses }
}

const fn buffer_uses(stages: StageMask, accesses: AccessMask) -> BufferUses {
    BufferUses { stages, accesses }
}

fn submit(
    device: &Device<Vulkan>,
    lane: LaneId,
    encoder: CommandEncoder<Vulkan>,
) -> CompletionPoint<Vulkan> {
    // SAFETY: the single compiled step describes the recording's lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 895_002,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    // SAFETY: the step uses the declared lane and contains explicit dependencies.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            steps: vec![BoundStep {
                step: plan.step(0),
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            plan,
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(mut receipt) = outcome else {
        panic!("Vulkan shader-table submission rejected");
    };
    receipt.checkpoints.remove(0).point
}
