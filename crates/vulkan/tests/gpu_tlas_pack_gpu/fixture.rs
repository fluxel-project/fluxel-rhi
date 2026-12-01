//! GPU record producer and reusable native scene setup for packed TLAS tests.

use super::*;

pub(super) const RECORD_PREFIX: u64 = 16;
pub(super) const RECORD_COUNT: u64 = 7;
pub(super) const RECORD_BYTES: u64 = RECORD_PREFIX + RECORD_COUNT * GPU_TLAS_INSTANCE_BYTES;

pub(super) fn ray_domain(device: &Device<Vulkan>, query: bool) -> Option<RayDomain<'_, Vulkan>> {
    let ray = device.ray().filter(|ray| ray.supports_gpu_tlas());
    if ray.is_none() || (query && !device.capabilities().ray_query) {
        eprintln!("SKIP: Vulkan GPU TLAS packing or required ray query unavailable");
        return None;
    }
    ray
}

const RECORDS_WGSL: &[u8] = br#"
struct Record { a: array<u32, 16> }
struct Input { prefix: vec4<u32>, records: array<Record> }
@group(0) @binding(0) var<storage, read_write> input: Input;
fn write_record(index: u32, mask: u32, blas: u32) {
  input.records[index].a = array<u32, 16>(
    0x3f800000u, 0u, 0u, 0u, 0u, 0x3f800000u, 0u, 0u,
    0u, 0u, 0x3f800000u, 0u, mask << 24u, 0u, blas, 0u
  );
}
@compute @workgroup_size(1) fn main() {
  write_record(0u, 255u, 1u); // valid: must select table slot one
  write_record(1u, 255u, 7u); // invalid table index: must not traverse
  write_record(2u, 0u, 1u);   // masked: must not traverse
  write_record(3u, 255u, 1u); input.records[3].a[13] = 12u << 24u;
  write_record(4u, 255u, 1u); input.records[4].a[15] = 1u;
  write_record(5u, 255u, 1u); input.records[5].a[3] = 0x7fc00000u;
  write_record(6u, 255u, 1u); input.records[6].a[0] = 0u;
}
"#;

pub(super) fn write_records(
    device: &Device<Vulkan>,
    encoder: &mut CommandEncoder<Vulkan>,
    records: &Buffer<Vulkan>,
) {
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: RECORD_BYTES,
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
            layout: &layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: records,
                    range: 0..RECORD_BYTES,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(RECORDS_WGSL),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: pipeline_layout,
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
    transition_buffer(encoder, records, RECORD_BYTES, empty(), compute_write());
    let mut pass = device.compute().unwrap().begin(encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
}

pub(super) fn blas(
    device: &Device<Vulkan>,
    ray: &RayDomain<'_, Vulkan>,
    encoder: &mut CommandEncoder<Vulkan>,
    x: f32,
) -> (AccelerationStructure<Vulkan>, Buffer<Vulkan>) {
    let vertices = buffer(
        device,
        36,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    );
    let bytes: Vec<u8> = [x - 0.8, -0.8, 0.0, x + 0.8, -0.8, 0.0, x, 0.8, 0.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    encoder.write_buffer(&vertices, 0, &bytes).unwrap();
    transition_buffer(encoder, &vertices, 36, empty(), accel_read());
    let desc = AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: None,
            opaque: true,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let acceleration = ray.create_acceleration(&desc).unwrap();
    let sizes = ray.sizes(&desc).unwrap();
    let scratch = buffer(device, sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    transition_buffer(
        encoder,
        &scratch,
        sizes.scratch_bytes,
        empty(),
        accel_write(),
    );
    ray.build(encoder, &acceleration, &scratch, &desc).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &acceleration,
            before: accel_write_scope(),
            after: accel_read_scope(),
        }])
        .unwrap();
    (acceleration, scratch)
}

pub(super) fn query(
    device: &Device<Vulkan>,
    lane: LaneId,
    tlas: AccelerationStructure<Vulkan>,
    ordinal: u64,
    expected: [u8; 4],
) {
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: compute_read_scope(),
            after: compute_read_scope(),
        }])
        .unwrap();
    traversal::query_and_readback_expected(device, lane, encoder, tlas, None, expected, ordinal);
}

pub(super) fn graphics_lane(device: &Device<Vulkan>) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id
}
pub(super) fn buffer(device: &Device<Vulkan>, size: u64, usage: BufferUsage) -> Buffer<Vulkan> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage,
            memory: MemoryClass::Device,
        })
        .unwrap()
}
pub(super) fn empty() -> BufferUses {
    BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    }
}
pub(super) fn compute_write() -> BufferUses {
    BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    }
}
pub(super) fn compute_read() -> BufferUses {
    BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ,
    }
}
fn accel_read() -> BufferUses {
    BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    }
}
pub(super) fn accel_write() -> BufferUses {
    BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    }
}
fn accel_read_scope() -> AccessScope {
    AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    }
}
pub(super) fn accel_write_scope() -> AccessScope {
    AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    }
}
pub(super) fn compute_read_scope() -> AccessScope {
    AccessScope {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::ACCEL_READ,
    }
}
pub(super) fn transition_buffer(
    e: &mut CommandEncoder<Vulkan>,
    b: &Buffer<Vulkan>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) {
    e.transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer: b,
            range: 0..size,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })])
    .unwrap();
}
pub(super) fn submit(
    device: &Device<Vulkan>,
    lane: LaneId,
    encoder: CommandEncoder<Vulkan>,
    ordinal: u64,
) -> CompletionPoint<Vulkan> {
    match submit_outcome(device, lane, encoder, ordinal) {
        SubmitOutcome::Accepted(mut receipt) => receipt.checkpoints.remove(0).point,
        SubmitOutcome::Rejected { error, .. }
        | SubmitOutcome::PartiallyAccepted { error, .. }
        | SubmitOutcome::Indeterminate { error, .. } => {
            panic!("GPU TLAS pack submission failed: {error:?}");
        }
    }
}

pub(super) fn submit_outcome(
    device: &Device<Vulkan>,
    lane: LaneId,
    encoder: CommandEncoder<Vulkan>,
    ordinal: u64,
) -> SubmitOutcome<Vulkan> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    // SAFETY: the only bound recording belongs to the declared device lane.
    unsafe {
        device.queue().submit(SubmitPacket {
            steps: vec![BoundStep {
                step: plan.step(0),
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            plan,
            completion: CompletionRequest::End,
        })
    }
}
