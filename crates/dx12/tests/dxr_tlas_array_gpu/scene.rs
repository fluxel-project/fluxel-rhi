//! Common two-TLAS scene for native DXR library-array tracing.

use super::*;

/// Records one BLAS and two identity TLAS instances that differ only in their
/// shader-visible custom IDs. The encoder retains all build inputs and scratch
/// through submission; only the two TLAS handles escape for descriptor binding.
pub(super) fn build(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
) -> [AccelerationStructure<Dx12>; 2] {
    let ray = device.ray().expect("DXR acceleration structures");
    let buffer = |size, usage| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let vertices = buffer(36, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let bytes = [-1f32, -1., 0., 1., -1., 0., 0., 1., 0.]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    encoder.write_buffer(&vertices, 0, &bytes).unwrap();
    let blas_desc = AccelerationDesc {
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
    let blas = ray.create_acceleration(&blas_desc).unwrap();
    let tlas_desc = |custom_index| AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            transform: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
            mask: 255,
            custom_index,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let first_desc = tlas_desc(17);
    let second_desc = tlas_desc(29);
    let first = ray.create_acceleration(&first_desc).unwrap();
    let second = ray.create_acceleration(&second_desc).unwrap();
    let blas_sizes = ray.sizes(&blas_desc).unwrap();
    let first_sizes = ray.sizes(&first_desc).unwrap();
    let second_sizes = ray.sizes(&second_desc).unwrap();
    let blas_scratch = buffer(blas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let first_scratch = buffer(first_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let second_scratch = buffer(second_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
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
    let barrier = |buffer, size, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from: empty, to },
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[
            barrier(&vertices, 36, accel_read),
            barrier(&blas_scratch, blas_sizes.scratch_bytes, accel_write),
            barrier(&first_scratch, first_sizes.scratch_bytes, accel_write),
            barrier(&second_scratch, second_sizes.scratch_bytes, accel_write),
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
    ray.build(encoder, &first, &first_scratch, &first_desc)
        .unwrap();
    ray.build(encoder, &second, &second_scratch, &second_desc)
        .unwrap();
    for tlas in [&first, &second] {
        encoder
            .transition_resources(&[ResourceTransition::Acceleration {
                target: tlas,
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
    }
    drop((
        vertices,
        blas,
        blas_scratch,
        first_scratch,
        second_scratch,
        blas_desc,
        first_desc,
        second_desc,
    ));
    [first, second]
}
