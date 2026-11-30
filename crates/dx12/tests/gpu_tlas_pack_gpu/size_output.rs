//! Caller-owned DXR postbuild size output for BLAS and TLAS builds and refits.

use super::*;

const ACCEL_UPDATE: AccessScope = AccessScope {
    stages: StageMask::ACCELERATION,
    accesses: AccessMask(AccessMask::ACCEL_READ.0 | AccessMask::ACCEL_WRITE.0),
};

#[test]
fn caller_owned_blas_and_tlas_size_outputs_cover_bounds_and_refits() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.acceleration_build_size_output
        || !caps.acceleration_compaction_size
        || !caps.acceleration_structure_update
    {
        eprintln!("SKIP: DXR postbuild size output, compaction sizes, or refit unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = graphics_lane(&device);
    let vertices = vertices(&device);
    let blas_desc = blas_desc(vertices.clone());
    let blas_sizes = ray.sizes(&blas_desc).unwrap();
    let compact_blas_sizes = ray.compactable_sizes(&blas_desc).unwrap();
    let blas = ray.create_acceleration(&blas_desc).unwrap();
    let compact_blas = ray.create_compactable_acceleration(&blas_desc).unwrap();
    let tlas_desc = refit::instance(&blas, 0.0);
    let compact_tlas_desc = refit::instance(&compact_blas, 0.0);
    let tlas_sizes = ray.sizes(&tlas_desc).unwrap();
    let compact_tlas_sizes = ray.compactable_sizes(&compact_tlas_desc).unwrap();
    let tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let compact_tlas = ray
        .create_compactable_acceleration(&compact_tlas_desc)
        .unwrap();
    let output = buffer(&device, 32, BufferUsage::STORAGE | BufferUsage::COPY_SRC);

    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(
            &vertices,
            0,
            &[-1f32, -1., 0., 1., -1., 0., 0., 1., 0.]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();
    to_accel_read(&mut encoder, &vertices, 36, NO_BUFFER_ACCESS);
    to_compute_write(&mut encoder, &output, 32, NO_BUFFER_ACCESS);
    let blas_scratch = refit::scratch(&device, &ray, &mut encoder, &blas_desc);
    ray.build_with_size_output(
        &mut encoder,
        &blas,
        &blas_scratch,
        &blas_desc,
        AccelerationSizeOutput {
            buffer: &output,
            offset: 0,
            kind: AccelerationSizeKind::Current,
        },
    )
    .unwrap();
    let compact_blas_scratch = compact_scratch(&device, compact_blas_sizes.scratch_bytes);
    to_accel_write(
        &mut encoder,
        &compact_blas_scratch,
        compact_blas_sizes.scratch_bytes,
        NO_BUFFER_ACCESS,
    );
    ray.build_with_size_output(
        &mut encoder,
        &compact_blas,
        &compact_blas_scratch,
        &blas_desc,
        AccelerationSizeOutput {
            buffer: &output,
            offset: 8,
            kind: AccelerationSizeKind::Compacted,
        },
    )
    .unwrap();
    refit::barrier(&mut encoder, &blas, refit::BUILD_WRITE, refit::BUILD_READ);
    refit::barrier(
        &mut encoder,
        &compact_blas,
        refit::BUILD_WRITE,
        refit::BUILD_READ,
    );
    let tlas_scratch = refit::scratch(&device, &ray, &mut encoder, &tlas_desc);
    ray.build_with_size_output(
        &mut encoder,
        &tlas,
        &tlas_scratch,
        &tlas_desc,
        AccelerationSizeOutput {
            buffer: &output,
            offset: 16,
            kind: AccelerationSizeKind::Current,
        },
    )
    .unwrap();
    let compact_tlas_scratch = compact_scratch(&device, compact_tlas_sizes.scratch_bytes);
    to_accel_write(
        &mut encoder,
        &compact_tlas_scratch,
        compact_tlas_sizes.scratch_bytes,
        NO_BUFFER_ACCESS,
    );
    ray.build_with_size_output(
        &mut encoder,
        &compact_tlas,
        &compact_tlas_scratch,
        &compact_tlas_desc,
        AccelerationSizeOutput {
            buffer: &output,
            offset: 24,
            kind: AccelerationSizeKind::Compacted,
        },
    )
    .unwrap();
    to_copy_read(
        &mut encoder,
        &output,
        32,
        BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_WRITE,
        },
    );
    let ticket = encoder.readback_buffer(&output, 0..32).unwrap();
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    for (label, offset, bound) in [
        ("BLAS current", 0, blas_sizes.storage_bytes),
        ("BLAS compacted", 8, compact_blas_sizes.storage_bytes),
        ("TLAS current", 16, tlas_sizes.storage_bytes),
        ("TLAS compacted", 24, compact_tlas_sizes.storage_bytes),
    ] {
        let size = u64::from_ne_bytes(bytes[offset..offset + 8].try_into().unwrap());
        println!("{label} postbuild size {size} bytes (bound {bound})");
        assert!(
            size > 0 && size <= bound,
            "{label} must fit its prebuild bound"
        );
    }

    let mut encoder = device.encoder(lane).unwrap();
    to_compute_write(
        &mut encoder,
        &output,
        32,
        BufferUses {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        },
    );
    let update_scratch = refit::scratch(&device, &ray, &mut encoder, &blas_desc);
    refit::barrier(&mut encoder, &blas, refit::BUILD_READ, ACCEL_UPDATE);
    ray.update_with_size_output(
        &mut encoder,
        &blas,
        &update_scratch,
        &blas_desc,
        AccelerationSizeOutput {
            buffer: &output,
            offset: 0,
            kind: AccelerationSizeKind::Current,
        },
    )
    .unwrap();
    to_copy_read(
        &mut encoder,
        &output,
        32,
        BufferUses {
            stages: StageMask::COMPUTE,
            accesses: AccessMask::SHADER_WRITE,
        },
    );
    let ticket = encoder.readback_buffer(&output, 0..8).unwrap();
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let size = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
    assert!(size > 0 && size <= blas_sizes.storage_bytes);
}

#[test]
fn caller_owned_size_output_rejects_invalid_ranges_capacity_and_aliases() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().acceleration_build_size_output {
        eprintln!("SKIP: DXR postbuild size output unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = graphics_lane(&device);
    let vertices = buffer(
        &device,
        36,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::STORAGE,
    );
    let desc = blas_desc(vertices.clone());
    let target = ray.create_acceleration(&desc).unwrap();
    let scratch_bytes = ray.sizes(&desc).unwrap().scratch_bytes;

    let output = buffer(&device, 8, BufferUsage::STORAGE);
    let mut encoder = device.encoder(lane).unwrap();
    let scratch = compact_scratch(&device, scratch_bytes);
    assert_eq!(
        ray.build_with_size_output(
            &mut encoder,
            &target,
            &scratch,
            &desc,
            AccelerationSizeOutput {
                buffer: &output,
                offset: 4,
                kind: AccelerationSizeKind::Current,
            },
        )
        .unwrap_err(),
        Error::InvalidRange
    );

    let mut encoder = device.encoder(lane).unwrap();
    let scratch = compact_scratch(&device, scratch_bytes);
    assert_eq!(
        ray.build_with_size_output(
            &mut encoder,
            &target,
            &scratch,
            &desc,
            AccelerationSizeOutput {
                buffer: &output,
                offset: 8,
                kind: AccelerationSizeKind::Current,
            },
        )
        .unwrap_err(),
        Error::InvalidRange
    );

    let shared = buffer(
        &device,
        scratch_bytes,
        BufferUsage::ACCEL_SCRATCH | BufferUsage::STORAGE,
    );
    let mut encoder = device.encoder(lane).unwrap();
    assert_eq!(
        ray.build_with_size_output(
            &mut encoder,
            &target,
            &shared,
            &desc,
            AccelerationSizeOutput {
                buffer: &shared,
                offset: 0,
                kind: AccelerationSizeKind::Current,
            },
        )
        .unwrap_err(),
        Error::InvalidState
    );

    let mut encoder = device.encoder(lane).unwrap();
    let scratch = compact_scratch(&device, scratch_bytes);
    assert_eq!(
        ray.build_with_size_output(
            &mut encoder,
            &target,
            &scratch,
            &desc,
            AccelerationSizeOutput {
                buffer: &vertices,
                offset: 0,
                kind: AccelerationSizeKind::Current,
            },
        )
        .unwrap_err(),
        Error::InvalidState
    );
}

fn vertices(device: &Device<Dx12>) -> Buffer<Dx12> {
    buffer(
        device,
        36,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    )
}

fn blas_desc(vertices: Buffer<Dx12>) -> AccelerationDesc<Dx12> {
    AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
            vertices,
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: None,
            opaque: true,
        }]),
        fast_trace: true,
        allow_update: true,
    }
}

fn compact_scratch(device: &Device<Dx12>, size: u64) -> Buffer<Dx12> {
    buffer(device, size, BufferUsage::ACCEL_SCRATCH)
}

fn to_copy_read(
    encoder: &mut CommandEncoder<Dx12>,
    output: &Buffer<Dx12>,
    size: u64,
    from: BufferUses,
) {
    transition(
        encoder,
        output,
        size,
        from,
        BufferUses {
            stages: StageMask::COPY,
            accesses: AccessMask::COPY_READ,
        },
    );
}
