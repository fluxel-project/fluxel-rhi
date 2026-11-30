//! Ordinary BLAS and TLAS updates with the shared DXR traversal oracle.

use super::*;

const HIT: [u8; 4] = [255, 0, 0, 255];
const MISS: [u8; 4] = [0, 255, 0, 255];
pub(super) const AT_ORIGIN: [[u8; 4]; 6] = [HIT, MISS, MISS, MISS, MISS, HIT];
pub(super) const AT_MIDDLE: [[u8; 4]; 6] = [MISS, HIT, MISS, MISS, MISS, MISS];
const AT_END: [[u8; 4]; 6] = [MISS, MISS, HIT, MISS, MISS, MISS];

pub(super) const BUILD_READ: AccessScope = AccessScope {
    stages: StageMask::ACCELERATION,
    accesses: AccessMask::ACCEL_READ,
};
pub(super) const BUILD_WRITE: AccessScope = AccessScope {
    stages: StageMask::ACCELERATION,
    accesses: AccessMask::ACCEL_WRITE,
};
const UPDATE: AccessScope = AccessScope {
    stages: StageMask::ACCELERATION,
    accesses: AccessMask(AccessMask::ACCEL_READ.0 | AccessMask::ACCEL_WRITE.0),
};
pub(super) const TRACE: AccessScope = AccessScope {
    stages: StageMask::COMPUTE,
    accesses: AccessMask::ACCEL_READ,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Geometry {
    Triangles,
    TransformedTriangles,
    Aabbs,
}

#[test]
fn ordinary_blas_and_cpu_tlas_refits_move_the_hit_across_submissions() {
    exercise(Geometry::Triangles);
}

#[test]
fn geometry_transform_refits_change_the_hit_and_reject_an_incompatible_rebuild() {
    exercise(Geometry::TransformedTriangles);
}

#[test]
fn procedural_blas_refit_moves_the_candidate_bounds() {
    exercise(Geometry::Aabbs);
}

fn exercise(kind: Geometry) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.ray_query
        || !caps.acceleration_structure_update
        || (kind == Geometry::TransformedTriangles && !caps.acceleration_geometry_transform)
    {
        eprintln!("SKIP: required DX12 ray queries or acceleration update mechanism unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let first = geometry(&device, &mut encoder, 0.0, kind);
    if kind == Geometry::TransformedTriangles {
        check_transform_admission(&device, &ray, &first);
    }
    let blas = ray.create_acceleration(&first).unwrap();
    let initial_tlas = instance(&blas, 0.0);
    let tlas = ray.create_acceleration(&initial_tlas).unwrap();

    let storage = scratch(&device, &ray, &mut encoder, &first);
    ray.build(&mut encoder, &blas, &storage, &first).unwrap();
    barrier(&mut encoder, &blas, BUILD_WRITE, BUILD_READ);
    let storage = scratch(&device, &ray, &mut encoder, &initial_tlas);
    ray.build(&mut encoder, &tlas, &storage, &initial_tlas)
        .unwrap();
    barrier(&mut encoder, &tlas, BUILD_WRITE, TRACE);
    drop(first);
    let first_trace = traversal::record_query(&device, &mut encoder, &tlas, 6);
    // The first traversal reads both structures. Order those reads before
    // either in-place update within this command list.
    barrier(&mut encoder, &blas, TRACE, UPDATE);
    barrier(&mut encoder, &tlas, TRACE, UPDATE);
    let desc = geometry(&device, &mut encoder, 5.5, kind);
    update_blas(&device, &ray, &mut encoder, &blas, &desc);
    update_tlas(&device, &ray, &mut encoder, &tlas, &initial_tlas);
    let updated_trace = traversal::record_query(&device, &mut encoder, &tlas, 6);
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    println!("initial build: {kind:?}");
    traversal::check_query(&device, &point, first_trace, &AT_ORIGIN);
    println!("same-list BLAS refit to x=5.5: {kind:?}");
    traversal::check_query(&device, &point, updated_trace, &AT_MIDDLE);

    // The next refit is separately submitted after the earlier traversal
    // completes. Refresh the referencing TLAS before tracing new bounds.
    let mut encoder = device.encoder(lane).unwrap();
    let desc = geometry(&device, &mut encoder, 8.0, kind);
    update_blas(&device, &ray, &mut encoder, &blas, &desc);
    update_tlas(&device, &ray, &mut encoder, &tlas, &initial_tlas);
    drop(desc);
    println!("separate BLAS refit to x=8: {kind:?}");
    traversal::query(&device, lane, encoder, tlas.clone(), &AT_END);

    let mut encoder = device.encoder(lane).unwrap();
    update_tlas(&device, &ray, &mut encoder, &tlas, &instance(&blas, -8.0));
    println!("CPU TLAS instance translates BLAS from x=8 to x=0");
    traversal::query(&device, lane, encoder, tlas.clone(), &AT_ORIGIN);

    if kind == Geometry::TransformedTriangles {
        let mut encoder = device.encoder(lane).unwrap();
        let plain = geometry(&device, &mut encoder, 5.5, Geometry::Triangles);
        let storage = scratch(&device, &ray, &mut encoder, &plain);
        ray.build(&mut encoder, &blas, &storage, &plain).unwrap();
        let with_transform = geometry(&device, &mut encoder, 8.0, kind);
        let storage = scratch(&device, &ray, &mut encoder, &with_transform);
        barrier(&mut encoder, &blas, BUILD_WRITE, UPDATE);
        ray.update(&mut encoder, &blas, &storage, &with_transform)
            .unwrap();
        admission::assert_rejected(&device, lane, encoder.finish().unwrap());
        println!("incompatible rebuild packet rejected, prior TLAS still traversable");
        traversal::query(
            &device,
            lane,
            device.encoder(lane).unwrap(),
            tlas,
            &AT_ORIGIN,
        );
    }
}

pub(super) fn geometry(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    x: f32,
    kind: Geometry,
) -> AccelerationDesc<Dx12> {
    if kind == Geometry::Aabbs {
        let data = input(device, encoder, [x - 1.0, -1.0, -0.25, x + 1.0, 1.0, 0.25]);
        return AccelerationDesc {
            input: AccelerationInput::Blas(vec![AccelerationGeometry::Aabbs {
                data,
                offset: 0,
                stride: 24,
                count: 1,
                opaque: true,
            }]),
            fast_trace: true,
            allow_update: true,
        };
    }
    let transformed = kind == Geometry::TransformedTriangles;
    let center = if transformed { 0.0 } else { x };
    let positions = [
        center - 1.0,
        -1.0,
        0.0,
        center + 1.0,
        -1.0,
        0.0,
        center,
        1.0,
        0.0,
    ];
    let vertices = input(device, encoder, positions);
    if transformed {
        let transform = input(
            device,
            encoder,
            translate(x).into_iter().flatten().collect::<Vec<_>>(),
        );
        transformed_desc(&vertices, transform, 0)
    } else {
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
}

fn transformed_desc(
    vertices: &Buffer<Dx12>,
    transform: Buffer<Dx12>,
    transform_offset: u64,
) -> AccelerationDesc<Dx12> {
    AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::TransformedTriangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: None,
            opaque: true,
            transform,
            transform_offset,
        }]),
        fast_trace: true,
        allow_update: true,
    }
}

fn check_transform_admission(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    original: &AccelerationDesc<Dx12>,
) {
    let AccelerationInput::Blas(geometries) = &original.input else {
        unreachable!()
    };
    let AccelerationGeometry::TransformedTriangles {
        vertices,
        transform,
        ..
    } = &geometries[0]
    else {
        unreachable!()
    };
    let short = buffer(device, 44, BufferUsage::ACCEL_BUILD_INPUT);
    let other = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let foreign = buffer(&other, 48, BufferUsage::ACCEL_BUILD_INPUT);
    for (desc, error) in [
        (
            transformed_desc(vertices, transform.clone(), 4),
            Error::InvalidRange,
        ),
        (transformed_desc(vertices, short, 0), Error::InvalidRange),
        (transformed_desc(vertices, foreign, 0), Error::WrongDevice),
    ] {
        assert_eq!(ray.sizes(&desc).unwrap_err(), error);
    }
}

fn input(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    values: impl IntoIterator<Item = f32>,
) -> Buffer<Dx12> {
    let bytes: Vec<_> = values.into_iter().flat_map(f32::to_ne_bytes).collect();
    let size = bytes.len() as u64;
    let storage = buffer(
        device,
        size,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    );
    encoder.write_buffer(&storage, 0, &bytes).unwrap();
    to_accel_read(encoder, &storage, size, NO_BUFFER_ACCESS);
    storage
}

fn translate(x: f32) -> [[f32; 4]; 3] {
    [
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
}

pub(super) fn instance(blas: &AccelerationStructure<Dx12>, x: f32) -> AccelerationDesc<Dx12> {
    AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            transform: translate(x),
            mask: 255,
            custom_index: 1,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
        }]),
        fast_trace: true,
        allow_update: true,
    }
}

fn update_tlas(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    target: &AccelerationStructure<Dx12>,
    desc: &AccelerationDesc<Dx12>,
) {
    let storage = scratch(device, ray, encoder, desc);
    ray.update(encoder, target, &storage, desc).unwrap();
    barrier(encoder, target, UPDATE, TRACE);
}

fn update_blas(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    target: &AccelerationStructure<Dx12>,
    desc: &AccelerationDesc<Dx12>,
) {
    let storage = scratch(device, ray, encoder, desc);
    ray.update(encoder, target, &storage, desc).unwrap();
    barrier(encoder, target, UPDATE, BUILD_READ);
}

pub(super) fn scratch(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    desc: &AccelerationDesc<Dx12>,
) -> Buffer<Dx12> {
    let size = ray.sizes(desc).unwrap().scratch_bytes;
    let storage = buffer(device, size, BufferUsage::ACCEL_SCRATCH);
    to_accel_write(encoder, &storage, size, NO_BUFFER_ACCESS);
    storage
}

pub(super) fn barrier(
    encoder: &mut CommandEncoder<Dx12>,
    target: &AccelerationStructure<Dx12>,
    before: AccessScope,
    after: AccessScope,
) {
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target,
            before,
            after,
        }])
        .unwrap();
}
