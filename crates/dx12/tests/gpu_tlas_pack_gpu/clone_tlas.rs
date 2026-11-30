//! Direct TLAS clones retain their original BLAS owners across later source rebuilds.

use super::*;
use refit::{
    barrier, geometry, instance, scratch, Geometry, AT_MIDDLE, AT_ORIGIN, BUILD_READ, BUILD_WRITE,
    TRACE,
};

#[test]
fn tlas_clone_same_recording_retains_original_blas_after_source_rebuild() {
    run(false);
}

#[test]
fn tlas_clone_across_submissions_retains_original_blas_after_source_rebuild() {
    run(true);
}

fn run(split_clone_submission: bool) {
    let Some(device) = device() else { return };
    let ray = device.ray().unwrap();
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let (blas_a, blas_a_desc) = build_blas(&device, &ray, &mut encoder, 0.0);
    let (blas_b, blas_b_desc) = build_blas(&device, &ray, &mut encoder, 5.5);
    if split_clone_submission {
        let point = submission::submit(&device, lane, encoder.finish().unwrap());
        block(device.wait_completion(&point)).unwrap();
        encoder = device.encoder(lane).unwrap();
    }
    let tlas_a = instance(&blas_a, 0.0);
    let tlas_b = instance(&blas_b, 0.0);
    let source = ray.create_acceleration(&tlas_a).unwrap();
    let clone = ray.create_acceleration(&tlas_a).unwrap();

    build_tlas(&device, &ray, &mut encoder, &source, &tlas_a, BUILD_READ);
    if split_clone_submission {
        let point = submission::submit(&device, lane, encoder.finish().unwrap());
        block(device.wait_completion(&point)).unwrap();
        encoder = device.encoder(lane).unwrap();
    }
    ray.clone_acceleration(&mut encoder, &clone, &source)
        .unwrap();
    barrier(&mut encoder, &clone, BUILD_WRITE, TRACE);
    if split_clone_submission {
        let point = submission::submit(&device, lane, encoder.finish().unwrap());
        block(device.wait_completion(&point)).unwrap();
        encoder = device.encoder(lane).unwrap();
    }
    barrier(&mut encoder, &source, BUILD_READ, BUILD_WRITE);
    build_tlas(&device, &ray, &mut encoder, &source, &tlas_b, TRACE);
    let source_ticket = traversal::record_query(&device, &mut encoder, &source, 6);
    let clone_ticket = traversal::record_query(&device, &mut encoder, &clone, 6);
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    traversal::check_query(&device, &point, source_ticket, &AT_MIDDLE);
    traversal::check_query(&device, &point, clone_ticket, &AT_ORIGIN);

    drop((
        source,
        blas_a,
        blas_b,
        tlas_a,
        tlas_b,
        blas_a_desc,
        blas_b_desc,
    ));
    println!(
        "{} TLAS clone survives source and BLAS owner drops",
        if split_clone_submission {
            "cross-submission"
        } else {
            "same-recording"
        }
    );
    traversal::query(
        &device,
        lane,
        device.encoder(lane).unwrap(),
        clone,
        &AT_ORIGIN,
    );
}

fn device() -> Option<Device<Dx12>> {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query || !device.ray().unwrap().supports_acceleration_clone() {
        eprintln!("SKIP: DXR ray queries or direct acceleration clones unavailable");
        return None;
    }
    Some(device)
}

fn build_blas(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    x: f32,
) -> (AccelerationStructure<Dx12>, AccelerationDesc<Dx12>) {
    let desc = geometry(device, encoder, x, Geometry::Triangles);
    let blas = ray.create_acceleration(&desc).unwrap();
    let storage = scratch(device, ray, encoder, &desc);
    ray.build(encoder, &blas, &storage, &desc).unwrap();
    barrier(encoder, &blas, BUILD_WRITE, BUILD_READ);
    (blas, desc)
}

fn build_tlas(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    tlas: &AccelerationStructure<Dx12>,
    desc: &AccelerationDesc<Dx12>,
    after: AccessScope,
) {
    let storage = scratch(device, ray, encoder, desc);
    ray.build(encoder, tlas, &storage, desc).unwrap();
    barrier(encoder, tlas, BUILD_WRITE, after);
}
