//! Native compacted-size tickets and functional top-level compact copies.

use super::*;
use refit::{
    AT_MIDDLE, BUILD_READ, BUILD_WRITE, Geometry, TRACE, barrier, geometry, instance, scratch,
};

#[path = "../support/native_queue_gate.rs"]
mod gate;

#[test]
fn compaction_tickets_hold_completed_sizes_and_reject_stale_revisions() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.ray_query || !caps.acceleration_compaction || !caps.acceleration_structure_update {
        eprintln!("SKIP: required DX12 ray query, compaction or refit support unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let mut gate = gate::Gate::new(&device);
    gate.record_wait(&device, &mut encoder);
    let (child, _) = blas(&device, &ray, &mut encoder, 0.0);
    let initial = instance(&child, 0.0);
    let bound = ray.compactable_sizes(&initial).unwrap();
    let source = ray.create_compactable_acceleration(&initial).unwrap();
    let storage = compaction_scratch(&device, &mut encoder, &bound);
    let obsolete = ray
        .build_for_compaction(&mut encoder, &source, &storage, &initial)
        .unwrap();
    barrier(&mut encoder, &source, BUILD_WRITE, BUILD_READ);
    let work = encoder.finish().unwrap();

    assert_eq!(ray.compacted_size(&obsolete), Ok(None));
    let mut rejected = device.encoder(lane).unwrap();
    assert!(matches!(
        ray.compact(&mut rejected, &obsolete),
        Err(Error::InvalidState)
    ));
    let point = submission::submit(&device, lane, work);
    assert_eq!(ray.compacted_size(&obsolete), Ok(None));
    assert!(matches!(
        ray.compact(&mut rejected, &obsolete),
        Err(Error::InvalidState)
    ));
    drop(rejected);
    gate.release();
    block(device.wait_completion(&point)).unwrap();
    let measured = measured_size(&ray, &obsolete, &bound);
    println!(
        "TLAS compacted size {measured}, prebuild bound {}",
        bound.storage_bytes
    );

    // The compact flag is part of the submitted refit signature.
    let mut wrong_flags = device.encoder(lane).unwrap();
    let updated = instance(&child, 5.5);
    let wrong_scratch = scratch(&device, &ray, &mut wrong_flags, &updated);
    ray.update(&mut wrong_flags, &source, &wrong_scratch, &updated)
        .unwrap();
    admission::assert_rejected(&device, lane, wrong_flags.finish().unwrap());

    // The original ticket is still current after the failed submission. Record
    // a copy from it, then replace its source revision before submitting it.
    let mut delayed_encoder = device.encoder(lane).unwrap();
    let delayed_dst = ray.compact(&mut delayed_encoder, &obsolete).unwrap();
    let delayed_copy = delayed_encoder.finish().unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let storage = compaction_scratch(&device, &mut encoder, &bound);
    let current = ray
        .update_for_compaction(&mut encoder, &source, &storage, &updated)
        .unwrap();
    barrier(&mut encoder, &source, BUILD_WRITE, BUILD_READ);
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let refit_size = measured_size(&ray, &current, &bound);
    println!("refitted TLAS compacted size {refit_size}");
    assert_eq!(ray.compacted_size(&obsolete), Ok(Some(measured)));
    let mut rejected = device.encoder(lane).unwrap();
    assert!(matches!(
        ray.compact(&mut rejected, &obsolete),
        Err(Error::InvalidState)
    ));
    drop(rejected);
    admission::assert_rejected(&device, lane, delayed_copy);
    drop((delayed_dst, obsolete));

    drop((initial, updated, source, child));
    compact_and_trace(&device, lane, current);
}

#[test]
fn blas_compacted_size_is_available_but_copy_is_rejected() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.acceleration_compaction || !caps.acceleration_structure_update {
        eprintln!("SKIP: required DX12 compaction or refit support unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let initial = geometry(&device, &mut encoder, 0.0, Geometry::Triangles);
    let bound = ray.compactable_sizes(&initial).unwrap();
    let source = ray.create_compactable_acceleration(&initial).unwrap();
    let storage = compaction_scratch(&device, &mut encoder, &bound);
    let original = ray
        .build_for_compaction(&mut encoder, &source, &storage, &initial)
        .unwrap();
    barrier(&mut encoder, &source, BUILD_WRITE, BUILD_WRITE);
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    println!(
        "BLAS compacted size {}",
        measured_size(&ray, &original, &bound)
    );

    let mut encoder = device.encoder(lane).unwrap();
    let updated = geometry(&device, &mut encoder, 5.5, Geometry::Triangles);
    let storage = compaction_scratch(&device, &mut encoder, &bound);
    let ticket = ray
        .update_for_compaction(&mut encoder, &source, &storage, &updated)
        .unwrap();
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    println!(
        "refitted BLAS compacted size {}",
        measured_size(&ray, &ticket, &bound)
    );
    let mut encoder = device.encoder(lane).unwrap();
    assert!(matches!(
        ray.compact(&mut encoder, &ticket),
        Err(Error::Unsupported(
            "DX12 bottom-level acceleration compaction"
        ))
    ));
}

#[test]
fn tlas_compaction_after_rebuild_preserves_traversal() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query || !device.capabilities().acceleration_compaction {
        eprintln!("SKIP: required DX12 ray query or compaction support unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let initial = geometry(&device, &mut encoder, 5.5, Geometry::Triangles);
    let child = ray.create_acceleration(&initial).unwrap();
    let storage = scratch(&device, &ray, &mut encoder, &initial);
    ray.build(&mut encoder, &child, &storage, &initial).unwrap();
    barrier(&mut encoder, &child, BUILD_WRITE, BUILD_READ);
    let top = instance(&child, 0.0);
    let top_bound = ray.compactable_sizes(&top).unwrap();
    let source_tlas = ray.create_compactable_acceleration(&top).unwrap();
    let storage = compaction_scratch(&device, &mut encoder, &top_bound);
    let top_ticket = ray
        .build_for_compaction(&mut encoder, &source_tlas, &storage, &top)
        .unwrap();
    barrier(&mut encoder, &source_tlas, BUILD_WRITE, TRACE);
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    let top_size = measured_size(&ray, &top_ticket, &top_bound);
    println!(
        "TLAS compacted size {top_size}, prebuild bound {}",
        top_bound.storage_bytes
    );
    println!("traverse the original BLAS before TLAS compaction");
    traversal::query(
        &device,
        lane,
        device.encoder(lane).unwrap(),
        source_tlas.clone(),
        &AT_MIDDLE,
    );

    let mut stale = device.encoder(lane).unwrap();
    let stale_dst = ray.compact(&mut stale, &top_ticket).unwrap();
    let stale_copy = stale.finish().unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let storage = compaction_scratch(&device, &mut encoder, &top_bound);
    let rebuilt = ray
        .build_for_compaction(&mut encoder, &source_tlas, &storage, &top)
        .unwrap();
    barrier(&mut encoder, &source_tlas, BUILD_WRITE, BUILD_READ);
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    admission::assert_rejected(&device, lane, stale_copy);
    drop((top, top_ticket, source_tlas, child, stale_dst));
    compact_and_trace(&device, lane, rebuilt);
}

fn compact_and_trace(
    device: &Device<Dx12>,
    lane: LaneId,
    ticket: AccelerationCompactionTicket<Dx12>,
) {
    let ray = device.ray().unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let compacted_tlas = ray.compact(&mut encoder, &ticket).unwrap();
    barrier(&mut encoder, &compacted_tlas, BUILD_WRITE, TRACE);
    drop(ticket);
    let point = submission::submit(device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    traversal::query(
        device,
        lane,
        device.encoder(lane).unwrap(),
        compacted_tlas,
        &AT_MIDDLE,
    );
}

fn measured_size(
    ray: &RayDomain<'_, Dx12>,
    ticket: &AccelerationCompactionTicket<Dx12>,
    bound: &AccelerationSizes,
) -> u64 {
    let size = ray
        .compacted_size(ticket)
        .unwrap()
        .expect("covering completion");
    assert!(size > 0 && size <= bound.storage_bytes);
    size
}

fn compaction_scratch(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    bound: &AccelerationSizes,
) -> Buffer<Dx12> {
    let storage = buffer(device, bound.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    to_accel_write(encoder, &storage, bound.scratch_bytes, NO_BUFFER_ACCESS);
    storage
}
