//! Full-size DXR BLAS clone, refit, and retry readback.

use super::*;
use refit::{
    AT_MIDDLE, AT_ORIGIN, BUILD_READ, BUILD_WRITE, Geometry, TRACE, barrier, geometry, instance,
    scratch,
};
use std::sync::Arc;

#[test]
fn blas_clone_chains_preserve_hit_positions_and_refit_signature() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.ray_query || !caps.acceleration_structure_update {
        eprintln!("SKIP: required DX12 traversal or refit support unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    assert!(ray.supports_acceleration_clone());
    let lane = graphics_lane(&device);
    let mut encoder = device.encoder(lane).unwrap();
    let initial = geometry(&device, &mut encoder, 0.0, Geometry::Triangles);
    let source = ray.create_acceleration(&initial).unwrap();
    let first = ray.create_acceleration(&initial).unwrap();
    let second = ray.create_acceleration(&initial).unwrap();
    let storage = scratch(&device, &ray, &mut encoder, &initial);
    ray.build(&mut encoder, &source, &storage, &initial)
        .unwrap();
    barrier(&mut encoder, &source, BUILD_WRITE, BUILD_READ);
    ray.clone_acceleration(&mut encoder, &first, &source)
        .unwrap();
    barrier(&mut encoder, &first, BUILD_WRITE, BUILD_READ);
    drop(source);
    println!("same-list BLAS clone after source handle release");
    query_child(&device, &ray, lane, encoder, &first, &AT_ORIGIN);

    let mut encoder = device.encoder(lane).unwrap();
    ray.clone_acceleration(&mut encoder, &second, &first)
        .unwrap();
    barrier(&mut encoder, &second, BUILD_WRITE, BUILD_READ);
    let point = submission::submit(&device, lane, encoder.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    drop(first);
    println!("clone of clone across submissions");
    query_child(
        &device,
        &ray,
        lane,
        device.encoder(lane).unwrap(),
        &second,
        &AT_ORIGIN,
    );

    let mut encoder = device.encoder(lane).unwrap();
    let moved = geometry(&device, &mut encoder, 5.5, Geometry::Triangles);
    let storage = scratch(&device, &ray, &mut encoder, &moved);
    ray.update(&mut encoder, &second, &storage, &moved).unwrap();
    barrier(&mut encoder, &second, BUILD_WRITE, BUILD_READ);
    println!("refit of cloned BLAS");
    query_child(&device, &ray, lane, encoder, &second, &AT_MIDDLE);
}

#[test]
fn blas_clone_rejects_invalid_targets_and_retries_after_source_build() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query {
        eprintln!("SKIP: DX12 traversal support unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    assert!(ray.supports_acceleration_clone());
    let lane = graphics_lane(&device);
    let mut build = device.encoder(lane).unwrap();
    let desc = geometry(&device, &mut build, 0.0, Geometry::Triangles);
    let source = ray.create_acceleration(&desc).unwrap();
    let target = ray.create_acceleration(&desc).unwrap();
    check_targets(&device, &ray, lane, &desc, &source, &target);

    let mut encoder = device.encoder(lane).unwrap();
    ray.clone_acceleration(&mut encoder, &target, &source)
        .unwrap();
    barrier(&mut encoder, &target, BUILD_WRITE, BUILD_READ);
    let work = encoder.finish().unwrap();
    // SAFETY: the only step is on the graphics lane used to record the copy.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_913,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the packet binds one fresh recording. The backend must reject
    // it before execution because the native source has no accepted build.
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
    let SubmitOutcome::Rejected {
        error: Error::InvalidState,
        work: RetryableSubmit::Fresh(retry),
    } = outcome
    else {
        panic!("unbuilt BLAS should reject the fresh clone packet");
    };
    let storage = scratch(&device, &ray, &mut build, &desc);
    ray.build(&mut build, &source, &storage, &desc).unwrap();
    barrier(&mut build, &source, BUILD_WRITE, BUILD_READ);
    let point = submission::submit(&device, lane, build.finish().unwrap());
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the returned packet has not executed. Its source build is now complete.
    let outcome = unsafe { device.queue().submit(retry) };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("clone retry rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    drop(source);
    println!("original rejected clone packet retried after its source build");
    query_child(
        &device,
        &ray,
        lane,
        device.encoder(lane).unwrap(),
        &target,
        &AT_ORIGIN,
    );
}

fn check_targets(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    lane: LaneId,
    desc: &AccelerationDesc<Dx12>,
    source: &AccelerationStructure<Dx12>,
    target: &AccelerationStructure<Dx12>,
) {
    let wrong_kind = ray.create_acceleration(&instance(source, 0.0)).unwrap();
    let mut larger = desc.clone();
    let AccelerationInput::Blas(geometries) = &mut larger.input else {
        unreachable!()
    };
    *geometries = vec![geometries[0].clone(); 32];
    assert!(ray.sizes(&larger).unwrap().storage_bytes > ray.sizes(desc).unwrap().storage_bytes);
    let large_source = ray.create_acceleration(&larger).unwrap();
    let other = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let mut foreign_encoder = other.encoder(graphics_lane(&other)).unwrap();
    let foreign_desc = geometry(&other, &mut foreign_encoder, 0.0, Geometry::Triangles);
    let foreign = other
        .ray()
        .unwrap()
        .create_acceleration(&foreign_desc)
        .unwrap();
    for (dst, src, error) in [
        (&wrong_kind, source, Error::InvalidState),
        (source, source, Error::InvalidRange),
        (target, &large_source, Error::InvalidRange),
        (target, &foreign, Error::WrongDevice),
    ] {
        let mut encoder = device.encoder(lane).unwrap();
        assert_eq!(ray.clone_acceleration(&mut encoder, dst, src), Err(error));
    }
}

fn query_child(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    lane: LaneId,
    mut encoder: CommandEncoder<Dx12>,
    blas: &AccelerationStructure<Dx12>,
    expected: &[[u8; 4]],
) {
    let top = instance(blas, 0.0);
    let tlas = ray.create_acceleration(&top).unwrap();
    let storage = scratch(device, ray, &mut encoder, &top);
    ray.build(&mut encoder, &tlas, &storage, &top).unwrap();
    barrier(&mut encoder, &tlas, BUILD_WRITE, TRACE);
    traversal::query(device, lane, encoder, tlas, expected);
}
