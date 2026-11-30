//! Isolated late-handoff retirement quarantine regression.

use super::*;
use std::{env, process::Command};

const CHILD_ENV: &str = "FLUXEL_DX12_LATE_HANDOFF_CHILD";
const CHILD_VERIFIED: i32 = 42;
const CHILD_SKIPPED: i32 = 43;

#[test]
fn late_handoff_keeps_later_normal_and_sparse_owners_quarantined() {
    run_isolated(
        "late_handoff_keeps_later_normal_and_sparse_owners_quarantined",
        late_handoff_child,
    );
}

#[test]
fn sparse_only_terminal_signal_failure_keeps_device_texture_and_heap() {
    run_isolated(
        "sparse_only_terminal_signal_failure_keeps_device_texture_and_heap",
        sparse_only_child,
    );
}

fn run_isolated(name: &str, fixture: fn() -> bool) {
    if env::var_os(CHILD_ENV).is_some() {
        std::process::exit(if fixture() {
            CHILD_VERIFIED
        } else {
            CHILD_SKIPPED
        });
    }
    let (_, module) = module_path!().split_once("::").expect("test module path");
    let child_test = format!("{module}::{name}");
    let mut child = Command::new(env::current_exe().expect("current test executable"))
        .args(["--exact", &child_test, "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, "1")
        .spawn()
        .expect("start isolated late-handoff child");
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll isolated late-handoff child") {
            break status;
        }
        if Instant::now() >= deadline {
            child
                .kill()
                .expect("terminate timed-out late-handoff child");
            child.wait().expect("reap timed-out late-handoff child");
            panic!("late-handoff child exceeded its 20-second bound");
        }
        thread::sleep(Duration::from_millis(10));
    };
    match status.code() {
        Some(CHILD_VERIFIED) => eprintln!("Verified {name} in child"),
        Some(CHILD_SKIPPED) => eprintln!("SKIP: late-handoff sparse fixture was unavailable"),
        _ => panic!("late-handoff child did not verify the case: {status}"),
    }
}

fn sparse_bind_fixture(
    device: &Device<crate::backend::Dx12>,
) -> Option<SparseBind<crate::backend::Dx12>> {
    let Some(sparse) = device.sparse() else {
        eprintln!("SKIP: DX12 sparse resources are unsupported");
        return None;
    };
    let texture = match sparse.texture(&TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [256, 256, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::COPY_DST,
        view_formats: vec![],
    }) {
        Ok(texture) => texture,
        Err(Error::Unsupported(reason)) => {
            eprintln!("SKIP: sparse Rgba8 mapping unavailable: {reason}");
            return None;
        }
        Err(error) => panic!("create sparse texture: {error:?}"),
    };
    let tiling = sparse.tiling(&texture).expect("sparse tiling");
    let Some(&grid) = tiling.standard_mip_grids.first() else {
        eprintln!("SKIP: sparse Rgba8 fixture has no standard tile grid");
        return None;
    };
    let tile_count = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2]);
    let allocation = sparse
        .allocation(tile_count * tiling.tile_bytes)
        .expect("sparse allocation");
    Some(SparseBind {
        resource: texture,
        tiles: vec![SparseTile {
            aspect: None,
            mip: 0,
            layer: 0,
            origin: [0, 0, 0],
            count: grid,
        }],
        allocation: Some(allocation),
        allocation_offset: 0,
    })
}

fn late_handoff_child() -> bool {
    use crate::backend::encoder::submit::Dx12SubmissionOperation;

    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(sparse_bind) = sparse_bind_fixture(&device) else {
        return false;
    };
    let direct = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let compute = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Compute)
        .unwrap()
        .id;
    let mut gate = hold_native_queue(&device, false);
    let make_buffer = || {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size: 4,
                usage: BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let direct_buffer = make_buffer();
    let compute_buffer = make_buffer();
    let direct_weak = Arc::downgrade(&unsafe { direct_buffer.native_ref() }.mapped);
    let compute_weak = Arc::downgrade(&unsafe { compute_buffer.native_ref() }.mapped);
    let mut direct_encoder = device.encoder(direct).unwrap();
    direct_encoder
        .write_buffer(&direct_buffer, 0, &[1; 4])
        .unwrap();
    direct_encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &direct_buffer,
                range: 0..4,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    let direct_ticket = direct_encoder
        .readback_buffer(&direct_buffer, 0..4)
        .unwrap();
    let mut compute_encoder = device.encoder(compute).unwrap();
    compute_encoder
        .write_buffer(&compute_buffer, 0, &[2; 4])
        .unwrap();
    compute_encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &compute_buffer,
                range: 0..4,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    let compute_ticket = compute_encoder
        .readback_buffer(&compute_buffer, 0..4)
        .unwrap();
    let id = PlanId {
        device: device.id(),
        ordinal: 99_946,
    };
    let direct_step = StepId { plan: id, index: 0 };
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([
                StepDesc {
                    lane: direct,
                    kind: StepKind::Commands,
                    waits: vec![],
                },
                StepDesc {
                    lane: compute,
                    kind: StepKind::Commands,
                    waits: vec![StepWait {
                        previous: direct_step,
                        destination: AccessScope {
                            stages: StageMask::COPY,
                            accesses: AccessMask::COPY_WRITE,
                        },
                    }],
                },
                StepDesc {
                    lane: direct,
                    kind: StepKind::SparseBind,
                    waits: vec![],
                },
            ]),
        )
    };
    // Step 1 forces the first direct signal. Step 2 maps sparse tiles after
    // that proof; the injected second direct signal then crosses the late
    // handoff boundary with no completion fact for either later owner.
    super::super::inject_late_direct_signal_failure_after(2);
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan: plan.clone(),
            steps: vec![
                BoundStep {
                    step: plan.step(0),
                    payload: StepPayload::Commands(vec![direct_encoder.finish().unwrap()]),
                },
                BoundStep {
                    step: plan.step(1),
                    payload: StepPayload::Commands(vec![compute_encoder.finish().unwrap()]),
                },
                BoundStep {
                    step: plan.step(2),
                    payload: StepPayload::SparseBind(vec![sparse_bind]),
                },
            ],
            completion: CompletionRequest::None,
        })
    };
    let SubmitOutcome::Indeterminate { error, uncertain } = outcome else {
        panic!("late handoff must be indeterminate");
    };
    assert!(matches!(error, Error::Backend(message) if message.contains("late direct")));
    assert_eq!(uncertain.device, device.id());
    assert_eq!(uncertain.native.plan, plan.id());
    assert_eq!(
        uncertain.native.operation,
        Dx12SubmissionOperation::QueueSignal
    );
    assert_eq!(uncertain.native.lane, direct);
    assert_eq!(uncertain.native.step, None);
    assert_eq!(
        uncertain.native.issued_steps,
        vec![plan.step(0), plan.step(1), plan.step(2)]
    );
    assert_eq!(uncertain.native.checkpoints.len(), 1);
    assert_eq!(
        uncertain.native.checkpoints[0].covers.lane_frontiers,
        vec![(direct, plan.step(0))]
    );
    let direct_checkpoint = uncertain.native.checkpoints[0].point.clone();
    assert_eq!(direct_checkpoint.device(), device.id());
    assert!(matches!(
        device.readback_status(&direct_ticket),
        Ok(CompletionState::Pending)
    ));
    assert!(matches!(
        device.readback_status(&compute_ticket),
        Ok(CompletionState::Failed(Error::Backend(message))) if message.contains("late direct")
    ));
    drop(direct_buffer);
    drop(compute_buffer);

    let native = unsafe { device.native_ref() };
    // SAFETY: inspect the checkpoint's native provenance on its owning device.
    let direct_proof = unsafe { direct_checkpoint.native_ref() };
    assert_eq!(direct_proof.fence, native.0.fence);
    assert_eq!(direct_proof.value, 1);
    assert_eq!(native.0.in_flight.lock().unwrap().len(), 1);
    assert_eq!(native.0.multi_queue.in_flight.lock().unwrap().len(), 1);
    assert_eq!(native.0.sparse_in_flight.lock().unwrap().len(), 1);
    assert_eq!(native.0.in_flight.lock().unwrap()[0].0, 1);
    assert_eq!(
        native.0.multi_queue.in_flight.lock().unwrap()[0].0,
        u64::MAX
    );
    assert_eq!(native.0.sparse_in_flight.lock().unwrap()[0].0, u64::MAX);
    assert_eq!(native.0.abandoned_fence_events.lock().unwrap().len(), 1);
    assert!(direct_weak.upgrade().is_some());
    assert!(compute_weak.upgrade().is_some());

    gate.release();
    drop(gate);
    block(device.wait_completion(&direct_checkpoint)).unwrap();
    let direct_bytes = block(device.read_private(direct_ticket)).unwrap().bytes;
    assert_eq!(direct_bytes, [1; 4]);
    assert!(matches!(
        device.readback_status(&compute_ticket),
        Ok(CompletionState::Failed(Error::Backend(message))) if message.contains("late direct")
    ));
    // `read_private` returns this terminal failure before entering the native
    // map path, so the uncertain Compute staging allocation is never mapped.
    assert!(matches!(
        block(device.read_private(compute_ticket)),
        Err(Error::Backend(message)) if message.contains("late direct")
    ));
    let deadline = Instant::now() + Duration::from_secs(5);
    while direct_weak.upgrade().is_some() {
        assert!(
            Instant::now() < deadline,
            "covered direct owner did not retire at its valid fence"
        );
        thread::sleep(Duration::from_millis(5));
    }
    assert!(compute_weak.upgrade().is_some());
    assert!(native.0.in_flight.lock().unwrap().is_empty());
    assert_eq!(
        native.0.multi_queue.in_flight.lock().unwrap()[0].0,
        u64::MAX
    );
    assert_eq!(native.0.sparse_in_flight.lock().unwrap()[0].0, u64::MAX);
    assert_eq!(native.0.abandoned_fence_events.lock().unwrap().len(), 1);
    // The child deliberately exits with the two `u64::MAX` quarantines live.
    // This is the production isolation contract; the parent subprocess test
    // bounds those owners to this executable without inventing a cleanup API.
    true
}

fn sparse_only_child() -> bool {
    use crate::backend::encoder::submit::Dx12SubmissionOperation;

    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(bind) = sparse_bind_fixture(&device) else {
        return false;
    };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    // SAFETY: these native references belong to live handles on this device.
    // Only weak references are retained past handoff.
    let (device_owner, texture_owner, allocation_owner) = unsafe {
        (
            Arc::downgrade(&device.native_ref().0),
            Arc::downgrade(&bind.resource.native_ref().0),
            Arc::downgrade(&bind.allocation.as_ref().unwrap().native_ref().0),
        )
    };
    // SAFETY: the plan binds one native mapping, on the owning graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 99_947,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::SparseBind,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    super::super::inject_late_direct_signal_failure_after(1);
    // SAFETY: the bind is the first mapping of these tiles and all inputs
    // belong to the otherwise unused device. No other queue uses this memory.
    let result = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::SparseBind(vec![bind]),
            }],
            completion: CompletionRequest::None,
        })
    };
    let SubmitOutcome::Indeterminate { error, uncertain } = result else {
        panic!("terminal sparse signal failure must be indeterminate");
    };
    assert!(matches!(error, Error::Backend(message) if message.contains("late direct")));
    assert_eq!(uncertain.device, device.id());
    assert_eq!(uncertain.native.plan, step.plan);
    assert_eq!(
        uncertain.native.operation,
        Dx12SubmissionOperation::QueueSignal
    );
    assert_eq!(uncertain.native.lane, lane);
    assert_eq!(uncertain.native.step, None);
    assert_eq!(uncertain.native.issued_steps, vec![step]);
    assert!(uncertain.native.checkpoints.is_empty());
    drop(uncertain);
    drop(device);

    // Inspect the texture and heap before upgrading the device weak reference,
    // so these checks do not introduce a replacement owner during handle drop.
    assert!(
        texture_owner.upgrade().is_some(),
        "sparse texture owner was lost"
    );
    assert!(
        allocation_owner.upgrade().is_some(),
        "sparse heap owner was lost"
    );
    let device_state = device_owner
        .upgrade()
        .expect("sparse device owner was lost");
    let sparse = device_state.sparse_in_flight.lock().unwrap();
    assert_eq!(sparse.len(), 1);
    assert_eq!(sparse[0].0, u64::MAX);
    assert_eq!(sparse[0].1.len(), 1);
    assert_eq!(device_state.abandoned_fence_events.lock().unwrap().len(), 1);
    true
}
