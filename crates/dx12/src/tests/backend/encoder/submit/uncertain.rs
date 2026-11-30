//! Post-native DX12 submission-handoff uncertainty regressions.

use super::super::{Dx12SubmissionOperation, PostNativeHandoff, inject_post_native_handoff};
use crate::backend::Dx12Instance;
use fluxel_rhi_core::api::*;
use std::{
    env,
    process::Command,
    sync::{Arc, atomic::Ordering},
    thread,
    time::{Duration, Instant},
};

#[path = "../../support.rs"]
mod support;
use support::block;

const UNCERTAIN_CHILD: &str = "FLUXEL_DX12_UNCERTAIN_HANDOFF_CHILD";
const CHILD_VERIFIED: i32 = 42;

fn lane(device: &Device<crate::backend::Dx12>, class: LaneClass) -> LaneId {
    device
        .lanes()
        .iter()
        .find(|lane| lane.class == class)
        .expect("required DX12 lane")
        .id
}

#[test]
fn post_native_cross_lane_wait_is_indeterminate_without_a_retry_tail() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let direct = lane(&device, LaneClass::Graphics);
    let compute = lane(&device, LaneClass::Compute);
    let id = PlanId {
        device: device.id(),
        ordinal: 9_981,
    };
    let first = StepId { plan: id, index: 0 };
    // SAFETY: both steps use their declared device lanes and dependency order.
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
                        previous: first,
                        destination: AccessScope {
                            stages: StageMask::COMPUTE,
                            accesses: AccessMask::SHADER_WRITE,
                        },
                    }],
                },
            ]),
        )
    };
    let direct_work = device.encoder(direct).unwrap().finish().unwrap();
    let compute_work = device.encoder(compute).unwrap().finish().unwrap();
    let _injection = inject_post_native_handoff(PostNativeHandoff::QueueWait);

    // SAFETY: each closed encoder is consumed exactly at its matching step.
    let result = unsafe {
        device.queue().submit(SubmitPacket {
            plan: plan.clone(),
            steps: vec![
                BoundStep {
                    step: plan.step(0),
                    payload: StepPayload::Commands(vec![direct_work]),
                },
                BoundStep {
                    step: plan.step(1),
                    payload: StepPayload::Commands(vec![compute_work]),
                },
            ],
            completion: CompletionRequest::None,
        })
    };
    let SubmitOutcome::Indeterminate {
        error,
        mut uncertain,
    } = result
    else {
        panic!("post-native Queue::Wait must not produce retryable work");
    };
    assert!(matches!(error, Error::Backend(message) if message.contains("Queue::Wait")));
    assert_eq!(uncertain.device, device.id());
    assert_eq!(uncertain.native.plan, plan.id());
    assert_eq!(
        uncertain.native.operation,
        Dx12SubmissionOperation::QueueWait
    );
    assert_eq!(uncertain.native.step, Some(plan.step(1)));
    assert_eq!(uncertain.native.lane, compute);
    assert_eq!(uncertain.native.issued_steps, vec![plan.step(0)]);
    assert_eq!(uncertain.native.checkpoints.len(), 1);
    let checkpoint = uncertain.native.checkpoints.pop().unwrap();
    assert_eq!(checkpoint.covers.lane_frontiers, [(direct, plan.step(0))]);
    assert_eq!(checkpoint.point.device(), device.id());
    block(device.wait_completion_timeout(&checkpoint.point, Duration::from_secs(3))).unwrap();
}

#[test]
fn post_native_segmented_boundary_is_indeterminate_without_a_retry_tail() {
    run_isolated(
        "post_native_segmented_boundary_is_indeterminate_without_a_retry_tail",
        segmented_child,
    );
}

#[test]
fn post_native_compute_signal_is_indeterminate_without_a_retry_tail() {
    run_isolated(
        "post_native_compute_signal_is_indeterminate_without_a_retry_tail",
        compute_signal_child,
    );
}

#[test]
fn resumed_failure_correlates_only_the_current_suffix_to_the_full_plan() {
    run_isolated(
        "resumed_failure_correlates_only_the_current_suffix_to_the_full_plan",
        resumed_signal_child,
    );
}

fn run_isolated(test_name: &str, fixture: fn() -> bool) {
    if env::var_os(UNCERTAIN_CHILD).is_some() {
        std::process::exit(if fixture() { CHILD_VERIFIED } else { 1 });
    }
    let (_, module) = module_path!().split_once("::").expect("test module path");
    let child_test = format!("{module}::{test_name}");
    let mut child = Command::new(env::current_exe().expect("current test executable"))
        .args(["--exact", &child_test, "--nocapture", "--test-threads=1"])
        .env(UNCERTAIN_CHILD, "1")
        .spawn()
        .expect("start isolated handoff child");
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll isolated child") {
            break status;
        }
        if Instant::now() >= deadline {
            child.kill().expect("terminate timed-out child");
            child.wait().expect("reap timed-out child");
            panic!("handoff child exceeded its 20-second bound");
        }
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(status.code(), Some(CHILD_VERIFIED));
}

fn compute_signal_child() -> bool {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let compute = lane(&device, LaneClass::Compute);
    let work = device.encoder(compute).unwrap().finish().unwrap();
    // SAFETY: the only step owns a closed Compute list on the private device.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 9_983,
            },
            Arc::from([StepDesc {
                lane: compute,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let _fault = inject_post_native_handoff(PostNativeHandoff::QueueSignal);
    // SAFETY: this packet binds only its own work on the matching lane.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::None,
        })
    };
    let SubmitOutcome::Indeterminate { error, uncertain } = outcome else {
        return false;
    };
    // SAFETY: inspection only, while the device and its quarantine store live.
    let native = unsafe { device.native_ref() };
    let retained = native.0.multi_queue.in_flight.lock().unwrap();
    matches!(error, Error::Backend(message) if message.contains("Queue::Signal"))
        && uncertain.device == device.id()
        && uncertain.native.plan == step.plan
        && uncertain.native.operation == Dx12SubmissionOperation::QueueSignal
        && uncertain.native.step.is_none()
        && uncertain.native.lane == compute
        && uncertain.native.issued_steps == [step]
        && uncertain.native.checkpoints.is_empty()
        && retained
            .iter()
            .any(|(value, works)| *value == u64::MAX && works.len() == 1)
}

fn resumed_signal_child() -> bool {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let direct = lane(&device, LaneClass::Graphics);
    let compute = lane(&device, LaneClass::Compute);
    let id = PlanId {
        device: device.id(),
        ordinal: 9_984,
    };
    let prefix = StepId { plan: id, index: 0 };
    // SAFETY: both steps use private lists and provide the intended lane edge.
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
                        previous: prefix,
                        destination: AccessScope {
                            stages: StageMask::COPY,
                            accesses: AccessMask::COPY_READ,
                        },
                    }],
                },
            ]),
        )
    };
    let suffix = plan.step(1);
    let work = |lane, step| BoundStep {
        step,
        payload: StepPayload::Commands(vec![device.encoder(lane).unwrap().finish().unwrap()]),
    };
    let steps = vec![work(direct, prefix), work(compute, suffix)];
    // SAFETY: only this fixture uses the device. The untouched Compute
    // counter will be restored before any signal can use it.
    let native = unsafe { device.native_ref() };
    let next_compute = &native.0.multi_queue.next_fence;
    let prior_compute_value = next_compute.swap(u64::MAX, Ordering::Relaxed);
    // SAFETY: exact plan bindings with only the declared dependency.
    let initial = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps,
            completion: CompletionRequest::Steps(Arc::from([suffix])),
        })
    };
    assert_eq!(
        next_compute.swap(prior_compute_value, Ordering::Relaxed),
        u64::MAX
    );
    let SubmitOutcome::PartiallyAccepted {
        error: Error::InvalidRange,
        accepted,
        tail,
    } = initial
    else {
        return false;
    };
    assert_eq!(accepted.accepted, [prefix]);
    assert_eq!(tail.next_step, suffix.index);
    assert_eq!(tail.accepted_frontier.len(), 1);
    assert_eq!(
        tail.accepted_frontier[0].covers.lane_frontiers,
        [(direct, prefix)]
    );
    let completed = tail.accepted_frontier[0].point.clone();
    block(device.wait_completion_timeout(&completed, Duration::from_secs(3))).unwrap();

    let direct_value = native.0.next_fence.load(Ordering::Relaxed);
    let _fault = inject_post_native_handoff(PostNativeHandoff::QueueSignal);
    // SAFETY: the same owning suffix is resumed after the observed Direct frontier.
    let outcome = unsafe { device.queue().resume(tail) };
    let SubmitOutcome::Indeterminate { error, uncertain } = outcome else {
        return false;
    };
    assert_eq!(native.0.next_fence.load(Ordering::Relaxed), direct_value);
    assert!(matches!(
        device.completion_status(&completed),
        Ok(CompletionState::Complete)
    ));
    matches!(error, Error::Backend(message) if message.contains("Queue::Signal"))
        && uncertain.device == device.id()
        && uncertain.native.plan == id
        && uncertain.native.operation == Dx12SubmissionOperation::QueueSignal
        && uncertain.native.lane == compute
        && uncertain.native.step == Some(suffix)
        && uncertain.native.issued_steps == [suffix]
        && uncertain.native.checkpoints.is_empty()
}

fn segmented_child() -> bool {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let direct = lane(&device, LaneClass::Graphics);
    let external = device.external().expect("DX12 external memory");
    let (memory, _handle) = external
        .create_shared_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut encoder = device.encoder(direct).unwrap();
    let _release = external.release(&mut encoder, &memory).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: the one command step uses the matching direct lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 9_982,
            },
            Arc::from([StepDesc {
                lane: direct,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let _injection = inject_post_native_handoff(PostNativeHandoff::SegmentedBoundary);
    // SAFETY: the closed encoder is consumed by its only matching plan step.
    let result = unsafe {
        device.queue().submit(SubmitPacket {
            plan: plan.clone(),
            steps: vec![BoundStep {
                step: plan.step(0),
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::None,
        })
    };
    let SubmitOutcome::Indeterminate { error, uncertain } = result else {
        return false;
    };
    matches!(error, Error::Backend(message) if message.contains("segmented queue boundary"))
        && uncertain.device == device.id()
        && uncertain.native.plan == plan.id()
        && uncertain.native.operation == Dx12SubmissionOperation::CommandListHandoff
        && uncertain.native.step == Some(plan.step(0))
        && uncertain.native.lane == direct
        && uncertain.native.issued_steps.is_empty()
        && uncertain.native.checkpoints.is_empty()
}
