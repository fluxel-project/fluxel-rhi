//! Real device-loss retention of submitted command-queue owners.
//!
//! A removed D3D12 device reports `u64::MAX` from its fences. That sentinel is
//! terminal failure, never a successful completion, so submitted work must
//! retain its private native owners after every public handle is dropped.

use super::*;
use std::{env, process::Command};
use windows::{Win32::Graphics::Direct3D12::ID3D12Device5, core::Interface};

const CHILD_ENV: &str = "FLUXEL_DX12_REAL_REMOVAL_RETENTION_CHILD";
const CHILD_VERIFIED: i32 = 42;

#[test]
fn removed_device_keeps_submitted_direct_owner() {
    run_isolated(
        "removed_device_keeps_submitted_direct_owner",
        LaneClass::Graphics,
    );
}

#[test]
fn removed_device_keeps_submitted_compute_owner() {
    run_isolated(
        "removed_device_keeps_submitted_compute_owner",
        LaneClass::Compute,
    );
}

fn run_isolated(name: &str, class: LaneClass) {
    if env::var_os(CHILD_ENV).is_some() {
        removed_device_child(class);
        std::process::exit(CHILD_VERIFIED);
    }
    let (_, module) = module_path!().split_once("::").expect("test module path");
    let child_test = format!("{module}::{name}");
    let mut child = Command::new(env::current_exe().expect("current test executable"))
        .args(["--exact", &child_test, "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, "1")
        .spawn()
        .expect("start isolated real-removal retention child");
    let deadline = Instant::now() + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll isolated child") {
            break status;
        }
        if Instant::now() >= deadline {
            child.kill().expect("terminate timed-out child");
            child.wait().expect("reap timed-out child");
            panic!("real-removal retention child exceeded its 20-second bound");
        }
        thread::sleep(Duration::from_millis(10));
    };
    assert_eq!(status.code(), Some(CHILD_VERIFIED));
}

fn removed_device_child(class: LaneClass) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let compute = class == LaneClass::Compute;
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == class)
        .expect("DX12 test lane")
        .id;
    // SAFETY: this fixture owns its private device and observes only its Arc
    // state. The weak reference does not extend that state lifetime.
    let state_weak = Arc::downgrade(&unsafe { device.native_ref() }.0);
    // SAFETY: the device state remains live through the native removal call;
    // the returned interface is an owned COM reference held by this fixture.
    let native = unsafe { device.native_ref() }
        .0
        .native
        .cast::<ID3D12Device5>()
        .expect("DX12 device removal interface");
    let buffer = device
        .create_buffer(&BufferDesc {
            label: Some("real removal retained command owner".into()),
            size: 4,
            usage: BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    // SAFETY: `buffer` remains live while its backend owner Arc is weakened.
    let buffer_weak = Arc::downgrade(&unsafe { buffer.native_ref() }.mapped);
    // Keep the native command queued but incomplete. Queue::Signal still
    // yields a valid pending completion receipt after this wait boundary.
    let _gate = hold_native_queue(&device, compute);
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&buffer, 0, &[0x7b; 4]).unwrap();
    let id = PlanId {
        device: device.id(),
        ordinal: 99_955,
    };
    // SAFETY: the sole packet step consumes this private recording on its own lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            id,
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the recording, plan, and lane all belong to this private device.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("gated {class:?} submission was rejected");
    };
    let checkpoint = receipt
        .checkpoints
        .iter()
        .find(|checkpoint| checkpoint.covers.lane_frontiers == [(lane, step)])
        .expect("terminal checkpoint covers the submitted lane")
        .point
        .clone();
    assert!(matches!(
        device.completion_status(&checkpoint),
        Ok(CompletionState::Pending)
    ));
    // SAFETY: inspect the retained fence and value without changing the point.
    let native_point = unsafe { checkpoint.native_ref() };
    let submitted_value = native_point.value;
    // SAFETY: only compare identity against the native fence of the held lane.
    let state = &unsafe { device.native_ref() }.0;
    let owning_fence = if compute {
        &state.multi_queue.fence
    } else {
        &state.fence
    };
    assert_eq!(native_point.fence.as_raw(), owning_fence.as_raw());
    assert!((1..u64::MAX).contains(&submitted_value));

    // SAFETY: this integration child exclusively owns the D3D12 device and
    // intentionally turns its pending fence into the terminal MAX sentinel.
    unsafe { native.RemoveDevice() };
    // SAFETY: these calls only observe the removed device and its retained fence.
    assert!(unsafe { native.GetDeviceRemovedReason() }.is_err());
    assert_eq!(unsafe { owning_fence.GetCompletedValue() }, u64::MAX);
    assert!(matches!(
        device.completion_status(&checkpoint),
        Ok(CompletionState::Failed(Error::DeviceLost))
    ));
    assert!(matches!(
        block(device.wait_completion_timeout(&checkpoint, Duration::ZERO)),
        Err(Error::DeviceLost)
    ));
    assert!(matches!(block(device.wait_idle()), Err(Error::DeviceLost)));
    // Drive the same retirement predicate that ordinary completion polling
    // invokes. A MAX fence must preserve, not drain, the command owner.
    // SAFETY: a private reference to this same device drives its retirement.
    crate::backend::encoder::retire(unsafe { device.native_ref() });

    drop(checkpoint);
    drop(receipt);
    drop(buffer);
    drop(device);

    // The command record owns both the resource and Dx12Device state. The
    // native fence's MAX result cannot drain this entry as if it completed.
    let buffer_owner = buffer_weak.upgrade().expect("recording retains buffer");
    let state = state_weak
        .upgrade()
        .expect("submitted command owner retains removed device state");
    let in_flight = if compute {
        &state.multi_queue.in_flight
    } else {
        &state.in_flight
    };
    let in_flight = in_flight.lock().unwrap();
    assert_eq!(in_flight.len(), 1);
    let (fence_value, owners) = &in_flight[0];
    assert_eq!(*fence_value, submitted_value);
    assert_eq!(owners.len(), 1);
    assert_eq!(owners[0].lane, lane);
    assert!(
        owners[0]
            .encoder
            .buffers
            .iter()
            .any(|buffer| { Arc::ptr_eq(&buffer_owner, &buffer.mapped) })
    );
}
