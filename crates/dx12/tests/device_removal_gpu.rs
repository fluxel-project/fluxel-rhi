//! Isolated native device removal with an outstanding completion and live descriptors.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::{
    future::Future,
    pin::pin,
    sync::{Arc, mpsc},
    task::{Context, Poll, Wake, Waker},
    time::Duration,
};
use windows::{
    Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Device5},
    core::Interface,
};

#[path = "support/native_queue_gate.rs"]
mod native_queue_gate;
#[path = "support/mod.rs"]
mod support;
use support::block;

#[path = "device_removal_gpu/cpu_visible_heaps.rs"]
mod cpu_visible_heaps;
#[path = "device_removal_gpu/descriptors.rs"]
mod descriptors;
#[path = "device_removal_gpu/pipelines.rs"]
mod pipelines;
#[path = "device_removal_gpu/readback.rs"]
mod readback;

#[track_caller]
fn assert_lost<T>(result: Result<T>, operation: &str) {
    assert_eq!(result.err(), Some(Error::DeviceLost), "{operation}");
}

struct Notify(mpsc::Sender<()>);

impl Wake for Notify {
    fn wake(self: Arc<Self>) {
        let _ = self.0.send(());
    }
}

fn packet(
    device: &Device<Dx12>,
    lane: LaneId,
    work: RecordedWork<Dx12>,
    ordinal: u64,
) -> SubmitPacket<Dx12> {
    // SAFETY: the recorded list is bound once to its own graphics lane.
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
    SubmitPacket {
        steps: vec![BoundStep {
            step: plan.step(0),
            payload: StepPayload::Commands(vec![work]),
        }],
        plan,
        completion: CompletionRequest::End,
    }
}

#[test]
fn native_removal_wakes_pending_completion_and_rejects_new_work() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let survivor = device.clone();
    assert_eq!(survivor.id(), device.id());
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let interop = device.native_interop().unwrap();
    // SAFETY: the guard pins the native device while we acquire an owned COM reference.
    let native = unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .cast::<ID3D12Device5>()
            .unwrap()
    };
    let pipelines = pipelines::Pipelines::prepare(&device);
    let descriptors = descriptors::prepare(&device);
    let cpu_visible_heaps = cpu_visible_heaps::prepare(&device);

    let fresh = packet(
        &device,
        lane,
        device.encoder(lane).unwrap().finish().unwrap(),
        98_951,
    );
    let fresh_plan = fresh.plan.id();
    let fresh_step = fresh.steps[0].step;
    let mut gate = native_queue_gate::Gate::new(&device);
    let mut encoder = device.encoder(lane).unwrap();
    gate.record_wait(&device, &mut encoder);
    let readback = readback::prepare(&device, lane, &mut encoder);
    let gated = packet(&device, lane, encoder.finish().unwrap(), 98_950);
    // SAFETY: the gate and the command list refer to this device and live
    // through the wait. The packet uses one graphics-lane step.
    let result = unsafe { device.queue().submit(gated) };
    let SubmitOutcome::Accepted(receipt) = result else {
        panic!("gated submission was rejected");
    };
    let point = &receipt.checkpoints[0].point;
    readback.assert_unissued_pending(&device);
    assert!(matches!(
        device.completion_status(point),
        Ok(CompletionState::Pending)
    ));

    let (notify, awakened) = mpsc::channel();
    let waker = Waker::from(Arc::new(Notify(notify)));
    let mut cx = Context::from_waker(&waker);
    {
        let mut pending = pin!(device.wait_completion(point));
        assert!(matches!(pending.as_mut().poll(&mut cx), Poll::Pending));
        assert!(matches!(
            awakened.try_recv(),
            Err(mpsc::TryRecvError::Empty)
        ));

        // SAFETY: this integration executable creates and uses a single private
        // device. The call intentionally invalidates it and its pending work.
        unsafe { native.RemoveDevice() };
        awakened
            .recv_timeout(Duration::from_secs(5))
            .expect("native removal did not wake completion");
        // SAFETY: the test owns the native device reference and only reads the reason.
        assert!(unsafe { native.GetDeviceRemovedReason() }.is_err());
        assert!(matches!(
            pending.as_mut().poll(&mut cx),
            Poll::Ready(Err(Error::DeviceLost))
        ));
        assert!(matches!(
            device.completion_status(point),
            Ok(CompletionState::Failed(Error::DeviceLost))
        ));
        assert_lost(
            block(device.wait_completion_timeout(point, Duration::from_millis(50))),
            "bounded completion after removal",
        );
        assert!(matches!(device.encoder(lane), Err(Error::DeviceLost)));
        let mut idle = pin!(device.wait_idle());
        assert!(matches!(
            idle.as_mut().poll(&mut cx),
            Poll::Ready(Err(Error::DeviceLost))
        ));
    }
    drop(device);
    assert_lost(survivor.encoder(lane), "encoder through surviving clone");
    assert!(matches!(
        survivor.completion_status(point),
        Ok(CompletionState::Failed(Error::DeviceLost))
    ));

    // SAFETY: the packet was fully recorded before removal and has never been
    // offered to the queue. Its device and lane match this queue.
    let result = unsafe { survivor.queue().submit(fresh) };
    let SubmitOutcome::Rejected {
        error: Error::DeviceLost,
        work: RetryableSubmit::Fresh(returned),
    } = result
    else {
        panic!("device removal must reject and return the fresh packet");
    };
    assert_eq!(returned.plan.id(), fresh_plan);
    assert_eq!(returned.steps.len(), 1);
    assert_eq!(returned.steps[0].step, fresh_step);
    pipelines.assert_removed(&survivor);
    descriptors.assert_removed(&survivor, &mut cx);
    for heap in cpu_visible_heaps.iter().flatten() {
        heap.assert_removed(&survivor);
    }
    readback.assert_removed(&survivor, point);
}
