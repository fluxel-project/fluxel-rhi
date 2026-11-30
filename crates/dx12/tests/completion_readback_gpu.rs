//! Readback admission against real pending, timed-out, and completed queue work.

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

#[path = "support/native_queue_gate.rs"]
mod native_queue_gate;
#[path = "completion_readback_gpu/shared.rs"]
mod shared;
#[path = "support/single_submission.rs"]
mod single_submission;
#[path = "support/mod.rs"]
mod support;

use native_queue_gate::Gate;
use single_submission::submit;
use support::block;

struct Notify(mpsc::Sender<()>);

impl Wake for Notify {
    fn wake(self: Arc<Self>) {
        let _ = self.0.send(());
    }
}

#[test]
fn timed_out_queue_checkpoint_later_covers_private_readback() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    assert!(device.capabilities().completion_timeout);
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let marker = [0x47, 0xf1, 0x7b, 0x31, 0, 0x9e, 0x61, 0x27].repeat(4);
    let size = marker.len() as u64;
    let source = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut gate = Gate::new(&device);
    let mut encoder = device.encoder(lane).unwrap();
    gate.record_wait(&device, &mut encoder);
    encoder.write_buffer(&source, 0, &marker).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &source,
                range: 0..size,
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
    let observation = encoder.readback_buffer(&source, 0..size).unwrap();
    let premature_private = encoder.readback_buffer(&source, 0..size).unwrap();
    let premature_covered = encoder.readback_buffer(&source, 0..size).unwrap();
    let point = submit(&device, lane, encoder.finish().unwrap());

    assert!(matches!(
        device.completion_status(&point),
        Ok(CompletionState::Pending)
    ));
    assert!(matches!(
        device.readback_status(&observation),
        Ok(CompletionState::Pending)
    ));
    assert_eq!(
        block(device.wait_completion_timeout(&point, Duration::ZERO)),
        Err(Error::Timeout)
    );
    {
        let (send, receive) = mpsc::channel();
        let waker = Waker::from(Arc::new(Notify(send)));
        let mut context = Context::from_waker(&waker);
        let mut wait = pin!(device.wait_completion_timeout(&point, Duration::from_millis(30)));
        let result = match wait.as_mut().poll(&mut context) {
            Poll::Ready(result) => result,
            Poll::Pending => {
                receive
                    .recv_timeout(Duration::from_secs(2))
                    .expect("native timeout did not wake the task");
                let Poll::Ready(result) = wait.as_mut().poll(&mut context) else {
                    panic!("timeout wake left the wait pending");
                };
                result
            }
        };
        assert_eq!(result, Err(Error::Timeout));
    }
    assert!(matches!(
        device.completion_status(&point),
        Ok(CompletionState::Pending)
    ));
    assert!(matches!(
        block(device.read_private(premature_private)),
        Err(Error::InvalidState)
    ));
    // SAFETY: the point covers this ticket and only this submission writes it.
    // The pending check must stop before native CPU access.
    let pending_map = unsafe { block(device.read_after(premature_covered, &point)) };
    assert!(matches!(pending_map, Err(Error::InvalidState)));

    gate.release();
    block(device.wait_completion_timeout(&point, Duration::from_secs(2))).unwrap();
    block(device.wait_completion_timeout(&point, Duration::ZERO)).unwrap();
    assert!(matches!(
        device.completion_status(&point),
        Ok(CompletionState::Complete)
    ));
    assert!(matches!(
        device.readback_status(&observation),
        Ok(CompletionState::Complete)
    ));
    assert_eq!(
        block(device.read_private(observation)).unwrap().bytes,
        marker
    );
    println!("zero and nonzero timeouts preserved the same queue point and exact private readback");
}
