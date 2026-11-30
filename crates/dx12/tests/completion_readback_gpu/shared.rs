//! Shared readback tickets and completion-gated direct mappings.

use super::*;
use std::{
    future::Future,
    task::{Context, Poll, Waker},
};

const MARKER: [u8; 32] = [
    0x31, 0xaa, 0x07, 0xe4, 0x59, 0x13, 0xce, 0x72, 0x90, 0x4d, 0xb8, 0x26, 0xfd, 0x68, 0x05, 0x9b,
    0x42, 0xd1, 0x7c, 0x18, 0xa6, 0x3f, 0xe9, 0x54, 0x0c, 0x87, 0x2b, 0xf0, 0x65, 0x1e, 0xb3, 0x49,
];

#[test]
fn shared_readback_and_map_after_observe_one_gated_gpu_copy() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .expect("DX12 publishes a Direct lane")
        .id;
    let size = MARKER.len() as u64;
    let source = device
        .create_buffer(&BufferDesc {
            label: Some("shared-readback-source".into()),
            size,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: Some("shared-readback-target".into()),
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();

    let mut initialize = device.encoder(lane).unwrap();
    initialize.write_buffer(&source, 0, &MARKER).unwrap();
    let initialization = submit(&device, lane, initialize.finish().unwrap());
    block(device.wait_completion(&initialization)).unwrap();

    let mut gate = Gate::new(&device);
    let mut encoder = device.encoder(lane).unwrap();
    gate.record_wait(&device, &mut encoder);
    encoder
        .transition_resources(&[buffer_barrier(
            &source,
            BufferUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&source, 0, &readback, 0, size).unwrap();
    let pending_ticket = encoder.readback_buffer(&readback, 0..size).unwrap();
    assert!(matches!(
        device.readback_status(&pending_ticket),
        Err(Error::Unsupported("DX12 shared readback storage"))
    ));
    let point = submit(&device, lane, encoder.finish().unwrap());
    assert!(matches!(
        device.completion_status(&point),
        Ok(CompletionState::Pending)
    ));

    // SAFETY: the point covers the copy, but the native gate keeps it pending.
    let wait = unsafe { device.map_buffer_after(&readback, 0..size, MapMode::Read, &point) };
    let mut wait = Box::pin(wait);
    let mut context = Context::from_waker(Waker::noop());
    assert!(matches!(wait.as_mut().poll(&mut context), Poll::Pending));
    drop(wait);

    // SAFETY: the point covers this shared ticket; pending status must reject
    // before attempting its native map.
    assert!(matches!(
        unsafe { block(device.read_after(pending_ticket, &point)) },
        Err(Error::InvalidState)
    ));

    gate.release();
    // SAFETY: gate release permits the sole copy covered by this point; no
    // later GPU work accesses the mapped Readback buffer.
    let direct_lease =
        unsafe { block(device.map_buffer_after(&readback, 0..size, MapMode::Read, &point)) }
            .unwrap();
    assert_eq!(direct_lease.bytes(), MARKER);

    let blocked_ticket = shared_ticket(&device, lane, &readback, size);
    // SAFETY: the completed point covers the source bytes. The live direct
    // lease deliberately owns the native read mapping, so shared mapping must
    // refuse rather than create a second lease.
    assert!(matches!(
        unsafe { block(device.read_after(blocked_ticket, &point)) },
        Err(Error::InvalidState)
    ));
    drop(direct_lease);

    let retry_ticket = shared_ticket(&device, lane, &readback, size);
    // SAFETY: the copy is complete and the direct lease was dropped.
    let retried = unsafe { block(device.read_after(retry_ticket, &point)) }.unwrap();
    assert_eq!(retried.bytes, MARKER);
    println!("shared ticket and map-after observed the same gated GPU marker");
}

fn shared_ticket(
    device: &Device<Dx12>,
    lane: LaneId,
    readback: &Buffer<Dx12>,
    size: u64,
) -> ReadbackTicket<Dx12> {
    let mut encoder = device.encoder(lane).unwrap();
    let ticket = encoder.readback_buffer(readback, 0..size).unwrap();
    drop(encoder);
    ticket
}

fn buffer_barrier<'a>(
    buffer: &'a Buffer<Dx12>,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'a, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..MARKER.len() as u64,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}
