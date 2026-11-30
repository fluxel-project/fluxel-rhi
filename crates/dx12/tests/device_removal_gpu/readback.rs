//! Readback and completion-gated mapping rejection after native device removal.

use super::*;

const SIZE: u64 = 16;

pub(super) struct ReadbackState {
    private_status: ReadbackTicket<Dx12>,
    private_after: ReadbackTicket<Dx12>,
    shared: ReadbackTicket<Dx12>,
    shared_buffer: Buffer<Dx12>,
    open_encoder: CommandEncoder<Dx12>,
    unissued_ticket: ReadbackTicket<Dx12>,
    // Keep the recording's private receipt unresolved until after removal.
    _unissued_work: RecordedWork<Dx12>,
}

pub(super) fn prepare(
    device: &Device<Dx12>,
    lane: LaneId,
    encoder: &mut CommandEncoder<Dx12>,
) -> ReadbackState {
    let source = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE,
            usage: BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let shared_buffer = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let prepare_source = |encoder: &mut CommandEncoder<Dx12>| {
        encoder
            .write_buffer(&source, 0, &[0x5d; SIZE as usize])
            .unwrap();
        encoder
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &source,
                    range: 0..SIZE,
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
    };
    prepare_source(encoder);
    let private_status = encoder.readback_buffer(&source, 0..SIZE).unwrap();
    let private_after = encoder.readback_buffer(&source, 0..SIZE).unwrap();
    encoder
        .copy_buffer(&source, 0, &shared_buffer, 0, SIZE)
        .unwrap();
    let shared = encoder.readback_buffer(&shared_buffer, 0..SIZE).unwrap();
    let mut unissued = device.encoder(lane).unwrap();
    prepare_source(&mut unissued);
    let unissued_ticket = unissued.readback_buffer(&source, 0..SIZE).unwrap();
    let unissued_work = unissued.finish().unwrap();
    ReadbackState {
        private_status,
        private_after,
        shared,
        shared_buffer,
        open_encoder: device.encoder(lane).unwrap(),
        unissued_ticket,
        _unissued_work: unissued_work,
    }
}

impl ReadbackState {
    pub(super) fn assert_unissued_pending(&self, device: &Device<Dx12>) {
        assert!(matches!(
            device.readback_status(&self.unissued_ticket),
            Ok(CompletionState::Pending)
        ));
    }

    pub(super) fn assert_removed(mut self, device: &Device<Dx12>, point: &CompletionPoint<Dx12>) {
        assert_lost(
            self.open_encoder
                .readback_buffer(&self.shared_buffer, 0..SIZE),
            "readback recording on an encoder opened before removal",
        );
        assert_lost(
            block(device.wait_completion_timeout(point, Duration::ZERO)),
            "bounded wait on the removed completion",
        );
        assert!(matches!(
            device.readback_status(&self.private_status),
            Ok(CompletionState::Failed(Error::DeviceLost))
        ));
        assert_lost(
            block(device.read_private(self.private_status)),
            "private staging readback after removal",
        );
        assert!(matches!(
            device.readback_status(&self.unissued_ticket),
            Ok(CompletionState::Failed(Error::DeviceLost))
        ));
        assert_lost(
            block(device.read_private(self.unissued_ticket)),
            "private readback from unissued work after removal",
        );
        // SAFETY: both tickets belong to this device. The failed completion
        // must reject before either ticket opens a native mapping.
        assert_lost(
            unsafe { block(device.read_after(self.private_after, point)) },
            "private readback after removed completion",
        );
        // SAFETY: the shared ticket likewise has no mapping before this call.
        assert_lost(
            unsafe { block(device.read_after(self.shared, point)) },
            "shared readback after removed completion",
        );
        // SAFETY: the point identifies the same removed device. The buffer has
        // no in-flight writes because the gated work never passed its wait.
        assert_lost(
            unsafe {
                block(device.map_buffer_after(&self.shared_buffer, 0..SIZE, MapMode::Read, point))
            },
            "shared readback mapping after removed completion",
        );
        println!("private and shared readback paths rejected the removed completion");
    }
}
