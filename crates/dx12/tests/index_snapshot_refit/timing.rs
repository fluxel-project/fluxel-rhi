//! GPU timestamp interval for the snapshot copy and its private transitions.

use super::*;

pub(super) struct SnapshotTiming {
    ticket: ReadbackTicket<Dx12>,
    frequency: u64,
    bytes: u64,
}

pub(super) fn capture(
    device: &Device<Dx12>,
    ray: &RayDomain<'_, Dx12>,
    lane: LaneId,
    encoder: &mut CommandEncoder<Dx12>,
    source: &AccelerationIndices<Dx12>,
) -> (AccelerationIndexSnapshot<Dx12>, SnapshotTiming) {
    let queries = device.queries(QueryKind::Timestamp).unwrap();
    let frequency = queries.timestamp_frequency(lane).unwrap();
    let set = queries
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: 2,
        })
        .unwrap();
    let results = device
        .create_buffer(&BufferDesc {
            label: Some("Snapshot timestamp readback".into()),
            size: 16,
            usage: BufferUsage::QUERY_RESOLVE | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    queries.timestamp(encoder, &set, 0).unwrap();
    let snapshot = ray.snapshot_indices(encoder, source).unwrap();
    queries.timestamp(encoder, &set, 1).unwrap();
    queries.resolve(encoder, &set, 0..2, &results, 0).unwrap();
    let ticket = encoder.readback_buffer(&results, 0..16).unwrap();
    let bytes = snapshot.byte_len();
    (
        snapshot,
        SnapshotTiming {
            ticket,
            frequency,
            bytes,
        },
    )
}

impl SnapshotTiming {
    pub(super) fn report(self, device: &Device<Dx12>, point: &CompletionPoint<Dx12>) {
        block(device.wait_completion(point)).unwrap();
        // SAFETY: the caller selects the checkpoint covering the snapshot and query resolve.
        let data = unsafe { block(device.read_after(self.ticket, point)).unwrap() };
        let start = u64::from_ne_bytes(data.bytes[..8].try_into().unwrap());
        let end = u64::from_ne_bytes(data.bytes[8..16].try_into().unwrap());
        assert!(start > 0 && end >= start);
        let ticks = end - start;
        eprintln!(
            "Index snapshot: {} bytes, {ticks} ticks, {} Hz, {:.1} ns",
            self.bytes,
            self.frequency,
            ticks as f64 * 1e9 / self.frequency as f64,
        );
    }
}
