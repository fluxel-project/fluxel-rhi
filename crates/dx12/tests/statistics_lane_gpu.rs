//! Pipeline-statistics queue admission against a real DX12 device.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[test]
fn pipeline_statistics_direct_and_compute_lane_admission() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();

    assert!(device.capabilities().pipeline_statistics);
    let statistics = device
        .queries(QueryKind::PipelineStatistics)
        .expect("DX12 exposes the generic pipeline-statistics interval query");
    let set = statistics
        .create(&QueryDesc {
            kind: QueryKind::PipelineStatistics,
            count: 2,
        })
        .unwrap();
    let destination = device
        .create_buffer(&BufferDesc {
            label: None,
            size: QueryKind::PipelineStatistics.result_stride(),
            usage: BufferUsage::QUERY_RESOLVE,
            memory: MemoryClass::Device,
        })
        .unwrap();

    let lane = |class| {
        device
            .lanes()
            .iter()
            .find(|lane| lane.class == class)
            .unwrap()
            .id
    };
    let compute = lane(LaneClass::Compute);
    let graphics = lane(LaneClass::Graphics);
    statistics
        .resolve_support(graphics, &set, 0..1, &destination, 0)
        .unwrap();
    assert_eq!(
        statistics.resolve_support(compute, &set, 0..1, &destination, 0),
        Err(Error::Unsupported("DX12 compute queue query kind")),
    );

    let mut begin = device.encoder(compute).unwrap();
    assert_eq!(
        statistics.begin_statistics(&mut begin, &set, 0),
        Err(Error::Unsupported("DX12 compute queue query")),
    );
    // A rejected recording poisons the encoder rather than leaving a partially
    // mutated native command list reusable.
    assert!(matches!(begin.finish(), Err(Error::InvalidState)));

    let mut resolve = device.encoder(compute).unwrap();
    assert_eq!(
        statistics.resolve(&mut resolve, &set, 0..1, &destination, 0),
        Err(Error::Unsupported("DX12 compute queue query kind")),
    );
    assert!(matches!(resolve.finish(), Err(Error::InvalidState)));

    let mut reset = device.encoder(compute).unwrap();
    assert_eq!(
        statistics.reset(&mut reset, &set, 0..1),
        Err(Error::Unsupported("DX12 compute queue query kind")),
    );
    assert!(matches!(reset.finish(), Err(Error::InvalidState)));

    let timestamps = device.queries(QueryKind::Timestamp).unwrap();
    let timestamp_set = timestamps
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: 1,
        })
        .unwrap();
    let mut wrong_kind = device.encoder(graphics).unwrap();
    assert_eq!(
        statistics.begin_statistics(&mut wrong_kind, &timestamp_set, 0),
        Err(Error::InvalidState),
    );
    // Core rejected the mismatched set before backend recording, so this
    // otherwise empty encoder remains valid.
    assert!(wrong_kind.finish().is_ok());

    let mut invalid_slot = device.encoder(graphics).unwrap();
    assert_eq!(
        statistics.begin_statistics(&mut invalid_slot, &set, 2),
        Err(Error::InvalidRange),
    );
    assert!(invalid_slot.finish().is_ok());

    let mut no_begin = device.encoder(graphics).unwrap();
    assert_eq!(
        statistics.end_statistics(&mut no_begin),
        Err(Error::InvalidState),
    );
    assert!(matches!(no_begin.finish(), Err(Error::InvalidState)));

    let mut overlap = device.encoder(graphics).unwrap();
    statistics.begin_statistics(&mut overlap, &set, 0).unwrap();
    assert_eq!(
        statistics.begin_statistics(&mut overlap, &set, 1),
        Err(Error::InvalidState),
    );
    // The second begin was rejected before a second native BeginQuery. Its
    // Core encoder is deliberately poisoned and never closed or submitted,
    // so the already recorded begin cannot execute on the queue.
    assert!(matches!(overlap.finish(), Err(Error::InvalidState)));

    let plain_destination = device
        .create_buffer(&BufferDesc {
            label: None,
            size: QueryKind::PipelineStatistics.result_stride(),
            usage: BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let short_destination = device
        .create_buffer(&BufferDesc {
            label: None,
            size: QueryKind::PipelineStatistics.result_stride() - 8,
            usage: BufferUsage::QUERY_RESOLVE,
            memory: MemoryClass::Device,
        })
        .unwrap();
    assert_eq!(
        statistics.resolve_support(graphics, &set, 0..1, &destination, 4),
        Err(Error::InvalidRange),
    );
    assert_eq!(
        statistics.resolve_support(graphics, &set, 0..1, &short_destination, 0),
        Err(Error::InvalidRange),
    );
    assert_eq!(
        statistics.resolve_support(graphics, &set, 0..1, &plain_destination, 0),
        Err(Error::Unsupported("DX12 query resolve destination usage")),
    );
}
