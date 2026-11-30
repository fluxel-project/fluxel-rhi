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
            count: 1,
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
    statistics
        .resolve_support(lane(LaneClass::Graphics), &set, 0..1, &destination, 0)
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
}
