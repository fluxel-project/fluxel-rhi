//! Reuse one pipeline-statistics slot and keep its adjacent result intact.

use super::{pass_timestamps::submit_readback, query_to_copy};
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12;

pub(super) fn check(
    device: &Device<Dx12>,
    lane: LaneId,
    set: &QuerySet<Dx12>,
    pipeline: &ComputePipeline<Dx12>,
    retained_raster: [u64; 11],
    draw: impl FnOnce(&mut CommandEncoder<Dx12>),
) {
    const STRIDE: usize = QueryKind::PipelineStatistics.result_stride() as usize;
    const GUARD: usize = 8;
    const SIZE: usize = STRIDE * 2 + GUARD * 2;
    const SENTINEL: u8 = 0xa5;
    let stats = device.queries(QueryKind::PipelineStatistics).unwrap();
    let destination = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE as u64,
            usage: BufferUsage::QUERY_RESOLVE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&destination, 0, &[SENTINEL; SIZE])
        .unwrap();
    stats.reset(&mut encoder, set, 1..2).unwrap();
    stats.begin_statistics(&mut encoder, set, 1).unwrap();
    draw(&mut encoder);
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.dispatch([7, 1, 1]).unwrap();
    pass.finish().unwrap();
    stats.end_statistics(&mut encoder).unwrap();
    stats
        .resolve_support(lane, set, 0..2, &destination, GUARD as u64)
        .unwrap();
    stats
        .resolve(&mut encoder, set, 0..2, &destination, GUARD as u64)
        .unwrap();
    query_to_copy(&mut encoder, &destination, SIZE as u64);
    let ticket = encoder
        .readback_buffer(&destination, 0..SIZE as u64)
        .unwrap();
    let bytes = submit_readback(device, lane, encoder, ticket, 755312);
    assert_eq!(bytes.len(), SIZE);
    assert_eq!(bytes[..GUARD], [SENTINEL; GUARD]);
    assert_eq!(bytes[SIZE - GUARD..], [SENTINEL; GUARD]);
    let decode = |record: &[u8]| {
        std::array::from_fn(|field| {
            let start = field * 8;
            u64::from_le_bytes(record[start..start + 8].try_into().unwrap())
        })
    };
    assert_eq!(decode(&bytes[GUARD..GUARD + STRIDE]), retained_raster);
    let reused_mixed = decode(&bytes[GUARD + STRIDE..SIZE - GUARD]);
    assert_eq!(&reused_mixed[..7], &[9, 3, 9, 0, 0, 3, 3]);
    assert!(reused_mixed[7] > 0);
    // The fixture's existing compute stage runs four threads per group.
    assert_eq!(&reused_mixed[8..], &[0, 0, 28]);
    println!("reset slot 1: mixed interval {reused_mixed:?}; slot 0 and guards preserved");
}
