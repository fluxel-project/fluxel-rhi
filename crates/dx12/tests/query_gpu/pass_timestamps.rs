//! Explicit timestamp order and slot reuse on DX12 graphics and compute lists.

use super::{block_on, query_to_copy};
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12;
use std::sync::Arc;

pub(super) fn assert_samples(ts: &Queries<'_, Dx12>, lane: LaneId, bytes: &[u8]) -> Vec<u64> {
    let samples: Vec<_> = bytes
        .chunks_exact(8)
        .map(|sample| u64::from_ne_bytes(sample.try_into().unwrap()))
        .collect();
    assert_eq!(samples.len() * 8, bytes.len());
    let clock = ts.timestamp_clock(lane).unwrap();
    assert_eq!(clock.valid_bits, 64);
    let frequency = ts.timestamp_frequency(lane).unwrap();
    assert_eq!(clock.period_ns, 1e9 / frequency as f64);
    assert!(
        samples.windows(2).all(|pair| pair[0] <= pair[1]),
        "{samples:?}"
    );
    let (first, last) = (samples[0], *samples.last().unwrap());
    let elapsed = ts.elapsed_timestamp_ns(lane, first, last).unwrap();
    assert!(elapsed > 0.0, "{samples:?}");
    assert_eq!(elapsed, (last - first) as f64 * clock.period_ns);
    println!(
        "lane {} at {frequency} Hz: {samples:?}, elapsed {elapsed} ns",
        lane.ordinal
    );
    samples
}

pub(super) fn compute_pass_timestamps(d: &Device<Dx12>, pipeline: &ComputePipeline<Dx12>) {
    const COUNT: u32 = 5;
    const SIZE: u64 = COUNT as u64 * QueryKind::Timestamp.result_stride();
    assert!(d.capabilities().timestamp_compute_pass);
    let lane = d
        .lanes()
        .iter()
        .find(|info| info.class == LaneClass::Compute)
        .unwrap()
        .id;
    let compute = d.compute().unwrap();
    let ts = d.queries(QueryKind::Timestamp).unwrap();
    let queries = ts
        .create(&QueryDesc {
            kind: QueryKind::Timestamp,
            count: COUNT,
        })
        .unwrap();

    let run = |reset, ordinal| {
        let dst = d
            .create_buffer(&BufferDesc {
                label: None,
                size: SIZE,
                usage: BufferUsage::QUERY_RESOLVE.union(BufferUsage::COPY_SRC),
                memory: MemoryClass::Device,
            })
            .unwrap();
        let mut e = d.encoder(lane).unwrap();
        if reset {
            ts.reset(&mut e, &queries, 0..COUNT).unwrap();
        }
        ts.timestamp(&mut e, &queries, 0).unwrap();
        let mut pass = compute.begin(&mut e).unwrap();
        pass.set_pipeline(pipeline).unwrap();
        assert_eq!(
            ts.compute_timestamp(&mut pass, &queries, COUNT),
            Err(Error::InvalidRange)
        );
        ts.compute_timestamp(&mut pass, &queries, 1).unwrap();
        pass.dispatch([32, 1, 1]).unwrap();
        ts.compute_timestamp(&mut pass, &queries, 2).unwrap();
        pass.dispatch([32, 1, 1]).unwrap();
        ts.compute_timestamp(&mut pass, &queries, 3).unwrap();
        pass.finish().unwrap();
        ts.timestamp(&mut e, &queries, 4).unwrap();
        ts.resolve(&mut e, &queries, 0..COUNT, &dst, 0).unwrap();
        query_to_copy(&mut e, &dst, SIZE);
        let ticket = e.readback_buffer(&dst, 0..SIZE).unwrap();
        let bytes = submit_readback(d, lane, e, ticket, ordinal);
        assert_eq!(bytes.len() as u64, SIZE);
        assert_samples(&ts, lane, &bytes)
    };

    let first = run(false, 755320);
    let reused = run(true, 755321);
    assert!(reused[0] >= first[4], "old {first:?}, reused {reused:?}");
}

pub(super) fn submit_readback(
    d: &Device<Dx12>,
    lane: LaneId,
    encoder: CommandEncoder<Dx12>,
    ticket: ReadbackTicket<Dx12>,
    ordinal: u64,
) -> Vec<u8> {
    let work = encoder.finish().unwrap();
    let id = PlanId {
        device: d.id(),
        ordinal,
    };
    // SAFETY: this plan covers one command recording on its producer lane.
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
    // SAFETY: the command recording is submitted once on the same lane.
    let outcome = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(accepted) = outcome else {
        panic!("timestamp submission rejected");
    };
    let point = accepted.checkpoints.into_iter().next().unwrap().point;
    block_on(d.wait_completion(&point)).unwrap();
    // SAFETY: the awaited completion covers the ticket from this recording.
    unsafe { block_on(d.read_after(ticket, &point)).unwrap().bytes }
}
