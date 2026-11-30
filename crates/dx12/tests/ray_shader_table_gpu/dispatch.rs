//! Descriptor admission and recording checks for DXR dispatch.

use super::*;

pub(super) const SENTINEL: [u8; RESULT_BYTES as usize] = [0xa5; RESULT_BYTES as usize];

pub(super) fn assert_refusals(
    device: &Device<Dx12>,
    lane: LaneId,
    pipeline: &RayPipeline<Dx12>,
    other_pipeline: &RayPipeline<Dx12>,
    table: &ShaderTable<Dx12>,
) {
    let ray = device.ray().unwrap();
    let props = ray.shader_table_properties().unwrap();
    let alignment = u64::from(props.table_alignment);
    let record = u64::from(props.record_alignment);
    let max_stride = u64::from(props.max_record_stride);
    let max_threads = device.capabilities().limits.max_ray_dispatch_count;

    let reject = |label, candidate: &ShaderTable<Dx12>, dims| {
        let support = ray.trace_support(pipeline, candidate, dims);
        assert_eq!(support, Err(Error::InvalidRange), "{label}: query");
        let mut probe = device.encoder(lane).unwrap();
        ray.set_pipeline(&mut probe, pipeline).unwrap();
        assert_eq!(
            ray.trace(&mut probe, pipeline, candidate, dims),
            support,
            "{label}: recording"
        );
    };

    let mut wrong_usage = table.clone();
    wrong_usage.raygen.buffer = buffer(device, alignment, BufferUsage::COPY_DST);
    reject("missing SHADER_TABLE usage", &wrong_usage, DIMS);

    let mut wrong_offset = table.clone();
    wrong_offset.miss.as_mut().unwrap().offset += record;
    reject("misaligned optional offset", &wrong_offset, DIMS);
    reject(
        "misaligned optional offset on empty grid",
        &wrong_offset,
        [0, 1, 1],
    );

    let mut wrong_stride = table.clone();
    let miss = wrong_stride.miss.as_mut().unwrap();
    miss.buffer = buffer(device, max_stride + record, BufferUsage::SHADER_TABLE);
    miss.offset = 0;
    miss.size = max_stride;
    miss.stride = max_stride;
    ray.trace_support(pipeline, &wrong_stride, DIMS).unwrap();
    let miss = wrong_stride.miss.as_mut().unwrap();
    miss.size = max_stride + record;
    miss.stride = miss.size;
    reject("aligned stride above native limit", &wrong_stride, DIMS);
    let miss = wrong_stride.miss.as_mut().unwrap();
    miss.size = record + 1;
    miss.stride = miss.size;
    reject("unaligned stride", &wrong_stride, DIMS);

    let mut out_of_bounds = table.clone();
    let hit = out_of_bounds.hit.as_mut().unwrap();
    hit.buffer = buffer(device, alignment, BufferUsage::SHADER_TABLE);
    hit.offset = alignment;
    reject("aligned offset at buffer end", &out_of_bounds, DIMS);

    let mut bad_raygen = table.clone();
    bad_raygen.raygen.size *= 2;
    reject("two raygen records", &bad_raygen, DIMS);
    bad_raygen.raygen.stride = 0;
    reject("zero raygen stride", &bad_raygen, DIMS);

    for section in 0..3 {
        let mut short = table.clone();
        let region = match section {
            0 => short.miss.as_mut().unwrap(),
            1 => short.hit.as_mut().unwrap(),
            _ => short.callable.insert(table.miss.as_ref().unwrap().clone()),
        };
        region.size = u64::from(props.identifier_size) - 1;
        reject("short optional identifier", &short, DIMS);
    }

    // Verify the ceiling through the query without scheduling a billion invocations.
    ray.trace_support(pipeline, table, [max_threads, 1, 1])
        .unwrap();
    reject(
        "one thread over the ceiling",
        table,
        [max_threads + 1, 1, 1],
    );
    reject(
        "grid product exceeds the ceiling",
        table,
        [max_threads, 2, 1],
    );
    reject("grid product overflows u64", table, [u32::MAX; 3]);

    let mut unbound = device.encoder(lane).unwrap();
    ray.trace_support(pipeline, table, [0, 1, 1]).unwrap();
    assert_eq!(
        ray.trace(&mut unbound, pipeline, table, [0, 1, 1]),
        Err(Error::InvalidState),
    );
    let mut wrong_pipeline = device.encoder(lane).unwrap();
    ray.set_pipeline(&mut wrong_pipeline, other_pipeline)
        .unwrap();
    assert_eq!(
        ray.trace(&mut wrong_pipeline, pipeline, table, [0, 1, 1]),
        Err(Error::InvalidState),
    );
    println!("trace descriptor refusals and empty-grid pipeline requirement matched");
}
