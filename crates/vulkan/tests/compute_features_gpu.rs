//! Hardware evidence for compute indirect, dynamic storage offsets and cache.
#![cfg(feature = "hardware-tests")]
#[path = "support/mod.rs"]
mod support;
use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::VulkanInstance;
use std::sync::Arc;
use support::block;
#[test]
fn indirect_dynamic_storage_specialization_and_cache() {
    run(false, 0, false);
    run(true, 0, false);
    run(true, 1, false);
    run(true, 2, false);
}

#[test]
fn compute_pass_timestamps_bracket_dispatch_and_resolve() {
    run(true, 0, true);
}

fn run(wgsl: bool, array: u8, measure_timestamps: bool) {
    let d = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    if measure_timestamps && !d.capabilities().timestamp_compute_pass {
        eprintln!("SKIP: compute-pass timestamps unavailable");
        return;
    }
    if (array == 1 && !d.capabilities().binding_arrays)
        || (array == 2 && !d.capabilities().runtime_sized_binding_arrays)
    {
        eprintln!("descriptor array capability unavailable; skipping case {array}");
        return;
    }
    let timing = measure_timestamps.then(|| d.queries(QueryKind::Timestamp).unwrap());
    let lanes = d.lanes();
    let graphics = lanes
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let lane = timing
        .as_ref()
        .and_then(|queries| {
            lanes
                .iter()
                .find(|lane| {
                    lane.class == LaneClass::Compute && queries.timestamp_clock(lane.id).is_some()
                })
                .map(|lane| lane.id)
        })
        .unwrap_or(graphics);
    let timestamp_output = timing.as_ref().map(|queries| {
        let set = queries
            .create(&QueryDesc {
                kind: QueryKind::Timestamp,
                count: 2,
            })
            .unwrap();
        let buffer = d
            .create_buffer(&BufferDesc {
                label: None,
                size: 16,
                usage: BufferUsage::QUERY_RESOLVE | BufferUsage::MAP_READ,
                memory: MemoryClass::Readback,
            })
            .unwrap();
        (queries, set, buffer)
    });
    let out = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 512,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let args = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 12,
            usage: BufferUsage::INDIRECT | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size: 12,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let layout = d
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: true,
                    min_size: 12,
                    access: StorageAccess::ReadWrite,
                },
                count: match array {
                    1 => BindingCount::Fixed(2),
                    2 => BindingCount::RuntimeSized { max_count: 4 },
                    _ => BindingCount::One,
                },
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let resource = BindingResource::StorageBufferView {
        buffer: &out,
        range: 0..12,
        view: StorageBufferView::Raw,
    };
    let resource = if array != 0 {
        BindingResource::Array(vec![
            Some(BindingResource::StorageBufferView {
                buffer: &out,
                range: 0..12,
                view: StorageBufferView::Raw,
            }),
            Some(resource),
        ])
    } else {
        resource
    };
    let group = d
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource,
            }],
        })
        .unwrap();
    let pl = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[
                PushConstantRange {
                    stages: vec![ShaderStage::Vertex],
                    range: 0..4,
                },
                PushConstantRange {
                    stages: vec![ShaderStage::Compute],
                    range: 0..4,
                },
            ],
        })
        .unwrap();
    let shader = block(d.shader(ShaderDesc {
        label: None,
        format: if wgsl { ShaderFormat::Wgsl } else { ShaderFormat::SpirV },
        bytes: if wgsl {
            Arc::from(b"override value: u32 = 10u; struct Push { addend: u32, } var<push_constant> pc: Push; @group(0) @binding(0) var<storage, read_write> output_data: array<u32>; @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { output_data[id.x] = value + pc.addend + id.x; }".as_slice())
        } else { Arc::from(include_bytes!("assets/compute_features/compute.spv").as_slice()) },
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let cache = d.create_pipeline_cache(None).unwrap();
    let compute = d.compute().unwrap();
    let pipeline_desc = |cache| ComputePipelineDesc {
        label: None,
        layout: pl.clone(),
        compute: PipelineStage {
            module: shader.clone(),
            entry: "main".into(),
            constants: vec![("value".into(), SpecializationValue::U32(42))],
        },
        cache: Some(cache),
        required_subgroup_size: None,
    };
    let mut missing = pipeline_desc(cache.clone());
    missing.compute.entry = "missing".into();
    let error = compute.pipeline_support(&missing).unwrap_err();
    assert!(matches!(error, Error::Shader(_)));
    assert!(matches!(block(compute.create_pipeline(missing)), Err(actual) if actual == error));
    let invalid_size = ComputePipelineDesc {
        required_subgroup_size: Some(3),
        ..pipeline_desc(cache.clone())
    };
    let error = compute.pipeline_support(&invalid_size).unwrap_err();
    assert!(matches!(block(compute.create_pipeline(invalid_size)), Err(actual) if actual == error));
    let create = |cache| {
        let desc = pipeline_desc(cache);
        compute.pipeline_support(&desc).unwrap();
        block(compute.create_pipeline(desc)).unwrap()
    };
    let _first = create(cache.clone());
    let serialized = d.serialize_pipeline_cache(&cache).unwrap();
    let reopened = d.create_pipeline_cache(Some(&serialized)).unwrap();
    let pipeline = create(reopened);
    assert!(d.create_pipeline_cache(Some(&[0; 32])).is_err());
    let mut e = d.encoder(lane).unwrap();
    e.write_buffer(&args, 0, &[3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0])
        .unwrap();
    let barrier = |buffer, range, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice { buffer, range },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let copy_write = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let indirect_read = BufferUses {
        stages: StageMask::INDIRECT,
        accesses: AccessMask::INDIRECT_READ,
    };
    let compute_write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    e.transition_resources(&[barrier(&args, 0..12, copy_write, indirect_read)])
        .unwrap();
    {
        let mut pass = d.compute().unwrap().begin(&mut e).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[256]).unwrap();
        pass.push_constants(0, &5u32.to_le_bytes()).unwrap();
        if let Some((queries, set, _)) = &timestamp_output {
            assert_eq!(
                queries.compute_timestamp(&mut pass, set, 2),
                Err(Error::InvalidRange)
            );
            queries.compute_timestamp(&mut pass, set, 0).unwrap();
            // The same slot may be reset and written again before the dispatch.
            queries.compute_timestamp(&mut pass, set, 0).unwrap();
        }
        pass.dispatch_indirect(&args, 0).unwrap();
        if let Some((queries, set, _)) = &timestamp_output {
            queries.compute_timestamp(&mut pass, set, 1).unwrap();
        }
        pass.finish().unwrap();
    }
    e.transition_resources(&[barrier(&out, 0..512, compute_write, copy_read)])
        .unwrap();
    e.copy_buffer(&out, 256, &dst, 0, 12).unwrap();
    let ticket = e.readback_buffer(&dst, 0..12).unwrap();
    let timestamp_readback = timestamp_output.as_ref().map(|(queries, set, buffer)| {
        queries.resolve(&mut e, set, 0..2, buffer, 0).unwrap();
        (*queries, e.readback_buffer(buffer, 0..16).unwrap())
    });
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: d.id(),
                ordinal: 759123,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    let result = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![e.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let point = match result {
        SubmitOutcome::Accepted(r) => r.checkpoints[0].point.clone(),
        _ => panic!("submission rejected"),
    };
    block(d.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(bytes, [47, 0, 0, 0, 48, 0, 0, 0, 49, 0, 0, 0]);
    if let Some((queries, ticket)) = timestamp_readback {
        // SAFETY: the accepted checkpoint covers both readback tickets.
        let bytes = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
        let before = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
        let after = u64::from_ne_bytes(bytes[8..].try_into().unwrap());
        let elapsed = queries.elapsed_timestamp_ns(lane, before, after).unwrap();
        assert!(elapsed > 0.0);
        eprintln!(
            "Vulkan compute pass timestamp lane {} elapsed {elapsed} ns",
            lane.ordinal
        );
    }
}
