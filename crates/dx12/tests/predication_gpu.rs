//! GPU predicate polarity, snapshot lifetime, and graphics/compute execution.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

#[path = "predication_gpu/admission.rs"]
mod admission;
#[path = "predication_gpu/bundle.rs"]
mod bundle;
#[path = "predication_gpu/query.rs"]
mod query;
#[path = "predication_gpu/raster.rs"]
mod raster;

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    ordinal: u64,
    work: RecordedWork<Dx12>,
) -> CompletionPoint<Dx12> {
    let id = PlanId {
        device: device.id(),
        ordinal,
    };
    // SAFETY: this plan describes one command step on the recording lane.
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
    // SAFETY: the work belongs to this device and is consumed once on its lane.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    match outcome {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("predicate workload submission failed"),
    }
}

#[test]
fn predication_captures_64_bit_values_and_survives_resource_drop() {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(domain) = d.predication() else {
        eprintln!("SKIP: native predication unsupported");
        return;
    };
    for lane in d
        .lanes()
        .iter()
        .filter(|l| matches!(l.class, LaneClass::Graphics | LaneClass::Compute))
    {
        let make = |size, usage| {
            d.create_buffer(&BufferDesc {
                label: None,
                size,
                memory: MemoryClass::Device,
                usage,
            })
            .unwrap()
        };
        let predicate = make(16, BufferUsage::INDIRECT | BufferUsage::COPY_DST);
        let data = make(16, BufferUsage::COPY_SRC | BufferUsage::COPY_DST);
        let out = make(48, BufferUsage::COPY_SRC | BufferUsage::COPY_DST);
        let mut e = d.encoder(lane.id).unwrap();
        let data_bytes = [0u64, 123].map(u64::to_le_bytes).concat();
        let pred_bytes = [0u64, 1u64 << 40].map(u64::to_le_bytes).concat();
        e.write_buffer(&predicate, 0, &pred_bytes).unwrap();
        e.write_buffer(&data, 0, &data_bytes).unwrap();
        e.write_buffer(&out, 0, &[0u8; 48]).unwrap();
        let usage = |stages, accesses| BufferUses { stages, accesses };
        let empty = usage(StageMask::EMPTY, AccessMask::EMPTY);
        let read = usage(StageMask::COPY, AccessMask::COPY_READ);
        let write = usage(StageMask::COPY, AccessMask::COPY_WRITE);
        let indirect = usage(StageMask::INDIRECT, AccessMask::INDIRECT_READ);
        let transition = |e: &mut CommandEncoder<_>, buffer, size, from, to| {
            e.transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer,
                    range: 0..size,
                },
                usage: StateTransition { from, to },
                ownership: None,
            })])
            .unwrap()
        };
        transition(&mut e, &predicate, 16, empty, indirect);
        transition(&mut e, &data, 16, empty, read);
        transition(&mut e, &out, 48, empty, write);
        let condition = |offset, op| {
            Some(Predicate {
                buffer: &predicate,
                offset,
                op,
            })
        };
        assert!(matches!(
            domain.set(&mut e, condition(4, PredicateOp::SkipIfZero)),
            Err(Error::InvalidRange)
        ));
        assert!(matches!(
            domain.set(&mut e, condition(16, PredicateOp::SkipIfZero)),
            Err(Error::InvalidRange)
        ));
        assert!(matches!(
            domain.set(
                &mut e,
                Some(Predicate {
                    buffer: &data,
                    offset: 0,
                    op: PredicateOp::SkipIfZero
                })
            ),
            Err(Error::Unsupported("DX12 predicate buffer usage or heap"))
        ));
        domain
            .set(&mut e, condition(0, PredicateOp::SkipIfZero))
            .unwrap();
        e.copy_buffer(&data, 8, &out, 0, 8).unwrap();
        domain
            .set(&mut e, condition(0, PredicateOp::SkipIfNonZero))
            .unwrap();
        e.copy_buffer(&data, 8, &out, 8, 8).unwrap();
        domain
            .set(&mut e, condition(8, PredicateOp::SkipIfNonZero))
            .unwrap();
        e.copy_buffer(&data, 8, &out, 16, 8).unwrap();
        domain
            .set(&mut e, condition(8, PredicateOp::SkipIfZero))
            .unwrap();
        transition(&mut e, &predicate, 16, indirect, write);
        e.copy_buffer(&data, 0, &predicate, 8, 8).unwrap();
        transition(&mut e, &predicate, 16, write, indirect);
        e.copy_buffer(&data, 8, &out, 24, 8).unwrap();
        domain
            .set(&mut e, condition(8, PredicateOp::SkipIfZero))
            .unwrap();
        e.copy_buffer(&data, 8, &out, 32, 8).unwrap();
        domain.set(&mut e, None).unwrap();
        e.copy_buffer(&data, 8, &out, 40, 8).unwrap();
        transition(&mut e, &out, 48, write, read);
        drop(predicate);
        let ticket = e.readback_buffer(&out, 0..48).unwrap();
        let point = submit(
            &d,
            lane.id,
            84_000 + u64::from(lane.id.ordinal),
            e.finish().unwrap(),
        );
        block(d.wait_completion(&point)).unwrap();
        let read = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
        let result = read
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(result, [0, 123, 0, 123, 0, 123]);
    }
}

#[test]
fn shared_predicate_and_indirect_argument_buffer_skips_selected_dispatches() {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(lane) = d
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Compute)
        .map(|l| l.id)
    else {
        eprintln!("SKIP: no DX12 compute lane");
        return;
    };
    let Some(domain) = d.predication() else {
        eprintln!("SKIP: native predication unsupported");
        return;
    };
    let make = |size, usage| {
        d.create_buffer(&BufferDesc {
            label: None,
            size,
            memory: MemoryClass::Device,
            usage,
        })
        .unwrap()
    };
    let arguments = make(40, BufferUsage::COPY_DST | BufferUsage::INDIRECT);
    let output = make(
        4,
        BufferUsage::COPY_SRC | BufferUsage::COPY_DST | BufferUsage::STORAGE,
    );
    let layout = d
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 4,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let group = d
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &output,
                    range: 0..4,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let shader = block(d.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(60),
        bytes: Arc::from(
            &b"RWByteAddressBuffer output : register(u0);
        [numthreads(1,1,1)] void main() { uint old; output.InterlockedAdd(0,1,old); }"[..],
        ),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    let compute = d.compute().unwrap();
    let pipeline = block(
        compute.create_pipeline(ComputePipelineDesc {
            label: None,
            layout: d
                .create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[&layout],
                    push_constants: &[],
                })
                .unwrap(),
            compute: PipelineStage {
                module: shader,
                entry: "main".into(),
                constants: vec![],
            },
            required_subgroup_size: None,
            cache: None,
        }),
    )
    .unwrap();
    let mut e = d.encoder(lane).unwrap();
    let mut words = [0u64, 1].map(u64::to_le_bytes).concat();
    words.extend([7u32, 1, 1, 3, 1, 1].into_iter().flat_map(u32::to_le_bytes));
    e.write_buffer(&arguments, 0, &words).unwrap();
    e.write_buffer(&output, 0, &[0u8; 4]).unwrap();
    let usage = |stages, accesses| BufferUses { stages, accesses };
    let empty = usage(StageMask::EMPTY, AccessMask::EMPTY);
    let storage = usage(
        StageMask::COMPUTE,
        AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    );
    let transition = |e: &mut CommandEncoder<_>, buffer: &Buffer<_>, size, from, to| {
        e.transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })])
        .unwrap()
    };
    transition(
        &mut e,
        &arguments,
        40,
        empty,
        usage(StageMask::INDIRECT, AccessMask::INDIRECT_READ),
    );
    transition(&mut e, &output, 4, empty, storage);
    let mut pass = compute.begin(&mut e).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    for (offset, args_offset) in [(0, 16), (8, 28)] {
        domain
            .set_compute(
                &mut pass,
                Some(Predicate {
                    buffer: &arguments,
                    offset,
                    op: PredicateOp::SkipIfZero,
                }),
            )
            .unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.dispatch_indirect(&arguments, args_offset).unwrap();
    }
    domain.set_compute(&mut pass, None).unwrap();
    pass.finish().unwrap();
    transition(
        &mut e,
        &output,
        4,
        storage,
        usage(StageMask::COPY, AccessMask::COPY_READ),
    );
    let ticket = e.readback_buffer(&output, 0..4).unwrap();
    let point = submit(&d, lane, 84_010, e.finish().unwrap());
    block(d.wait_completion(&point)).unwrap();
    let bytes = unsafe { block(d.read_after(ticket, &point)).unwrap().bytes };
    let result = u32::from_le_bytes(bytes.try_into().unwrap());
    assert_eq!(result, 4);
    println!("shared predicate and argument buffer: zero skips 1+7 groups, nonzero runs 1+3");
}
