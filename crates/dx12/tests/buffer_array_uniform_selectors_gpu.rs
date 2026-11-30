//! Real GPU selection of fixed uniform and storage buffer descriptor arrays.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const OUTPUT_SIZE: u64 = 256;

#[test]
fn fixed_buffer_arrays_use_constant_and_workgroup_uniform_selectors() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().binding_arrays {
        eprintln!("SKIP: binding arrays unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let allocate = |size, usage, memory| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage,
                memory,
            })
            .unwrap()
    };
    let parameters = std::array::from_fn::<_, 2, _>(|_| {
        allocate(
            256,
            BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            MemoryClass::Device,
        )
    });
    let inputs = std::array::from_fn::<_, 2, _>(|_| {
        allocate(
            32,
            BufferUsage::STORAGE | BufferUsage::COPY_DST,
            MemoryClass::Device,
        )
    });
    let output = allocate(
        OUTPUT_SIZE,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        MemoryClass::Device,
    );
    let readback = allocate(
        OUTPUT_SIZE,
        BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        MemoryClass::Readback,
    );

    let entry = |binding, ty, count| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty,
        count,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let storage = |min_size, access| BindingType::StorageBuffer {
        dynamic_offset: false,
        min_size,
        access,
    };
    let fixed = BindingCount::Fixed(2);
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                entry(
                    0,
                    BindingType::UniformBuffer {
                        dynamic_offset: false,
                        min_size: 32,
                    },
                    fixed,
                ),
                entry(2, storage(32, StorageAccess::Read), fixed),
                entry(
                    4,
                    storage(OUTPUT_SIZE, StorageAccess::ReadWrite),
                    BindingCount::One,
                ),
                entry(
                    5,
                    BindingType::UniformBuffer {
                        dynamic_offset: false,
                        min_size: 16,
                    },
                    BindingCount::One,
                ),
            ],
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Array(
                        parameters
                            .iter()
                            .map(|buffer| {
                                Some(BindingResource::Buffer {
                                    buffer,
                                    range: 0..256,
                                })
                            })
                            .collect(),
                    ),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Array(
                        inputs.iter().map(|buffer| Some(raw(buffer, 32))).collect(),
                    ),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: raw(&output, OUTPUT_SIZE),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::Buffer {
                        buffer: &parameters[0],
                        range: 0..256,
                    },
                },
            ],
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(include_bytes!("assets/buffer_array_uniform_selectors.wgsl").as_slice()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([4, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let compute = device.compute().unwrap();
    let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pipeline_layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    }))
    .unwrap();

    let mut encoder = device.encoder(lane).unwrap();
    let uses = |stages, accesses| BufferUses { stages, accesses };
    let copy_write = uses(StageMask::COPY, AccessMask::COPY_WRITE);
    for (buffers, values, size, access) in [
        (&parameters, [11u32, 22], 256, AccessMask::UNIFORM_READ),
        (&inputs, [101u32, 202], 32, AccessMask::SHADER_READ),
    ] {
        for (buffer, value) in buffers.iter().zip(values) {
            let mut payload = [0xa5u8; 32];
            payload[0..4].copy_from_slice(&1u32.to_le_bytes());
            payload[16..20].copy_from_slice(&value.to_le_bytes());
            encoder.write_buffer(buffer, 0, &payload).unwrap();
            encoder
                .transition_resources(&[transition(
                    buffer,
                    size,
                    copy_write,
                    uses(StageMask::COMPUTE, access),
                )])
                .unwrap();
        }
    }
    let shader_write = uses(StageMask::COMPUTE, AccessMask::SHADER_WRITE);
    encoder
        .transition_resources(&[transition(
            &output,
            OUTPUT_SIZE,
            uses(StageMask::EMPTY, AccessMask::EMPTY),
            shader_write,
        )])
        .unwrap();
    {
        let mut pass = compute.begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([2, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[transition(
            &output,
            OUTPUT_SIZE,
            shader_write,
            uses(StageMask::COPY, AccessMask::COPY_READ),
        )])
        .unwrap();
    encoder
        .copy_buffer(&output, 0, &readback, 0, OUTPUT_SIZE)
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..OUTPUT_SIZE).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: the only step runs on the lane that recorded the dispatch and copies.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 1,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the packet supplies the recorded work for the plan's only step.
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
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("buffer array submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: the checkpoint covers the step containing the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    assert_eq!(bytes.len() as u64, OUTPUT_SIZE);
    for (i, actual) in bytes.chunks_exact(32).enumerate() {
        let expected = if i < 4 {
            [11u32, 101, 11, 101, 22, 202, 0, 0]
        } else {
            [11, 101, 22, 202, 22, 202, 0, 0]
        };
        let actual: [u32; 8] = std::array::from_fn(|j| {
            u32::from_le_bytes(actual[j * 4..j * 4 + 4].try_into().unwrap())
        });
        assert_eq!(
            actual,
            expected,
            "workgroup {}, invocation {}",
            i / 4,
            i % 4
        );
    }
    println!("constant and workgroup-uniform buffer array readback passed");
}

fn raw(buffer: &Buffer<Dx12>, size: u64) -> BindingResource<'_, Dx12> {
    BindingResource::StorageBufferView {
        buffer,
        range: 0..size,
        view: StorageBufferView::Raw,
    }
}

fn transition(
    buffer: &Buffer<Dx12>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..size,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}
