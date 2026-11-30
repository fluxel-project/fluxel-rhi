//! Native HLSL and DXIL layout inference for raw and structured storage views.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const HLSL: &str = include_str!("assets/inferred_native_layout/storage.hlsl");
const STRIPPED_DXIL: &[u8] = include_bytes!("assets/inferred_native_layout/raw_stripped.dxil");
const VIEW_OFFSET: u64 = 16;

#[derive(Clone, Copy, Debug)]
enum Domain {
    Raw,
    Structured,
}

impl Domain {
    fn define(self) -> &'static str {
        match self {
            Self::Raw => "#define DOMAIN_RAW 1\n",
            Self::Structured => "#define DOMAIN_STRUCTURED 1\n",
        }
    }

    fn dxil(self) -> &'static [u8] {
        match self {
            Self::Raw => include_bytes!("assets/inferred_native_layout/raw.dxil"),
            Self::Structured => include_bytes!("assets/inferred_native_layout/structured.dxil"),
        }
    }

    fn view(self) -> StorageBufferView {
        match self {
            Self::Raw => StorageBufferView::Raw,
            Self::Structured => StorageBufferView::Structured { stride: 16 },
        }
    }

    fn range(self) -> std::ops::Range<u64> {
        match self {
            Self::Raw => VIEW_OFFSET..VIEW_OFFSET + 16,
            Self::Structured => VIEW_OFFSET..VIEW_OFFSET + 32,
        }
    }

    fn result(self) -> u32 {
        match self {
            Self::Raw => 59,
            Self::Structured => 71,
        }
    }
}

#[test]
fn inferred_native_storage_layouts_execute_without_static_minimum_sizes() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    for domain in [Domain::Raw, Domain::Structured] {
        execute(
            &device,
            domain,
            shader_desc(domain, true),
            u64::from(matches!(domain, Domain::Structured)),
        )
        .unwrap();
        execute(
            &device,
            domain,
            shader_desc(domain, false),
            2 + u64::from(matches!(domain, Domain::Structured)),
        )
        .unwrap();
    }
}

#[test]
fn inferred_layout_executes_stripped_dxil_when_dxc_can_reflect_it() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let desc = ShaderDesc {
        bytes: Arc::from(STRIPPED_DXIL),
        ..shader_desc(Domain::Raw, false)
    };
    match execute(&device, Domain::Raw, desc, 4) {
        Ok(()) => {}
        Err(Error::Shader(reason)) if reason.contains("DXIL reflection unavailable") => {
            eprintln!("SKIP: installed DXC cannot reflect this stripped DXIL: {reason}");
        }
        Err(error) => panic!("stripped DXIL reflection failed: {error:?}"),
    }
}

#[test]
fn stripped_dxil_executes_with_explicit_layout_and_rejects_wrong_visibility() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let shader = block(device.shader(ShaderDesc {
        bytes: Arc::from(STRIPPED_DXIL),
        ..shader_desc(Domain::Raw, false)
    }))
    .unwrap();
    let stage = PipelineStage {
        module: shader,
        entry: "main".into(),
        constants: vec![],
    };
    if matches!(
        device.infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[]),
        Err(Error::Unsupported("DXC runtime unavailable"))
    ) {
        println!("confirmed DXC runtime unavailable in this process");
    }

    let make_layout = |input_stage| {
        let entry = |binding, stage, access| BindGroupLayoutEntry {
            binding,
            visibility: vec![stage],
            ty: BindingType::StorageBuffer {
                dynamic_offset: false,
                min_size: 16,
                access,
            },
            count: BindingCount::One,
            partially_bound: false,
            nonuniform_indexing: false,
        };
        let group = device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries: vec![
                    entry(0, input_stage, StorageAccess::Read),
                    entry(1, ShaderStage::Compute, StorageAccess::ReadWrite),
                ],
            })
            .unwrap();
        device
            .create_pipeline_layout_with_native_registers(
                &PipelineLayoutDesc {
                    label: None,
                    groups: &[&group],
                    push_constants: &[],
                },
                &[
                    NativeBindingRegister {
                        group: 0,
                        binding: 0,
                        register: 0,
                    },
                    NativeBindingRegister {
                        group: 0,
                        binding: 1,
                        register: 1,
                    },
                ],
            )
            .unwrap()
    };
    let rejected = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: make_layout(ShaderStage::Fragment),
                compute: stage.clone(),
                required_subgroup_size: None,
                cache: None,
            }),
    );
    assert!(matches!(
        rejected,
        Err(Error::Shader(message)) if message == "DX12 binding 0:0 is not visible to Compute"
    ));
    println!("explicit layout rejected the stripped DXIL input visibility");

    execute_pipeline(
        &device,
        Domain::Raw,
        ShaderFormat::Dxil,
        stage,
        make_layout(ShaderStage::Compute),
        5,
    )
    .unwrap();
}

fn execute(device: &Device<Dx12>, domain: Domain, desc: ShaderDesc, ordinal: u64) -> Result<()> {
    let format = desc.format;
    let shader = block(device.shader(desc))?;
    let stage = PipelineStage {
        module: shader,
        entry: "main".into(),
        constants: vec![],
    };
    let layout = device.infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[])?;
    let group_layout = layout.bind_group_layout(0).unwrap();
    assert_eq!(group_layout.entries().len(), 2);
    for (entry, access) in group_layout
        .entries()
        .iter()
        .zip([StorageAccess::Read, StorageAccess::ReadWrite])
    {
        assert_eq!(
            entry.binding,
            if access == StorageAccess::Read { 0 } else { 1 }
        );
        assert_eq!(entry.visibility, [ShaderStage::Compute]);
        assert_eq!(entry.count, BindingCount::One);
        assert!(matches!(
            entry.ty,
            BindingType::StorageBuffer {
                dynamic_offset: false,
                min_size: 0,
                access: actual,
            } if actual == access
        ));
    }
    assert!(layout.bind_group_layout(1).is_none());
    execute_pipeline(device, domain, format, stage, layout, ordinal)
}

fn execute_pipeline(
    device: &Device<Dx12>,
    domain: Domain,
    format: ShaderFormat,
    stage: PipelineStage<Dx12>,
    layout: PipelineLayout<Dx12>,
    ordinal: u64,
) -> Result<()> {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let group_layout = layout.bind_group_layout(0).unwrap();
    let buffer = |usage| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size: 64,
                usage,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let input = buffer(BufferUsage::STORAGE | BufferUsage::COPY_DST);
    let output = buffer(BufferUsage::STORAGE | BufferUsage::COPY_SRC);
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();

    for range in [VIEW_OFFSET..VIEW_OFFSET, invalid_range(domain)] {
        let invalid = BindGroupEntry {
            binding: 0,
            resource: BindingResource::StorageBufferView {
                buffer: &input,
                range,
                view: domain.view(),
            },
        };
        assert!(
            device
                .create_bind_group(&BindGroupDesc {
                    label: None,
                    layout: group_layout,
                    entries: &[invalid, storage_entry(1, &output, domain)],
                })
                .is_err()
        );
    }
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: group_layout,
            entries: &[
                storage_entry(0, &input, domain),
                storage_entry(1, &output, domain),
            ],
        })
        .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout,
                compute: stage,
                required_subgroup_size: None,
                cache: None,
            }),
    )
    .unwrap();

    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let read = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ,
    };
    let write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut encoder = device.encoder(lane).unwrap();
    let mut upload = [0u8; 64];
    upload[VIEW_OFFSET as usize..VIEW_OFFSET as usize + 4].copy_from_slice(&42u32.to_le_bytes());
    encoder.write_buffer(&input, 0, &upload).unwrap();
    encoder
        .transition_resources(&[barrier(&input, empty, read), barrier(&output, empty, write)])
        .unwrap();
    {
        let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
        pass.set_pipeline(&pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        pass.dispatch([1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[barrier(&output, write, copy)])
        .unwrap();
    encoder
        .copy_buffer(&output, VIEW_OFFSET, &readback, 0, 4)
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..4).unwrap();
    let point = submit(device, lane, encoder.finish().unwrap(), ordinal);
    block(device.wait_completion(&point)).unwrap();
    assert_eq!(
        unsafe { block(device.read_after(ticket, &point)).unwrap().bytes },
        domain.result().to_le_bytes()
    );
    println!(
        "{domain:?} {format:?} case {ordinal}: read back {}",
        domain.result()
    );
    Ok(())
}

fn shader_desc(domain: Domain, hlsl: bool) -> ShaderDesc {
    let (format, bytes) = if hlsl {
        (
            ShaderFormat::Hlsl(60),
            Arc::from(format!("{}{}", domain.define(), HLSL).into_bytes()),
        )
    } else {
        (ShaderFormat::Dxil, Arc::from(domain.dxil()))
    };
    ShaderDesc {
        label: None,
        format,
        bytes,
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }
}

fn invalid_range(domain: Domain) -> std::ops::Range<u64> {
    match domain {
        Domain::Raw => VIEW_OFFSET + 2..VIEW_OFFSET + 14,
        Domain::Structured => VIEW_OFFSET + 4..VIEW_OFFSET + 20,
    }
}

fn storage_entry<'a>(
    binding: u32,
    buffer: &'a Buffer<Dx12>,
    domain: Domain,
) -> BindGroupEntry<'a, Dx12> {
    BindGroupEntry {
        binding,
        resource: BindingResource::StorageBufferView {
            buffer,
            range: domain.range(),
            view: domain.view(),
        },
    }
}

fn barrier(
    buffer: &Buffer<Dx12>,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..64,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}

fn submit(
    device: &Device<Dx12>,
    lane: LaneId,
    work: RecordedWork<Dx12>,
    ordinal: u64,
) -> CompletionPoint<Dx12> {
    // SAFETY: the one command step uses the encoder's graphics lane once.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 271_000 + ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(mut receipt) => receipt.checkpoints.remove(0).point,
        SubmitOutcome::Rejected { error, .. }
        | SubmitOutcome::PartiallyAccepted { error, .. }
        | SubmitOutcome::Indeterminate { error, .. } => {
            panic!("native inferred-layout submission failed: {error:?}")
        }
    }
}
