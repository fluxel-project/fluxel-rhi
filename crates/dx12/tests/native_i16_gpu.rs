//! Native 16-bit integer admission, reflection, and packed storage readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

#[path = "support/mod.rs"]
mod support;
use support::block;

const HLSL: &[u8] = include_bytes!("assets/native_i16.hlsl");
const DXIL: &[u8] = include_bytes!("assets/native_i16.dxil");
const SM60_DXIL: &[u8] = include_bytes!("assets/compute_indirect/consumer.dxil");
const WGSL: &[u8] = b"@compute @workgroup_size(1) fn main() {}";
const PACKED_SIZE: u64 = 24;
const RAW_SIZE: u64 = 24;

#[test]
fn shader_i16_matches_native_options_and_shader_admission() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapters = instance.enumerate().unwrap();
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();
        let native = native_16bit_support(&device);
        println!(
            "{}: SM6.2 plus OPTIONS4 native 16-bit support={native}",
            adapter.name
        );
        assert_eq!(
            device.capabilities().supports(DeviceFeature::ShaderI16),
            native
        );
        let requested = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![DeviceFeature::ShaderI16.name()],
        }));
        if native {
            assert!(requested.unwrap().capabilities().shader_i16);
            assert!(matches!(
                device.shader_route(&descriptor(ShaderFormat::Hlsl(62), HLSL, true)),
                ShaderRoute::Direct(_)
            ));
        } else {
            assert!(matches!(requested, Err(Error::Unsupported("shader-i16"))));
            assert_refused(&device, descriptor(ShaderFormat::Hlsl(62), HLSL, true));
            assert_refused(&device, descriptor(ShaderFormat::Dxil, DXIL, true));
            assert_refused(&device, descriptor(ShaderFormat::Dxil, DXIL, false));
        }
        assert_refused(&device, descriptor(ShaderFormat::Hlsl(61), HLSL, true));
        assert_refused(&device, descriptor(ShaderFormat::Dxil, SM60_DXIL, true));
        assert_refused(&device, descriptor(ShaderFormat::Wgsl, WGSL, true));
        for scalar in ["i16", "u16"] {
            let source =
                format!("@compute @workgroup_size(1) fn main() {{ var value: {scalar}; }}");
            assert!(matches!(
                block(device.shader(descriptor(ShaderFormat::Wgsl, source.as_bytes(), false))),
                Err(Error::ShaderCompilation(report)) if report.source == ShaderDiagnosticSource::Wgsl
            ));
        }
    }
}

fn native_16bit_support(device: &Device<Dx12>) -> bool {
    let domain = device.native_interop().unwrap();
    // SAFETY: The device guard retains the COM pointer during both typed synchronous queries.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let device = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_2,
        };
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                std::ptr::from_mut(&mut model).cast(),
                std::mem::size_of_val(&model) as u32,
            )
            .is_ok()
            && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_2.0
            && device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS4,
                    std::ptr::from_mut(&mut options).cast(),
                    std::mem::size_of_val(&options) as u32,
                )
                .is_ok()
            && options.Native16BitShaderOpsSupported.as_bool()
    }
}

fn descriptor(format: ShaderFormat, bytes: &[u8], requires_i16: bool) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: requires_i16
            .then(|| SHADER_FEATURE_I16.into())
            .into_iter()
            .collect(),
    }
}

fn assert_refused(device: &Device<Dx12>, desc: ShaderDesc) {
    assert!(
        matches!(device.shader_route(&desc), ShaderRoute::Unsupported),
        "{:?}",
        desc.format
    );
    assert!(matches!(
        block(device.shader(desc)),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn native_i16_hlsl_and_dxil_read_write_packed_storage() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_i16 {
        println!("SKIP: default adapter lacks native 16-bit shader operations");
        return;
    }

    let hlsl_without_feature =
        block(device.shader(descriptor(ShaderFormat::Hlsl(62), HLSL, false))).unwrap();
    let stage = PipelineStage {
        module: hlsl_without_feature,
        entry: "main".into(),
        constants: vec![],
    };
    assert!(matches!(
        device.infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[]),
        Err(Error::ShaderCompilation(report)) if report.source == ShaderDiagnosticSource::Hlsl
    ));

    for (ordinal, (format, bytes, requires_i16)) in [
        (ShaderFormat::Hlsl(62), HLSL, true),
        (ShaderFormat::Dxil, DXIL, true),
        (ShaderFormat::Dxil, DXIL, false),
    ]
    .into_iter()
    .enumerate()
    {
        let desc = descriptor(format, bytes, requires_i16);
        assert!(matches!(device.shader_route(&desc), ShaderRoute::Direct(_)));
        let stage = PipelineStage {
            module: block(device.shader(desc)).unwrap(),
            entry: "main".into(),
            constants: vec![],
        };
        let layout = device
            .infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[])
            .unwrap();
        let group_layout = layout.bind_group_layout(0).unwrap();
        assert_eq!(group_layout.entries().len(), 2);
        for (entry, binding) in group_layout.entries().iter().zip(0..2) {
            assert_eq!(entry.binding, binding);
            assert_eq!(entry.visibility, [ShaderStage::Compute]);
            assert_eq!(entry.count, BindingCount::One);
            assert!(matches!(
                entry.ty,
                BindingType::StorageBuffer {
                    access: StorageAccess::ReadWrite,
                    ..
                }
            ));
        }
        let compute = device.compute().unwrap();
        let desc = ComputePipelineDesc {
            label: None,
            layout: layout.clone(),
            compute: stage,
            required_subgroup_size: None,
            cache: None,
        };
        compute.pipeline_support(&desc).unwrap();
        let pipeline = block(compute.create_pipeline(desc)).unwrap();
        verify_readback(&device, group_layout, &pipeline, ordinal as u64);
        println!(
            "{format:?} (declared={requires_i16}): packed records and halfword sentinels match"
        );
    }
}

fn verify_readback(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    pipeline: &ComputePipeline<Dx12>,
    ordinal: u64,
) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let storage = |size| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage: BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let values = storage(PACKED_SIZE);
    let raw = storage(RAW_SIZE);
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: PACKED_SIZE + RAW_SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::StorageBufferView {
                        buffer: &values,
                        range: 0..PACKED_SIZE,
                        view: StorageBufferView::Structured { stride: 8 },
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &raw,
                        range: 0..RAW_SIZE,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap();

    let values_input = [
        (-30000i16) as u16,
        65534,
        (-1234i16) as u16,
        9,
        30001,
        13,
        (-2001i16) as u16,
        409,
        0x7777,
        0xabcd,
        0x1234,
        0x9876,
    ];
    let raw_input = [
        (-100i16) as u16,
        26,
        0xbeef,
        0x7777,
        0x1357,
        0xbaad,
        41,
        589,
        0xace1,
        0x7654,
        0x1234,
        0xfeed,
    ];
    let values_expected = [
        (-31234i16) as u16,
        7,
        (-1234i16) as u16,
        9,
        28000,
        422,
        (-2001i16) as u16,
        409,
        0x7777,
        0xabcd,
        0x1234,
        0x9876,
    ];
    let raw_expected = [
        (-100i16) as u16,
        26,
        0xbeef,
        (-15717i16) as u16,
        33,
        0xbaad,
        41,
        589,
        0xace1,
        14041,
        1011,
        0xfeed,
    ];
    let copy_write = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let shader_access = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let barriers = |from, to| {
        [(&values, PACKED_SIZE), (&raw, RAW_SIZE)].map(|(buffer, size)| {
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer,
                    range: 0..size,
                },
                usage: StateTransition { from, to },
                ownership: None,
            })
        })
    };

    let mut encoder = device.encoder(lane).unwrap();
    for (buffer, words) in [(&values, values_input), (&raw, raw_input)] {
        let bytes: Vec<_> = words.into_iter().flat_map(u16::to_le_bytes).collect();
        encoder.write_buffer(buffer, 0, &bytes).unwrap();
    }
    encoder
        .transition_resources(&barriers(copy_write, shader_access))
        .unwrap();
    let compute = device.compute().unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([2, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&barriers(shader_access, copy_read))
        .unwrap();
    encoder
        .copy_buffer(&values, 0, &output, 0, PACKED_SIZE)
        .unwrap();
    encoder
        .copy_buffer(&raw, 0, &output, PACKED_SIZE, RAW_SIZE)
        .unwrap();
    let ticket = encoder
        .readback_buffer(&output, 0..PACKED_SIZE + RAW_SIZE)
        .unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: The single commands step uses the graphics lane that recorded the work.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: The work is submitted once to its originating device.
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
        panic!("native i16 submission rejected");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: This completed submission covers the output ticket.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    let words: Vec<_> = bytes
        .chunks_exact(2)
        .map(|word| u16::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(&words[..values_expected.len()], &values_expected);
    assert_eq!(&words[values_expected.len()..], &raw_expected);
}
