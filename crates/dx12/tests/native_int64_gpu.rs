//! DX12 Int64 arithmetic admission and readback through HLSL and DXIL.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

#[path = "support/mod.rs"]
mod support;
use support::block;

const HLSL: &[u8] = include_bytes!("assets/native_int64.hlsl");
const DXIL: &[u8] = include_bytes!("assets/native_int64.dxil");
const VALUES_SIZE: u64 = 96;
const REPORT_SIZE: u64 = 16;

fn descriptor(format: ShaderFormat, source: &[u8], declared: bool) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(source),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: declared
            .then(|| SHADER_FEATURE_INT64.into())
            .into_iter()
            .collect(),
    }
}

#[test]
fn int64_requirement_matches_device_and_profile_admission() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapters = instance.enumerate().unwrap();
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();

        let native = supports_int64(&device);
        println!(
            "{}: SM6.0 and OPTIONS1 Int64ShaderOps={native}",
            adapter.name
        );
        assert_eq!(
            device.capabilities().supports(DeviceFeature::ShaderInt64),
            native
        );
        let requested = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![DeviceFeature::ShaderInt64.name()],
        }));
        if native {
            assert!(requested.unwrap().capabilities().shader_int64);
            for desc in [
                descriptor(ShaderFormat::Hlsl(60), HLSL, true),
                descriptor(ShaderFormat::Dxil, DXIL, true),
                descriptor(ShaderFormat::Dxil, DXIL, false),
            ] {
                assert!(matches!(device.shader_route(&desc), ShaderRoute::Direct(_)));
                block(device.shader(desc)).unwrap();
            }
        } else {
            assert!(matches!(requested, Err(Error::Unsupported("shader-int64"))));
            for desc in [
                descriptor(ShaderFormat::Hlsl(60), HLSL, true),
                descriptor(ShaderFormat::Dxil, DXIL, true),
                descriptor(ShaderFormat::Dxil, DXIL, false),
            ] {
                assert_refused(&device, desc);
            }
            let stage = PipelineStage {
                module: block(device.shader(descriptor(ShaderFormat::Hlsl(60), HLSL, false)))
                    .unwrap(),
                entry: "main".into(),
                constants: vec![],
            };
            assert!(matches!(
                device.infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[]),
                Err(Error::Unsupported(_))
            ));
        }
        assert_refused(&device, descriptor(ShaderFormat::Hlsl(51), HLSL, true));
        assert_refused(&device, descriptor(ShaderFormat::Hlsl(70), HLSL, true));
        assert_refused(
            &device,
            descriptor(
                ShaderFormat::Wgsl,
                b"@compute @workgroup_size(1) fn main() {}",
                true,
            ),
        );
        for scalar in ["i64", "u64"] {
            let source =
                format!("@compute @workgroup_size(1) fn main() {{ var value: {scalar}; }}");
            assert!(matches!(
                block(device.shader(descriptor(ShaderFormat::Wgsl, source.as_bytes(), false))),
                Err(Error::ShaderCompilation(report)) if report.source == ShaderDiagnosticSource::Wgsl
            ));
        }
    }
}

fn assert_refused(device: &Device<Dx12>, desc: ShaderDesc) {
    assert!(matches!(
        device.shader_route(&desc),
        ShaderRoute::Unsupported
    ));
    assert!(matches!(
        block(device.shader(desc)),
        Err(Error::Unsupported(_))
    ));
}

fn supports_int64(device: &Device<Dx12>) -> bool {
    let domain = device.native_interop().unwrap();
    // SAFETY: The guard holds the COM pointer during both typed synchronous queries.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_0,
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        native
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                std::ptr::from_mut(&mut model).cast(),
                std::mem::size_of_val(&model) as u32,
            )
            .is_ok()
            && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_0.0
            && native
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS1,
                    std::ptr::from_mut(&mut options).cast(),
                    std::mem::size_of_val(&options) as u32,
                )
                .is_ok()
            && options.Int64ShaderOps.as_bool()
    }
}

#[test]
fn native_int64_shader_arithmetic_preserves_wide_bits() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_int64 {
        println!("SKIP: default adapter lacks native Int64 shader operations");
        return;
    }
    let compute = device.compute().unwrap();
    for (ordinal, (format, source, declared)) in [
        (ShaderFormat::Hlsl(60), HLSL, true),
        (ShaderFormat::Hlsl(60), HLSL, false),
        (ShaderFormat::Dxil, DXIL, true),
        (ShaderFormat::Dxil, DXIL, false),
    ]
    .into_iter()
    .enumerate()
    {
        let stage = PipelineStage {
            module: block(device.shader(descriptor(format, source, declared))).unwrap(),
            entry: "main".into(),
            constants: vec![],
        };
        let layout = device
            .infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[])
            .unwrap();
        let bindings = layout.bind_group_layout(0).unwrap().clone();
        let desc = ComputePipelineDesc {
            label: None,
            layout,
            compute: stage,
            cache: None,
            required_subgroup_size: None,
        };
        compute.pipeline_support(&desc).unwrap();
        let pipeline = block(compute.create_pipeline(desc)).unwrap();
        assert_gpu_values(&device, &bindings, &pipeline, ordinal as u64 + 1900);
        println!(
            "{format:?} (declared={declared}): native Int64 arithmetic, high words and untouched record match"
        );
    }
}

fn assert_gpu_values(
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
    let values = storage(VALUES_SIZE);
    let report = storage(REPORT_SIZE);
    let size = VALUES_SIZE + REPORT_SIZE;
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size,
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
                        range: 0..VALUES_SIZE,
                        view: StorageBufferView::Structured { stride: 32 },
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &report,
                        range: 0..REPORT_SIZE,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap();
    let input: [[u64; 4]; 3] = [
        [
            (-0x0040_0000_0123_i64) as u64,
            0x1234_5678,
            0xffff_ffff_ffff_ffef,
            0x0001_2345_6789,
        ],
        [
            0x0479_abcd_ef00,
            (-0x1234_5678_i64) as u64,
            0x1000_0001_fedc_ba98,
            0x1234_5678_90ab_cdef,
        ],
        [
            0x01ab_cdef_0234_5678,
            0xabab_abab_abab_abab,
            0x7890_1234_5678_9abc,
            0x1212_1212_1212_1212,
        ],
    ];
    let mut expected = input;
    expected[0][0] = 0xffff_fffe_0091_a2aa;
    expected[0][2] = 0x0000_0001_5cba_9887;
    expected[1][0] = 0x0000_0023_cccc_ccc4;
    expected[1][2] = 0x2234_567a_8788_8887;
    let input_bytes: Vec<_> = input
        .into_iter()
        .flatten()
        .flat_map(u64::to_le_bytes)
        .collect();

    let shader_rw = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let shader_write = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let barrier = |buffer, size, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&values, 0, &input_bytes).unwrap();
    encoder
        .transition_resources(&[
            barrier(
                &values,
                VALUES_SIZE,
                BufferUses {
                    stages: StageMask::COPY,
                    accesses: AccessMask::COPY_WRITE,
                },
                shader_rw,
            ),
            barrier(
                &report,
                REPORT_SIZE,
                BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                shader_write,
            ),
        ])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([2, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[
            barrier(&values, VALUES_SIZE, shader_rw, copy_read),
            barrier(&report, REPORT_SIZE, shader_write, copy_read),
        ])
        .unwrap();
    encoder
        .copy_buffer(&values, 0, &readback, 0, VALUES_SIZE)
        .unwrap();
    encoder
        .copy_buffer(&report, 0, &readback, VALUES_SIZE, REPORT_SIZE)
        .unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..size).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: The commands step runs on the graphics lane that recorded the work.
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
    let result = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = result else {
        panic!("Int64 submission rejected");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: The completion point covers the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    let (actual_values, actual_report) = bytes.split_at(VALUES_SIZE as usize);
    let expected_values: Vec<_> = expected
        .into_iter()
        .flatten()
        .flat_map(u64::to_le_bytes)
        .collect();
    let expected_report: Vec<_> = [1u32, 1, 0, 0x2234_567a]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert_eq!(actual_values, expected_values);
    assert_eq!(actual_report, expected_report);
}
