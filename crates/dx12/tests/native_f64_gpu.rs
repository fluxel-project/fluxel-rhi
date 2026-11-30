//! Native DX12 double-precision admission and precision-sensitive raw buffer readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

#[path = "support/mod.rs"]
mod support;
use support::block;

const HLSL: &[u8] = include_bytes!("assets/native_f64.hlsl");
const DXIL: &[u8] = include_bytes!("assets/native_f64.dxil");
const DIVIDE_DXIL: &[u8] = include_bytes!("assets/native_f64_divide.dxil");
const SIZE: u64 = 96;

fn descriptor(format: ShaderFormat, source: &[u8], declare_f64: bool) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(source),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: declare_f64
            .then(|| SHADER_FEATURE_F64.into())
            .into_iter()
            .collect(),
    }
}

#[test]
fn double_precision_admission_matches_the_opened_device() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapters = instance.enumerate().unwrap();
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();
        let supported = native_f64_support(&device);
        assert_eq!(
            device.capabilities().supports(DeviceFeature::ShaderF64),
            supported
        );
        println!(
            "{}: SM6.0 and OPTIONS DoublePrecisionFloatShaderOps={supported}",
            adapter.name
        );
        let requested = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![DeviceFeature::ShaderF64.name()],
        }));
        let mut extended = descriptor(ShaderFormat::Dxil, DIVIDE_DXIL, false);
        extended.entries[0].name = "divide_exact".into();
        let native = [
            descriptor(ShaderFormat::Hlsl(60), HLSL, true),
            descriptor(ShaderFormat::Dxil, DXIL, true),
            descriptor(ShaderFormat::Dxil, DXIL, false),
            extended,
        ];
        if supported {
            assert!(requested.unwrap().capabilities().shader_f64);
            for desc in native {
                assert!(matches!(device.shader_route(&desc), ShaderRoute::Direct(_)));
                block(device.shader(desc)).unwrap();
            }
        } else {
            assert!(matches!(requested, Err(Error::Unsupported("shader-f64"))));
            for desc in native {
                assert_refused(&device, desc);
            }
            let source =
                block(device.shader(descriptor(ShaderFormat::Hlsl(60), HLSL, false))).unwrap();
            let stage = PipelineStage {
                module: source,
                entry: "main".into(),
                constants: vec![],
            };
            assert!(matches!(
                device.infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[]),
                Err(Error::Unsupported(_))
            ));
        }
        assert_refused(&device, descriptor(ShaderFormat::Hlsl(51), HLSL, true));
        let wgsl = b"@compute @workgroup_size(1) fn main() {}";
        assert_refused(&device, descriptor(ShaderFormat::Wgsl, wgsl, true));
        for source in [
            br#"@group(0) @binding(0) var<storage, read_write> wide: array<f64, 2>;
                @compute @workgroup_size(1) fn main() { wide[0] = wide[1]; }"#
                .as_slice(),
            br#"@group(0) @binding(0) var<storage, read_write> words: array<u32, 2>;
                @compute @workgroup_size(1) fn main() {
                    words[0] = u32(bitcast<f64>(vec2u(words[0], words[1])));
                }"#
            .as_slice(),
        ] {
            let result = block(device.shader(descriptor(ShaderFormat::Wgsl, source, false)));
            assert!(
                matches!(
                   &result,
                   Err(Error::ShaderCompilation(report)) if report.source == ShaderDiagnosticSource::Wgsl
                ),
                "WGSL F64 unexpectedly admitted: {:?}",
                result.err()
            );
        }
        let mut stage = descriptor(
            ShaderFormat::Wgsl,
            br#"@vertex fn main(@location(0) wide: f64) -> @builtin(position) vec4f {
                return vec4f(f32(wide));
            }"#,
            false,
        );
        stage.entries[0].stage = ShaderStage::Vertex;
        stage.entries[0].workgroup_size = None;
        assert!(matches!(
            block(device.shader(stage)),
            Err(Error::ShaderCompilation(_))
        ));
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

fn native_f64_support(device: &Device<Dx12>) -> bool {
    let domain = device.native_interop().unwrap();
    // SAFETY: The native guard retains the COM pointer and each query uses its matching data.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        let mut shader = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_0,
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        native
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                std::ptr::from_mut(&mut shader).cast(),
                std::mem::size_of_val(&shader) as u32,
            )
            .is_ok()
            && shader.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_0.0
            && native
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS,
                    std::ptr::from_mut(&mut options).cast(),
                    std::mem::size_of_val(&options) as u32,
                )
                .is_ok()
            && options.DoublePrecisionFloatShaderOps.as_bool()
    }
}

#[test]
fn native_f64_keeps_bits_that_single_precision_loses() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_f64 {
        println!("SKIP: default adapter lacks double-precision shader operations");
        return;
    }
    verify_workload(
        &device,
        "main",
        DXIL,
        [
            [0x3fc0_0000_0000_0000, 0x3fc0_0000_0040_0000],
            [0x3f30_0000_0000_0000, 0x3f30_0000_0040_0000],
        ],
        1964,
    );
    verify_workload(
        &device,
        "divide_exact",
        DIVIDE_DXIL,
        [
            [0x42a0_0000_0000_0000, u64::MAX],
            [0xc290_0000_0000_0000, u64::MAX],
        ],
        1968,
    );
}

fn verify_workload(
    device: &Device<Dx12>,
    entry: &str,
    dxil: &[u8],
    expected_outputs: [[u64; 2]; 2],
    ordinal_start: u64,
) {
    let compute = device.compute().unwrap();
    for (ordinal, (format, source, declare_f64)) in [
        (ShaderFormat::Hlsl(60), HLSL, true),
        (ShaderFormat::Hlsl(60), HLSL, false),
        (ShaderFormat::Dxil, dxil, true),
        (ShaderFormat::Dxil, dxil, false),
    ]
    .into_iter()
    .enumerate()
    {
        let mut shader_desc = descriptor(format, source, declare_f64);
        shader_desc.entries[0].name = entry.into();
        let stage = PipelineStage {
            module: block(device.shader(shader_desc)).unwrap(),
            entry: entry.into(),
            constants: vec![],
        };
        let layout = device
            .infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[])
            .unwrap();
        let group_layout = layout.bind_group_layout(0).unwrap().clone();
        let candidate = ComputePipelineDesc {
            label: None,
            layout,
            compute: stage,
            cache: None,
            required_subgroup_size: None,
        };
        compute.pipeline_support(&candidate).unwrap();
        let pipeline = block(compute.create_pipeline(candidate)).unwrap();
        verify_precision(
            device,
            &group_layout,
            &pipeline,
            expected_outputs,
            ordinal_start + ordinal as u64,
        );
        println!(
            "{entry} {format:?} (declared={declare_f64}): F64 output bits and guard record match"
        );
    }
}

fn verify_precision(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    pipeline: &ComputePipeline<Dx12>,
    expected_outputs: [[u64; 2]; 2],
    ordinal: u64,
) {
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let values = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: SIZE,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &values,
                    range: 0..SIZE,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let inputs = [
        (1_099_511_627_776.0_f64, 0.125_f64),
        (-1_073_741_824.0, 1.0 / 4096.0),
    ];
    let mut words = [
        [
            inputs[0].0.to_bits(),
            inputs[0].1.to_bits(),
            u64::MAX,
            u64::MAX,
        ],
        [
            inputs[1].0.to_bits(),
            inputs[1].1.to_bits(),
            u64::MAX,
            u64::MAX,
        ],
        [
            0xbaba_baba_baba_baba,
            0x1234_5678_8765_4321,
            0xaaaa_bbbb_cccc_dddd,
            0xbeef_1337_beef_1337,
        ],
    ];
    for (large, small) in inputs {
        assert_eq!((large as f32 + small as f32) - large as f32, 0.0);
    }
    let upload: Vec<_> = words
        .into_iter()
        .flatten()
        .flat_map(u64::to_le_bytes)
        .collect();
    let shader_rw = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let barrier = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &values,
                range: 0..SIZE,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };

    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&values, 0, &upload).unwrap();
    encoder
        .transition_resources(&[barrier(
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            shader_rw,
        )])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([2, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[barrier(
            shader_rw,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&values, 0, &output, 0, SIZE).unwrap();
    let ticket = encoder.readback_buffer(&output, 0..SIZE).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: This single commands step runs on the lane that recorded the work.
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
    // SAFETY: The command recording is submitted once to its source device.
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
        panic!("F64 submission rejected");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: The completion point covers this readback ticket.
    let actual = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    for (row, outputs) in words.iter_mut().zip(expected_outputs) {
        row[2..].copy_from_slice(&outputs);
    }
    let expected: Vec<_> = words
        .into_iter()
        .flatten()
        .flat_map(u64::to_le_bytes)
        .collect();
    assert_eq!(actual, expected);
}
