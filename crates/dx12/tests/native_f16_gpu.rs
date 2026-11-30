//! DX12 F16 shader admission, workgroup exchange, specialization, and storage readback.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const HLSL: &[u8] = include_bytes!("assets/native_f16.hlsl");
const DXIL: &[u8] = include_bytes!("assets/native_f16.dxil");
const SIZE: u64 = 20;
const WGSL: &[u8] = br#"
enable f16;

override BIAS: f16 = 0.00048828125h;
struct Pair { low: f16, high: f16 }
@group(0) @binding(0) var<storage, read_write> values: array<Pair, 5>;
var<workgroup> staged: array<vec2h, 2>;

@compute @workgroup_size(2)
fn main(@builtin(local_invocation_index) lane: u32) {
    let pair = values[lane];
    staged[lane] = vec2h(pair.low + BIAS, pair.high * 0.5h);
    workgroupBarrier();
    let peer = 1u - lane;
    let other = staged[peer];
    values[2u + lane] = Pair(other.x - values[peer].low, other.y);
}
"#;

fn descriptor(format: ShaderFormat, source: &[u8], declared: bool) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(source),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([2, 1, 1]),
        }],
        required_features: declared
            .then(|| SHADER_FEATURE_F16.into())
            .into_iter()
            .collect(),
    }
}

#[test]
fn shader_f16_requests_and_artifact_admission_share_native_16bit_support() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapters = instance.enumerate().unwrap();
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();
        let supported = device.capabilities().supports(DeviceFeature::ShaderF16);
        assert_eq!(
            supported,
            device.capabilities().supports(DeviceFeature::ShaderI16)
        );
        println!("{}: native F16 support={supported}", adapter.name);
        let requested = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![DeviceFeature::ShaderF16.name()],
        }));
        if supported {
            assert!(requested.unwrap().capabilities().shader_f16);
            for desc in [
                descriptor(ShaderFormat::Wgsl, WGSL, true),
                descriptor(ShaderFormat::Hlsl(62), HLSL, true),
                descriptor(ShaderFormat::Dxil, DXIL, true),
                descriptor(ShaderFormat::Dxil, DXIL, false),
            ] {
                block(device.shader(desc)).unwrap();
            }
            assert!(matches!(
                block(device.shader(descriptor(ShaderFormat::Wgsl, WGSL, false))),
                Err(Error::ShaderCompilation(report)) if report.source == ShaderDiagnosticSource::Wgsl
            ));
        } else {
            assert!(matches!(requested, Err(Error::Unsupported("shader-f16"))));
            for desc in [
                descriptor(ShaderFormat::Wgsl, WGSL, true),
                descriptor(ShaderFormat::Hlsl(62), HLSL, true),
                descriptor(ShaderFormat::Dxil, DXIL, true),
                descriptor(ShaderFormat::Dxil, DXIL, false),
            ] {
                assert_refused(&device, desc);
            }
        }
        assert_refused(&device, descriptor(ShaderFormat::Hlsl(61), HLSL, true));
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

#[test]
fn native_half_workgroup_rounding_and_finite_overrides_read_back_exactly() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_f16 {
        println!("SKIP: default DX12 adapter lacks native F16");
        return;
    }

    let bindings = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: SIZE,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&bindings],
            push_constants: &[],
        })
        .unwrap();
    let compute = device.compute().unwrap();
    let pipeline_desc = |module, constants| ComputePipelineDesc {
        label: None,
        layout: layout.clone(),
        compute: PipelineStage {
            module,
            entry: "main".into(),
            constants,
        },
        cache: None,
        required_subgroup_size: None,
    };
    let wgsl = block(device.shader(descriptor(ShaderFormat::Wgsl, WGSL, true))).unwrap();
    for (value, expected) in [
        (
            SpecializationValue::F32(0.5),
            Error::Shader("override BIAS type mismatch".into()),
        ),
        (
            SpecializationValue::F16Bits(0x7c00),
            Error::Unsupported("DX12 WGSL non-finite f16 specialization"),
        ),
    ] {
        assert_eq!(
            block(
                compute.create_pipeline(pipeline_desc(wgsl.clone(), vec![("BIAS".into(), value)]))
            )
            .err(),
            Some(expected)
        );
    }
    let positive = [
        (
            ShaderFormat::Wgsl,
            WGSL,
            true,
            Some(SpecializationValue::F16Bits(0x1000)),
            [0x1000, 0],
        ),
        (
            ShaderFormat::Wgsl,
            WGSL,
            true,
            Some(SpecializationValue::F16Bits(0x1400)),
            [0x1400, 0x1400],
        ),
        (
            ShaderFormat::Hlsl(62),
            HLSL,
            true,
            Some(SpecializationValue::F16Bits(0x1000)),
            [0x1000, 0],
        ),
        (ShaderFormat::Dxil, DXIL, true, None, [0x1000, 0]),
        (ShaderFormat::Dxil, DXIL, false, None, [0x1000, 0]),
    ];
    for (ordinal, (format, source, declared, bias, residual)) in positive.into_iter().enumerate() {
        let module = block(device.shader(descriptor(format, source, declared))).unwrap();
        let constants = bias
            .into_iter()
            .map(|value| ("BIAS".into(), value))
            .collect();
        let candidate = pipeline_desc(module, constants);
        compute.pipeline_support(&candidate).unwrap();
        let pipeline = block(compute.create_pipeline(candidate)).unwrap();
        assert_readback(
            &device,
            &bindings,
            &pipeline,
            ordinal as u64 + 2060,
            residual,
        );
        println!(
            "{format:?} declared={declared} bias={bias:?}: exact half residuals {residual:04x?} and untouched record match"
        );
    }
}

fn assert_readback(
    device: &Device<Dx12>,
    layout: &BindGroupLayout<Dx12>,
    pipeline: &ComputePipeline<Dx12>,
    ordinal: u64,
    residual: [u16; 2],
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

    // The positive tie rounds back to 1.0. The negative-side spacing lets
    // -1.0 + 2^-11 survive as the next representable half toward zero.
    let input = [
        0x3c00u16, 0x4300, 0xbc00, 0xc600, 0xffff, 0xaadd, 0xdead, 0xabcd, 0x60a5, 0x6bee,
    ];
    let expected = [
        0x3c00u16,
        0x4300,
        0xbc00,
        0xc600,
        residual[0],
        0xc200,
        residual[1],
        0x3f00,
        0x60a5,
        0x6bee,
    ];
    let bytes: Vec<_> = input.into_iter().flat_map(u16::to_le_bytes).collect();
    let shader_access = BufferUses {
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
    encoder.write_buffer(&values, 0, &bytes).unwrap();
    encoder
        .transition_resources(&[barrier(
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            shader_access,
        )])
        .unwrap();
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[barrier(
            shader_access,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&values, 0, &output, 0, SIZE).unwrap();
    let ticket = encoder.readback_buffer(&output, 0..SIZE).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: This step runs on the graphics lane that recorded the work.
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
    // SAFETY: Work is submitted once to its source device.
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
        panic!("F16 workgroup submission rejected");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: This completion point covers the readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    let actual: Vec<_> = bytes
        .chunks_exact(2)
        .map(|word| u16::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(actual, expected);
}
