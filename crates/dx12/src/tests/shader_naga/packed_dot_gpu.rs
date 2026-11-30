//! Compare DX12's WGSL packed-dot native and software artifacts on the same GPU.

use super::{WgslTarget, compile_variant_impl, dxil_container};
use crate::{Dx12, Dx12Instance};
use fluxel_rhi_core::api::*;
use std::{future::Future, sync::Arc};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

const SOURCE: &[u8] = br#"
requires packed_4x8_integer_dot_product;

@group(0) @binding(0) var<storage, read_write> data: array<vec4u>;

@compute @workgroup_size(1) fn packed_dot(@builtin(global_invocation_id) id: vec3u) {
    let row = data[id.x];
    let signed_result = dot4I8Packed(row.x, row.y);
    let unsigned_result = dot4U8Packed(row.x, row.y);
    data[id.x] = vec4u(row.x, row.y, bitcast<u32>(signed_result), unsigned_result);
}
"#;

const INPUT: [[u32; 4]; 6] = [
    [0x8080_8080, 0x7f7f_7f7f, u32::MAX, u32::MAX],
    [u32::MAX, u32::MAX, u32::MAX, u32::MAX],
    [0x8080_8080, 0x8080_8080, u32::MAX, u32::MAX],
    [0xff7f_8005, 0xfe01_7f03, u32::MAX, u32::MAX],
    [0, u32::MAX, u32::MAX, u32::MAX],
    [0xcafe_0001, 0xd15c_a11e, 0x55aa_aa55, 0x0123_4567],
];
const COUNT: usize = INPUT.len() - 1;
const SIZE: u64 = std::mem::size_of_val(&INPUT) as u64;

#[test]
fn packed_dot_compiler_profiles_produce_equal_gpu_results() {
    let source = ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(SOURCE),
        entries: vec![ShaderEntryPoint {
            name: "packed_dot".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    };
    let compile = |shader_model| {
        compile_variant_impl(
            &source,
            &source.entries[0],
            &[],
            &[],
            None,
            None,
            WgslTarget {
                shader_model,
                ..Default::default()
            },
            false,
        )
        .unwrap()
    };
    let software = compile(63);
    let native = compile(64);
    for (label, compiled, model) in [("software", &software, 60), ("native", &native, 64)] {
        for intrinsic in ["dot4add_i8packed", "dot4add_u8packed"] {
            assert_eq!(compiled.hlsl.contains(intrinsic), model == 64);
        }
        let (program, _) = dxil_container::parts(&compiled.bytes, *b"PSV0").unwrap();
        assert_eq!(
            dxil_container::shader_model(dxil_container::word(program, 0).unwrap()),
            model
        );
        println!("{label}: DXIL shader model {model}");
    }

    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let expected = expected_results();
    let software_readback = readback(&device, artifact(software), 8051);
    assert_eq!(software_readback, expected);
    println!(
        "SM6.0 software signed/unsigned readback {:?}",
        results(&software_readback)
    );

    let production_readback = readback(&device, source, 8052);
    assert_eq!(production_readback, expected);
    println!(
        "Selected WGSL route readback {:?}",
        results(&production_readback)
    );

    if supports_shader_model_64(&device) {
        let native_readback = readback(&device, artifact(native), 8053);
        assert_eq!(native_readback, software_readback);
        println!("SM6.4 native and SM6.0 fallback produce identical results");
    } else {
        println!(
            "Native SM6.4 artifact unavailable on this adapter; verified SM6.0 and selected WGSL routes"
        );
    }
}

fn artifact(compiled: super::CompiledEntry) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format: ShaderFormat::Dxil,
        bytes: Arc::from(compiled.bytes),
        entries: vec![ShaderEntryPoint {
            name: compiled.translated_name,
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }
}

fn supports_shader_model_64(device: &Device<Dx12>) -> bool {
    let native = device.native_interop().unwrap();
    let mut options = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_4,
    };
    // SAFETY: The interop guard keeps the device alive and the initialized
    // shader-model structure matches the native feature selector.
    let supported = unsafe {
        let guard = native.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        ID3D12Device::from_raw_borrowed(&pointer)
            .unwrap()
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                std::ptr::from_mut(&mut options).cast(),
                std::mem::size_of_val(&options) as u32,
            )
    }
    .is_ok();
    supported && options.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_4.0
}

fn expected_results() -> [[u32; 4]; INPUT.len()] {
    let mut expected = INPUT;
    for row in &mut expected[..COUNT] {
        let operands = row[0].to_le_bytes().into_iter().zip(row[1].to_le_bytes());
        let signed = operands
            .clone()
            .map(|(a, b)| i32::from(a as i8) * i32::from(b as i8))
            .sum::<i32>();
        let unsigned = operands
            .map(|(a, b)| u32::from(a) * u32::from(b))
            .sum::<u32>();
        row[2] = signed as u32;
        row[3] = unsigned;
    }
    assert_eq!(results(&expected)[0], (-65_024, 65_024));
    assert_eq!(results(&expected)[1], (4, 260_100));
    assert_eq!(results(&expected)[2], (65_536, 65_536));
    expected
}

fn results(rows: &[[u32; 4]]) -> Vec<(i32, u32)> {
    rows[..COUNT]
        .iter()
        .map(|row| (row[2] as i32, row[3]))
        .collect()
}

fn readback(device: &Device<Dx12>, desc: ShaderDesc, ordinal: u64) -> [[u32; 4]; INPUT.len()] {
    let entry = desc.entries[0].name.clone();
    let module = block(device.shader(desc)).unwrap();
    let stage = PipelineStage {
        module,
        entry,
        constants: vec![],
    };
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
    let pipeline = block(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout,
        compute: stage,
        required_subgroup_size: None,
        cache: None,
    }))
    .unwrap();

    let data = device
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
            usage: BufferUsage::MAP_READ | BufferUsage::COPY_DST,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &bindings,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &data,
                    range: 0..SIZE,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();

    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let input: Vec<_> = INPUT
        .into_iter()
        .flatten()
        .flat_map(u32::to_le_bytes)
        .collect();
    let shader_access = BufferUses {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::SHADER_READ | AccessMask::SHADER_WRITE,
    };
    let transition = |from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &data,
                range: 0..SIZE,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&data, 0, &input).unwrap();
    encoder
        .transition_resources(&[transition(
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_WRITE,
            },
            shader_access,
        )])
        .unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([COUNT as u32, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            shader_access,
            BufferUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        )])
        .unwrap();
    encoder.copy_buffer(&data, 0, &output, 0, SIZE).unwrap();
    let ticket = encoder.readback_buffer(&output, 0..SIZE).unwrap();
    let work = encoder.finish().unwrap();

    // SAFETY: The commands step uses the originating graphics lane.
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
    // SAFETY: Work is submitted exactly once on its originating device.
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
        panic!("packed-dot submission rejected");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: The completion point covers the readback copy.
    let result = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            let offset = row * 16 + column * 4;
            u32::from_le_bytes(result[offset..offset + 4].try_into().unwrap())
        })
    })
}

fn block<F: Future>(future: F) -> F::Output {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    let mut future = std::pin::pin!(future);
    loop {
        match future.as_mut().poll(&mut context) {
            std::task::Poll::Ready(value) => return value,
            std::task::Poll::Pending => std::thread::sleep(std::time::Duration::from_millis(1)),
        }
    }
}
