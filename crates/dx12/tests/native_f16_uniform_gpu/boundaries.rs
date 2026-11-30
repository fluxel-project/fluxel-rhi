//! Verify the smallest logical F16 CBV and the final halfword of a 64 KiB CBV.

use super::{block, buffer, lane, submit, transition, uses};
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

const SCALAR: &[u8] = br#"
enable f16;
@group(0) @binding(0) var<uniform> input: f16;
@group(0) @binding(1) var<storage, read_write> output: array<u32, 1>;
@compute @workgroup_size(1) fn main() {
    output[0] = bitcast<u32>(f32(input));
}
"#;

const LAST_HALF: &[u8] = br#"
enable f16;
struct Row { @align(16) @size(14) padding: f16, last: f16 }
@group(0) @binding(0) var<uniform> input: array<Row, 4096>;
@group(0) @binding(1) var<storage, read_write> output: array<u32, 1>;
@compute @workgroup_size(1) fn main() {
    output[0] = bitcast<u32>(f32(input[4095].last));
}
"#;

#[test]
fn f16_uniform_reads_two_byte_binding_and_final_halfword_at_64kib() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().shader_f16 {
        println!("SKIP: default adapter lacks native F16");
        return;
    }
    check(&device, SCALAR, 2, 0xc000_3e00, 1.5, 2115);
    check(&device, LAST_HALF, 65536, 0x4000_c000, 2.0, 2116);
}

fn check(
    device: &Device<Dx12>,
    wgsl: &[u8],
    uniform_size: u64,
    final_word: u32,
    expected: f32,
    ordinal: u64,
) {
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(wgsl),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![SHADER_FEATURE_F16.into()],
    }))
    .unwrap();
    let stage = PipelineStage {
        module: shader,
        entry: "main".into(),
        constants: vec![],
    };
    let layout = device
        .infer_pipeline_layout(&[(ShaderStage::Compute, &stage)], &[], &[])
        .unwrap();
    let bindings = layout.bind_group_layout(0).unwrap();
    assert!(matches!(
        bindings.entries()[0].ty,
        BindingType::UniformBuffer { min_size, .. } if min_size == uniform_size
    ));

    let input = buffer(
        device,
        uniform_size.max(4),
        BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        MemoryClass::Device,
    );
    let output = buffer(
        device,
        4,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC,
        MemoryClass::Device,
    );
    let readback = buffer(
        device,
        4,
        BufferUsage::COPY_DST | BufferUsage::MAP_READ,
        MemoryClass::Readback,
    );
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: bindings,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: &input,
                        range: 0..uniform_size,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..4,
                        view: StorageBufferView::Raw,
                    },
                },
            ],
        })
        .unwrap();

    let compute = device.compute().unwrap();
    let desc = ComputePipelineDesc {
        label: None,
        layout,
        compute: stage,
        cache: None,
        required_subgroup_size: None,
    };
    compute.pipeline_support(&desc).unwrap();
    let pipeline = block(compute.create_pipeline(desc)).unwrap();
    let lane = lane(device);
    let mut encoder = device.encoder(lane).unwrap();
    let final_dword = uniform_size.saturating_sub(4);
    encoder
        .write_buffer(&input, final_dword, &final_word.to_le_bytes())
        .unwrap();
    let output_write = uses(StageMask::COMPUTE, AccessMask::SHADER_WRITE);
    encoder
        .transition_resources(&[
            transition(
                &input,
                uniform_size.max(4),
                uses(StageMask::COPY, AccessMask::COPY_WRITE),
                uses(StageMask::COMPUTE, AccessMask::UNIFORM_READ),
            ),
            transition(
                &output,
                4,
                uses(StageMask::EMPTY, AccessMask::EMPTY),
                output_write,
            ),
        ])
        .unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[transition(
            &output,
            4,
            output_write,
            uses(StageMask::COPY, AccessMask::COPY_READ),
        )])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 4).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..4).unwrap();
    let point = submit(device, lane, encoder.finish().unwrap(), ordinal);
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: The completed commands step includes the copy and readback.
    let actual = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(actual, expected.to_le_bytes());
    println!("F16 uniform logical range {uniform_size} bytes read back {expected}");
}
