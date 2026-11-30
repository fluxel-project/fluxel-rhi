//! Compute producer for logical GPU TLAS records.
use super::*;
use std::sync::Arc;

pub(super) enum Phase {
    Initial,
    Refit,
    Empty,
}
pub(super) fn records(device: &Device<Dx12>) -> Buffer<Dx12> {
    buffer(device, 256, BufferUsage::STORAGE)
}
pub(super) fn write(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    records: &Buffer<Dx12>,
    phase: Phase,
) {
    let entry = match phase {
        Phase::Initial => "initial",
        Phase::Refit => "refit",
        Phase::Empty => "empty_table",
    };
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 64,
                    access: StorageAccess::ReadWrite,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &layout,
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: records,
                    range: 0..256,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let pl = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(PRODUCER),
        entries: vec![ShaderEntryPoint {
            name: entry.into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    }))
    .unwrap();
    let pipeline = block(
        device
            .compute()
            .unwrap()
            .create_pipeline(ComputePipelineDesc {
                label: None,
                layout: pl,
                compute: PipelineStage {
                    module: shader,
                    entry: entry.into(),
                    constants: vec![],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )
    .unwrap();
    let mut pass = device.compute().unwrap().begin(encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
}
const PRODUCER: &[u8] = br#"
struct LogicalInstance {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    custom_index_and_mask: u32,
    shader_table_offset_and_flags: u32,
    blas_index: u32,
    reserved: u32,
}

@group(0) @binding(0) var<storage, read_write> records: array<LogicalInstance>;

fn instance(x: f32, mask: u32, blas_index: u32, custom_index: u32) -> LogicalInstance {
    return LogicalInstance(
        vec4<f32>(1.0, 0.0, 0.0, x),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
        custom_index | (mask << 24u), 0u, blas_index, 0u,
    );
}

@compute @workgroup_size(1) fn initial() {
    records[0] = instance(0.0, 1u, 0u, 1u);
    records[1] = instance(4.0, 1u, 1u, 2u);
    records[2] = instance(8.0, 128u, 7u, 3u);
    records[3] = instance(12.0, 0u, 0u, 4u);
}

@compute @workgroup_size(1) fn refit() {
    records[1] = instance(2.0, 1u, 1u, 2u);
}

@compute @workgroup_size(1) fn empty_table() {
    records[0] = instance(0.0, 255u, 0u, 1u);
}
"#;
