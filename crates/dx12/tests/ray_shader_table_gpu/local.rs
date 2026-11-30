//! Maximum-size local-root constant shader-record readback.

use super::*;
use std::sync::Arc;

const DWORDS: usize = 1016;
const LOCAL_BYTES: u32 = (DWORDS * 4) as u32;
const SENTINEL: u32 = 0xD15C_A11E;
const LIBRARY: &[u8] = br#"
RWByteAddressBuffer output : register(u0);
cbuffer Local : register(b1) { uint4 words[254]; }
[shader("raygeneration")] void raygen() { output.Store(0, words[253].w); }
"#;

#[test]
fn raygen_reads_end_of_maximum_local_constant_block() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray {
        eprintln!("SKIP: DXR pipeline unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let group_layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::RayGeneration],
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
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&group_layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::Hlsl(63),
        bytes: Arc::from(LIBRARY),
        entries: vec![ShaderEntryPoint {
            name: "raygen".into(),
            stage: ShaderStage::RayGeneration,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    let desc = RayPipelineDesc {
        layout,
        shaders: vec![PipelineStage {
            module: shader,
            entry: "raygen".into(),
            constants: vec![],
        }],
        groups: vec![RayGroup {
            general: Some(0),
            closest_hit: None,
            any_hit: None,
            intersection: None,
            local_constants: Some(RayLocalConstants {
                binding: 1,
                group: 0,
                size_bytes: LOCAL_BYTES,
            }),
        }],
        max_recursion: 0,
        payload_bytes: 0,
        hit_attribute_bytes: 0,
        cache: None,
    };
    assert_local_refusals(&device, &desc, &group_layout);
    ray.pipeline_support(&desc).unwrap();
    let pipeline = block(ray.create_pipeline(desc)).unwrap();
    let properties = ray.shader_table_properties().unwrap();
    let record_bytes = u64::from(properties.identifier_size) + u64::from(LOCAL_BYTES);
    let stride = record_bytes.div_ceil(u64::from(properties.record_alignment))
        * u64::from(properties.record_alignment);
    assert_eq!(stride, u64::from(properties.max_record_stride));
    let table_buffer = buffer(
        &device,
        stride,
        BufferUsage::SHADER_TABLE | BufferUsage::COPY_DST,
    );
    let output = buffer(&device, 4, BufferUsage::STORAGE | BufferUsage::COPY_SRC);
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: &group_layout,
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
    let identifier = ray.shader_group_identifier(&pipeline, 0).unwrap();
    let mut record = vec![0; stride as usize];
    record[..identifier.len()].copy_from_slice(&identifier);
    let local_offset = identifier.len();
    record[local_offset + (DWORDS - 1) * 4..local_offset + DWORDS * 4]
        .copy_from_slice(&SENTINEL.to_le_bytes());
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&table_buffer, 0, &record).unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let ray_read = BufferUses {
        stages: StageMask::RAY,
        accesses: AccessMask::RAY_TRACING_SHADER_DATA_READ,
    };
    let ray_write = BufferUses {
        stages: StageMask::RAY,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    encoder
        .transition_resources(&[
            barrier(&table_buffer, stride, empty, ray_read),
            barrier(&output, 4, empty, ray_write),
        ])
        .unwrap();
    ray.set_pipeline(&mut encoder, &pipeline).unwrap();
    ray.set_bind_group(&mut encoder, 0, &group, &[]).unwrap();
    let table = ShaderTable {
        raygen: ShaderTableRegion {
            buffer: table_buffer.clone(),
            offset: 0,
            size: stride,
            stride,
        },
        miss: None,
        hit: None,
        callable: None,
    };
    ray.trace(&mut encoder, &pipeline, &table, [1, 1, 1])
        .unwrap();
    encoder
        .transition_resources(&[barrier(&output, 4, ray_write, copy)])
        .unwrap();
    encoder.copy_buffer(&output, 0, &readback, 0, 4).unwrap();
    let ticket = encoder.readback_buffer(&readback, 0..4).unwrap();
    let work = encoder.finish().unwrap();
    drop((group, table, table_buffer, output, pipeline));
    let point = submit(&device, lane, work);
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the one-step completion covers the output copy into this ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    let actual = u32::from_le_bytes(bytes[..4].try_into().unwrap());
    println!("local constant: {LOCAL_BYTES} bytes, final DWORD {actual:#010x}");
    assert_eq!(actual, SENTINEL);
}

fn assert_local_refusals(
    device: &Device<Dx12>,
    ordinary: &RayPipelineDesc<Dx12>,
    group: &BindGroupLayout<Dx12>,
) {
    let ray = device.ray().unwrap();
    let reject = |desc, expected: Error, label| {
        assert_eq!(
            ray.pipeline_support(&desc),
            Err(expected.clone()),
            "{label}"
        );
        assert_eq!(
            block(ray.create_pipeline(desc)).err(),
            Some(expected),
            "{label}"
        );
    };
    let mut too_large = ordinary.clone();
    too_large.groups[0]
        .local_constants
        .as_mut()
        .unwrap()
        .size_bytes += 4;
    reject(too_large, Error::InvalidRange, "oversized local record");

    let global_cbv = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 1,
                visibility: vec![ShaderStage::RayGeneration],
                ty: BindingType::UniformBuffer {
                    dynamic_offset: false,
                    min_size: 16,
                },
                count: BindingCount::One,
                partially_bound: false,
                nonuniform_indexing: false,
            }],
        })
        .unwrap();
    let mut occupied = ordinary.clone();
    occupied.layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&global_cbv],
            push_constants: &[],
        })
        .unwrap();
    let collision = Error::Unsupported("DX12 local ray constants overlap a global CBV");
    reject(occupied, collision.clone(), "global CBV overlap");

    let mut immediate = ordinary.clone();
    immediate.layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[group],
            push_constants: &[PushConstantRange {
                stages: vec![ShaderStage::Compute],
                range: 0..4,
            }],
        })
        .unwrap();
    reject(immediate, collision, "compute immediate overlap");
}
