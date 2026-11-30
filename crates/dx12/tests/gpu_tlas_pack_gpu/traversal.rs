//! Inline ray-query readback for packed TLAS acceptance.
use super::*;
use std::sync::Arc;

const QUERY: &[u8] = br#"
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(6) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let origins = array<f32, 6>(0.0, 5.5, 8.0, 12.0, 3.5, 0.0);
    // The invalid index must miss both at its supplied transform and at the
    // identity transform used by the packer for inactive fallback records.
    let masks = array<u32, 6>(1u, 1u, 128u, 1u, 1u, 128u);
    var query: ray_query;
    rayQueryInitialize(&query, scene, RayDesc(
        1u, masks[id.x], 0.0, 10.0,
        vec3<f32>(origins[id.x], 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0),
    ));
    while (rayQueryProceed(&query)) {
        let candidate = rayQueryGetCandidateIntersection(&query);
        if candidate.kind == RAY_QUERY_INTERSECTION_AABB {
            // Refit fixtures put every box around z=0 on this fixed ray.
            rayQueryGenerateIntersection(&query, 1.0);
        }
    }
    let hit = rayQueryGetCommittedIntersection(&query);
    let hit_color = select(vec4<f32>(1.0, 0.0, 0.0, 1.0),
                           vec4<f32>(0.0, 0.0, 1.0, 1.0), hit.instance_custom_data == 2u);
    let color = select(vec4<f32>(0.0, 1.0, 0.0, 1.0), hit_color,
        hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE || hit.kind == RAY_QUERY_INTERSECTION_GENERATED);
    textureStore(output, vec2<i32>(i32(id.x), 0), color);
}
"#;
pub(super) fn query(
    device: &Device<Dx12>,
    lane: LaneId,
    e: CommandEncoder<Dx12>,
    tlas: AccelerationStructure<Dx12>,
    expected: &[[u8; 4]],
) {
    query_inner(device, lane, e, tlas, expected, None);
}
pub(super) fn query_wait(
    device: &Device<Dx12>,
    lane: LaneId,
    e: CommandEncoder<Dx12>,
    tlas: AccelerationStructure<Dx12>,
    producer_lane: LaneId,
    producer: RecordedWork<Dx12>,
    expected: &[[u8; 4]],
) {
    query_inner(
        device,
        lane,
        e,
        tlas,
        expected,
        Some((producer_lane, producer)),
    );
}
fn query_inner(
    device: &Device<Dx12>,
    lane: LaneId,
    mut e: CommandEncoder<Dx12>,
    tlas: AccelerationStructure<Dx12>,
    expected: &[[u8; 4]],
    producer: Option<(LaneId, RecordedWork<Dx12>)>,
) {
    let ticket = record_query(device, &mut e, &tlas, expected.len() as u32);
    let work = e.finish().unwrap();
    drop(tlas);
    let point = submission::submit_with(device, lane, work, producer);
    block(device.wait_completion(&point)).unwrap();
    check_query(device, &point, ticket, expected);
}

pub(super) fn record_query(
    device: &Device<Dx12>,
    e: &mut CommandEncoder<Dx12>,
    tlas: &AccelerationStructure<Dx12>,
    width: u32,
) -> ReadbackTicket<Dx12> {
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [width, 1, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::STORAGE_BINDING | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &texture,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::AccelerationStructure,
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::StorageTexture {
                        format: TextureFormat::Rgba8Unorm,
                        dimension: TextureViewDimension::D2,
                        access: StorageAccess::Write,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                },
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
                    resource: BindingResource::Acceleration(tlas),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&view),
                },
            ],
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
        bytes: Arc::from(QUERY),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([6, 1, 1]),
        }],
        required_features: vec![SHADER_FEATURE_RAY_QUERY.into()],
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
                    entry: "main".into(),
                    constants: vec![],
                },
                cache: None,
                required_subgroup_size: None,
            }),
    )
    .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 256,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let range = || Subresources {
        texture: &texture,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    };
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: range(),
        usage: StateTransition {
            from: TextureUses {
                stages: StageMask::EMPTY,
                accesses: AccessMask::EMPTY,
            },
            to: TextureUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_WRITE,
            },
        },
        layout: Some((ImageLayout::Undefined, ImageLayout::General)),
        ownership: None,
    })])
    .unwrap();
    let mut pass = device.compute().unwrap().begin(e).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    e.transition_resources(&[ResourceTransition::Texture(TextureBarrier {
        target: range(),
        usage: StateTransition {
            from: TextureUses {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::SHADER_WRITE,
            },
            to: TextureUses {
                stages: StageMask::COPY,
                accesses: AccessMask::COPY_READ,
            },
        },
        layout: Some((ImageLayout::General, ImageLayout::CopySrc)),
        ownership: None,
    })])
    .unwrap();
    e.texture_to_buffer(
        TextureRegion {
            texture: &texture,
            mip: 0,
            origin: [0, 0, 0],
            extent: [width, 1, 1],
            aspect: TextureAspects::COLOR,
        },
        &readback,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: 256,
            rows_per_image: 1,
        },
    )
    .unwrap();
    e.readback_buffer(&readback, 0..256).unwrap()
}

pub(super) fn check_query(
    device: &Device<Dx12>,
    point: &CompletionPoint<Dx12>,
    ticket: ReadbackTicket<Dx12>,
    expected: &[[u8; 4]],
) {
    // SAFETY: the caller waited for the completion covering this recorded copy.
    let bytes = unsafe { block(device.read_after(ticket, point)).unwrap().bytes };
    for (index, color) in expected.iter().enumerate() {
        println!(
            "DXR traversal pixel {index}: {:?}",
            &bytes[index * 4..index * 4 + 4]
        );
        assert_eq!(&bytes[index * 4..index * 4 + 4], color);
    }
}
