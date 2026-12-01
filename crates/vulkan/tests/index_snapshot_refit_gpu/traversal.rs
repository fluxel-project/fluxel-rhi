//! Headless inline ray-query readback shared by acceleration fixtures.

use super::*;

const QUERY: &[u8] = br#"
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1) fn main() {
  var query: ray_query;
  rayQueryInitialize(&query, scene, RayDesc(1u, 255u, 0.0, 10.0, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0)));
  while (rayQueryProceed(&query)) {}
  let hit = rayQueryGetCommittedIntersection(&query);
  textureStore(output, vec2<i32>(0, 0), select(vec4<f32>(0.0, 1.0, 0.0, 1.0), vec4<f32>(1.0, 0.0, 0.0, 1.0), hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE));
}
"#;

#[allow(dead_code)]
pub(super) fn query_and_readback(
    device: &Device<Vulkan>,
    lane: LaneId,
    encoder: CommandEncoder<Vulkan>,
    tlas: AccelerationStructure<Vulkan>,
    producer: Option<(LaneId, RecordedWork<Vulkan>, AccessScope)>,
    ordinal: u64,
) {
    query_and_readback_expected(
        device,
        lane,
        encoder,
        tlas,
        producer,
        [255, 0, 0, 255],
        ordinal,
    );
}

pub(super) fn query_and_readback_expected(
    device: &Device<Vulkan>,
    lane: LaneId,
    mut encoder: CommandEncoder<Vulkan>,
    tlas: AccelerationStructure<Vulkan>,
    producer: Option<(LaneId, RecordedWork<Vulkan>, AccessScope)>,
    expected: [u8; 4],
    ordinal: u64,
) {
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [1, 1, 1],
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
    let group_layout = device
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
            layout: &group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Acceleration(&tlas),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&view),
                },
            ],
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
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(QUERY),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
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
                layout,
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
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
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
    let mut pass = device.compute().unwrap().begin(&mut encoder).unwrap();
    pass.set_pipeline(&pipeline).unwrap();
    pass.set_bind_group(0, &group, &[]).unwrap();
    pass.dispatch([1, 1, 1]).unwrap();
    pass.finish().unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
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
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [1, 1, 1],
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
    let ticket = encoder.readback_buffer(&readback, 0..256).unwrap();
    let work = encoder.finish().unwrap();
    let id = PlanId {
        device: device.id(),
        ordinal,
    };
    let mut descriptors = Vec::new();
    let mut waits = Vec::new();
    if let Some((producer_lane, _, producer_destination)) = &producer {
        descriptors.push(StepDesc {
            lane: *producer_lane,
            kind: StepKind::Commands,
            waits: vec![],
        });
        waits.push(StepWait {
            previous: StepId { plan: id, index: 0 },
            destination: *producer_destination,
        });
    }
    descriptors.push(StepDesc {
        lane,
        kind: StepKind::Commands,
        waits,
    });
    // SAFETY: the optional predecessor performs explicitly synchronized
    // producer work before the consumer's declared wait scope.
    let plan = unsafe { SubmissionPlan::from_compiled(id, Arc::from(descriptors)) };
    let consumer = plan.step(usize::from(producer.is_some()));
    let mut steps = Vec::new();
    if let Some((_, work, _)) = producer {
        steps.push(BoundStep {
            step: plan.step(0),
            payload: StepPayload::Commands(vec![work]),
        });
    }
    steps.push(BoundStep {
        step: consumer,
        payload: StepPayload::Commands(vec![work]),
    });
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps,
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("ray query submission {ordinal} rejected");
    };
    let point = receipt
        .checkpoints
        .into_iter()
        .find(|checkpoint| checkpoint.covers.lane_frontiers.contains(&(lane, consumer)))
        .expect("completion must cover ray-query consumer step")
        .point;
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the accepted completion covers this readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(
        &bytes[..4],
        &expected,
        "ray query {ordinal} readback differs"
    );
}
