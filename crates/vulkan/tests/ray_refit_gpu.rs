//! Real GPU validation for non-indexed in-place BLAS and TLAS refits.
#![cfg(all(windows, feature = "hardware-tests"))]

#[path = "ray_refit_gpu/fixture.rs"]
mod fixture;
#[path = "support/mod.rs"]
mod support;

use fixture::{FixtureGeometry, dispatch, texture_to_compute, texture_to_copy};
use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::VulkanInstance;
use std::sync::Arc;
use support::block_on;

const QUERY: &[u8] = br#"
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(1)
fn main() {
  var query: ray_query;
  rayQueryInitialize(
    &query,
    scene,
    RayDesc(1u, 255u, 0.0, 10.0, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0)),
  );
  while (rayQueryProceed(&query)) {
    let candidate = rayQueryGetCandidateIntersection(&query);
    if candidate.kind == RAY_QUERY_INTERSECTION_AABB {
      rayQueryGenerateIntersection(&query, 1.0);
    }
  }
  let hit = rayQueryGetCommittedIntersection(&query);
  textureStore(
    output,
    vec2<i32>(0, 0),
    select(
      vec4<f32>(0.0, 1.0, 0.0, 1.0),
      vec4<f32>(1.0, 0.0, 0.0, 1.0),
      hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE || hit.kind == RAY_QUERY_INTERSECTION_GENERATED,
    ),
  );
}
"#;

#[test]
fn non_indexed_blas_refit_and_tlas_update_change_traversal() {
    run(FixtureGeometry::Triangles);
}

#[test]
fn procedural_blas_refit_and_tlas_update_change_traversal() {
    run(FixtureGeometry::Aabbs);
}

fn run(geometry: FixtureGeometry) {
    let device = block_on(VulkanInstance::new().unwrap().open_default()).unwrap();
    let caps = device.capabilities();
    if !caps.ray_query || !caps.acceleration_structure_update {
        eprintln!("SKIP: Vulkan ray query or acceleration-structure update unavailable");
        return;
    }
    let lane = if matches!(geometry, FixtureGeometry::Aabbs) {
        device
            .lanes()
            .iter()
            .find(|lane| lane.class == LaneClass::Compute)
            .or_else(|| {
                device
                    .lanes()
                    .iter()
                    .find(|lane| lane.class == LaneClass::Graphics)
            })
            .expect("Vulkan compute or graphics lane")
            .id
    } else {
        device
            .lanes()
            .iter()
            .find(|lane| lane.class == LaneClass::Graphics)
            .expect("Vulkan graphics lane")
            .id
    };
    let ray = device
        .ray()
        .expect("ray-query capability requires the ray domain");
    let buffer = |size, usage| {
        device
            .create_buffer(&BufferDesc {
                label: None,
                size,
                usage,
                memory: MemoryClass::Device,
            })
            .unwrap()
    };
    let input_bytes = geometry.byte_len();
    let vertices = buffer(
        input_bytes,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST,
    );
    let updated_vertices = buffer(input_bytes, BufferUsage::COPY_SRC | BufferUsage::COPY_DST);
    let blas_desc = geometry.blas_desc(&vertices, true);
    let blas = ray.create_acceleration(&blas_desc).unwrap();
    let tlas_desc = |x| AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            transform: [
                [1.0, 0.0, 0.0, x],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            mask: 255,
            custom_index: 0,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
        }]),
        fast_trace: true,
        allow_update: true,
    };
    let initial_tlas_desc = tlas_desc(0.0);
    let shifted_tlas_desc = tlas_desc(-4.0);
    let tlas = ray.create_acceleration(&initial_tlas_desc).unwrap();
    let blas_sizes = ray.sizes(&blas_desc).unwrap();
    let tlas_sizes = ray.sizes(&initial_tlas_desc).unwrap();
    let blas_scratch = buffer(blas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let tlas_scratch = buffer(tlas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);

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
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block_on(device.shader(ShaderDesc {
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
    let compute = device.compute().unwrap();
    let pipeline = block_on(compute.create_pipeline(ComputePipelineDesc {
        label: None,
        layout: pipeline_layout,
        compute: PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    }))
    .unwrap();
    let mut outputs = Vec::new();
    for _ in 0..3 {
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
        let group = device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &layout,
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
        outputs.push((texture, view, group));
    }
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 768,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();

    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let buffer_transition = |buffer, size, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let accel_read = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ,
    };
    let accel_write = BufferUses {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let copy_write = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let accel_write_scope = AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_WRITE,
    };
    let accel_read_write_scope = AccessScope {
        stages: StageMask::ACCELERATION,
        accesses: AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
    };
    let compute_read_scope = AccessScope {
        stages: StageMask::COMPUTE,
        accesses: AccessMask::ACCEL_READ,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&vertices, 0, &geometry.data_at(0.0))
        .unwrap();
    // `write_buffer` is initialization-only on this Vulkan path. Populate the
    // replacement geometry before any transition, then use an explicit GPU copy
    // for the refit mutation below.
    encoder
        .write_buffer(&updated_vertices, 0, &geometry.data_at(4.0))
        .unwrap();
    encoder
        .transition_resources(&[
            buffer_transition(&vertices, input_bytes, empty, accel_read),
            buffer_transition(&blas_scratch, blas_sizes.scratch_bytes, empty, accel_write),
            buffer_transition(&tlas_scratch, tlas_sizes.scratch_bytes, empty, accel_write),
        ])
        .unwrap();
    ray.build(&mut encoder, &blas, &blas_scratch, &blas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &blas,
            before: accel_write_scope,
            after: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_READ,
            },
        }])
        .unwrap();
    ray.build(&mut encoder, &tlas, &tlas_scratch, &initial_tlas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: accel_write_scope,
            after: compute_read_scope,
        }])
        .unwrap();

    for (texture, _, _) in &outputs {
        encoder
            .transition_resources(&[texture_to_compute(texture)])
            .unwrap();
    }
    dispatch(&compute, &mut encoder, &pipeline, &outputs[0].2);

    // Move the non-indexed triangle away from the ray, then refit both levels
    // before traversing again. Each transition is caller-provided deliberately.
    encoder
        .transition_resources(&[
            buffer_transition(&updated_vertices, input_bytes, empty, copy_read),
            buffer_transition(&vertices, input_bytes, accel_read, copy_write),
        ])
        .unwrap();
    encoder
        .copy_buffer(&updated_vertices, 0, &vertices, 0, input_bytes)
        .unwrap();
    encoder
        .transition_resources(&[
            buffer_transition(&vertices, input_bytes, copy_write, accel_read),
            buffer_transition(
                &blas_scratch,
                blas_sizes.scratch_bytes,
                accel_write,
                accel_write,
            ),
            ResourceTransition::Acceleration {
                target: &blas,
                before: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_READ,
                },
                after: accel_read_write_scope,
            },
        ])
        .unwrap();
    ray.update(&mut encoder, &blas, &blas_scratch, &blas_desc)
        .unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Acceleration {
                target: &blas,
                before: accel_write_scope,
                after: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_READ,
                },
            },
            buffer_transition(
                &tlas_scratch,
                tlas_sizes.scratch_bytes,
                accel_write,
                accel_write,
            ),
            ResourceTransition::Acceleration {
                target: &tlas,
                before: compute_read_scope,
                after: accel_read_write_scope,
            },
        ])
        .unwrap();
    ray.update(&mut encoder, &tlas, &tlas_scratch, &initial_tlas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: accel_write_scope,
            after: compute_read_scope,
        }])
        .unwrap();
    dispatch(&compute, &mut encoder, &pipeline, &outputs[1].2);

    let submit = |encoder: CommandEncoder<fluxel_rhi_vulkan::Vulkan>, ordinal| {
        // SAFETY: the recorded work belongs to this device and lane.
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
        let work = encoder.finish().unwrap();
        // SAFETY: explicit resource transitions order the work on this lane.
        // All resources stay alive until the submission completes.
        unsafe {
            device.queue().submit(SubmitPacket {
                plan,
                steps: vec![BoundStep {
                    step,
                    payload: StepPayload::Commands(vec![work]),
                }],
                completion: CompletionRequest::End,
            })
        }
    };
    let wait = |outcome| {
        let receipt = match outcome {
            SubmitOutcome::Accepted(receipt) => receipt,
            SubmitOutcome::Rejected { error, .. } => panic!("refit submission rejected: {error:?}"),
            SubmitOutcome::PartiallyAccepted { .. } | SubmitOutcome::Indeterminate { .. } => {
                panic!("single-step refit submission was not accepted atomically")
            }
        };
        let point = receipt.checkpoints.into_iter().next().unwrap().point;
        block_on(device.wait_completion(&point)).unwrap();
        point
    };
    wait(submit(encoder, 889_401));

    // Updating only the instance transform brings the refitted BLAS back under
    // the same ray. This packet must use the previous packet's accepted shape.
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .transition_resources(&[
            buffer_transition(
                &tlas_scratch,
                tlas_sizes.scratch_bytes,
                accel_write,
                accel_write,
            ),
            ResourceTransition::Acceleration {
                target: &tlas,
                before: compute_read_scope,
                after: accel_read_write_scope,
            },
        ])
        .unwrap();
    ray.update(&mut encoder, &tlas, &tlas_scratch, &shifted_tlas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: accel_write_scope,
            after: compute_read_scope,
        }])
        .unwrap();
    dispatch(&compute, &mut encoder, &pipeline, &outputs[2].2);

    for (index, (texture, _, _)) in outputs.iter().enumerate() {
        encoder
            .transition_resources(&[texture_to_copy(texture)])
            .unwrap();
        encoder
            .texture_to_buffer(
                TextureRegion {
                    texture,
                    mip: 0,
                    origin: [0, 0, 0],
                    extent: [1, 1, 1],
                    aspect: TextureAspects::COLOR,
                },
                &readback,
                TexelCopyBufferLayout {
                    offset: index as u64 * 256,
                    bytes_per_row: 256,
                    rows_per_image: 1,
                },
            )
            .unwrap();
    }
    let ticket = encoder.readback_buffer(&readback, 0..768).unwrap();
    let point = wait(submit(encoder, 889_402));
    // SAFETY: the waited completion covers all three texture copies.
    let bytes = unsafe { block_on(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(&bytes[0..4], &[255, 0, 0, 255], "initial BLAS should hit");
    assert_eq!(
        &bytes[256..260],
        &[0, 255, 0, 255],
        "refitted BLAS should miss at its old position"
    );
    assert_eq!(
        &bytes[512..516],
        &[255, 0, 0, 255],
        "updated TLAS transform should restore the hit"
    );

    // Both errors must return the packet before a native queue handoff.
    let incompatible_blas_desc = geometry.blas_desc(&vertices, false);
    let unbuilt = ray.create_acceleration(&blas_desc).unwrap();
    for (ordinal, target, desc) in [
        (889_403, &blas, &incompatible_blas_desc),
        (889_404, &unbuilt, &blas_desc),
    ] {
        let mut encoder = device.encoder(lane).unwrap();
        ray.update(&mut encoder, target, &blas_scratch, desc)
            .unwrap();
        assert!(matches!(
            submit(encoder, ordinal),
            SubmitOutcome::Rejected {
                error: Error::InvalidState,
                work: RetryableSubmit::Fresh(_),
            }
        ));
    }
    eprintln!(
        "Vulkan lane {}: hit, miss, hit; incompatible and unbuilt updates rejected",
        lane.ordinal
    );
}
