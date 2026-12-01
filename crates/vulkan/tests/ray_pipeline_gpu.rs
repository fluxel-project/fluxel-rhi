//! Vulkan ray-pipeline smoke: raygen storage writes through a real SBT.
#![cfg(feature = "hardware-tests")]

#[path = "support/mod.rs"]
mod support;

use fluxel_rhi_core::api::*;
use fluxel_rhi_vulkan::VulkanInstance;
use std::sync::Arc;
use support::block;

#[test]
fn raygen_pipeline_writes_each_launch_index_and_rejects_bad_dispatch() {
    verify_raygen(None);
    verify_raygen(Some(17));
}

fn verify_raygen(bias: Option<u32>) {
    let device = block(VulkanInstance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray {
        eprintln!("SKIP: Vulkan ray pipeline unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    let limits = &device.capabilities().limits;
    assert!(limits.max_ray_dispatch_count >= 6);
    assert!(limits.max_ray_recursion_depth >= 1);
    eprintln!(
        "Vulkan ray limits: {} invocations, recursion {}",
        limits.max_ray_dispatch_count, limits.max_ray_recursion_depth
    );
    let lane = device
        .lanes()
        .iter()
        .find(|x| x.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 24,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::RayGeneration],
                ty: BindingType::StorageBuffer {
                    dynamic_offset: false,
                    min_size: 24,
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
                    buffer: &output,
                    range: 0..24,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let pipeline_layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[&layout],
            push_constants: &[],
        })
        .unwrap();
    let shader = block(device.shader(ShaderDesc {
        label: None,
        format: ShaderFormat::SpirV,
        bytes: Arc::from(include_bytes!("assets/ray_pipeline/write_launch.spv").as_slice()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::RayGeneration,
            workgroup_size: None,
        }],
        required_features: vec![],
    }))
    .unwrap();
    let cache = device.create_pipeline_cache(None).unwrap();
    let cache_before = device.serialize_pipeline_cache(&cache).unwrap();
    let desc = RayPipelineDesc {
        layout: pipeline_layout,
        shaders: vec![PipelineStage {
            module: shader,
            entry: "main".into(),
            constants: bias
                .map(|value| vec![("0".into(), SpecializationValue::U32(value))])
                .unwrap_or_default(),
        }],
        groups: vec![RayGroup {
            local_constants: Some(RayLocalConstants {
                group: 1,
                binding: 0,
                size_bytes: 4,
            }),
            general: Some(0),
            closest_hit: None,
            any_hit: None,
            intersection: None,
        }],
        max_recursion: 0,
        payload_bytes: 0,
        hit_attribute_bytes: 0,
        cache: Some(cache.clone()),
    };
    ray.pipeline_support(&desc).unwrap();
    let mut outside_limit = desc.clone();
    outside_limit.max_recursion = limits.max_ray_recursion_depth + 1;
    assert_eq!(
        ray.pipeline_support(&outside_limit),
        Err(Error::InvalidRange)
    );
    assert!(matches!(
        block(ray.create_pipeline(outside_limit)),
        Err(Error::InvalidRange)
    ));
    let mut wrong_group = desc.clone();
    wrong_group.groups[0].general = None;
    wrong_group.groups[0].closest_hit = Some(0);
    assert_eq!(ray.pipeline_support(&wrong_group), Err(Error::InvalidState));
    assert!(matches!(
        block(ray.create_pipeline(wrong_group)),
        Err(Error::InvalidState)
    ));
    let mut wrong_override = desc.clone();
    wrong_override.shaders[0].constants = vec![("0".into(), SpecializationValue::Bool(false))];
    assert!(matches!(
        ray.pipeline_support(&wrong_override),
        Err(Error::Shader(_))
    ));
    assert!(matches!(
        block(ray.create_pipeline(wrong_override)),
        Err(Error::Shader(_))
    ));
    assert_eq!(
        device.serialize_pipeline_cache(&cache).unwrap(),
        cache_before
    );
    let pipeline = block(ray.create_pipeline(desc)).unwrap();
    let mut id = ray.shader_group_identifier(&pipeline, 0).unwrap();
    let properties = ray.shader_table_properties().unwrap();
    assert_eq!(id.len(), properties.identifier_size as usize);
    let alignment = u64::from(properties.record_alignment);
    id.extend_from_slice(&0xC0DE0000u32.to_ne_bytes());
    let stride = (id.len() as u64).div_ceil(alignment) * alignment;
    let table_buffer = device
        .create_buffer(&BufferDesc {
            label: None,
            size: stride + 4,
            usage: BufferUsage::SHADER_TABLE | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    encoder.write_buffer(&table_buffer, 0, &id).unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer: &table_buffer,
                range: 0..stride,
            },
            usage: StateTransition {
                from: BufferUses {
                    stages: StageMask::EMPTY,
                    accesses: AccessMask::EMPTY,
                },
                to: BufferUses {
                    stages: StageMask::RAY,
                    accesses: AccessMask::RAY_TRACING_SHADER_DATA_READ,
                },
            },
            ownership: None,
        })])
        .unwrap();
    let table = ShaderTable {
        raygen: ShaderTableRegion {
            buffer: table_buffer,
            offset: 0,
            size: stride,
            stride,
        },
        miss: None,
        hit: None,
        callable: None,
    };
    ray.set_pipeline(&mut encoder, &pipeline).unwrap();
    ray.set_bind_group(&mut encoder, 0, &group, &[]).unwrap();
    let dims = [2, 3, 1];
    assert_eq!(ray.trace_support(&pipeline, &table, dims), Ok(()));
    for axis in 0..3 {
        let bound = u64::from(limits.max_compute_workgroups[axis])
            * u64::from(limits.max_compute_workgroup_size[axis]);
        if let Ok(outside) = u32::try_from(bound + 1) {
            let mut too_wide = [1, 1, 1];
            too_wide[axis] = outside;
            assert_eq!(
                ray.trace_support(&pipeline, &table, too_wide),
                Err(Error::InvalidRange)
            );
        }
    }
    let mut wrong_usage = table.clone();
    wrong_usage.raygen.buffer = output.clone();
    wrong_usage.raygen.size = 24;
    wrong_usage.raygen.stride = 24;
    assert_eq!(
        ray.trace_support(&pipeline, &wrong_usage, dims),
        Err(Error::InvalidRange)
    );
    let mut wrong_address = table.clone();
    wrong_address.raygen.offset = 1;
    assert_eq!(
        ray.trace_support(&pipeline, &wrong_address, dims),
        Err(Error::InvalidRange)
    );
    assert_eq!(
        ray.trace_support(&pipeline, &wrong_address, [0, 3, 1]),
        Err(Error::InvalidRange)
    );
    let mut bad_encoder = device.encoder(lane).unwrap();
    ray.set_pipeline(&mut bad_encoder, &pipeline).unwrap();
    assert_eq!(
        ray.trace(&mut bad_encoder, &pipeline, &wrong_address, dims),
        Err(Error::InvalidRange)
    );
    let transition = |encoder: &mut CommandEncoder<_>, from, to| {
        encoder
            .transition_resources(&[ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &output,
                    range: 0..24,
                },
                usage: StateTransition { from, to },
                ownership: None,
            })])
            .unwrap();
    };
    let copy_write = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_WRITE,
    };
    let copy_read = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let ray_write = BufferUses {
        stages: StageMask::RAY,
        accesses: AccessMask::SHADER_WRITE,
    };
    let sentinel = [0x5au8; 24];
    encoder.write_buffer(&output, 0, &sentinel).unwrap();
    transition(&mut encoder, copy_write, ray_write);
    for empty in [[0, 3, 1], [2, 0, 1], [2, 3, 0]] {
        ray.trace_support(&pipeline, &table, empty).unwrap();
        ray.trace(&mut encoder, &pipeline, &table, empty).unwrap();
    }
    transition(&mut encoder, ray_write, copy_read);
    let empty_output = encoder.readback_buffer(&output, 0..24).unwrap();
    transition(&mut encoder, copy_read, ray_write);
    ray.trace(&mut encoder, &pipeline, &table, dims).unwrap();
    transition(&mut encoder, ray_write, copy_read);
    let readback = encoder.readback_buffer(&output, 0..24).unwrap();
    // SAFETY: the single step owns the finished recording on its selected lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 895_001,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the bound work belongs to the plan and contains explicit barriers.
    let outcome = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![encoder.finish().unwrap()]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("Vulkan ray pipeline packet rejected");
    };
    let point = &receipt.checkpoints[0].point;
    block(device.wait_completion(point)).unwrap();
    // SAFETY: the completion point covers the only step and its storage readback.
    let empty_output = unsafe { block(device.read_after(empty_output, point)).unwrap().bytes };
    assert_eq!(&empty_output[..], &sentinel);
    // SAFETY: the same step covers the second, distinct readback allocation.
    let output = unsafe { block(device.read_after(readback, point)).unwrap().bytes };
    let actual: Vec<_> = output
        .chunks_exact(4)
        .map(|word| u32::from_ne_bytes(word.try_into().unwrap()))
        .collect();
    let base = 0xC0DE0000u32 + bias.unwrap_or_default();
    assert_eq!(actual, (base..base + 6).collect::<Vec<_>>());
    eprintln!("Vulkan raygen 2x3x1 readback: {actual:x?}");
}
