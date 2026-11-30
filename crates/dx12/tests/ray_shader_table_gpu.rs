//! DXR shader records, recursive dispatch, and selected library exports.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "ray_shader_table_gpu/dispatch.rs"]
mod dispatch_validation;
#[path = "ray_shader_table_gpu/local.rs"]
mod local;
#[path = "ray_shader_table_gpu/pipeline_admission.rs"]
mod pipeline_admission;
#[path = "dxr_tlas_array_gpu/scene.rs"]
mod scene;
#[path = "support/mod.rs"]
mod support;
use support::block;

const SOURCE: &[u8] = include_bytes!("assets/ray_shader_table.hlsl");
const LIBRARY: &[u8] = include_bytes!("assets/ray_shader_table.dxil");
const RESULT_BYTES: u64 = 12;
const DIMS: [u32; 3] = [3, 1, 1];

#[derive(Clone, Copy, Debug)]
enum Dispatch {
    Callable,
    Nested,
}

#[test]
fn zero_stride_optional_records_and_nested_traces_produce_library_results() {
    let Some(device) = device() else { return };
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let mut encoder = device.encoder(lane).unwrap();
    let scenes = scene::build(&device, &mut encoder);
    let group_layout = layout(&device);
    let tickets = [ShaderFormat::Hlsl(63), ShaderFormat::Dxil].map(|format| {
        [Dispatch::Callable, Dispatch::Nested].map(|dispatch| {
            (
                format,
                dispatch,
                record(
                    &device,
                    lane,
                    &mut encoder,
                    &group_layout,
                    &scenes[0],
                    format,
                    dispatch,
                ),
            )
        })
    });
    let work = encoder.finish().unwrap();
    drop(scenes);
    let point = submit(&device, lane, work);
    block(device.wait_completion(&point)).unwrap();
    for (format, dispatch, (empty, ticket)) in tickets.into_iter().flatten() {
        // SAFETY: the same checkpoint covers the sentinel copy before the nonempty dispatch.
        let sentinel = unsafe { block(device.read_after(empty, &point)).unwrap().bytes };
        assert_eq!(
            sentinel.as_slice(),
            dispatch_validation::SENTINEL,
            "{format:?} {dispatch:?}: empty dispatch modified the sentinel",
        );
        // SAFETY: the checkpoint covers all dispatches and copies on the only command list.
        let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
        let actual = std::array::from_fn::<u32, 3, _>(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        });
        println!("{format:?} {dispatch:?}: empty-grid sentinel intact, normal output {actual:?}");
        assert_eq!(
            actual,
            match dispatch {
                Dispatch::Callable => [0xc001, 0xc002, 0xc003],
                Dispatch::Nested => [154, 155, 156],
            }
        );
    }
}

#[test]
fn library_admission_rejects_unusable_exports_and_recursion_depth() {
    let Some(device) = device() else { return };
    let group = layout(&device);
    let ray = device.ray().unwrap();
    let nested_shader = shader(
        &device,
        ShaderFormat::Dxil,
        LIBRARY,
        &[
            ("nested_raygen", ShaderStage::RayGeneration),
            ("nested_miss", ShaderStage::Miss),
            ("nested_hit", ShaderStage::ClosestHit),
        ],
    )
    .unwrap();
    let mut too_deep = pipeline_desc(&device, &group, Dispatch::Nested, nested_shader);
    too_deep.max_recursion = u32::MAX;
    assert_pipeline_rejected(&ray, too_deep, "recursion limit");

    for (label, artifact, export) in [
        ("wrong-stage export", LIBRARY, "nested_miss"),
        (
            "non-library DXIL",
            include_bytes!("assets/ray_query/query.dxil").as_slice(),
            "main",
        ),
    ] {
        match shader(
            &device,
            ShaderFormat::Dxil,
            artifact,
            &[(export, ShaderStage::RayGeneration)],
        ) {
            Ok(shader) => {
                let mut desc = pipeline_desc(&device, &group, Dispatch::Callable, shader);
                desc.shaders.truncate(1);
                desc.shaders[0].entry = export.into();
                desc.groups.truncate(1);
                assert_pipeline_rejected(&ray, desc, label);
            }
            Err(error) => println!("{label} rejected at shader creation: {error:?}"),
        }
    }
    let old_model = shader(
        &device,
        ShaderFormat::Hlsl(62),
        SOURCE,
        &[
            ("callable_raygen", ShaderStage::RayGeneration),
            ("callable_record", ShaderStage::Callable),
        ],
    );
    match old_model {
        Ok(shader) => assert_pipeline_rejected(
            &ray,
            pipeline_desc(&device, &group, Dispatch::Callable, shader),
            "library model 6.2",
        ),
        Err(error) => println!("library model 6.2 rejected at shader creation: {error:?}"),
    }
}

fn assert_pipeline_rejected(ray: &RayDomain<'_, Dx12>, desc: RayPipelineDesc<Dx12>, label: &str) {
    let query = ray.pipeline_support(&desc).expect_err(label);
    let created = block(ray.create_pipeline(desc)).err().expect(label);
    println!("{label} rejected: {created:?}");
    assert_eq!(query, created);
}

#[test]
fn dxr_disabled_adapter_rejects_ray_library_routes() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let mut adapters = instance.enumerate().unwrap();
    if !adapters.iter().any(|adapter| {
        instance
            .adapter_properties(adapter.id)
            .is_ok_and(|props| props.is_software == Some(true))
    }) {
        adapters.extend(instance.request_adapter(AdapterPreference::Software).ok());
    }
    for adapter in adapters {
        let Ok(device) = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        })) else {
            continue;
        };
        println!("{}: ray={}", adapter.name, device.capabilities().ray);
        if device.capabilities().ray {
            continue;
        }
        for (format, bytes) in [
            (ShaderFormat::Hlsl(63), SOURCE),
            (ShaderFormat::Dxil, LIBRARY),
        ] {
            let desc = ShaderDesc {
                label: None,
                format,
                bytes: Arc::from(bytes),
                entries: vec![ShaderEntryPoint {
                    name: "callable_raygen".into(),
                    stage: ShaderStage::RayGeneration,
                    workgroup_size: None,
                }],
                required_features: vec![],
            };
            assert!(matches!(
                device.shader_route(&desc),
                ShaderRoute::Unsupported
            ));
            assert_eq!(
                block(device.shader(desc)).err(),
                Some(Error::Unsupported("shader format/profile/ABI"))
            );
        }
        return;
    }
    eprintln!("SKIP: all available DX12 adapters report DXR support");
}

fn device() -> Option<Device<Dx12>> {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray {
        eprintln!("SKIP: DXR pipelines unavailable on the default adapter");
        return None;
    }
    Some(device)
}

fn layout(device: &Device<Dx12>) -> BindGroupLayout<Dx12> {
    let entry = |binding, ty, visibility| BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                entry(
                    0,
                    BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: RESULT_BYTES,
                        access: StorageAccess::ReadWrite,
                    },
                    vec![ShaderStage::RayGeneration],
                ),
                entry(
                    1,
                    BindingType::AccelerationStructure,
                    vec![ShaderStage::RayGeneration, ShaderStage::ClosestHit],
                ),
            ],
        })
        .unwrap()
}

fn shader(
    device: &Device<Dx12>,
    format: ShaderFormat,
    source: &[u8],
    exports: &[(&str, ShaderStage)],
) -> Result<Shader<Dx12>> {
    block(
        device.shader(ShaderDesc {
            label: None,
            format,
            bytes: Arc::from(source),
            entries: exports
                .iter()
                .map(|&(name, stage)| ShaderEntryPoint {
                    name: name.into(),
                    stage,
                    workgroup_size: None,
                })
                .collect(),
            required_features: vec![],
        }),
    )
}

fn exports(dispatch: Dispatch) -> &'static [(&'static str, ShaderStage)] {
    match dispatch {
        Dispatch::Callable => &[
            ("callable_raygen", ShaderStage::RayGeneration),
            ("callable_record", ShaderStage::Callable),
        ],
        Dispatch::Nested => &[
            ("nested_raygen", ShaderStage::RayGeneration),
            ("nested_miss", ShaderStage::Miss),
            ("nested_hit", ShaderStage::ClosestHit),
        ],
    }
}

fn pipeline_desc(
    device: &Device<Dx12>,
    group: &BindGroupLayout<Dx12>,
    dispatch: Dispatch,
    shader: Shader<Dx12>,
) -> RayPipelineDesc<Dx12> {
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[group],
            push_constants: &[],
        })
        .unwrap();
    let groups = exports(dispatch)
        .iter()
        .enumerate()
        .map(|(i, &(_, stage))| RayGroup {
            general: (stage != ShaderStage::ClosestHit).then_some(i as u32),
            closest_hit: (stage == ShaderStage::ClosestHit).then_some(i as u32),
            any_hit: None,
            intersection: None,
            local_constants: None,
        })
        .collect();
    RayPipelineDesc {
        layout,
        groups,
        shaders: exports(dispatch)
            .iter()
            .map(|&(entry, _)| PipelineStage {
                module: shader.clone(),
                entry: entry.into(),
                constants: vec![],
            })
            .collect(),
        max_recursion: match dispatch {
            Dispatch::Callable => 0,
            Dispatch::Nested => 2,
        },
        payload_bytes: 8,
        hit_attribute_bytes: 8,
        cache: None,
    }
}

fn record(
    device: &Device<Dx12>,
    lane: LaneId,
    encoder: &mut CommandEncoder<Dx12>,
    group_layout: &BindGroupLayout<Dx12>,
    scene: &AccelerationStructure<Dx12>,
    format: ShaderFormat,
    dispatch: Dispatch,
) -> (ReadbackTicket<Dx12>, ReadbackTicket<Dx12>) {
    let ray = device.ray().unwrap();
    let source = if matches!(format, ShaderFormat::Dxil) {
        LIBRARY
    } else {
        SOURCE
    };
    let library = shader(device, format, source, exports(dispatch)).unwrap();
    let desc = pipeline_desc(device, group_layout, dispatch, library);
    ray.pipeline_support(&desc).unwrap();
    let validation_pipeline = matches!((format, dispatch), (ShaderFormat::Dxil, Dispatch::Nested))
        .then(|| block(ray.create_pipeline(desc.clone())).unwrap());
    let pipeline = block(ray.create_pipeline(desc))
        .unwrap_or_else(|e| panic!("{format:?} {dispatch:?}: {e:?}"));
    let output = buffer(
        device,
        RESULT_BYTES,
        BufferUsage::STORAGE | BufferUsage::COPY_SRC | BufferUsage::COPY_DST,
    );
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: group_layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::StorageBufferView {
                        buffer: &output,
                        range: 0..RESULT_BYTES,
                        view: StorageBufferView::Raw,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Acceleration(scene),
                },
            ],
        })
        .unwrap();
    let table = shader_table(device, encoder, &pipeline, dispatch);
    if let Some(other_pipeline) = validation_pipeline {
        dispatch_validation::assert_refusals(device, lane, &pipeline, &other_pipeline, &table);
    }
    let write = BufferUses {
        stages: StageMask::RAY,
        accesses: AccessMask::SHADER_WRITE,
    };
    let copy = BufferUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    encoder
        .write_buffer(&output, 0, &dispatch_validation::SENTINEL)
        .unwrap();
    encoder
        .transition_resources(&[barrier(&output, RESULT_BYTES, NO_BUFFER_ACCESS, write)])
        .unwrap();
    ray.set_pipeline(encoder, &pipeline).unwrap();
    ray.set_bind_group(encoder, 0, &group, &[]).unwrap();
    for dims in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        ray.trace_support(&pipeline, &table, dims).unwrap();
        ray.trace(encoder, &pipeline, &table, dims).unwrap();
    }
    encoder
        .transition_resources(&[barrier(&output, RESULT_BYTES, write, copy)])
        .unwrap();
    let empty = encoder.readback_buffer(&output, 0..RESULT_BYTES).unwrap();
    encoder
        .transition_resources(&[barrier(&output, RESULT_BYTES, copy, write)])
        .unwrap();
    ray.trace_support(&pipeline, &table, DIMS).unwrap();
    ray.trace(encoder, &pipeline, &table, DIMS).unwrap();
    encoder
        .transition_resources(&[barrier(&output, RESULT_BYTES, write, copy)])
        .unwrap();
    (
        empty,
        encoder.readback_buffer(&output, 0..RESULT_BYTES).unwrap(),
    )
}

fn shader_table(
    device: &Device<Dx12>,
    encoder: &mut CommandEncoder<Dx12>,
    pipeline: &RayPipeline<Dx12>,
    dispatch: Dispatch,
) -> ShaderTable<Dx12> {
    let ray = device.ray().unwrap();
    let props = ray.shader_table_properties().unwrap();
    let id = u64::from(props.identifier_size);
    let record = align(id, props.record_alignment.into());
    let section = align(record, props.table_alignment.into());
    let size = section * exports(dispatch).len() as u64;
    let mut bytes = vec![0; size as usize];
    for index in 0..exports(dispatch).len() as u32 {
        let offset = (u64::from(index) * section) as usize;
        let identifier = ray.shader_group_identifier(pipeline, index).unwrap();
        bytes[offset..offset + identifier.len()].copy_from_slice(&identifier);
    }
    let buffer = buffer(
        device,
        size,
        BufferUsage::SHADER_TABLE | BufferUsage::COPY_DST,
    );
    encoder.write_buffer(&buffer, 0, &bytes).unwrap();
    encoder
        .transition_resources(&[barrier(
            &buffer,
            size,
            NO_BUFFER_ACCESS,
            BufferUses {
                stages: StageMask::RAY,
                accesses: AccessMask::RAY_TRACING_SHADER_DATA_READ,
            },
        )])
        .unwrap();
    let region = |offset, size, stride| ShaderTableRegion {
        buffer: buffer.clone(),
        offset,
        size,
        stride,
    };
    let raygen = region(0, record, record);
    match dispatch {
        Dispatch::Callable => ShaderTable {
            raygen,
            miss: None,
            hit: None,
            callable: Some(region(section, id, 0)),
        },
        Dispatch::Nested => ShaderTable {
            raygen,
            miss: Some(region(section, id, 0)),
            hit: Some(region(section * 2, id, 0)),
            callable: None,
        },
    }
}

const NO_BUFFER_ACCESS: BufferUses = BufferUses {
    stages: StageMask::EMPTY,
    accesses: AccessMask::EMPTY,
};

fn align(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

fn buffer(device: &Device<Dx12>, size: u64, usage: BufferUsage) -> Buffer<Dx12> {
    device
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage,
            memory: MemoryClass::Device,
        })
        .unwrap()
}

fn barrier(
    buffer: &Buffer<Dx12>,
    size: u64,
    from: BufferUses,
    to: BufferUses,
) -> ResourceTransition<'_, Dx12> {
    ResourceTransition::Buffer(BufferBarrier {
        target: BufferSlice {
            buffer,
            range: 0..size,
        },
        usage: StateTransition { from, to },
        ownership: None,
    })
}

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    // SAFETY: the plan has one command step for the list's recording lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 63_031,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: work belongs to this exact device and is bound once to its recording lane.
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
        panic!("shader-table commands rejected")
    };
    receipt.checkpoints.into_iter().next().unwrap().point
}
