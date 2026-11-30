//! Indexed BLAS refit retains its captured indices after source mutation.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const QUERY: &[u8] = br#"
@group(0) @binding(0) var scene: acceleration_structure;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@compute @workgroup_size(1) fn main() {
  var query: ray_query;
  rayQueryInitialize(&query, scene, RayDesc(1u, 255u, 0.0, 10.0, vec3<f32>(0.0, 0.0, -1.0), vec3<f32>(0.0, 0.0, 1.0)));
  while (rayQueryProceed(&query)) {}
  let hit = rayQueryGetCommittedIntersection(&query);
  textureStore(output, vec2<i32>(0, 0), select(vec4<f32>(0.0, 1.0, 0.0, 1.0), vec4<f32>(1.0, 0.0, 0.0, 1.0), hit.kind == 1u));
}
"#;

#[test]
fn indexed_blas_refit_uses_captured_u16_and_u32_indices() {
    run(IndexFormat::Uint16);
    run(IndexFormat::Uint32);
}

fn run(format: IndexFormat) {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query {
        eprintln!("SKIP: ray query unavailable");
        return;
    }
    let ray = device.ray().unwrap();
    if !ray.supports_index_snapshots() {
        eprintln!("SKIP: indexed BLAS snapshots unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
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
    let vertices = buffer(72, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let index_width = match format {
        IndexFormat::Uint16 => 2,
        IndexFormat::Uint32 => 4,
    };
    let indices = buffer(
        3 * index_width,
        BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST | BufferUsage::COPY_SRC,
    );
    let index_source = AccelerationIndices {
        buffer: indices.clone(),
        offset: 0,
        count: 3,
        format,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&vertices, 0, &triangle_pair(4.0))
        .unwrap();
    encoder
        .write_buffer(&indices, 0, &index_bytes(format, [0, 1, 2]))
        .unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let state = |stages, accesses| BufferUses { stages, accesses };
    let transition = |buffer, size, from, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from, to },
            ownership: None,
        })
    };
    let accel_read = state(StageMask::ACCELERATION, AccessMask::ACCEL_READ);
    let accel_write = state(StageMask::ACCELERATION, AccessMask::ACCEL_WRITE);
    let copy_read = state(StageMask::COPY, AccessMask::COPY_READ);
    encoder
        .transition_resources(&[
            transition(&vertices, 72, empty, accel_read),
            transition(&indices, 3 * index_width, empty, copy_read),
        ])
        .unwrap();
    let snapshot = ray.snapshot_indices(&mut encoder, &index_source).unwrap();
    let blas_desc = AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::SnapshotTriangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 6,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: snapshot.clone(),
            opaque: true,
            transform: None,
        }]),
        fast_trace: true,
        allow_update: true,
    };
    let blas = ray.create_acceleration(&blas_desc).unwrap();
    let blas_sizes = ray.sizes(&blas_desc).unwrap();
    let blas_scratch = buffer(blas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    encoder
        .transition_resources(&[transition(
            &blas_scratch,
            blas_sizes.scratch_bytes,
            empty,
            accel_write,
        )])
        .unwrap();
    // The captured [0,1,2] initially addresses the triangle at x=4, so it
    // misses the later ray from x=0.  The original index buffer is then
    // changed to [3,4,5], which continues to select the x=4 triangle.
    ray.build(&mut encoder, &blas, &blas_scratch, &blas_desc)
        .unwrap();
    encoder
        .transition_resources(&[
            transition(&vertices, 72, accel_read, empty),
            transition(&indices, 3 * index_width, copy_read, empty),
        ])
        .unwrap();
    encoder
        .write_buffer(&vertices, 0, &triangle_pair(0.0))
        .unwrap();
    encoder
        .write_buffer(&indices, 0, &index_bytes(format, [3, 4, 5]))
        .unwrap();
    encoder
        .transition_resources(&[
            transition(&vertices, 72, empty, accel_read),
            transition(
                &blas_scratch,
                blas_sizes.scratch_bytes,
                accel_write,
                accel_write,
            ),
            ResourceTransition::Acceleration {
                target: &blas,
                before: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_WRITE,
                },
                after: AccessScope {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_READ | AccessMask::ACCEL_WRITE,
                },
            },
        ])
        .unwrap();
    // A green result means either the refit was skipped (old x=4 positions)
    // or it read the overwritten source indices.  Red proves both contracts.
    ray.update(&mut encoder, &blas, &blas_scratch, &blas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &blas,
            before: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_WRITE,
            },
            after: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_READ,
            },
        }])
        .unwrap();
    let tlas_desc = AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            mask: 255,
            custom_index: 0,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let tlas_sizes = ray.sizes(&tlas_desc).unwrap();
    let tlas_scratch = buffer(tlas_sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    encoder
        .transition_resources(&[transition(
            &tlas_scratch,
            tlas_sizes.scratch_bytes,
            empty,
            accel_write,
        )])
        .unwrap();
    ray.build(&mut encoder, &tlas, &tlas_scratch, &tlas_desc)
        .unwrap();
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas,
            before: AccessScope {
                stages: StageMask::ACCELERATION,
                accesses: AccessMask::ACCEL_WRITE,
            },
            after: AccessScope {
                stages: StageMask::COMPUTE,
                accesses: AccessMask::ACCEL_READ,
            },
        }])
        .unwrap();
    query_and_readback(&device, lane, encoder, &tlas);
}

fn query_and_readback(
    device: &Device<Dx12>,
    lane: LaneId,
    mut encoder: CommandEncoder<Dx12>,
    tlas: &AccelerationStructure<Dx12>,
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
    let pipeline_layout = device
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
                layout: pipeline_layout,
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
    let point = submit(device, lane, work);
    block(device.wait_completion(&point)).unwrap();
    // SAFETY: the submitted completion covers this readback ticket.
    let bytes = unsafe { block(device.read_after(ticket, &point)).unwrap().bytes };
    assert_eq!(&bytes[..4], &[255, 0, 0, 255]);
}

fn triangle_pair(first_x: f32) -> Vec<u8> {
    let values = [
        first_x - 1.0,
        -1.0,
        0.0,
        first_x + 1.0,
        -1.0,
        0.0,
        first_x,
        1.0,
        0.0,
        3.0,
        -1.0,
        0.0,
        5.0,
        -1.0,
        0.0,
        4.0,
        1.0,
        0.0,
    ];
    values.into_iter().flat_map(f32::to_ne_bytes).collect()
}

fn index_bytes(format: IndexFormat, values: [u32; 3]) -> Vec<u8> {
    match format {
        IndexFormat::Uint16 => values
            .into_iter()
            .flat_map(|value| u16::try_from(value).unwrap().to_ne_bytes())
            .collect(),
        IndexFormat::Uint32 => values.into_iter().flat_map(u32::to_ne_bytes).collect(),
    }
}

fn submit(device: &Device<Dx12>, lane: LaneId, work: RecordedWork<Dx12>) -> CompletionPoint<Dx12> {
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 181_802,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    match unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    } {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("snapshot-refit submission rejected"),
    }
}
