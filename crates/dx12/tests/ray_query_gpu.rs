//! Real GPU inline ray query: the first ray hits and the second misses.
#![cfg(all(windows, feature = "hardware-tests"))]
use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "ray_query_gpu/mod.rs"]
mod fixture;
#[path = "support/mod.rs"]
mod support;

use fixture::QueryRoute;
use support::block as block_on;

#[test]
fn inline_ray_query_hits_and_misses() {
    run_query(QueryRoute::Scalar);
}

#[test]
fn inline_ray_query_consumes_acceleration_array() {
    run_query(QueryRoute::FixedArray);
}

#[test]
fn inline_ray_query_consumes_runtime_acceleration_array() {
    run_query(QueryRoute::RuntimeArray);
}

#[test]
fn inline_ray_query_consumes_partially_bound_acceleration_array() {
    run_query(QueryRoute::PartiallyBoundArray);
}

#[test]
fn hlsl_inline_ray_query_consumes_fixed_acceleration_array() {
    run_query(QueryRoute::HlslFixedArray);
}

#[test]
fn hlsl_inline_ray_query_consumes_runtime_acceleration_array() {
    run_query(QueryRoute::HlslRuntimeArray);
}

#[test]
fn wgsl_inline_ray_query_consumes_fixed_acceleration_array() {
    run_query(QueryRoute::WgslFixedArray);
}

#[test]
fn wgsl_inline_ray_query_consumes_runtime_acceleration_array() {
    run_query(QueryRoute::WgslRuntimeArray);
}

#[test]
fn runtime_tlas_array_must_be_final_layout_entry() {
    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device
        .capabilities()
        .runtime_sized_acceleration_structure_binding_arrays
    {
        return;
    }
    let result = device.create_bind_group_layout(&BindGroupLayoutDesc {
        label: None,
        entries: vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: vec![ShaderStage::Compute],
                ty: BindingType::AccelerationStructure,
                count: BindingCount::RuntimeSized { max_count: 2 },
                partially_bound: false,
                nonuniform_indexing: true,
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
    });
    assert!(matches!(result, Err(Error::InvalidState)));

    let zero_capacity = device.create_bind_group_layout(&BindGroupLayoutDesc {
        label: None,
        entries: vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: vec![ShaderStage::Compute],
            ty: BindingType::AccelerationStructure,
            count: BindingCount::RuntimeSized { max_count: 0 },
            partially_bound: false,
            nonuniform_indexing: true,
        }],
    });
    assert!(matches!(zero_capacity, Err(Error::InvalidRange)));

    if !device.capabilities().native_binding_registers {
        return;
    }
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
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
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: vec![ShaderStage::Compute],
                    ty: BindingType::AccelerationStructure,
                    count: BindingCount::RuntimeSized { max_count: 2 },
                    partially_bound: false,
                    nonuniform_indexing: true,
                },
            ],
        })
        .unwrap();
    let desc = PipelineLayoutDesc {
        label: None,
        groups: &[&layout],
        push_constants: &[],
    };
    // Explicit mappings must cover every logical binding; otherwise a source
    // lane cannot silently inherit a mismatched default register assignment.
    assert!(matches!(
        device.create_pipeline_layout_with_native_registers(
            &desc,
            &[NativeBindingRegister {
                group: 0,
                binding: 1,
                register: 0,
            }],
        ),
        Err(Error::InvalidState)
    ));
}

fn run_query(route: QueryRoute) {
    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().ray_query {
        eprintln!("SKIP: DXR 1.1 and shader model 6.5 unavailable");
        return;
    }
    if route.array() && !device.capabilities().binding_arrays {
        return;
    }
    if route.array() && !device.capabilities().acceleration_structure_binding_arrays {
        eprintln!("SKIP: acceleration structure descriptor arrays unavailable");
        return;
    }
    if route.runtime_array()
        && !device
            .capabilities()
            .runtime_sized_acceleration_structure_binding_arrays
    {
        eprintln!("SKIP: runtime-sized acceleration structure arrays unavailable");
        return;
    }
    if route == QueryRoute::PartiallyBoundArray
        && !device
            .capabilities()
            .partially_bound_acceleration_structure_binding_arrays
    {
        eprintln!("SKIP: partially bound acceleration structure arrays unavailable");
        return;
    }
    if matches!(
        route,
        QueryRoute::RuntimeArray | QueryRoute::HlslRuntimeArray
    ) && !device.capabilities().native_binding_registers
    {
        eprintln!("SKIP: explicit native register assignments unavailable");
        return;
    }
    let lane = device
        .lanes()
        .iter()
        .find(|l| l.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let ray = device
        .ray()
        .expect("ray query requires acceleration structure support");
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
    let vertices = buffer(36, BufferUsage::ACCEL_BUILD_INPUT | BufferUsage::COPY_DST);
    let blas_desc = AccelerationDesc {
        input: AccelerationInput::Blas(vec![AccelerationGeometry::Triangles {
            vertices: vertices.clone(),
            vertex_offset: 0,
            vertex_count: 3,
            vertex_format: VertexFormat::Float32(3),
            stride: 12,
            indices: None,
            opaque: true,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let blas = ray.create_acceleration(&blas_desc).unwrap();
    let tlas_desc = AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            transform: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
            mask: 255,
            custom_index: 0,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let tlas = ray.create_acceleration(&tlas_desc).unwrap();
    let tlas2_desc = AccelerationDesc {
        input: AccelerationInput::Tlas(vec![AccelerationInstance {
            blas: blas.clone(),
            // Keep the second populated array slot hit-visible.  The partial
            // route replaces this element with a native null AS descriptor,
            // making its second lane a definite miss.
            transform: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
            mask: 255,
            custom_index: 1,
            shader_table_offset: 0,
            flags: AccelerationInstanceFlags::TRIANGLE_CULL_DISABLE,
        }]),
        fast_trace: true,
        allow_update: false,
    };
    let tlas2 = ray.create_acceleration(&tlas2_desc).unwrap();
    let bs = ray.sizes(&blas_desc).unwrap();
    let ts = ray.sizes(&tlas_desc).unwrap();
    let bscratch = buffer(bs.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let tscratch = buffer(ts.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let t2sizes = ray.sizes(&tlas2_desc).unwrap();
    let t2scratch = buffer(t2sizes.scratch_bytes, BufferUsage::ACCEL_SCRATCH);
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [2, 1, 1],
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
    let bindings = block_on(fixture::create(&device, route, &tlas, &tlas2, &view)).unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 256,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let mut encoder = device.encoder(lane).unwrap();
    let bytes: Vec<_> = [-1f32, -1., 0., 1., -1., 0., 0., 1., 0.]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    encoder.write_buffer(&vertices, 0, &bytes).unwrap();
    let empty = BufferUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let barrier = |buffer, size, to| {
        ResourceTransition::Buffer(BufferBarrier {
            target: BufferSlice {
                buffer,
                range: 0..size,
            },
            usage: StateTransition { from: empty, to },
            ownership: None,
        })
    };
    encoder
        .transition_resources(&[
            barrier(
                &vertices,
                36,
                BufferUses {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_READ,
                },
            ),
            barrier(
                &bscratch,
                bs.scratch_bytes,
                BufferUses {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_WRITE,
                },
            ),
            barrier(
                &tscratch,
                ts.scratch_bytes,
                BufferUses {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_WRITE,
                },
            ),
            barrier(
                &t2scratch,
                t2sizes.scratch_bytes,
                BufferUses {
                    stages: StageMask::ACCELERATION,
                    accesses: AccessMask::ACCEL_WRITE,
                },
            ),
        ])
        .unwrap();
    ray.build(&mut encoder, &blas, &bscratch, &blas_desc)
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
    ray.build(&mut encoder, &tlas, &tscratch, &tlas_desc)
        .unwrap();
    ray.build(&mut encoder, &tlas2, &t2scratch, &tlas2_desc)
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
    encoder
        .transition_resources(&[ResourceTransition::Acceleration {
            target: &tlas2,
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
    let compute = device.compute().unwrap();
    let mut pass = compute.begin(&mut encoder).unwrap();
    pass.set_pipeline(&bindings.pipeline).unwrap();
    pass.set_bind_group(0, &bindings.group, &[]).unwrap();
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
                extent: [2, 1, 1],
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
    if route.array() {
        // The recorded work and bind group must retain both distinct TLAS
        // values plus the BLAS/build inputs after caller handles are released.
        drop(bindings);
        drop(view);
        drop(texture);
        drop(tlas);
        drop(tlas2);
        drop(blas);
        drop(bscratch);
        drop(tscratch);
        drop(t2scratch);
        drop(vertices);
    }
    // SAFETY: one submitted command step matches the recording device and lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 755499,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the submitted recording and retained resources remain valid until completion.
    let result = unsafe {
        device.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let point = match result {
        SubmitOutcome::Accepted(receipt) => receipt.checkpoints.into_iter().next().unwrap().point,
        _ => panic!("submission rejected"),
    };
    block_on(device.wait_completion(&point)).unwrap();
    // SAFETY: the waited completion covers the readback operation.
    let bytes = unsafe { block_on(device.read_after(ticket, &point)).unwrap().bytes };
    let expected = match route {
        // The omitted array element must become a null acceleration-structure
        // descriptor, not a stale descriptor from the populated fixed route.
        QueryRoute::PartiallyBoundArray => &[255, 0, 0, 255, 0, 255, 0, 255][..],
        QueryRoute::Scalar => &[255, 0, 0, 255, 0, 255, 0, 255][..],
        QueryRoute::FixedArray
        | QueryRoute::RuntimeArray
        | QueryRoute::HlslFixedArray
        | QueryRoute::HlslRuntimeArray
        | QueryRoute::WgslFixedArray
        | QueryRoute::WgslRuntimeArray => &[255, 0, 0, 255, 0, 0, 255, 255][..],
    };
    assert_eq!(&bytes[..8], expected);
}
