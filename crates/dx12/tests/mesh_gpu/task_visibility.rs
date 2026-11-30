//! Amplification and mesh DXIL register visibility acceptance.

use super::*;

const TASK: &[u8] = include_bytes!("../assets/mesh_visibility/task.dxil");
const MESH: &[u8] = include_bytes!("../assets/mesh_visibility/mesh.dxil");
const MESH_INCOMPATIBLE_PAYLOAD: &[u8] =
    include_bytes!("../assets/mesh_visibility/mesh_incompatible_payload.dxil");
const PIXEL: &[u8] = include_bytes!("../assets/mesh/pixel.dxil");

#[test]
fn task_and_mesh_dxil_obey_active_storage_binding_visibility() {
    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().mesh {
        eprintln!("SKIP: mesh shader tier unavailable");
        return;
    }
    let shader = |bytes, stage| {
        block_on(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap()
    };
    let task = shader(TASK, ShaderStage::Task);
    let mesh_stage = shader(MESH, ShaderStage::Mesh);
    let fragment = shader(PIXEL, ShaderStage::Fragment);
    let make_layout = |visibility: Vec<ShaderStage>| {
        let group = device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility,
                    ty: BindingType::StorageBuffer {
                        dynamic_offset: false,
                        min_size: 4,
                        access: StorageAccess::Read,
                    },
                    count: BindingCount::One,
                    partially_bound: false,
                    nonuniform_indexing: false,
                }],
            })
            .unwrap();
        device
            .create_pipeline_layout_with_native_registers(
                &PipelineLayoutDesc {
                    label: None,
                    groups: &[&group],
                    push_constants: &[],
                },
                &[NativeBindingRegister {
                    group: 0,
                    binding: 0,
                    register: 0,
                }],
            )
            .unwrap()
    };
    let desc = |layout| MeshPipelineDesc {
        layout,
        task: Some(PipelineStage {
            module: task.clone(),
            entry: "main".into(),
            constants: vec![],
        }),
        mesh: PipelineStage {
            module: mesh_stage.clone(),
            entry: "main".into(),
            constants: vec![],
        },
        fragment: Some(PipelineStage {
            module: fragment.clone(),
            entry: "main".into(),
            constants: vec![],
        }),
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        targets: vec![Some(ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: None,
            write_mask: 15,
        })],
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        cache: None,
    };
    let mesh = device.mesh().unwrap();
    for visibility in [vec![ShaderStage::Task], vec![ShaderStage::Mesh]] {
        let stage = if visibility == [ShaderStage::Task] {
            "Mesh"
        } else {
            "Task"
        };
        let candidate = desc(make_layout(visibility));
        let expected = format!("DX12 binding 0:0 is not visible to {stage}");
        assert!(matches!(
            mesh.pipeline_support(&candidate),
            Err(Error::Shader(message)) if message == expected
        ));
        let rejected = block_on(mesh.create_pipeline(candidate));
        assert!(matches!(
            rejected,
            Err(Error::Shader(message)) if message == expected
        ));
    }
    let layout = make_layout(vec![ShaderStage::Task, ShaderStage::Mesh]);
    let pipeline = block_on(mesh.create_pipeline(desc(layout.clone()))).unwrap();

    let lane = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let input = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4,
            usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
            memory: MemoryClass::Device,
        })
        .unwrap();
    let group = device
        .create_bind_group(&BindGroupDesc {
            label: None,
            layout: layout.bind_group_layout(0).unwrap(),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: BindingResource::StorageBufferView {
                    buffer: &input,
                    range: 0..4,
                    view: StorageBufferView::Raw,
                },
            }],
        })
        .unwrap();
    let color = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [4, 4, 1],
            array_layers: 1,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let view = device
        .create_view(
            &color,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
        )
        .unwrap();
    let readback = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 1024,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let empty = TextureUses {
        stages: StageMask::EMPTY,
        accesses: AccessMask::EMPTY,
    };
    let render = TextureUses {
        stages: StageMask::COLOR_OUTPUT,
        accesses: AccessMask::COLOR_WRITE,
    };
    let copy = TextureUses {
        stages: StageMask::COPY,
        accesses: AccessMask::COPY_READ,
    };
    let mut encoder = device.encoder(lane).unwrap();
    encoder
        .write_buffer(&input, 0, &37u32.to_le_bytes())
        .unwrap();
    encoder
        .transition_resources(&[
            ResourceTransition::Buffer(BufferBarrier {
                target: BufferSlice {
                    buffer: &input,
                    range: 0..4,
                },
                usage: StateTransition {
                    from: BufferUses {
                        stages: StageMask::COPY,
                        accesses: AccessMask::COPY_WRITE,
                    },
                    to: BufferUses {
                        stages: StageMask::TASK | StageMask::MESH,
                        accesses: AccessMask::SHADER_READ,
                    },
                },
                ownership: None,
            }),
            ResourceTransition::Texture(TextureBarrier {
                target: Subresources {
                    texture: &color,
                    aspects: TextureAspects::COLOR,
                    mips: 0..1,
                    layers: 0..1,
                },
                usage: StateTransition {
                    from: empty,
                    to: render,
                },
                layout: Some((ImageLayout::Undefined, ImageLayout::ColorAttachment)),
                ownership: None,
            }),
        ])
        .unwrap();
    {
        let attachments = [Some(ColorAttachment {
            view: AttachmentView::Texture(&view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0, 0.0, 0.0, 1.0])),
            store: StoreOp::Store,
        })];
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &attachments,
                depth_stencil: None,
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: 4,
                    height: 4,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        mesh.bind_pipeline(&mut pass, &pipeline).unwrap();
        pass.set_bind_group(0, &group, &[]).unwrap();
        mesh.dispatch(&mut pass, [1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    encoder
        .transition_resources(&[ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &color,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition {
                from: render,
                to: copy,
            },
            layout: Some((ImageLayout::ColorAttachment, ImageLayout::CopySrc)),
            ownership: None,
        })])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &color,
                mip: 0,
                origin: [2, 2, 0],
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
    // The recorded command list, not user-owned handles, must retain every native
    // object required until the completion point retires this submission.
    drop(group);
    drop(pipeline);
    drop(view);
    drop(color);
    drop(input);
    // SAFETY: this one-step submission consumes work recorded for its graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal: 4096,
            },
            Arc::from([StepDesc {
                lane,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the packet supplies the recorded work for the plan's single step.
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
        panic!("mesh visibility submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block_on(device.wait_completion(point)).unwrap();
    // SAFETY: the completion point covers the copied texel ticket.
    let bytes = unsafe { block_on(device.read_after(ticket, point)).unwrap().bytes };
    assert_eq!(&bytes[0..4], &[255, 0, 0, 255]);
    println!("task and mesh visibility read back [255, 0, 0, 255]");
}

#[test]
fn task_mesh_pipeline_rejects_incompatible_payload_layouts() {
    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    if !device.capabilities().mesh {
        eprintln!("SKIP: mesh shader tier unavailable");
        return;
    }
    let shader = |bytes, stage| {
        block_on(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap()
    };
    let task = shader(TASK, ShaderStage::Task);
    let mesh_stage = shader(MESH_INCOMPATIBLE_PAYLOAD, ShaderStage::Mesh);
    let fragment = shader(PIXEL, ShaderStage::Fragment);
    let layout = device.create_pipeline_layout(&PipelineLayoutDesc {
        label: None,
        groups: &[],
        push_constants: &[],
    }).unwrap();
    let descriptor = MeshPipelineDesc {
        layout,
        task: Some(PipelineStage { module: task, entry: "main".into(), constants: vec![] }),
        mesh: PipelineStage { module: mesh_stage, entry: "main".into(), constants: vec![] },
        fragment: Some(PipelineStage { module: fragment, entry: "main".into(), constants: vec![] }),
        primitive: PrimitiveState { topology: PrimitiveTopology::TriangleList, strip_index_format: None, front_face: FrontFace::Ccw, cull_mode: CullMode::None, unclipped_depth: false, polygon_mode: PolygonMode::Fill, conservative: false },
        targets: vec![Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: 15 })],
        depth_stencil: None,
        multisample: MultisampleState { count: 1, mask: u64::from(u32::MAX), alpha_to_coverage_enabled: false },
        cache: None,
    };
    let result = block_on(device.mesh().unwrap().create_pipeline(descriptor));
    assert!(matches!(result, Err(Error::Shader(_))), "incompatible task/mesh payload was accepted");
}
