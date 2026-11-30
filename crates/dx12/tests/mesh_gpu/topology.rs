//! Native mesh line and triangle topology admission and pixel readback.

use super::*;
use fluxel_rhi_dx12::Dx12;

#[test]
fn mesh_output_topology_queries_match_pipelines_and_readback() {
    use PrimitiveTopology::{LineList, LineStrip, PointList, TriangleList, TriangleStrip};

    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(mesh) = device.mesh() else {
        println!("SKIP: DX12 mesh tier unavailable");
        return;
    };
    let graphics = device
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let shader = |bytes: &'static [u8], stage, name: &str| {
        block_on(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: name.into(),
                stage,
                workgroup_size: None,
            }],
            required_features: vec![],
        }))
        .unwrap()
    };
    let line = shader(
        include_bytes!("../assets/mesh/line.dxil"),
        ShaderStage::Mesh,
        "main",
    );
    let triangle = shader(
        include_bytes!("../assets/mesh/mesh.dxil"),
        ShaderStage::Mesh,
        "main",
    );
    let pixel = shader(
        include_bytes!("../assets/mesh/pixel.dxil"),
        ShaderStage::Fragment,
        "main",
    );
    let stage = |module: &Shader<Dx12>| PipelineStage {
        module: module.clone(),
        entry: "main".into(),
        constants: vec![],
    };
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let desc = |topology, module| MeshPipelineDesc {
        layout: layout.clone(),
        task: None,
        mesh: stage(module),
        fragment: Some(stage(&pixel)),
        primitive: PrimitiveState {
            topology,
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
    for topology in [PointList, LineStrip, TriangleStrip] {
        assert!(matches!(
            mesh.topology_support(topology),
            Support::Unsupported("DX12 mesh output topology")
        ));
        let descriptor = desc(topology, &line);
        let expected = Error::Unsupported("DX12 mesh output topology");
        assert_eq!(mesh.pipeline_support(&descriptor), Err(expected.clone()));
        assert_eq!(
            block_on(mesh.create_pipeline(descriptor)).err(),
            Some(expected)
        );
    }
    for (topology, module) in [(LineList, &triangle), (TriangleList, &line)] {
        assert!(matches!(
            mesh.topology_support(topology),
            Support::Supported(())
        ));
        let descriptor = desc(topology, module);
        let expected = Error::Shader("DX12 mesh topology differs from its pipeline".into());
        assert_eq!(mesh.pipeline_support(&descriptor), Err(expected.clone()));
        assert_eq!(
            block_on(mesh.create_pipeline(descriptor)).err(),
            Some(expected)
        );
    }
    if !device.capabilities().mesh_multiview {
        let candidate = desc(TriangleList, &triangle);
        mesh.pipeline_support(&candidate).unwrap();
        assert_eq!(
            block_on(mesh.create_multiview_pipeline(candidate, 2, None)).err(),
            Some(Error::Unsupported("mesh multiview"))
        );
        println!("mesh multiview rejected by the device capability gate");
    }
    for (ordinal, topology, module) in [(1, LineList, &line), (2, TriangleList, &triangle)] {
        assert!(matches!(
            mesh.topology_support(topology),
            Support::Supported(())
        ));
        let descriptor = desc(topology, module);
        mesh.pipeline_support(&descriptor).unwrap();
        let pipeline = block_on(mesh.create_pipeline(descriptor)).unwrap();
        let [inside, above] = readback(&device, graphics, pipeline, ordinal);
        assert_eq!(inside, [255, 0, 0, 255], "{topology:?}");
        assert_eq!(
            above,
            if matches!(topology, LineList) {
                [0, 0, 0, 255]
            } else {
                [255, 0, 0, 255]
            }
        );
        println!("{topology:?}: center {inside:?}, above {above:?}");
    }
    let max_output = shader(
        include_bytes!("../assets/mesh/budget.ms.dxil"),
        ShaderStage::Mesh,
        "mesh",
    );
    let task = shader(
        include_bytes!("../assets/mesh/budget.as.dxil"),
        ShaderStage::Task,
        "task",
    );
    let mut candidate = desc(TriangleList, &max_output);
    candidate.mesh.entry = "mesh".into();
    candidate.task = Some(PipelineStage {
        module: task,
        entry: "task".into(),
        constants: vec![],
    });
    mesh.pipeline_support(&candidate).unwrap();
    let pipeline = block_on(mesh.create_pipeline(candidate)).unwrap();
    let [center, above] = readback(&device, graphics, pipeline, 3);
    assert_eq!([center, above], [[255, 0, 0, 255]; 2]);
    println!("47 KiB combined task payload and mesh output budget: {center:?}");
}

fn readback(
    device: &Device<Dx12>,
    graphics: LaneId,
    pipeline: MeshPipeline<Dx12>,
    ordinal: u64,
) -> [[u8; 4]; 2] {
    let texture = device
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [16, 16, 1],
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
    let output = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 4096,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    let uses = |stages, accesses| TextureUses { stages, accesses };
    let empty = uses(StageMask::EMPTY, AccessMask::EMPTY);
    let render = uses(StageMask::COLOR_OUTPUT, AccessMask::COLOR_WRITE);
    let copy = uses(StageMask::COPY, AccessMask::COPY_READ);
    let barrier = |from, to, layout| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..1,
            },
            usage: StateTransition { from, to },
            layout: Some(layout),
            ownership: None,
        })
    };
    let mut encoder = device.encoder(graphics).unwrap();
    encoder
        .transition_resources(&[barrier(
            empty,
            render,
            (ImageLayout::Undefined, ImageLayout::ColorAttachment),
        )])
        .unwrap();
    let attachments = [Some(ColorAttachment {
        view: AttachmentView::Texture(&view),
        resolve_target: None,
        load: LoadOp::Clear(ClearColor::Float([0., 0., 0., 1.])),
        store: StoreOp::Store,
    })];
    {
        let domain = device.mesh().unwrap();
        let mut pass = encoder
            .begin_raster(&RasterPassDesc {
                label: None,
                colors: &attachments,
                depth_stencil: None,
                render_area: Rect {
                    x: 0,
                    y: 0,
                    width: 16,
                    height: 16,
                },
                multiview_mask: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                secondary_inheritance: None,
            })
            .unwrap();
        domain.bind_pipeline(&mut pass, &pipeline).unwrap();
        domain.dispatch(&mut pass, [1, 1, 1]).unwrap();
        pass.finish().unwrap();
    }
    drop(pipeline);
    encoder
        .transition_resources(&[barrier(
            render,
            copy,
            (ImageLayout::ColorAttachment, ImageLayout::CopySrc),
        )])
        .unwrap();
    encoder
        .texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, 0],
                extent: [16, 16, 1],
                aspect: TextureAspects::COLOR,
            },
            &output,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: 256,
                rows_per_image: 16,
            },
        )
        .unwrap();
    let ticket = encoder.readback_buffer(&output, 0..4096).unwrap();
    let work = encoder.finish().unwrap();
    // SAFETY: the only command step matches the recording's device and lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: device.id(),
                ordinal,
            },
            Arc::from([StepDesc {
                lane: graphics,
                kind: StepKind::Commands,
                waits: vec![],
            }]),
        )
    };
    let step = plan.step(0);
    // SAFETY: the packet consumes the finished recording once on that graphics lane.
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
        panic!("mesh topology submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block_on(device.wait_completion(point)).unwrap();
    // SAFETY: the awaited checkpoint covers the copy and its readback ticket.
    let bytes = unsafe { block_on(device.read_after(ticket, point)).unwrap().bytes };
    [8, 4].map(|y| {
        let offset = y * 256 + 8 * 4;
        bytes[offset..offset + 4].try_into().unwrap()
    })
}
