//! Native DX12 perspective and affine fragment weights against a CPU reference.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block;

const WIDTH: u32 = 16;
const HEIGHT: u32 = 16;
const PITCH: u32 = WIDTH * 16;
const LAYER_BYTES: u64 = PITCH as u64 * HEIGHT as u64;
const FORMAT: TextureFormat = TextureFormat::Rgba32Float;
const SOURCE: &[u8] = include_bytes!("assets/barycentrics.hlsl");
const FRAGMENT: &[u8] = include_bytes!("assets/barycentrics_ps.dxil");
const MESH: &[u8] = include_bytes!("assets/barycentrics_ms.dxil");

fn shader_desc(
    format: ShaderFormat,
    bytes: &'static [u8],
    entry: &str,
    stage: ShaderStage,
    barycentrics: bool,
) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: entry.into(),
            stage,
            workgroup_size: None,
        }],
        required_features: if barycentrics {
            vec![SHADER_FEATURE_BARYCENTRICS.into()]
        } else {
            vec![]
        },
    }
}

fn stage(d: &Device<Dx12>, desc: ShaderDesc) -> PipelineStage<Dx12> {
    let entry = desc.entries[0].name.clone();
    PipelineStage {
        module: block(d.shader(desc)).unwrap(),
        entry,
        constants: vec![],
    }
}

fn assert_refused(d: &Device<Dx12>, desc: ShaderDesc) {
    assert!(matches!(d.shader_route(&desc), ShaderRoute::Unsupported));
    assert!(matches!(block(d.shader(desc)), Err(Error::Unsupported(_))));
}

#[test]
fn native_barycentrics_follow_affine_and_perspective_weights() {
    let d = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let hlsl = shader_desc(
        ShaderFormat::Hlsl(61),
        SOURCE,
        "ps",
        ShaderStage::Fragment,
        true,
    );
    let dxil = shader_desc(
        ShaderFormat::Dxil,
        FRAGMENT,
        "ps",
        ShaderStage::Fragment,
        true,
    );
    let mut undeclared = dxil.clone();
    undeclared.required_features.clear();
    let mut undeclared_hlsl = hlsl.clone();
    undeclared_hlsl.required_features.clear();
    for desc in [
        shader_desc(
            ShaderFormat::Hlsl(60),
            SOURCE,
            "ps",
            ShaderStage::Fragment,
            true,
        ),
        shader_desc(
            ShaderFormat::Hlsl(61),
            SOURCE,
            "vs",
            ShaderStage::Vertex,
            true,
        ),
        shader_desc(
            ShaderFormat::Wgsl,
            b"@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }",
            "fs",
            ShaderStage::Fragment,
            true,
        ),
    ] {
        assert_refused(&d, desc);
    }
    let supported = d.capabilities().shader_barycentrics;
    if !supported {
        assert_refused(&d, hlsl.clone());
        assert_refused(&d, dxil.clone());
        assert_refused(&d, undeclared.clone());
        if matches!(d.shader_route(&undeclared_hlsl), ShaderRoute::Unsupported) {
            eprintln!("SKIP: adapter lacks DX12 fragment barycentrics and HLSL 6.1");
            return;
        }
    }
    let vs = stage(
        &d,
        shader_desc(
            ShaderFormat::Hlsl(60),
            SOURCE,
            "vs",
            ShaderStage::Vertex,
            false,
        ),
    );
    let layout = d
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let targets = vec![
        Some(ColorTargetState {
            format: FORMAT,
            blend: None,
            write_mask: 15
        });
        2
    ];
    let primitive = PrimitiveState {
        topology: PrimitiveTopology::TriangleList,
        strip_index_format: None,
        front_face: FrontFace::Ccw,
        cull_mode: CullMode::None,
        unclipped_depth: false,
        polygon_mode: PolygonMode::Fill,
        conservative: false,
    };
    let multisample = MultisampleState {
        count: 1,
        mask: u64::from(u32::MAX),
        alpha_to_coverage_enabled: false,
    };
    let raster_desc = |ps| RasterPipelineDesc {
        label: None,
        layout: layout.clone(),
        vertex: vs.clone(),
        fragment: Some(ps),
        vertex_buffers: vec![],
        color_targets: targets.clone(),
        primitive,
        depth_stencil: None,
        multisample,
        multiview: None,
        cache: None,
    };
    if !supported {
        let compiled = block(d.raster_pipeline(raster_desc(stage(&d, undeclared_hlsl))));
        assert!(matches!(
            compiled,
            Err(Error::Unsupported("DX12 native fragment barycentrics"))
        ));
        eprintln!("SKIP: adapter lacks DX12 fragment barycentrics");
        return;
    }
    assert!(matches!(d.shader_route(&hlsl), ShaderRoute::Direct(_)));
    assert!(matches!(d.shader_route(&dxil), ShaderRoute::Direct(_)));
    assert!(matches!(
        d.shader_route(&undeclared),
        ShaderRoute::Direct(_)
    ));
    let native_ps = stage(&d, dxil);
    for (ordinal, label, ps) in [
        (0xba21, "HLSL raster", stage(&d, hlsl)),
        (0xba22, "DXIL raster", native_ps.clone()),
    ] {
        let pipeline = block(d.raster_pipeline(raster_desc(ps))).unwrap();
        let data = capture(&d, ordinal, |pass| {
            pass.set_pipeline(&pipeline).unwrap();
            pass.draw(0..3, 0..1).unwrap();
        });
        check_samples(label, &data);
    }
    if let Some(mesh) = d.mesh() {
        let pipeline = block(mesh.create_pipeline(MeshPipelineDesc {
            layout,
            task: None,
            mesh: stage(
                &d,
                shader_desc(ShaderFormat::Dxil, MESH, "ms", ShaderStage::Mesh, false),
            ),
            fragment: Some(native_ps),
            targets,
            primitive,
            depth_stencil: None,
            multisample,
            cache: None,
        }))
        .unwrap();
        let data = capture(&d, 0xba23, |pass| {
            mesh.bind_pipeline(pass, &pipeline).unwrap();
            mesh.dispatch(pass, [1, 1, 1]).unwrap();
        });
        check_samples("DXIL mesh", &data);
    } else {
        eprintln!("SKIP: adapter lacks DX12 mesh shaders");
    }
}

fn check_samples(label: &str, bytes: &[u8]) {
    let read = |target: usize, x: usize, y: usize| -> [f32; 4] {
        let offset = target * LAYER_BYTES as usize + y * PITCH as usize + x * 16;
        std::array::from_fn(|component| {
            let i = offset + component * 4;
            f32::from_ne_bytes(bytes[i..i + 4].try_into().unwrap())
        })
    };
    assert_eq!(read(0, 15, 15), [0.0; 4], "{label} perspective clear");
    assert_eq!(read(1, 15, 15), [0.0; 4], "{label} affine clear");
    // After the perspective divide and viewport transform, the vertices land
    // at (2, 2), (14, 2), and (2, 14). The clip W values are 1, 2, and 4.
    for (x, y) in [(5, 5), (8, 5), (4, 9)] {
        let u = (x as f32 + 0.5 - 2.0) / 12.0;
        let v = (y as f32 + 0.5 - 2.0) / 12.0;
        let affine = [1.0 - u - v, u, v];
        let weighted = [affine[0], u / 2.0, v / 4.0];
        let sum = weighted.iter().sum::<f32>();
        let perspective = weighted.map(|weight| weight / sum);
        let actual = [read(0, x, y), read(1, x, y)];
        for (got, want) in actual.iter().zip([perspective, affine]) {
            assert_eq!(got[3], 1.0, "{label} coverage at ({x}, {y})");
            for (&got, want) in got[..3].iter().zip(want) {
                assert!(
                    (got - want).abs() < 1e-4,
                    "{label} at ({x}, {y}): {got} != {want}"
                );
            }
        }
        println!(
            "{label} ({x}, {y}): perspective {:?}; affine {:?}",
            actual[0], actual[1]
        );
    }
}

fn capture(
    d: &Device<Dx12>,
    ordinal: u64,
    draw: impl FnOnce(&mut RasterPass<'_, Dx12>),
) -> Vec<u8> {
    let lane = d
        .lanes()
        .iter()
        .find(|lane| lane.class == LaneClass::Graphics)
        .unwrap()
        .id;
    let texture = d
        .create_texture(&TextureDesc {
            label: None,
            dimension: TextureDimension::D2,
            extent: [WIDTH, HEIGHT, 1],
            array_layers: 2,
            format: FORMAT,
            mip_levels: 1,
            samples: 1,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::COPY_SRC,
            view_formats: vec![],
        })
        .unwrap();
    let views = [0, 1].map(|layer| {
        d.create_view(
            &texture,
            &TextureViewDesc {
                format: FORMAT,
                dimension: TextureViewDimension::D2,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: layer..layer + 1,
            },
        )
        .unwrap()
    });
    let colors = views.each_ref().map(|view| {
        Some(ColorAttachment {
            view: AttachmentView::Texture(view),
            resolve_target: None,
            load: LoadOp::Clear(ClearColor::Float([0.0; 4])),
            store: StoreOp::Store,
        })
    });
    let mut e = d.encoder(lane).unwrap();
    let initial = TextureUses {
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
    let transition = |from, to, old, new| {
        ResourceTransition::Texture(TextureBarrier {
            target: Subresources {
                texture: &texture,
                aspects: TextureAspects::COLOR,
                mips: 0..1,
                layers: 0..2,
            },
            usage: StateTransition { from, to },
            layout: Some((old, new)),
            ownership: None,
        })
    };
    e.transition_resources(&[transition(
        initial,
        render,
        ImageLayout::Undefined,
        ImageLayout::ColorAttachment,
    )])
    .unwrap();
    let mut pass = e
        .begin_raster(&RasterPassDesc {
            label: None,
            colors: &colors,
            depth_stencil: None,
            render_area: Rect {
                x: 0,
                y: 0,
                width: WIDTH,
                height: HEIGHT,
            },
            multiview_mask: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            secondary_inheritance: None,
        })
        .unwrap();
    draw(&mut pass);
    pass.finish().unwrap();
    e.transition_resources(&[transition(
        render,
        copy,
        ImageLayout::ColorAttachment,
        ImageLayout::CopySrc,
    )])
    .unwrap();
    let size = 2 * LAYER_BYTES;
    let dst = d
        .create_buffer(&BufferDesc {
            label: None,
            size,
            usage: BufferUsage::COPY_DST | BufferUsage::MAP_READ,
            memory: MemoryClass::Readback,
        })
        .unwrap();
    for layer in 0..2 {
        e.texture_to_buffer(
            TextureRegion {
                texture: &texture,
                mip: 0,
                origin: [0, 0, layer],
                extent: [WIDTH, HEIGHT, 1],
                aspect: TextureAspects::COLOR,
            },
            &dst,
            TexelCopyBufferLayout {
                offset: LAYER_BYTES * u64::from(layer),
                bytes_per_row: PITCH,
                rows_per_image: HEIGHT,
            },
        )
        .unwrap();
    }
    let ticket = e.readback_buffer(&dst, 0..size).unwrap();
    let work = e.finish().unwrap();
    // SAFETY: the one recorded step executes on the same graphics lane.
    let plan = unsafe {
        SubmissionPlan::from_compiled(
            PlanId {
                device: d.id(),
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
    // SAFETY: the recording is submitted once with all caller-owned objects live.
    let outcome = unsafe {
        d.queue().submit(SubmitPacket {
            plan,
            steps: vec![BoundStep {
                step,
                payload: StepPayload::Commands(vec![work]),
            }],
            completion: CompletionRequest::End,
        })
    };
    let SubmitOutcome::Accepted(receipt) = outcome else {
        panic!("barycentric submission rejected")
    };
    let point = &receipt.checkpoints[0].point;
    block(d.wait_completion(point)).unwrap();
    // SAFETY: the awaited completion covers both color readbacks.
    unsafe { block(d.read_after(ticket, point)).unwrap().bytes }
}
