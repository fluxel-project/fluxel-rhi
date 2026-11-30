//! Compare ordinary mesh descriptor support with native PSO creation.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "support/linkage.rs"]
mod linkage;
#[path = "support/mod.rs"]
mod support;
use support::block;

const STAGES: [(ShaderStage, &[u8], &[u8]); 3] = [
    (
        ShaderStage::Mesh,
        include_bytes!("assets/mesh_limits/mesh_payload_128.dxil"),
        include_bytes!("assets/mesh_limits/mesh_payload_128.hlsl"),
    ),
    (
        ShaderStage::Task,
        include_bytes!("assets/mesh_limits/task_128.dxil"),
        include_bytes!("assets/mesh_limits/task_128.hlsl"),
    ),
    (
        ShaderStage::Fragment,
        include_bytes!("assets/mesh/pixel.dxil"),
        include_bytes!("assets/mesh/pixel.hlsl"),
    ),
];

fn device() -> Device<Dx12> {
    block(Dx12Instance::new().unwrap().open_default()).unwrap()
}

fn stage(
    device: &Device<Dx12>,
    stage: ShaderStage,
    format: ShaderFormat,
    bytes: &[u8],
    entry: &str,
) -> PipelineStage<Dx12> {
    let module = block(device.shader(shader_desc(stage, format, bytes, entry))).unwrap();
    PipelineStage {
        module,
        entry: entry.into(),
        constants: vec![],
    }
}

fn shader_desc(stage: ShaderStage, format: ShaderFormat, bytes: &[u8], entry: &str) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: entry.into(),
            stage,
            workgroup_size: None,
        }],
        required_features: vec![],
    }
}

fn descriptor(device: &Device<Dx12>) -> MeshPipelineDesc<Dx12> {
    let [mesh, task, fragment] =
        STAGES.map(|(kind, dxil, _)| stage(device, kind, ShaderFormat::Dxil, dxil, "main"));
    MeshPipelineDesc {
        layout: device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[],
                push_constants: &[],
            })
            .unwrap(),
        task: Some(task),
        mesh,
        fragment: Some(fragment),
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
            mask: u32::MAX.into(),
            alpha_to_coverage_enabled: false,
        },
        cache: None,
    }
}

fn stage_slot(desc: &mut MeshPipelineDesc<Dx12>, stage: ShaderStage) -> &mut PipelineStage<Dx12> {
    match stage {
        ShaderStage::Mesh => &mut desc.mesh,
        ShaderStage::Task => desc.task.as_mut().unwrap(),
        ShaderStage::Fragment => desc.fragment.as_mut().unwrap(),
        _ => unreachable!("the fixture only contains mesh, task and fragment stages"),
    }
}

fn check(
    domain: &MeshDomain<'_, Dx12>,
    desc: MeshPipelineDesc<Dx12>,
    expected: Result<()>,
    label: &str,
) {
    assert_eq!(domain.pipeline_support(&desc), expected, "{label}: support");
    assert_eq!(
        block(domain.create_pipeline(desc)).map(drop),
        expected,
        "{label}: creation"
    );
}

#[test]
fn mesh_queries_and_creation_agree_on_provenance_and_stage_admission() {
    let device = device();
    let Some(domain) = device.mesh() else {
        eprintln!("SKIP: mesh shader tier unavailable");
        return;
    };
    let valid = descriptor(&device);
    check(
        &domain,
        valid.clone(),
        Ok(()),
        "same-device task, mesh and fragment",
    );

    let foreign = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let mut foreign_desc = descriptor(&foreign);
    let mut candidate = valid.clone();
    candidate.layout = foreign_desc.layout.clone();
    check(
        &domain,
        candidate,
        Err(Error::WrongDevice),
        "foreign layout",
    );
    let mut candidate = valid.clone();
    candidate.cache = Some(foreign.create_pipeline_cache(None).unwrap());
    check(&domain, candidate, Err(Error::WrongDevice), "foreign cache");

    for (kind, _, hlsl) in STAGES {
        let mut candidate = valid.clone();
        *stage_slot(&mut candidate, kind) = stage_slot(&mut foreign_desc, kind).clone();
        check(
            &domain,
            candidate,
            Err(Error::WrongDevice),
            &format!("foreign {kind:?} shader"),
        );

        let mut candidate = valid.clone();
        stage_slot(&mut candidate, kind).entry = "missing".into();
        check(
            &domain,
            candidate,
            Err(Error::InvalidState),
            &format!("missing {kind:?} entry"),
        );

        let mut candidate = valid.clone();
        let other = if kind == ShaderStage::Mesh {
            valid.fragment.as_ref().unwrap().clone()
        } else {
            valid.mesh.clone()
        };
        *stage_slot(&mut candidate, kind) = other;
        check(
            &domain,
            candidate,
            Err(Error::InvalidState),
            &format!("wrong stage for {kind:?}"),
        );

        if kind == ShaderStage::Fragment {
            let mut candidate = valid.clone();
            candidate.fragment = Some(stage(&device, kind, ShaderFormat::Hlsl(60), hlsl, "main"));
            check(
                &domain,
                candidate,
                Err(Error::Unsupported(
                    "DX12 mesh pipeline requires DXIL shader stages",
                )),
                "source fragment shader",
            );
        } else {
            let desc = shader_desc(kind, ShaderFormat::Hlsl(65), hlsl, "main");
            assert!(
                matches!(device.shader_route(&desc), ShaderRoute::Unsupported),
                "{kind:?}"
            );
            assert_eq!(
                block(device.shader(desc)).err(),
                Some(Error::Unsupported("shader format/profile/ABI")),
                "source {kind:?} shader must reject before a pipeline descriptor can use it"
            );
        }
    }

    for index in [IndexFormat::Uint16, IndexFormat::Uint32] {
        let mut candidate = valid.clone();
        candidate.primitive.strip_index_format = Some(index);
        check(
            &domain,
            candidate,
            Err(Error::Unsupported("DX12 mesh pipeline state")),
            "strip restart",
        );
    }

    if device.capabilities().binding_arrays {
        let entry = |binding, count| BindGroupLayoutEntry {
            binding,
            count,
            visibility: vec![ShaderStage::Fragment],
            ty: BindingType::SampledTexture {
                sample: TextureSampleType::Float,
                dimension: TextureViewDimension::D2,
                multisampled: false,
            },
            partially_bound: false,
            nonuniform_indexing: false,
        };
        for (binding, expected) in [
            (2, Ok(())),
            (
                1,
                Err(Error::Unsupported("DX12 DXIL descriptor register overlap")),
            ),
        ] {
            let group = device
                .create_bind_group_layout(&BindGroupLayoutDesc {
                    label: None,
                    entries: vec![
                        entry(0, BindingCount::Fixed(2)),
                        entry(binding, BindingCount::One),
                    ],
                })
                .unwrap();
            let mut candidate = valid.clone();
            candidate.layout = device
                .create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[&group],
                    push_constants: &[],
                })
                .unwrap();
            check(
                &domain,
                candidate,
                expected,
                &format!("native SRV binding {binding} after two-slot range"),
            );
        }
    } else {
        eprintln!("SKIP: descriptor arrays unavailable for native register overlap");
    }
    println!("mesh descriptor comparisons passed for all three stage slots");
}

#[test]
fn mesh_creation_checks_native_shader_linkage() {
    let id = windows::Win32::Graphics::Direct3D12::D3D12_MESSAGE_ID_CREATEGRAPHICSPIPELINESTATE_SHADER_LINKAGE_SEMANTICNAME_NOT_FOUND.0;
    linkage::check("mesh_creation_checks_native_shader_linkage", id, || {
        let device = device();
        let Some(domain) = device.mesh() else {
            eprintln!("SKIP: mesh shader tier unavailable");
            return;
        };
        let mut mismatch = descriptor(&device);
        // The mesh DXIL outputs SV_Position only. The fragment DXIL also
        // requires LOCATION0. Both individual stages pass admission.
        mismatch.fragment = Some(stage(
            &device,
            ShaderStage::Fragment,
            ShaderFormat::Dxil,
            include_bytes!("assets/vertex_formats.ps.dxil"),
            "ps_main",
        ));
        assert_eq!(domain.pipeline_support(&mismatch), Ok(()));
        let error = block(domain.create_pipeline(mismatch)).err();
        assert!(
            matches!(&error, Some(Error::Backend(message)) if message.starts_with("Direct3D 12:")),
            "native mesh linkage must fail at PSO creation: {error:?}"
        );
    });
}
