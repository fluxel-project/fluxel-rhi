//! Mesh and task DXIL declaration-limit admission regressions.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::Dx12Instance;
use std::sync::Arc;

#[path = "support/mod.rs"]
mod support;
use support::block as block_on;

const MESH_128: &[u8] = include_bytes!("assets/mesh_limits/mesh_128.dxil");
const TASK_128: &[u8] = include_bytes!("assets/mesh_limits/task_128.dxil");
const MESH_PAYLOAD_128: &[u8] = include_bytes!("assets/mesh_limits/mesh_payload_128.dxil");

#[test]
fn mesh_and_task_declarations_enforce_128_thread_limit() {
    let device = block_on(Dx12Instance::new().unwrap().open_default()).unwrap();
    let Some(mesh_domain) = device.mesh() else {
        eprintln!("SKIP: mesh shader tier unavailable");
        return;
    };
    let limits = device
        .capabilities()
        .limits
        .mesh_shader_limits
        .expect("mesh domain publishes declaration limits");
    assert_eq!(limits.max_mesh_workgroup_invocations, 128);
    assert_eq!(limits.max_task_workgroup_invocations, 128);

    let module = |bytes, stage, workgroup_size| {
        block_on(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Dxil,
            bytes: Arc::from(bytes),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage,
                workgroup_size,
            }],
            required_features: vec![],
        }))
        .unwrap()
    };
    let layout = device
        .create_pipeline_layout(&PipelineLayoutDesc {
            label: None,
            groups: &[],
            push_constants: &[],
        })
        .unwrap();
    let desc = |task, mesh| MeshPipelineDesc {
        layout: layout.clone(),
        task,
        mesh: PipelineStage {
            module: mesh,
            entry: "main".into(),
            constants: vec![],
        },
        fragment: None,
        primitive: PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
            unclipped_depth: false,
            polygon_mode: PolygonMode::Fill,
            conservative: false,
        },
        targets: vec![],
        depth_stencil: None,
        multisample: MultisampleState {
            count: 1,
            mask: u64::from(u32::MAX),
            alpha_to_coverage_enabled: false,
        },
        cache: None,
    };
    let stage = |module| PipelineStage {
        module,
        entry: "main".into(),
        constants: vec![],
    };

    let mesh_128 = module(MESH_128, ShaderStage::Mesh, Some([128, 1, 1]));
    mesh_domain
        .pipeline_support(&desc(None, mesh_128.clone()))
        .unwrap();
    block_on(mesh_domain.create_pipeline(desc(None, mesh_128.clone()))).unwrap();
    // The DXIL artifact remains checked when the API declaration is absent.
    let mesh_native_threads = module(MESH_128, ShaderStage::Mesh, None);
    mesh_domain
        .pipeline_support(&desc(None, mesh_native_threads.clone()))
        .unwrap();
    block_on(mesh_domain.create_pipeline(desc(None, mesh_native_threads))).unwrap();

    for invalid in [[0, 1, 1], [129, 1, 1], [u32::MAX, 2, 1]] {
        let shader = module(MESH_128, ShaderStage::Mesh, Some(invalid));
        let candidate = desc(None, shader);
        assert_eq!(
            mesh_domain.pipeline_support(&candidate),
            Err(Error::InvalidRange),
            "mesh declaration {invalid:?}"
        );
        assert_eq!(
            block_on(mesh_domain.create_pipeline(candidate)).err(),
            Some(Error::InvalidRange),
            "mesh declaration creation {invalid:?}"
        );
    }

    let task_128 = module(TASK_128, ShaderStage::Task, Some([128, 1, 1]));
    let mesh_payload = module(MESH_PAYLOAD_128, ShaderStage::Mesh, Some([128, 1, 1]));
    mesh_domain
        .pipeline_support(&desc(Some(stage(task_128.clone())), mesh_payload.clone()))
        .unwrap();
    block_on(mesh_domain.create_pipeline(desc(Some(stage(task_128)), mesh_payload.clone())))
        .unwrap();
    let task_native_threads = module(TASK_128, ShaderStage::Task, None);
    mesh_domain
        .pipeline_support(&desc(
            Some(stage(task_native_threads.clone())),
            mesh_payload.clone(),
        ))
        .unwrap();
    block_on(
        mesh_domain.create_pipeline(desc(Some(stage(task_native_threads)), mesh_payload.clone())),
    )
    .unwrap();

    for invalid in [[0, 1, 1], [129, 1, 1], [u32::MAX, 2, 1]] {
        let task = module(TASK_128, ShaderStage::Task, Some(invalid));
        let candidate = desc(Some(stage(task)), mesh_payload.clone());
        assert_eq!(
            mesh_domain.pipeline_support(&candidate),
            Err(Error::InvalidRange),
            "task declaration {invalid:?}"
        );
        assert_eq!(
            block_on(mesh_domain.create_pipeline(candidate)).err(),
            Some(Error::InvalidRange),
            "task declaration creation {invalid:?}"
        );
    }
}
