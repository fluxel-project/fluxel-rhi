//! Unit tests for mesh/task native limit publication helpers.

use super::*;

fn properties() -> vk::PhysicalDeviceMeshShaderPropertiesEXT<'static> {
    vk::PhysicalDeviceMeshShaderPropertiesEXT {
        max_mesh_work_group_count: [11, 13, 17],
        max_mesh_work_group_total_count: 1_001,
        max_mesh_work_group_size: [19, 23, 29],
        max_mesh_work_group_invocations: 2_003,
        max_mesh_output_vertices: 31,
        max_mesh_output_primitives: 37,
        max_mesh_output_layers: 41,
        max_mesh_output_memory_size: 2_009,
        max_mesh_payload_and_output_memory_size: 2_011,
        max_task_work_group_count: [43, 47, 53],
        max_task_work_group_total_count: 2_021,
        max_task_work_group_size: [59, 61, 67],
        max_task_work_group_invocations: 2_023,
        max_task_payload_size: 2_027,
        ..Default::default()
    }
}

#[test]
fn workgroup_limits_preserve_distinct_mesh_and_task_axes_and_totals() {
    let limits = workgroup_limits(&properties(), true);
    assert_eq!(limits.mesh.dispatch_count, [11, 13, 17]);
    assert_eq!(limits.mesh.dispatch_total, 1_001);
    assert_eq!(limits.mesh.local_size, [19, 23, 29]);
    let task = limits.task.expect("task limits");
    assert_eq!(task.dispatch_count, [43, 47, 53]);
    assert_eq!(task.dispatch_total, 2_021);
    assert_eq!(task.local_size, [59, 61, 67]);
}

#[test]
fn task_limits_are_hidden_when_task_shaders_are_not_enabled() {
    let limits = workgroup_limits(&properties(), false);
    assert!(limits.task.is_none());
    let shader = shader_limits(&properties(), false);
    assert_eq!(shader.max_task_workgroup_invocations, 0);
    assert_eq!(shader.max_task_payload_bytes, 0);
}

#[test]
fn shader_limits_preserve_native_mesh_and_task_declaration_limits() {
    let limits = shader_limits(&properties(), true);
    assert_eq!(limits.max_mesh_workgroup_invocations, 2_003);
    assert_eq!(limits.max_task_workgroup_invocations, 2_023);
    assert_eq!(limits.max_mesh_output_vertices, 31);
    assert_eq!(limits.max_mesh_output_primitives, 37);
    assert_eq!(limits.max_mesh_output_layers, 41);
    assert_eq!(limits.max_task_payload_bytes, 2_027);
    assert_eq!(limits.max_mesh_output_bytes, 2_009);
    assert_eq!(limits.max_task_payload_and_mesh_output_bytes, Some(2_011));
}

fn generated_mesh_words(local: [u32; 3], vertices: u32, primitives: u32) -> Vec<u32> {
    // Header, OpEntryPoint MeshEXT %7 "main", then literal execution modes.
    vec![
        0x0723_0203,
        0,
        0,
        0,
        0,
        (5 << 16) | 15,
        5365,
        7,
        0x6e69_616d,
        0,
        (6 << 16) | 16,
        7,
        17,
        local[0],
        local[1],
        local[2],
        (4 << 16) | 16,
        7,
        26,
        vertices,
        (4 << 16) | 16,
        7,
        5270,
        primitives,
    ]
}

#[test]
fn generated_mesh_shader_limits_check_local_and_output_declarations() {
    let good = generated_mesh_words([2, 3, 4], 5, 6);
    assert!(
        limits::validate_shader(
            &good,
            "main",
            api::ShaderStage::Mesh,
            [2, 3, 4],
            24,
            Some((5, 6)),
        )
        .is_ok()
    );
    let too_many_vertices = generated_mesh_words([2, 3, 4], 6, 6);
    assert!(matches!(
        limits::validate_shader(
            &too_many_vertices,
            "main",
            api::ShaderStage::Mesh,
            [2, 3, 4],
            24,
            Some((5, 6)),
        ),
        Err(Error::InvalidRange)
    ));
}

#[test]
fn dispatch_bounds_select_exact_stage_axes_and_preserve_zero_extents() {
    assert!(limits::dispatch_is_valid([11, 13, 17], [11, 13, 17], 2_431));
    assert!(!limits::dispatch_is_valid([12, 1, 1], [11, 13, 17], 2_431));
    assert!(!limits::dispatch_is_valid(
        [11, 13, 17],
        [11, 13, 17],
        2_430
    ));
    assert!(limits::dispatch_is_valid(
        [u32::MAX, u32::MAX, 0],
        [u32::MAX; 3],
        1
    ));
}
