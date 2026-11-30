//! Pure PSV mesh/task declaration-limit parsing regressions.

use super::*;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_SHVER_AMPLIFICATION_SHADER, D3D12_SHVER_MESH_SHADER,
};

fn limits() -> MeshShaderLimits {
    MeshShaderLimits {
        max_mesh_workgroup_invocations: 128,
        max_task_workgroup_invocations: 128,
        max_mesh_output_vertices: 3,
        max_mesh_output_primitives: 1,
        max_mesh_output_layers: 8,
        max_task_payload_bytes: 16,
        max_mesh_output_bytes: 32 * 1024,
        max_task_payload_and_mesh_output_bytes: Some(47 * 1024),
    }
}

fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn kind(stage: ShaderStage) -> u32 {
    match stage {
        ShaderStage::Mesh => D3D12_SHVER_MESH_SHADER.0 as u32,
        ShaderStage::Task => D3D12_SHVER_AMPLIFICATION_SHADER.0 as u32,
        _ => unreachable!("only mesh/task PSV fixtures are valid"),
    }
}

fn fixture(
    stage: ShaderStage,
    threads: [u32; 3],
    vertices: u16,
    primitives: u16,
    payload: u32,
) -> Vec<u8> {
    // The validator only consumes the first 48 bytes of the PSV runtime
    // information. These facts deliberately stay in this parser fixture and
    // are never submitted to a native driver.
    let mut runtime = vec![0; INFO2_BYTES];
    runtime[0..4].copy_from_slice(&payload.to_le_bytes());
    runtime[8..12].copy_from_slice(&payload.to_le_bytes());
    let output = u32::from(vertices) | (u32::from(primitives) << 16);
    runtime[12..16].copy_from_slice(&output.to_le_bytes());
    runtime[MESH_TOPOLOGY_OFFSET] = 2;
    for (index, value) in threads.into_iter().enumerate() {
        let offset = NUMTHREADS_OFFSET + index * 4;
        runtime[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    let mut psv = (INFO2_BYTES as u32).to_le_bytes().to_vec();
    psv.extend(runtime);
    container(words(&[(kind(stage) << 16) | 0x65]), psv)
}

fn container(program: Vec<u8>, psv: Vec<u8>) -> Vec<u8> {
    let header = 32usize;
    let index = 8usize;
    let dxil_offset = header + index;
    let psv_offset = dxil_offset + 8 + program.len();
    let size = psv_offset + 8 + psv.len();
    let mut bytes = vec![0; size];
    bytes[..4].copy_from_slice(b"DXBC");
    bytes[24..28].copy_from_slice(&(size as u32).to_le_bytes());
    bytes[28..32].copy_from_slice(&2u32.to_le_bytes());
    bytes[32..36].copy_from_slice(&(dxil_offset as u32).to_le_bytes());
    bytes[36..40].copy_from_slice(&(psv_offset as u32).to_le_bytes());
    bytes[dxil_offset..dxil_offset + 4].copy_from_slice(b"DXIL");
    bytes[dxil_offset + 4..dxil_offset + 8].copy_from_slice(&(program.len() as u32).to_le_bytes());
    bytes[dxil_offset + 8..dxil_offset + 8 + program.len()].copy_from_slice(&program);
    bytes[psv_offset..psv_offset + 4].copy_from_slice(b"PSV0");
    bytes[psv_offset + 4..psv_offset + 8].copy_from_slice(&(psv.len() as u32).to_le_bytes());
    bytes[psv_offset + 8..psv_offset + 8 + psv.len()].copy_from_slice(&psv);
    bytes
}

#[test]
fn psv_numthreads_without_an_api_declaration_reject_zero_excess_and_overflow() {
    for stage in [ShaderStage::Mesh, ShaderStage::Task] {
        for threads in [[0, 1, 1], [129, 1, 1], [u32::MAX, 2, 1]] {
            let bytes = fixture(stage, threads, 3, 1, 0);
            assert_eq!(
                validate(
                    &bytes,
                    stage,
                    None,
                    PrimitiveTopology::TriangleList,
                    65,
                    limits(),
                ),
                Err(Error::InvalidRange),
                "{stage:?} embedded numthreads {threads:?}"
            );
        }
    }
}

#[test]
fn psv_mesh_output_counts_obey_reported_limits() {
    let valid = fixture(ShaderStage::Mesh, [128, 1, 1], 3, 1, 0);
    assert_eq!(
        validate(
            &valid,
            ShaderStage::Mesh,
            None,
            PrimitiveTopology::TriangleList,
            65,
            limits(),
        ),
        Ok(0)
    );
    for (vertices, primitives) in [(4, 1), (3, 2)] {
        let bytes = fixture(ShaderStage::Mesh, [128, 1, 1], vertices, primitives, 0);
        assert_eq!(
            validate(
                &bytes,
                ShaderStage::Mesh,
                None,
                PrimitiveTopology::TriangleList,
                65,
                limits(),
            ),
            Err(Error::InvalidRange),
            "mesh output vertices={vertices}, primitives={primitives}"
        );
    }
}

#[test]
fn psv_task_and_mesh_payloads_obey_reported_limit_exactly() {
    for stage in [ShaderStage::Mesh, ShaderStage::Task] {
        let exact = fixture(stage, [128, 1, 1], 3, 1, 16);
        assert_eq!(
            validate(
                &exact,
                stage,
                None,
                PrimitiveTopology::TriangleList,
                65,
                limits(),
            ),
            Ok(16),
            "{stage:?} payload exactly at limit"
        );
        let over = fixture(stage, [128, 1, 1], 3, 1, 17);
        assert_eq!(
            validate(
                &over,
                stage,
                None,
                PrimitiveTopology::TriangleList,
                65,
                limits(),
            ),
            Err(Error::InvalidRange),
            "{stage:?} payload one byte over limit"
        );
    }
}
