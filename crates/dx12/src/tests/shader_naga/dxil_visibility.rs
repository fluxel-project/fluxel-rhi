//! PSV-only DXIL program-kind and register-range parsing without DXC.

use super::*;
const CBV: u32 = 2;
const REGISTER: u32 = 7;

fn kind(stage: ShaderStage) -> u32 {
    let kind = match stage {
        ShaderStage::Vertex => D3D12_SHVER_VERTEX_SHADER,
        ShaderStage::Fragment => D3D12_SHVER_PIXEL_SHADER,
        ShaderStage::Compute => D3D12_SHVER_COMPUTE_SHADER,
        ShaderStage::Mesh => D3D12_SHVER_MESH_SHADER,
        ShaderStage::Task => D3D12_SHVER_AMPLIFICATION_SHADER,
        _ => unreachable!("test stages have a PSV program kind"),
    };
    kind.0 as u32
}

fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn program(stage: ShaderStage, upper: u32) -> Vec<u8> {
    // PSV runtime header has zero runtime-info bytes. Its resource row is
    // resource type, space, lower register and inclusive upper register.
    let psv = words(&[0, 1, 16, CBV, 0, REGISTER, upper]);
    container(words(&[kind(stage) << 16]), psv)
}

fn malformed_program(stage: ShaderStage, psv: Vec<u8>) -> Vec<u8> {
    container(words(&[kind(stage) << 16]), psv)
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
fn psv_register_ranges_parse_vertex_fragment_compute_mesh_and_task() {
    for stage in [
        ShaderStage::Vertex,
        ShaderStage::Fragment,
        ShaderStage::Compute,
        ShaderStage::Mesh,
        ShaderStage::Task,
    ] {
        let bytes = program(stage, REGISTER + 1);
        let mut rows = resource_rows(&bytes, stage).unwrap();
        let row = rows.next().unwrap();
        assert!(rows.next().is_none());
        assert_eq!(word(row, 8).unwrap(), REGISTER);
        // The validator must convert this inclusive PSV upper value into an
        // exclusive native layout range before checking layout coverage.
        assert_eq!(word(row, 12).unwrap().checked_add(1), Some(REGISTER + 2));
    }
}

#[test]
fn psv_rejects_stage_mismatch_and_malformed_lengths() {
    assert!(matches!(
        resource_rows(
            &program(ShaderStage::Vertex, REGISTER + 1),
            ShaderStage::Compute,
        ),
        Err(Error::Shader(_))
    ));
    // runtime-info claims four bytes but has no following resource count.
    let truncated = malformed_program(ShaderStage::Compute, words(&[4]));
    assert!(matches!(
        resource_rows(&truncated, ShaderStage::Compute),
        Err(Error::Shader(_))
    ));
    // A resource table stride must cover the complete 16-byte prefix.
    let short_stride = malformed_program(ShaderStage::Compute, words(&[0, 1, 12]));
    assert!(matches!(
        resource_rows(&short_stride, ShaderStage::Compute),
        Err(Error::Shader(_))
    ));
}
