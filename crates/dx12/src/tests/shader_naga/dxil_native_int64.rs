//! Native Int64 DXIL artifact admission parser regressions.

use super::*;

const NATIVE_INT64: u32 = windows::Win32::Graphics::Direct3D12::D3D_SHADER_REQUIRES_INT64_OPS;

fn container(model: u16, flags: Option<u32>) -> Vec<u8> {
    let mut parts = vec![(b"DXIL".to_vec(), model_word(model).to_le_bytes().to_vec())];
    parts.push((b"PSV0".to_vec(), model_word(model).to_le_bytes().to_vec()));
    if let Some(flags) = flags {
        let mut data = flags.to_le_bytes().to_vec();
        data.extend_from_slice(&0u32.to_le_bytes());
        parts.push((b"SFI0".to_vec(), data));
    }
    let header = 32usize;
    let index_size = parts.len() * 4;
    let mut offsets = Vec::with_capacity(parts.len());
    let mut cursor = header + index_size;
    for (_, data) in &parts {
        offsets.push(cursor);
        cursor += 8 + data.len();
    }
    let mut bytes = vec![0; cursor];
    bytes[..4].copy_from_slice(b"DXBC");
    bytes[24..28].copy_from_slice(&(cursor as u32).to_le_bytes());
    bytes[28..32].copy_from_slice(&(parts.len() as u32).to_le_bytes());
    for (index, offset) in offsets.into_iter().enumerate() {
        bytes[header + index * 4..header + index * 4 + 4]
            .copy_from_slice(&(offset as u32).to_le_bytes());
    }
    let mut cursor = header + index_size;
    for (tag, data) in parts {
        bytes[cursor..cursor + 4].copy_from_slice(&tag);
        bytes[cursor + 4..cursor + 8].copy_from_slice(&(data.len() as u32).to_le_bytes());
        bytes[cursor + 8..cursor + 8 + data.len()].copy_from_slice(&data);
        cursor += 8 + data.len();
    }
    bytes
}

fn model_word(model: u16) -> u32 {
    let major = u32::from(model / 10);
    let minor = u32::from(model % 10);
    (major << 4) | minor
}

#[test]
fn declared_native_int64_dxil_requires_sm60_and_int64_support() {
    let low_model = container(59, None);
    assert_eq!(
        validate_native_int64_dxil(&low_model, 69, true, true),
        Err(Error::Unsupported(
            "DX12 native Int64 DXIL requires shader model 6.0 or newer"
        ))
    );
    let valid = container(60, None);
    assert_eq!(validate_native_int64_dxil(&valid, 69, true, true), Ok(()));
    assert_eq!(
        validate_native_int64_dxil(&valid, 69, false, true),
        Err(Error::Unsupported("DX12 native Int64 shader operations"))
    );
}

#[test]
fn retained_native_int64_flag_needs_the_same_facts_without_declaration() {
    let flagged = container(60, Some(NATIVE_INT64));
    assert_eq!(
        validate_native_int64_dxil(&flagged, 69, true, false),
        Ok(())
    );
    assert_eq!(
        validate_native_int64_dxil(&flagged, 69, false, false),
        Err(Error::Unsupported("DX12 native Int64 shader operations"))
    );
    assert_eq!(
        validate_native_int64_dxil(&flagged, 59, true, false),
        Err(Error::Unsupported(
            "DX12 native Int64 DXIL exceeds the device shader model"
        ))
    );
    let low_model = container(59, Some(NATIVE_INT64));
    assert_eq!(
        validate_native_int64_dxil(&low_model, 69, true, false),
        Err(Error::Unsupported(
            "DX12 native Int64 DXIL requires shader model 6.0 or newer"
        ))
    );
}

#[test]
fn non_native_int64_dxil_keeps_its_existing_direct_admission() {
    assert_eq!(
        validate_native_int64_dxil(b"legacy-direct-dxil", 69, false, false),
        Ok(())
    );
}
