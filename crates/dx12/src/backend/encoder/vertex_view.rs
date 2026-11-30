//! DX12 input-assembler vertex views shared by direct lists and bundles.

use super::{Dx12Buffer, Error, api};
use windows::Win32::Graphics::Direct3D12::D3D12_VERTEX_BUFFER_VIEW;

pub(super) fn make(
    buffer: &Dx12Buffer,
    offset: u64,
    size: u64,
    stride: u32,
) -> api::Result<D3D12_VERTEX_BUFFER_VIEW> {
    if !buffer.usage.contains(api::BufferUsage::VERTEX) {
        return Err(Error::Unsupported("DX12 vertex buffer usage"));
    }
    let size = checked_size(buffer.size, offset, size)?;
    // SAFETY: the buffer retains the native resource throughout the query.
    let base = unsafe { buffer.resource.GetGPUVirtualAddress() };
    Ok(D3D12_VERTEX_BUFFER_VIEW {
        BufferLocation: base.checked_add(offset).ok_or(Error::InvalidRange)?,
        SizeInBytes: size,
        StrideInBytes: stride,
    })
}

/// Validates the portable byte range before narrowing it to D3D12's view ABI.
///
/// This is deliberately shared by direct lists and bundles.  A D3D12 vertex
/// view encodes its byte size as `u32`, even though Core uses `u64` ranges.
fn checked_size(buffer_size: u64, offset: u64, size: u64) -> api::Result<u32> {
    if offset.checked_add(size).is_none_or(|end| end > buffer_size) {
        return Err(Error::InvalidRange);
    }
    u32::try_from(size).map_err(|_| Error::InvalidRange)
}

#[cfg(test)]
#[path = "../../tests/backend/encoder/vertex_view.rs"]
mod tests;
