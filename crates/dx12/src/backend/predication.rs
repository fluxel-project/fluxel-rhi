//! GPU predicate snapshots and recording lifetime.

use super::{Dx12, Dx12Buffer, encoder::Dx12Encoder};
use fluxel_rhi_core::api::{
    BufferUsage, Error, MemoryClass, PredicateOp, PredicationBackend, Result,
};
use windows::Win32::{
    Foundation::E_NOTIMPL,
    Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_PREDICATION, D3D12_FEATURE_PREDICATION, D3D12_PREDICATION_OP_EQUAL_ZERO,
        D3D12_PREDICATION_OP_NOT_EQUAL_ZERO, ID3D12Device, ID3D12Resource,
    },
};

pub(super) fn probe(device: &ID3D12Device) -> bool {
    let mut support = D3D12_FEATURE_DATA_PREDICATION::default();
    // SAFETY: the query selector matches the writable native structure.
    match unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_PREDICATION,
            std::ptr::from_mut(&mut support).cast(),
            std::mem::size_of_val(&support) as u32,
        )
    } {
        Ok(()) => support.Supported.as_bool(),
        // Legacy runtimes expose SetPredication on graphics and compute
        // lists even when the newer capability selector is unimplemented.
        Err(error) if error.code() == E_NOTIMPL => true,
        Err(_) => false,
    }
}

impl PredicationBackend for Dx12 {
    fn set_predication(
        encoder: &mut Dx12Encoder,
        predicate: Option<(&Dx12Buffer, u64, PredicateOp)>,
    ) -> Result<()> {
        encoder.device.require_active()?;
        if !encoder.device.0.predication {
            return Err(Error::Unsupported("DX12 predication"));
        }
        let Some((buffer, offset, op)) = predicate else {
            if std::mem::take(&mut encoder.predication_active) {
                // SAFETY: a null buffer clears predicate state on this open list.
                unsafe {
                    encoder.list.SetPredication(
                        None::<&ID3D12Resource>,
                        0,
                        D3D12_PREDICATION_OP_EQUAL_ZERO,
                    )
                };
            }
            return Ok(());
        };
        if !buffer.usage.contains(BufferUsage::INDIRECT) || buffer.memory == MemoryClass::Readback {
            return Err(Error::Unsupported("DX12 predicate buffer usage or heap"));
        }
        if offset % 8 != 0 || offset.checked_add(8).is_none_or(|end| end > buffer.size) {
            return Err(Error::InvalidRange);
        }
        let native_op = match op {
            PredicateOp::SkipIfZero => D3D12_PREDICATION_OP_EQUAL_ZERO,
            PredicateOp::SkipIfNonZero => D3D12_PREDICATION_OP_NOT_EQUAL_ZERO,
        };
        // SAFETY: the word is aligned and in bounds and the caller established
        // INDIRECT_ARGUMENT state. The encoder retains the buffer for execution.
        unsafe {
            encoder
                .list
                .SetPredication(&buffer.resource, offset, native_op)
        };
        encoder.predication_active = true;
        encoder.buffers.push(buffer.clone());
        Ok(())
    }
}
