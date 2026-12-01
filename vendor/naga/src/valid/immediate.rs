//! Layout checks for standard WGSL immediate data.
//!
//! The immediate address space is limited to 64 bytes. Its mask describes
//! the DWORDs that contain values, deliberately excluding layout padding.

use crate::{Handle, Module, Scalar, Type, TypeInner, VectorSize};

/// Why a WGSL immediate-data type has no portable DWORD layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WgslImmediateLayoutError {
    /// The type has no non-zero layout within the 64-byte immediate limit.
    Size,
    /// Arrays are not valid standard WGSL immediate store types.
    Array,
    /// The type contains a value without a standard immediate-data layout.
    UnsupportedType,
}

/// Returns the DWORDs containing values in a standard WGSL immediate store.
///
/// The returned mask has bit `n` set when byte range `n * 4 .. n * 4 + 4`
/// contains any value bits. Matrix row padding and structure padding are not
/// marked. This only accepts the scalar, vector, matrix, and structure forms
/// permitted by the standard immediate address space.
pub fn wgsl_immediate_word_mask(
    module: &Module,
    ty: Handle<Type>,
) -> Result<u32, WgslImmediateLayoutError> {
    let Some(size) = module.types[ty].inner.try_size(module.to_ctx()) else {
        return Err(WgslImmediateLayoutError::Size);
    };
    if size == 0 || size > STANDARD_IMMEDIATE_BYTES {
        return Err(WgslImmediateLayoutError::Size);
    }
    word_mask(module, ty, 0)
}

const STANDARD_IMMEDIATE_BYTES: u32 = 64;

fn word_mask(
    module: &Module,
    ty: Handle<Type>,
    offset: u32,
) -> Result<u32, WgslImmediateLayoutError> {
    match module.types[ty].inner {
        TypeInner::Scalar(scalar) if valid_scalar(scalar) => words(offset, u32::from(scalar.width)),
        TypeInner::Vector { size, scalar } if valid_scalar(scalar) => {
            words(offset, u32::from(size) * u32::from(scalar.width))
        }
        TypeInner::Matrix {
            columns,
            rows,
            scalar: scalar @ (Scalar::F32 | Scalar::F16),
        } => {
            let width = u32::from(scalar.width);
            let stride = width * if rows == VectorSize::Bi { 2 } else { 4 };
            (0..u32::from(columns)).try_fold(0, |mask, column| {
                let column_offset = offset
                    .checked_add(column * stride)
                    .ok_or(WgslImmediateLayoutError::Size)?;
                Ok(mask | words(column_offset, u32::from(rows) * width)?)
            })
        }
        TypeInner::Struct { ref members, .. } => members.iter().try_fold(0, |mask, member| {
            let member_offset = offset
                .checked_add(member.offset)
                .ok_or(WgslImmediateLayoutError::Size)?;
            Ok(mask | word_mask(module, member.ty, member_offset)?)
        }),
        TypeInner::Array { .. } => Err(WgslImmediateLayoutError::Array),
        _ => Err(WgslImmediateLayoutError::UnsupportedType),
    }
}

fn words(offset: u32, bytes: u32) -> Result<u32, WgslImmediateLayoutError> {
    let end = offset
        .checked_add(bytes)
        .ok_or(WgslImmediateLayoutError::Size)?;
    if bytes == 0 || end > STANDARD_IMMEDIATE_BYTES {
        return Err(WgslImmediateLayoutError::Size);
    }
    let start_word = offset / 4;
    let end_word = end.div_ceil(4);
    let count = end_word
        .checked_sub(start_word)
        .filter(|count| *count > 0 && *count <= u32::BITS)
        .ok_or(WgslImmediateLayoutError::Size)?;
    Ok((u32::MAX >> (u32::BITS - count)) << start_word)
}

fn valid_scalar(scalar: Scalar) -> bool {
    matches!(
        scalar,
        Scalar::I32 | Scalar::U32 | Scalar::F32 | Scalar::F16
    )
}
