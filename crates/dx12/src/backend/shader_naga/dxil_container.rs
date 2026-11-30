//! Checked byte-level reads of DXIL container parts.

use fluxel_rhi_core::api::{Error, Result};

// The DXIL container and part headers are specified in DXC's DxilContainer.h.
const CONTAINER_HEADER_SIZE: usize = 32;
const PART_HEADER_SIZE: usize = 8;
// D3D12Shader.h's GetRequiresFlags values are serialized in the SFI0 part.
// windows-rs exposes these legacy shared constants only through D3D11, so
// keep their DXIL wire values local rather than enable unrelated bindings.
pub(super) const DXIL_REQUIRES_DOUBLES: u32 = 0x1;
pub(super) const DXIL_REQUIRES_11_1_DOUBLE_EXTENSIONS: u32 = 0x20;
const DXIL_REQUIRES_BARYCENTRICS: u32 = 0x20000;
// DXC's DXIL ResourceKind values shared by PSV0 and RDAT.
pub(super) const FEEDBACK_TEXTURE_2D: u32 = 17;
pub(super) const FEEDBACK_TEXTURE_2D_ARRAY: u32 = 18;

/// Verify the selected pixel program's written dual-source output registers.
pub(in crate::backend) fn validate_dual_source_outputs(
    bytes: Option<&[u8]>,
    required: [u8; 2],
) -> Result<()> {
    use windows::Win32::Graphics::Direct3D12::D3D12_SHVER_PIXEL_SHADER;
    // DxilProgramSignature and DxilProgramSignatureElement from DxilContainer.h.
    const SIGNATURE_HEADER_SIZE: usize = 8;
    const ELEMENT_SIZE: usize = 32;
    const TARGET: u32 = 64;
    let missing =
        || Error::Unsupported("DX12 dual-source blend requires written SV_Target0 and SV_Target1");
    let (program, signature) = parts(bytes.ok_or_else(missing)?, *b"OSG1")?;
    if word(program, 0)? >> 16 != D3D12_SHVER_PIXEL_SHADER.0 as u32 {
        return Err(Error::Shader(
            "DX12 dual-source blend requires a pixel program".into(),
        ));
    }
    let signature = signature.ok_or_else(missing)?;
    let count = word(signature, 0)? as usize;
    let offset = word(signature, 4)? as usize;
    if offset < SIGNATURE_HEADER_SIZE {
        return Err(malformed());
    }
    let size = count.checked_mul(ELEMENT_SIZE).ok_or_else(malformed)?;
    let elements = signature
        .get(offset..)
        .and_then(|data| data.get(..size))
        .ok_or_else(malformed)?;
    let mut written = [0u8; 2];
    for element in elements.chunks_exact(ELEMENT_SIZE) {
        let mask = element[24] & !element[25] & 0xf;
        if word(element, 12)? != TARGET || mask == 0 {
            continue;
        }
        let index = word(element, 8)?;
        if index > 1 {
            return Err(Error::Unsupported(
                "DX12 dual-source blend permits only color outputs 0 and 1",
            ));
        }
        written[index as usize] |= mask;
    }
    if written.contains(&0) {
        return Err(missing());
    }
    if written
        .into_iter()
        .zip(required)
        .any(|(written, required)| written & required != required)
    {
        return Err(Error::Unsupported(
            "DX12 dual-source fragment outputs omit a component used by blending",
        ));
    }
    Ok(())
}

/// Qualify a precompiled program declaring native SM 6.6 compute atomics.
pub(in crate::backend) fn validate_atomic_dxil(bytes: &[u8], maximum_model: u16) -> Result<()> {
    let (program, _) = parts(bytes, *b"PSV0")?;
    let version = word(program, 0)?;
    let stage = version >> 16;
    let compute = windows::Win32::Graphics::Direct3D12::D3D12_SHVER_COMPUTE_SHADER.0 as u32;
    if stage != compute || !(66..=maximum_model).contains(&shader_model(version)) {
        return Err(Error::Unsupported(
            "DX12 Int64 atomics require compute DXIL at SM 6.6 or newer",
        ));
    }
    Ok(())
}

pub(super) fn shader_model(program_version: u32) -> u16 {
    (((program_version >> 4) & 0xf) * 10 + (program_version & 0xf)) as u16
}

pub(in crate::backend) fn validate_sampler_feedback_model(
    bytes: &[u8],
    maximum_model: u16,
) -> Result<()> {
    let (program, _) = parts(bytes, *b"PSV0")?;
    if !(65..=maximum_model).contains(&shader_model(word(program, 0)?)) {
        return Err(Error::Unsupported("DX12 sampler feedback shader model"));
    }
    Ok(())
}

/// Enforces the runtime feature recorded by DXC even without a caller declaration.
pub(in crate::backend) fn validate_barycentric_dxil(
    bytes: &[u8],
    maximum_model: u16,
    supported: bool,
) -> Result<()> {
    let Ok((program, Some(flags))) = parts(bytes, *b"SFI0") else {
        // Ordinary native artifacts keep their existing validation path.
        return Ok(());
    };
    if flags.len() < 8 {
        return Err(malformed());
    }
    if word(flags, 0)? & DXIL_REQUIRES_BARYCENTRICS == 0 {
        return Ok(());
    }
    if !supported {
        return Err(Error::Unsupported("DX12 native fragment barycentrics"));
    }
    let version = word(program, 0)?;
    if !(61..=maximum_model).contains(&shader_model(version)) {
        return Err(Error::Unsupported("DX12 barycentric DXIL shader model"));
    }
    use windows::Win32::Graphics::Direct3D12::D3D12_SHVER_PIXEL_SHADER;
    if version >> 16 != D3D12_SHVER_PIXEL_SHADER.0 as u32 {
        return Err(Error::Unsupported(
            "DX12 barycentric DXIL requires a pixel program",
        ));
    }
    Ok(())
}

/// The native artifact must declare the typed-resource Int64 atomic feature.
pub(in crate::backend) fn validate_typed_int64_atomics(bytes: &[u8]) -> Result<()> {
    use windows::Win32::Graphics::Direct3D12::D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_TYPED_RESOURCE;
    let (_, flags) = parts(bytes, *b"SFI0")?;
    let flags = flags.ok_or_else(malformed)?;
    if flags.len() < 8 {
        return Err(malformed());
    }
    if word(flags, 0)? & D3D_SHADER_REQUIRES_ATOMIC_INT64_ON_TYPED_RESOURCE == 0 {
        return Err(Error::Unsupported(
            "DX12 artifact does not use typed Int64 atomics",
        ));
    }
    Ok(())
}

/// Qualify native low-precision DXIL against the opened adapter facts.
///
/// A declared native-16-bit route may compile away all low-precision
/// operations, so its final DXIL is allowed to omit the shader flag. A
/// precompiled artifact which retains the native flag must still satisfy the
/// same Shader Model and OPTIONS4 requirements when it omitted the declaration.
#[cfg(test)]
pub(in crate::backend) fn validate_native_16bit_dxil(
    bytes: &[u8],
    maximum_model: u16,
    native_16bit_supported: bool,
    declared: bool,
) -> Result<()> {
    validate_native_arithmetic_dxil(
        bytes,
        maximum_model,
        native_16bit_supported,
        true,
        true,
        NativeArithmeticRequirements {
            check_native_16bit: true,
            declared_native_16bit: declared,
            check_int64: false,
            declared_int64: false,
            check_f64: false,
            declared_f64: false,
        },
    )
}

/// Qualify native Int64 DXIL against the opened adapter facts.
///
/// A caller may declare the generic Int64 requirement even when optimization
/// removes every wide operation. A precompiled artifact retaining the native
/// flag still requires the same device capability when the caller omitted it.
#[cfg(test)]
pub(in crate::backend) fn validate_native_int64_dxil(
    bytes: &[u8],
    maximum_model: u16,
    native_int64_supported: bool,
    declared: bool,
) -> Result<()> {
    validate_native_arithmetic_dxil(
        bytes,
        maximum_model,
        true,
        native_int64_supported,
        true,
        NativeArithmeticRequirements {
            check_native_16bit: false,
            declared_native_16bit: false,
            check_int64: true,
            declared_int64: declared,
            check_f64: false,
            declared_f64: false,
        },
    )
}

/// Qualify native double-precision DXIL against the opened adapter facts.
///
/// `D3D12_FEATURE_DATA_D3D12_OPTIONS::DoublePrecisionFloatShaderOps` covers
/// both ordinary doubles and the D3D11.1 extended-double flag; D3D12 exposes
/// no second capability query for the latter.
#[cfg(test)]
pub(in crate::backend) fn validate_native_f64_dxil(
    bytes: &[u8],
    maximum_model: u16,
    native_f64_supported: bool,
    declared: bool,
) -> Result<()> {
    validate_native_arithmetic_dxil(
        bytes,
        maximum_model,
        true,
        true,
        native_f64_supported,
        NativeArithmeticRequirements {
            check_native_16bit: false,
            declared_native_16bit: false,
            check_int64: false,
            declared_int64: false,
            check_f64: true,
            declared_f64: declared,
        },
    )
}

/// Declared requirements which must survive otherwise optimized-away code.
#[derive(Clone, Copy)]
pub(in crate::backend) struct NativeArithmeticRequirements {
    pub(in crate::backend) check_native_16bit: bool,
    pub(in crate::backend) declared_native_16bit: bool,
    pub(in crate::backend) check_int64: bool,
    pub(in crate::backend) declared_int64: bool,
    pub(in crate::backend) check_f64: bool,
    pub(in crate::backend) declared_f64: bool,
}

/// Qualify native arithmetic requirements in one SFI0 parse.
///
pub(in crate::backend) fn validate_native_arithmetic_dxil(
    bytes: &[u8],
    maximum_model: u16,
    native_16bit_supported: bool,
    native_int64_supported: bool,
    native_f64_supported: bool,
    requirements: NativeArithmeticRequirements,
) -> Result<()> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D_SHADER_REQUIRES_INT64_OPS, D3D_SHADER_REQUIRES_NATIVE_16BIT_OPS,
    };
    let (program, flags) = match parts(bytes, *b"SFI0") {
        Ok(parts) => parts,
        // Preserve ordinary DXIL admission when no native feature can be read.
        Err(_)
            if !requirements.declared_native_16bit
                && !requirements.declared_int64
                && !requirements.declared_f64 =>
        {
            return Ok(());
        }
        Err(error) => return Err(error),
    };
    let flags = flags
        .filter(|flags| flags.len() >= 8)
        .and_then(|flags| word(flags, 0).ok())
        .unwrap_or_default();
    let native_16bit = requirements.declared_native_16bit
        || requirements.check_native_16bit && flags & D3D_SHADER_REQUIRES_NATIVE_16BIT_OPS != 0;
    let native_int64 = requirements.declared_int64
        || requirements.check_int64 && flags & D3D_SHADER_REQUIRES_INT64_OPS != 0;
    let f64 =
        requirements.declared_f64 || requirements.check_f64 && flags & DXIL_REQUIRES_DOUBLES != 0;
    // Direct3D 12's one DoublePrecisionFloatShaderOps fact covers this legacy
    // shader-requirement bit too. Keep it distinct so a retained extended
    // operation cannot evade artifact admission when DOUBLES is absent.
    let extended_f64 = requirements.check_f64 && flags & DXIL_REQUIRES_11_1_DOUBLE_EXTENSIONS != 0;
    if !native_16bit && !native_int64 && !f64 && !extended_f64 {
        return Ok(());
    }
    let model = shader_model(word(program, 0)?);
    if native_16bit && !native_16bit_supported {
        return Err(Error::Unsupported("DX12 native 16-bit shader operations"));
    }
    if native_16bit && model < 62 {
        return Err(Error::Unsupported(
            "DX12 native 16-bit DXIL requires shader model 6.2 or newer",
        ));
    }
    if native_int64 && !native_int64_supported {
        return Err(Error::Unsupported("DX12 native Int64 shader operations"));
    }
    if native_int64 && model < 60 {
        return Err(Error::Unsupported(
            "DX12 native Int64 DXIL requires shader model 6.0 or newer",
        ));
    }
    if f64 && !native_f64_supported {
        return Err(Error::Unsupported(
            "DX12 double-precision shader operations",
        ));
    }
    if extended_f64 && !native_f64_supported {
        return Err(Error::Unsupported("DX12 extended double shader operations"));
    }
    if (f64 || extended_f64) && model < 60 {
        return Err(Error::Unsupported(
            "DX12 double-precision DXIL requires shader model 6.0 or newer",
        ));
    }
    if model > maximum_model {
        if native_16bit && !native_int64 && !f64 && !extended_f64 {
            return Err(Error::Unsupported(
                "DX12 native 16-bit DXIL exceeds the device shader model",
            ));
        }
        if native_int64 && !native_16bit && !f64 && !extended_f64 {
            return Err(Error::Unsupported(
                "DX12 native Int64 DXIL exceeds the device shader model",
            ));
        }
        if (f64 || extended_f64) && !native_16bit && !native_int64 {
            return Err(Error::Unsupported(
                "DX12 double-precision DXIL exceeds the device shader model",
            ));
        }
        return Err(Error::Unsupported(
            "DX12 native arithmetic DXIL exceeds the device shader model",
        ));
    }
    Ok(())
}

pub(super) fn parts(bytes: &[u8], tag: [u8; 4]) -> Result<(&[u8], Option<&[u8]>)> {
    if !bytes.starts_with(b"DXBC") {
        return Err(malformed());
    }
    let size = word(bytes, 24)? as usize;
    let bytes = bytes.get(..size).ok_or_else(malformed)?;
    let count = word(bytes, 28)? as usize;
    let index_size = count.checked_mul(4).ok_or_else(malformed)?;
    let offsets = bytes
        .get(CONTAINER_HEADER_SIZE..)
        .and_then(|data| data.get(..index_size))
        .ok_or_else(malformed)?;
    let mut program = None;
    let mut validation = None;
    for offset in offsets.chunks_exact(4) {
        let offset = word(offset, 0)? as usize;
        if offset < CONTAINER_HEADER_SIZE + index_size {
            return Err(malformed());
        }
        let part = bytes.get(offset..).ok_or_else(malformed)?;
        let size = word(part, 4)? as usize;
        let data = part
            .get(PART_HEADER_SIZE..)
            .and_then(|data| data.get(..size))
            .ok_or_else(malformed)?;
        let destination = match &part[..4] {
            b"DXIL" => &mut program,
            candidate if candidate == tag => &mut validation,
            _ => continue,
        };
        if destination.replace(data).is_some() {
            return Err(malformed());
        }
    }
    Ok((program.ok_or_else(malformed)?, validation))
}

pub(super) fn word(bytes: &[u8], offset: usize) -> Result<u32> {
    let data = bytes
        .get(offset..)
        .and_then(|data| data.first_chunk::<4>())
        .ok_or_else(malformed)?;
    Ok(u32::from_le_bytes(*data))
}

pub(super) fn malformed() -> Error {
    Error::Shader("invalid DXIL program or pipeline validation data".into())
}
