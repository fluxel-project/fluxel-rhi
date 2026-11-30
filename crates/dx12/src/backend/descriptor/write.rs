//! Bind-group resource validation and writes for null descriptors.
//!
//! The group owns heap ranges and resource lifetimes. This module checks
//! layout correspondence and initializes holes in the reserved tables.

use fluxel_rhi_core::api::{self, Error, Result};

use super::{BindingSlot, DescriptorClass, Dx12, Dx12Device};
use windows::Win32::Graphics::{
    Direct3D12::*,
    Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_UNKNOWN},
};

#[cfg(test)]
#[path = "../../tests/backend/null_texture_descriptors.rs"]
mod tests;

/// Initializes an inaccessible array element without retaining a resource.
/// Null views match the binding's native type. Shaders must not access holes.
pub(super) fn write_hole(
    device: &Dx12Device,
    slot: &BindingSlot,
    view: D3D12_CPU_DESCRIPTOR_HANDLE,
    sampler: u32,
) {
    match slot.binding_type {
        api::BindingType::AccelerationStructure => {
            write_acceleration_view(device, view, 0);
            return;
        }
        api::BindingType::SampledTexture {
            sample,
            dimension,
            multisampled,
        } => {
            let desc = null_sampled_desc(sample, dimension, multisampled);
            // SAFETY: the null SRV has the shader's numeric type and dimension,
            // and `view` belongs to the reserved descriptor range.
            unsafe {
                device
                    .0
                    .native
                    .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), view)
            };
            return;
        }
        api::BindingType::StorageTexture {
            format, dimension, ..
        } => {
            let desc = null_storage_desc(format, dimension);
            // SAFETY: layout admission qualified the UAV's format and dimension.
            // The null UAV has no resource or counter to retain.
            unsafe {
                device.0.native.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    view,
                )
            };
            return;
        }
        _ => {}
    }
    // SAFETY: the caller reserved these destination heap entries. Null views
    // have a complete valid description and cannot reference a dead resource.
    unsafe {
        match slot.class {
            DescriptorClass::Cbv => device.0.native.CreateConstantBufferView(None, view),
            DescriptorClass::Srv => {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: 1,
                            StructureByteStride: 0,
                            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        },
                    },
                };
                device.0.native.CreateShaderResourceView(
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    view,
                );
            }
            DescriptorClass::Uav => {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: 1,
                            StructureByteStride: 0,
                            CounterOffsetInBytes: 0,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        },
                    },
                };
                device.0.native.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&desc),
                    view,
                );
            }
            DescriptorClass::Sampler => {
                let comparison = matches!(
                    slot.binding_type,
                    api::BindingType::Sampler {
                        comparison: true,
                        ..
                    }
                );
                let desc = D3D12_SAMPLER_DESC {
                    Filter: if comparison {
                        D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT
                    } else {
                        D3D12_FILTER_MIN_MAG_MIP_POINT
                    },
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                    MipLODBias: 0.0,
                    MaxAnisotropy: 1,
                    ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                    BorderColor: [0.0; 4],
                    MinLOD: 0.0,
                    MaxLOD: f32::MAX,
                };
                device
                    .0
                    .native
                    .CreateSampler(&desc, device.0.descriptors.samplers.cpu(sampler));
            }
        }
    }
}

fn null_sampled_desc(
    sample: api::TextureSampleType,
    dimension: api::TextureViewDimension,
    multisampled: bool,
) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    use api::TextureFormat as F;
    let format = match sample {
        api::TextureSampleType::Float => F::Rgba8Unorm,
        api::TextureSampleType::Depth | api::TextureSampleType::UnfilterableFloat => F::R32Float,
        api::TextureSampleType::Sint => F::R32Sint,
        api::TextureSampleType::Uint => F::R32Uint,
    };
    super::super::texture::sampled_color_desc(
        &null_texture_view(format, dimension),
        multisampled,
        D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
    )
}

fn null_storage_desc(
    format: api::TextureFormat,
    dimension: api::TextureViewDimension,
) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    super::super::texture::storage_color_desc(&null_texture_view(format, dimension), 1)
}

fn null_texture_view(
    format: api::TextureFormat,
    dimension: api::TextureViewDimension,
) -> api::TextureViewDesc {
    let layers = match dimension {
        api::TextureViewDimension::Cube | api::TextureViewDimension::CubeArray => 0..6,
        _ => 0..1,
    };
    api::TextureViewDesc {
        format,
        dimension,
        mips: 0..1,
        layers,
        aspects: api::TextureAspects::COLOR,
    }
}

pub(super) fn write_acceleration_view(
    device: &Dx12Device,
    destination: D3D12_CPU_DESCRIPTOR_HANDLE,
    address: u64,
) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: address,
            },
        },
    };
    // SAFETY: the caller owns the destination descriptor. DXR takes the
    // retained TLAS address from the view, with zero denoting a null SRV.
    unsafe {
        device
            .0
            .native
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), destination)
    };
}

pub(super) fn validate_sampler_binding(
    slot: &BindingSlot,
    resource: &api::BindingResource<'_, Dx12>,
) -> Result<()> {
    validate_entries(resource, |entry| {
        let api::BindingResource::Sampler(sampler) = entry else {
            return Err(Error::InvalidState);
        };
        validate_sampler_type(slot, sampler)
    })
}

pub(super) fn validate_acceleration_binding(
    resource: &api::BindingResource<'_, Dx12>,
) -> Result<()> {
    validate_entries(resource, |entry| {
        let api::BindingResource::Acceleration(acceleration) = entry else {
            return Err(Error::InvalidState);
        };
        // SAFETY: Core checked the device; only immutable resource kind is read.
        if !unsafe { acceleration.native_ref() }.0.is_top_level {
            return Err(Error::InvalidState);
        }
        Ok(())
    })
}

pub(super) fn validate_storage_binding(
    slot: &BindingSlot,
    resource: &api::BindingResource<'_, Dx12>,
) -> Result<()> {
    validate_entries(resource, |entry| {
        let api::BindingResource::StorageBufferView {
            buffer,
            range,
            view,
        } = entry
        else {
            return Err(Error::Unsupported(
                "DX12 storage binding requires a raw or structured view",
            ));
        };
        if range
            .end
            .checked_sub(range.start)
            .is_none_or(|bytes| bytes < slot.min_size)
        {
            return Err(Error::InvalidRange);
        }
        // SAFETY: Core checked the device identity of each populated binding.
        let buffer = unsafe { buffer.native_ref() };
        super::storage_view_range(
            buffer,
            range.clone(),
            *view,
            slot.class == DescriptorClass::Uav,
        )?;
        Ok(())
    })
}

fn validate_entries(
    resource: &api::BindingResource<'_, Dx12>,
    validate: impl Fn(&api::BindingResource<'_, Dx12>) -> Result<()>,
) -> Result<()> {
    match resource {
        api::BindingResource::Array(entries) => entries.iter().flatten().try_for_each(validate),
        resource => validate(resource),
    }
}

pub(super) fn resource_descriptor_count(
    slot: &BindingSlot,
    resource: &api::BindingResource<'_, Dx12>,
) -> Result<u32> {
    if !slot.runtime_sized {
        return Ok(slot.descriptor_count);
    }
    let api::BindingResource::Array(values) = resource else {
        return Err(Error::InvalidState);
    };
    let count = u32::try_from(values.len()).map_err(|_| Error::InvalidRange)?;
    if count == 0 || count > slot.descriptor_count {
        return Err(Error::InvalidRange);
    }
    // Reserve the whole declared range: lower D3D12 binding tiers require
    // every covered CBV/UAV descriptor to be initialized.
    Ok(slot.descriptor_count)
}

/// Checks the native sampler modes against the shader-layout declaration before
/// its descriptor is copied into a shader-visible table.
fn validate_sampler_type(slot: &BindingSlot, sampler: &api::Sampler<Dx12>) -> Result<()> {
    let api::BindingType::Sampler {
        filtering,
        comparison,
    } = &slot.binding_type
    else {
        return Err(Error::InvalidState);
    };
    // SAFETY: Core checked the sampler's device identity before this backend
    // bind-group construction, and this only reads immutable sampler facts.
    let sampler = unsafe { sampler.native_ref() };
    if sampler.is_comparison() != *comparison
        || (!comparison && !filtering && !sampler.is_nonfiltering())
    {
        return Err(Error::InvalidState);
    }
    Ok(())
}

pub(super) fn validate_texture_binding(
    device: &Dx12Device,
    slot: &BindingSlot,
    resource: &api::BindingResource<'_, Dx12>,
) -> Result<()> {
    let expected = slot.view_dimension.ok_or(Error::InvalidState)?;
    match resource {
        api::BindingResource::TextureView(view) => {
            validate_bound_view(device, slot, view, expected)
        }
        api::BindingResource::Array(views) => {
            for view in views.iter().flatten() {
                let api::BindingResource::TextureView(view) = view else {
                    return Err(Error::Unsupported("DX12 texture view array resource"));
                };
                validate_bound_view(device, slot, view, expected)?;
            }
            Ok(())
        }
        _ => Err(Error::Unsupported("DX12 texture binding resource")),
    }
}

fn validate_bound_view(
    device: &Dx12Device,
    slot: &BindingSlot,
    view: &api::TextureView<Dx12>,
    expected: api::TextureViewDimension,
) -> Result<()> {
    // SAFETY: Core checked the view belongs to this device.
    let native = unsafe { view.native_ref() };
    if native.0.desc.dimension != expected
        || (native.0.texture.desc.samples > 1) != slot.multisampled
        || slot
            .texture_format
            .is_some_and(|format| format != native.0.desc.format)
    {
        return Err(Error::InvalidState);
    }
    match slot.class {
        DescriptorClass::Srv if native.0.srv.is_none() => {
            return Err(Error::Unsupported("DX12 sampled texture without SRV"));
        }
        DescriptorClass::Uav if native.0.uav.is_none() => {
            return Err(Error::Unsupported("DX12 storage texture without UAV"));
        }
        _ => {}
    }
    if let Some(sample) = slot.texture_sample {
        let format = native.0.desc.format;
        use api::TextureFormat as F;
        let integer_signed = matches!(
            format,
            F::R8Sint
                | F::Rg8Sint
                | F::Rgba8Sint
                | F::R16Sint
                | F::Rg16Sint
                | F::Rgba16Sint
                | F::R32Sint
                | F::Rg32Sint
                | F::Rgba32Sint
        );
        let stencil_plane = native.0.desc.aspects == api::TextureAspects::STENCIL;
        let depth_plane = native.0.desc.aspects == api::TextureAspects::DEPTH;
        let integer_unsigned = stencil_plane
            || matches!(
                format,
                F::R8Uint
                    | F::Rg8Uint
                    | F::Rgba8Uint
                    | F::R16Uint
                    | F::Rg16Uint
                    | F::Rgba16Uint
                    | F::R32Uint
                    | F::Rg32Uint
                    | F::Rgba32Uint
                    | F::Rgb10a2Uint
                    | F::R64Uint
                    | F::Rg64Uint
            );
        let depth_format = super::super::texture::is_depth(format);
        let depth = depth_format && depth_plane;
        if depth_format && !depth_plane && !stencil_plane {
            return Err(Error::InvalidState);
        }
        let compatible = match sample {
            api::TextureSampleType::Float => !integer_signed && !integer_unsigned && !depth_format,
            api::TextureSampleType::UnfilterableFloat => {
                !integer_signed && !integer_unsigned && !depth_format
            }
            api::TextureSampleType::Depth => depth,
            api::TextureSampleType::Sint => integer_signed,
            api::TextureSampleType::Uint => integer_unsigned,
        };
        if !compatible {
            return Err(Error::InvalidState);
        }
        use super::super::texture;
        let format_facts = texture::native_format_support(
            device,
            texture::sampled_srv_format(format, native.0.desc.aspects),
        );
        let sample_count = native.0.texture.desc.samples;
        let supported = format_facts.is_some_and(|facts| {
            if sample_count == 1 && sample == api::TextureSampleType::Float {
                texture::filterable_color(format, sample_count, facts.Support1)
            } else {
                facts
                    .Support1
                    .contains(texture::sample_load_requirement(sample_count))
            }
        });
        if !supported {
            return Err(Error::Unsupported("DX12 sampled texture format support"));
        }
    }
    Ok(())
}
