//! Native depth-plane reduction with caller-owned sample position provenance.

use super::{Dx12, Dx12Encoder, Dx12Texture, copy, texture};
use fluxel_rhi_core::api::{
    DepthResolveMode, Error, Result, TextureAspects, TextureDimension, TextureRegion, TextureUsage,
};
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::{Direct3D12::*, Dxgi::Common::*},
    },
    core::Interface,
};

struct DepthResolve<'a> {
    list: ID3D12GraphicsCommandList1,
    source: &'a Dx12Texture,
    destination: &'a Dx12Texture,
    source_subresource: u32,
    destination_subresource: u32,
    rect: RECT,
    format: DXGI_FORMAT,
}

fn validate<'a>(
    encoder: &Dx12Encoder,
    src: &TextureRegion<'a, Dx12>,
    dst: &TextureRegion<'a, Dx12>,
) -> Result<DepthResolve<'a>> {
    encoder.device.require_active()?;
    if encoder.is_compute || encoder.device.0.programmable_sample_positions.is_none() {
        return Err(Error::Unsupported("DX12 depth resolve"));
    }
    // SAFETY: Core checked both regions' device identity.
    let source = unsafe { src.texture.native_ref() };
    let destination = unsafe { dst.texture.native_ref() };
    let from = &source.0.desc;
    let to = &destination.0.desc;
    if from.dimension != TextureDimension::D2
        || to.dimension != TextureDimension::D2
        || from.format != to.format
        || from.samples <= 1
        || to.samples != 1
        || src.extent != dst.extent
        || src.aspect != TextureAspects::DEPTH
        || dst.aspect != TextureAspects::DEPTH
        || !from
            .usage
            .contains(TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING)
        || !to
            .usage
            .contains(TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING)
    {
        return Err(Error::Unsupported("DX12 depth resolve regions"));
    }
    // Resolve uses the non-integer plane format. Sampleable depth attachments
    // allocate the corresponding typeless parent rather than a typed DSV.
    let source_subresource = copy::validate_region(source, src)?;
    let destination_subresource = copy::validate_region(destination, dst)?;
    let allocation_format = texture::allocation_format(from)?;
    // SAFETY: both resource handles remain borrowed for the description queries.
    let (native_source, native_destination) = unsafe {
        (
            source.0.resource.GetDesc(),
            destination.0.resource.GetDesc(),
        )
    };
    if native_source.Format != allocation_format || native_destination.Format != allocation_format {
        return Err(Error::Unsupported("DX12 depth resolve allocation format"));
    }
    let format = texture::sampled_srv_format(from.format, TextureAspects::DEPTH);
    if !texture::native_format_support(&encoder.device, format).is_some_and(|facts| {
        facts
            .Support1
            .contains(D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE)
    }) {
        return Err(Error::Unsupported("DX12 depth resolve format"));
    }
    super::super::super::sample_positions::check_samples(encoder, Some(from.samples))?;
    let list = encoder
        .list
        .cast()
        .map_err(|_| Error::Unsupported("DX12 depth resolve command list"))?;
    let coordinate = |value: u32| i32::try_from(value).map_err(|_| Error::InvalidRange);
    Ok(DepthResolve {
        list,
        source,
        destination,
        source_subresource,
        destination_subresource,
        format,
        rect: RECT {
            left: coordinate(src.origin[0])?,
            top: coordinate(src.origin[1])?,
            right: coordinate(src.origin[0] + src.extent[0])?,
            bottom: coordinate(src.origin[1] + src.extent[1])?,
        },
    })
}

pub(in crate::backend::encoder) fn support(
    encoder: &Dx12Encoder,
    src: &TextureRegion<'_, Dx12>,
    dst: &TextureRegion<'_, Dx12>,
) -> Result<()> {
    validate(encoder, src, dst).map(drop)
}

pub(in crate::backend::encoder) fn record(
    encoder: &mut Dx12Encoder,
    src: TextureRegion<'_, Dx12>,
    dst: TextureRegion<'_, Dx12>,
    mode: DepthResolveMode,
) -> Result<()> {
    let resolve = validate(encoder, &src, &dst)?;
    let mode = match mode {
        DepthResolveMode::Min => D3D12_RESOLVE_MODE_MIN,
        DepthResolveMode::Max => D3D12_RESOLVE_MODE_MAX,
    };
    for layer in 0..src.extent[2] {
        // SAFETY: the ranges, depth planes and command list are validated.
        // The caller establishes the states and matching sample positions.
        // Both resources remain retained through GPU completion.
        unsafe {
            resolve.list.ResolveSubresourceRegion(
                &resolve.destination.0.resource,
                resolve.destination_subresource + layer * resolve.destination.0.desc.mip_levels,
                dst.origin[0],
                dst.origin[1],
                &resolve.source.0.resource,
                resolve.source_subresource + layer * resolve.source.0.desc.mip_levels,
                Some(&resolve.rect),
                resolve.format,
                mode,
            );
        }
    }
    encoder
        .textures
        .extend([resolve.source.clone(), resolve.destination.clone()]);
    Ok(())
}
