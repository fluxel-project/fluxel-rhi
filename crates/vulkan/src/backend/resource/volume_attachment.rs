//! 2D attachment views of individual slices of 3D images.
//!
//! The view retains the whole image. Explicit transitions still address the
//! entire 3D mip, including slices outside the view.

use super::*;

pub(in crate::backend) fn volume_attachment_slice_support(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
    slice: u32,
) -> Result<()> {
    volume_attachment_format(device, texture, desc, slice).map(|_| ())
}

pub(in crate::backend) fn create_volume_attachment_slice(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
    slice: u32,
) -> Result<VulkanTextureView> {
    let format = volume_attachment_format(device, texture, desc, slice)?;
    create_native_slice(
        device,
        texture,
        desc.format,
        format,
        desc.mips.start,
        slice,
        desc.aspects,
    )
}

fn volume_attachment_format(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    view: &api::TextureViewDesc,
    slice: u32,
) -> Result<vk::Format> {
    let mip = view.mips.start;
    validate_slice(&texture.0.desc, mip, slice)?;
    if view.dimension != api::TextureViewDimension::D3
        || view.aspects != api::TextureAspects::COLOR
        || view.mips != (mip..mip + 1)
        || view.layers != (0..1)
    {
        return Err(Error::InvalidRange);
    }
    let desc = &texture.0.desc;
    if is_depth(desc.format)
        || (view.format != desc.format && !desc.view_formats.contains(&view.format))
    {
        return Err(Error::Unsupported("Vulkan volume attachment view format"));
    }
    let format = native_format(&device.0, view.format)
        .ok_or(Error::Unsupported("Vulkan volume attachment view format"))?;
    // SAFETY: the device retains its instance and selected physical device.
    let features = unsafe {
        device
            .0
            .instance
            .instance
            .get_physical_device_format_properties(device.0.physical, format)
    }
    .optimal_tiling_features;
    if !features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
        return Err(Error::Unsupported("Vulkan volume attachment view format"));
    }
    Ok(format)
}

/// Internal attachment slice selected by a standalone clear.
pub(in crate::backend) fn create_slice_view(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    mip: u32,
    slice: u32,
    aspects: api::TextureAspects,
) -> Result<VulkanTextureView> {
    let desc = &texture.0.desc;
    validate_slice(desc, mip, slice)?;
    let format =
        native_format(&device.0, desc.format).ok_or(Error::Unsupported("Vulkan texture format"))?;
    create_native_slice(device, texture, desc.format, format, mip, slice, aspects)
}

fn validate_slice(desc: &api::TextureDesc, mip: u32, slice: u32) -> Result<()> {
    if desc.dimension != api::TextureDimension::D3
        || mip >= desc.mip_levels
        || slice >= (desc.extent[2] >> mip).max(1)
        || !desc.usage.contains(api::TextureUsage::RENDER_ATTACHMENT)
    {
        return Err(Error::InvalidRange);
    }
    Ok(())
}

fn create_native_slice(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    format: api::TextureFormat,
    native_format: vk::Format,
    mip: u32,
    slice: u32,
    aspects: api::TextureAspects,
) -> Result<VulkanTextureView> {
    let mut mask = vk::ImageAspectFlags::empty();
    for (aspect, native) in [
        (api::TextureAspects::COLOR, vk::ImageAspectFlags::COLOR),
        (api::TextureAspects::DEPTH, vk::ImageAspectFlags::DEPTH),
        (api::TextureAspects::STENCIL, vk::ImageAspectFlags::STENCIL),
    ] {
        if aspects.0 & aspect.0 != 0 {
            mask |= native;
        }
    }
    if mask.is_empty() {
        return Err(Error::InvalidRange);
    }
    let range = vk::ImageSubresourceRange {
        aspect_mask: mask,
        base_mip_level: mip,
        level_count: 1,
        base_array_layer: slice,
        layer_count: 1,
    };
    let attachment_usage = if is_depth(format) {
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
    } else {
        vk::ImageUsageFlags::COLOR_ATTACHMENT
    };
    let mut usage = vk::ImageViewUsageCreateInfo::default().usage(attachment_usage);
    let info = vk::ImageViewCreateInfo::default()
        .image(texture.0.image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(native_format)
        .subresource_range(range)
        .push_next(&mut usage);
    // SAFETY: the attachment image was created with 2D-array compatibility.
    // The range selects one in-bounds mip and slice in a declared view format.
    let view = unsafe { device.0.device.create_image_view(&info, None) }.map_err(vk_error)?;
    Ok(VulkanTextureView(Arc::new(TextureViewState {
        texture: texture.clone(),
        view,
        usage: api::TextureUsage::RENDER_ATTACHMENT,
        desc: api::TextureViewDesc {
            format,
            dimension: api::TextureViewDimension::D2,
            aspects,
            mips: mip..mip + 1,
            layers: slice..slice + 1,
        },
    })))
}
