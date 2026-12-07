//! Vulkan image-view descriptors, usage restrictions, and sampled component mapping.

use super::*;

const VIEW_ROLES: api::TextureUsage = api::TextureUsage::TEXTURE_BINDING
    .union(api::TextureUsage::STORAGE_BINDING)
    .union(api::TextureUsage::RENDER_ATTACHMENT);

pub(super) fn texture_view_support(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
) -> Result<()> {
    inherited_view_info(device, texture, desc).map(|_| ())
}

pub(in crate::backend) fn create_view(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
) -> Result<VulkanTextureView> {
    let info = inherited_view_info(device, texture, desc)?;
    create_image_view(device, texture, desc, texture.0.desc.usage, &info)
}

fn inherited_view_info<'a>(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
) -> Result<vk::ImageViewCreateInfo<'a>> {
    let info = image_view_info(device, texture, desc)?;
    let usage = texture.0.desc.usage;
    if usage.0 & VIEW_ROLES.0 == 0 {
        return Err(Error::Unsupported("Vulkan texture has no image view usage"));
    }
    // Ordinary views inherit image usage. With EXTENDED_USAGE, a compatible
    // format may have supplied an image usage that this particular view lacks.
    let native_usage = image_usage(usage, is_depth(texture.0.desc.format))?;
    check_view_format_usage(device, info.format, native_usage)?;
    Ok(info)
}

pub(in crate::backend) fn view_usage_support(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
    usage: api::TextureUsage,
) -> Result<()> {
    let info = image_view_info(device, texture, desc)?;
    restricted_view_usage(device, texture, desc, info.format, usage).map(|_| ())
}

pub(in crate::backend) fn create_view_with_usage(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
    usage: api::TextureUsage,
) -> Result<VulkanTextureView> {
    create_restricted_view(
        device,
        texture,
        desc,
        usage,
        vk::ComponentMapping::default(),
    )
}

pub(super) fn sampled_view_support(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
) -> Result<()> {
    require_sampled_color(desc)?;
    view_usage_support(device, texture, desc, api::TextureUsage::TEXTURE_BINDING)
}

pub(super) fn create_sampled_view(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
    mapping: api::TextureComponentMapping,
) -> Result<VulkanTextureView> {
    require_sampled_color(desc)?;
    let [r, g, b, a] = mapping.0.map(component_swizzle);
    create_restricted_view(
        device,
        texture,
        desc,
        api::TextureUsage::TEXTURE_BINDING,
        vk::ComponentMapping { r, g, b, a },
    )
}

fn require_sampled_color(desc: &api::TextureViewDesc) -> Result<()> {
    if desc.aspects != api::TextureAspects::COLOR {
        return Err(Error::Unsupported(
            "Vulkan component mapping requires a color view",
        ));
    }
    Ok(())
}

fn component_swizzle(component: api::TextureComponent) -> vk::ComponentSwizzle {
    match component {
        api::TextureComponent::Red => vk::ComponentSwizzle::R,
        api::TextureComponent::Green => vk::ComponentSwizzle::G,
        api::TextureComponent::Blue => vk::ComponentSwizzle::B,
        api::TextureComponent::Alpha => vk::ComponentSwizzle::A,
        api::TextureComponent::Zero => vk::ComponentSwizzle::ZERO,
        api::TextureComponent::One => vk::ComponentSwizzle::ONE,
    }
}

fn create_restricted_view(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
    usage: api::TextureUsage,
    components: vk::ComponentMapping,
) -> Result<VulkanTextureView> {
    let mut info = image_view_info(device, texture, desc)?;
    let native_usage = restricted_view_usage(device, texture, desc, info.format, usage)?;
    let mut restricted = vk::ImageViewUsageCreateInfo::default().usage(native_usage);
    info = info.components(components).push_next(&mut restricted);
    create_image_view(device, texture, desc, usage, &info)
}

fn restricted_view_usage(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
    format: vk::Format,
    usage: api::TextureUsage,
) -> Result<vk::ImageUsageFlags> {
    if usage.0 == 0 || !VIEW_ROLES.contains(usage) || !texture.0.desc.usage.contains(usage) {
        return Err(Error::InvalidState);
    }
    let mut native = vk::ImageUsageFlags::empty();
    if usage.contains(api::TextureUsage::TEXTURE_BINDING) {
        if desc.aspects.0.count_ones() != 1 {
            return Err(Error::Unsupported("Vulkan sampled view aspect"));
        }
        native |= vk::ImageUsageFlags::SAMPLED;
    }
    if usage.contains(api::TextureUsage::STORAGE_BINDING) {
        if texture.0.desc.samples != 1 {
            return Err(Error::Unsupported("Vulkan multisampled storage view"));
        }
        native |= vk::ImageUsageFlags::STORAGE;
    }
    if usage.contains(api::TextureUsage::RENDER_ATTACHMENT) {
        if !matches!(
            desc.dimension,
            api::TextureViewDimension::D2 | api::TextureViewDimension::D2Array
        ) || desc.mips.end - desc.mips.start != 1
        {
            return Err(Error::Unsupported("Vulkan attachment view shape"));
        }
        if is_depth(desc.format) {
            native |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else {
            native |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
    }
    check_view_format_usage(device, format, native)?;
    Ok(native)
}

fn check_view_format_usage(
    device: &VulkanDevice,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> Result<()> {
    use vk::{FormatFeatureFlags as F, ImageUsageFlags as U};
    let mut required = F::empty();
    for (role, feature) in [
        (U::SAMPLED, F::SAMPLED_IMAGE),
        (U::STORAGE, F::STORAGE_IMAGE),
        (U::COLOR_ATTACHMENT, F::COLOR_ATTACHMENT),
        (U::DEPTH_STENCIL_ATTACHMENT, F::DEPTH_STENCIL_ATTACHMENT),
    ] {
        if usage.contains(role) {
            required |= feature;
        }
    }
    // SAFETY: the device retains the instance and selected physical device.
    let features = unsafe {
        device
            .0
            .instance
            .instance
            .get_physical_device_format_properties(device.0.physical, format)
    }
    .optimal_tiling_features;
    if !features.contains(required) {
        return Err(Error::Unsupported("Vulkan texture view format usage"));
    }
    Ok(())
}

fn image_view_info<'a>(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
) -> Result<vk::ImageViewCreateInfo<'a>> {
    if desc.mips.start >= desc.mips.end
        || desc.layers.start >= desc.layers.end
        || desc.mips.end > texture.0.desc.mip_levels
        || desc.layers.end > texture.0.desc.array_layers
    {
        return Err(Error::InvalidRange);
    }
    if desc.format != texture.0.desc.format && !texture.0.desc.view_formats.contains(&desc.format) {
        return Err(Error::Unsupported("Vulkan mutable texture view format"));
    }
    let format = native_format(&device.0, desc.format)
        .ok_or(Error::Unsupported("Vulkan texture view format"))?;
    let count = desc.layers.end - desc.layers.start;
    let view_type = match (texture.0.desc.dimension, desc.dimension) {
        (api::TextureDimension::D1, api::TextureViewDimension::D1) if count == 1 => {
            vk::ImageViewType::TYPE_1D
        }
        (api::TextureDimension::D2, api::TextureViewDimension::D2) if count == 1 => {
            vk::ImageViewType::TYPE_2D
        }
        (api::TextureDimension::D2, api::TextureViewDimension::D2Array) => {
            vk::ImageViewType::TYPE_2D_ARRAY
        }
        (api::TextureDimension::D2, api::TextureViewDimension::Cube)
            if count == 6
                && image_flags(&texture.0.desc).contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) =>
        {
            vk::ImageViewType::CUBE
        }
        (api::TextureDimension::D2, api::TextureViewDimension::CubeArray)
            if count % 6 == 0
                && device.0.features.image_cube_array == vk::TRUE
                && image_flags(&texture.0.desc).contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) =>
        {
            vk::ImageViewType::CUBE_ARRAY
        }
        (api::TextureDimension::D3, api::TextureViewDimension::D3) if count == 1 => {
            vk::ImageViewType::TYPE_3D
        }
        _ => return Err(Error::Unsupported("Vulkan texture view dimension")),
    };
    if texture.0.desc.samples != 1
        && !matches!(
            view_type,
            vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_2D_ARRAY
        )
    {
        return Err(Error::Unsupported(
            "Vulkan multisampled texture view dimension",
        ));
    }
    let allowed = match desc.format {
        api::TextureFormat::Depth16Unorm
        | api::TextureFormat::Depth24Plus
        | api::TextureFormat::Depth32Float => api::TextureAspects::DEPTH.0,
        api::TextureFormat::Depth24PlusStencil8 | api::TextureFormat::Depth32FloatStencil8 => {
            api::TextureAspects::DEPTH.0 | api::TextureAspects::STENCIL.0
        }
        api::TextureFormat::Stencil8 => api::TextureAspects::STENCIL.0,
        _ => api::TextureAspects::COLOR.0,
    };
    if desc.aspects.0 == 0 || desc.aspects.0 & !allowed != 0 {
        return Err(Error::InvalidRange);
    }
    let mut aspect = vk::ImageAspectFlags::empty();
    if desc.aspects.0 & api::TextureAspects::COLOR.0 != 0 {
        aspect |= vk::ImageAspectFlags::COLOR;
    }
    if desc.aspects.0 & api::TextureAspects::DEPTH.0 != 0 {
        aspect |= vk::ImageAspectFlags::DEPTH;
    }
    if desc.aspects.0 & api::TextureAspects::STENCIL.0 != 0 {
        aspect |= vk::ImageAspectFlags::STENCIL;
    }
    let range = vk::ImageSubresourceRange {
        aspect_mask: aspect,
        base_mip_level: desc.mips.start,
        level_count: desc.mips.end - desc.mips.start,
        base_array_layer: desc.layers.start,
        layer_count: desc.layers.end - desc.layers.start,
    };
    Ok(vk::ImageViewCreateInfo::default()
        .image(texture.0.image)
        .view_type(view_type)
        .format(format)
        .subresource_range(range))
}

fn create_image_view(
    device: &VulkanDevice,
    texture: &VulkanTexture,
    desc: &api::TextureViewDesc,
    usage: api::TextureUsage,
    info: &vk::ImageViewCreateInfo<'_>,
) -> Result<VulkanTextureView> {
    // SAFETY: checked ranges, format, and aspect describe the retained image;
    // the view will retain that image through TextureViewState.
    let view = unsafe { device.0.device.create_image_view(info, None) }.map_err(vk_error)?;
    Ok(VulkanTextureView(Arc::new(TextureViewState {
        texture: texture.clone(),
        view,
        desc: desc.clone(),
        usage,
    })))
}
