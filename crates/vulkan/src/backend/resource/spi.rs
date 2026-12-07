//! Resource SPI forwarding to the Vulkan resource and binding owners.

use super::super::*;

impl fluxel_rhi_core::backend::ResourceBackend for Vulkan {
    fn buffer_support(
        device: &VulkanDevice,
        desc: &api::BufferDesc,
    ) -> api::Support<api::BufferSupport> {
        resource::buffer_support(device, desc)
    }
    fn storage_buffer_view_support(
        buffer: &VulkanBuffer,
        range: std::ops::Range<u64>,
        _view: api::StorageBufferView,
        _access: api::StorageAccess,
    ) -> Result<()> {
        // Core has validated the storage ABI and access. Both ABIs use the same Vulkan descriptor.
        resource::buffer_views::storage_descriptor_range(buffer, &range, 0).map(|_| ())
    }
    fn index_buffer_view_support(
        buffer: &VulkanBuffer,
        range: std::ops::Range<u64>,
        format: api::IndexFormat,
    ) -> Result<()> {
        let size = range
            .end
            .checked_sub(range.start)
            .ok_or(Error::InvalidRange)?;
        resource::buffer_views::index_view_type(buffer, range.start, size, format).map(|_| ())
    }
    fn texture_support(
        device: &VulkanDevice,
        desc: &api::TextureDesc,
    ) -> api::Support<api::TextureSupport> {
        resource::texture_support(device, desc)
    }
    fn create_buffer(device: &VulkanDevice, desc: &api::BufferDesc) -> Result<VulkanBuffer> {
        resource::create_buffer(device, desc)
    }
    fn create_texture(device: &VulkanDevice, desc: &api::TextureDesc) -> Result<VulkanTexture> {
        resource::create_texture(device, desc)
    }
    fn texture_uses_native_transient_attachment(texture: &VulkanTexture) -> bool {
        texture.0.lazy_allocated
    }
    fn texture_view_support(
        device: &VulkanDevice,
        texture: &VulkanTexture,
        desc: &api::TextureViewDesc,
    ) -> Result<()> {
        super::view::texture_view_support(device, texture, desc)
    }
    fn create_view(
        device: &VulkanDevice,
        texture: &VulkanTexture,
        desc: &api::TextureViewDesc,
    ) -> Result<VulkanTextureView> {
        resource::create_view(device, texture, desc)
    }
    fn texture_view_usage_support(
        device: &VulkanDevice,
        texture: &VulkanTexture,
        desc: &api::TextureViewDesc,
        usage: api::TextureUsage,
    ) -> Result<()> {
        resource::view_usage_support(device, texture, desc, usage)
    }
    fn create_texture_view_with_usage(
        device: &VulkanDevice,
        texture: &VulkanTexture,
        desc: &api::TextureViewDesc,
        usage: api::TextureUsage,
    ) -> Result<VulkanTextureView> {
        resource::create_view_with_usage(device, texture, desc, usage)
    }
    fn sampled_texture_view_support(
        device: &VulkanDevice,
        texture: &VulkanTexture,
        desc: &api::TextureViewDesc,
        _mapping: api::TextureComponentMapping,
    ) -> Result<()> {
        super::view::sampled_view_support(device, texture, desc)
    }
    fn create_sampled_texture_view(
        device: &VulkanDevice,
        texture: &VulkanTexture,
        desc: &api::TextureViewDesc,
        mapping: api::TextureComponentMapping,
    ) -> Result<VulkanTextureView> {
        super::view::create_sampled_view(device, texture, desc, mapping)
    }
    fn texture_3d_attachment_slice_support(
        device: &VulkanDevice,
        texture: &VulkanTexture,
        desc: &api::TextureViewDesc,
        depth_slice: u32,
    ) -> Result<()> {
        resource::volume_attachment_slice_support(device, texture, desc, depth_slice)
    }
    fn create_texture_3d_attachment_slice(
        device: &VulkanDevice,
        texture: &VulkanTexture,
        desc: &api::TextureViewDesc,
        depth_slice: u32,
    ) -> Result<VulkanTextureView> {
        resource::create_volume_attachment_slice(device, texture, desc, depth_slice)
    }
    fn sampler_support(device: &VulkanDevice, desc: &api::SamplerDesc) -> Result<()> {
        super::sampler_info(device, desc).map(|_| ())
    }
    fn create_sampler(device: &VulkanDevice, desc: &api::SamplerDesc) -> Result<VulkanSampler> {
        resource::create_sampler(device, desc)
    }
    fn bind_group_layout_support(
        device: &VulkanDevice,
        desc: &api::BindGroupLayoutDesc,
    ) -> Result<()> {
        pipeline::group_layout_support(device, desc)
    }
    fn create_bind_group_layout(
        device: &VulkanDevice,
        desc: &api::BindGroupLayoutDesc,
    ) -> Result<VulkanBindGroupLayout> {
        pipeline::create_group_layout(device, desc)
    }
    fn create_bind_group(
        device: &VulkanDevice,
        desc: &api::BindGroupDesc<'_, Self>,
    ) -> Result<VulkanBindGroup> {
        pipeline::create_group(device, desc)
    }
    fn create_pipeline_layout(
        device: &VulkanDevice,
        desc: &api::PipelineLayoutDesc<'_, Self>,
    ) -> Result<VulkanPipelineLayout> {
        pipeline::create_layout(device, desc)
    }
    fn pipeline_layout_support(
        device: &VulkanDevice,
        desc: &api::PipelineLayoutDesc<'_, Self>,
    ) -> Result<()> {
        pipeline::pipeline_layout_support(device, desc)
    }
}
