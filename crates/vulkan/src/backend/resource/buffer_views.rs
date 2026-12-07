//! Native buffer range admission shared by queries and descriptor or index binding.

use super::{VulkanBuffer, api, vk};
use api::{BufferUsage, Error, IndexFormat, Result};
use std::ops::Range;

pub(in crate::backend) fn index_view_type(
    buffer: &VulkanBuffer,
    offset: u64,
    size: u64,
    format: IndexFormat,
) -> Result<vk::IndexType> {
    let (stride, index_type) = match format {
        IndexFormat::Uint16 => (2, vk::IndexType::UINT16),
        IndexFormat::Uint32 => (4, vk::IndexType::UINT32),
    };
    if size == 0
        || offset % stride != 0
        || size % stride != 0
        || !buffer.0.usage.contains(BufferUsage::INDEX)
        || offset
            .checked_add(size)
            .is_none_or(|end| end > buffer.0.size)
    {
        return Err(Error::InvalidRange);
    }
    Ok(index_type)
}

pub(in crate::backend) fn storage_descriptor_range(
    buffer: &VulkanBuffer,
    range: &Range<u64>,
    min_size: u64,
) -> Result<u64> {
    let size = range
        .end
        .checked_sub(range.start)
        .ok_or(Error::InvalidRange)?;
    let device = &buffer.0.device;
    if !buffer.0.usage.contains(BufferUsage::STORAGE)
        || range.end > buffer.0.size
        || size == 0
        || size < min_size
        || range.start % device.storage_buffer_alignment != 0
        || size > device.max_storage_buffer_range
    {
        return Err(Error::InvalidRange);
    }
    Ok(size)
}
