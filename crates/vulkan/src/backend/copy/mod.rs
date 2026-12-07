//! Native transfer commands split by buffer and image responsibilities.

mod buffer;
mod texture;

pub(super) use buffer::{copy_buffer, write_buffer};
pub(super) use texture::{
    blit, buffer_to_texture, buffer_to_texture_support, copy_texture, copy_texture_support,
    resolve, resolve_support, texture_to_buffer, texture_to_buffer_support, write_texture,
};

fn lane_supports_graphics(encoder: &super::VulkanEncoder) -> bool {
    encoder.lane.ordinal == 0 || (encoder.lane.ordinal == 1 && encoder.device.compute_graphics)
}
