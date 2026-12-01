//! Vulkan indirect draws and push-constant lowering.
//!
//! These operations are valid only while the parent raster module has an
//! active dynamic-rendering scope. They validate the native command shape and
//! record it immediately; this module neither owns pass state nor stores a
//! replayable command stream.

use super::*;

pub struct RasterExtras;

impl fluxel_rhi_core::backend::RasterExtrasOps<Vulkan> for RasterExtras {
    const AVAILABLE: bool = true;

    fn draw_indirect(
        encoder: &mut VulkanEncoder,
        arguments: &VulkanBuffer,
        offset: u64,
        indexed: bool,
    ) -> Result<()> {
        validate_indirect(
            encoder,
            arguments,
            offset,
            1,
            indirect_stride(indexed),
            indexed,
        )?;
        // SAFETY: validation proves that this is a live raster command buffer,
        // the retained indirect buffer has the requested usage and range, and
        // the selected command form agrees with the bound index state.
        unsafe {
            if indexed {
                encoder.device.device.cmd_draw_indexed_indirect(
                    encoder.command,
                    arguments.0.buffer,
                    offset,
                    1,
                    indirect_stride(true),
                );
            } else {
                encoder.device.device.cmd_draw_indirect(
                    encoder.command,
                    arguments.0.buffer,
                    offset,
                    1,
                    indirect_stride(false),
                );
            }
        }
        encoder.buffers.push(arguments.clone());
        Ok(())
    }

    fn multi_draw(
        encoder: &mut VulkanEncoder,
        arguments: &VulkanBuffer,
        offset: u64,
        count: u32,
        stride: u32,
        indexed: bool,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if count > 1
            && (!encoder.device.multi_draw_indirect
                || count > encoder.device.max_draw_indirect_count)
        {
            return Err(Error::InvalidRange);
        }
        validate_indirect(encoder, arguments, offset, count, stride, indexed)?;
        // SAFETY: `validate_indirect` checked the native alignment, stride,
        // count limit and buffer extent before recording this command.
        unsafe {
            if indexed {
                encoder.device.device.cmd_draw_indexed_indirect(
                    encoder.command,
                    arguments.0.buffer,
                    offset,
                    count,
                    stride,
                );
            } else {
                encoder.device.device.cmd_draw_indirect(
                    encoder.command,
                    arguments.0.buffer,
                    offset,
                    count,
                    stride,
                );
            }
        }
        encoder.buffers.push(arguments.clone());
        Ok(())
    }

    fn multi_draw_count_support(
        (args, args_offset): (&VulkanBuffer, u64),
        (count, count_offset): (&VulkanBuffer, u64),
        maximum: u32,
        stride: u32,
        indexed: bool,
    ) -> Result<()> {
        validate_count_buffer(&args.0.device, count, count_offset)?;
        validate_argument_buffer(args, args_offset, maximum, stride, indexed)
    }

    fn multi_draw_count_batches(
        _pipeline: &VulkanRasterPipeline,
        maximum: u32,
        stride: u32,
        indexed: bool,
    ) -> Result<u32> {
        validate_indirect_stride(maximum, stride, indexed)?;
        Ok(u32::from(maximum != 0))
    }

    fn multi_draw_count(
        encoder: &mut VulkanEncoder,
        arguments: &VulkanBuffer,
        offset: u64,
        counts: &VulkanBuffer,
        count_offset: u64,
        max: u32,
        stride: u32,
        indexed: bool,
    ) -> Result<()> {
        validate_count_buffer(&encoder.device, counts, count_offset)?;
        validate_indirect(encoder, arguments, offset, max, stride, indexed)?;
        if max == 0 {
            return Ok(());
        }
        // SAFETY: active pipeline, index state, usage, offsets, stride, max,
        // argument extent and count extent were checked; both buffers are retained.
        // The public lowering profile supplies the caller's count-value bound.
        unsafe {
            if indexed {
                encoder.device.device.cmd_draw_indexed_indirect_count(
                    encoder.command,
                    arguments.0.buffer,
                    offset,
                    counts.0.buffer,
                    count_offset,
                    max,
                    stride,
                );
            } else {
                encoder.device.device.cmd_draw_indirect_count(
                    encoder.command,
                    arguments.0.buffer,
                    offset,
                    counts.0.buffer,
                    count_offset,
                    max,
                    stride,
                );
            }
        }
        encoder.buffers.push(arguments.clone());
        encoder.buffers.push(counts.clone());
        Ok(())
    }

    fn set_push_constants(
        encoder: &mut VulkanEncoder,
        stages: api::StageMask,
        offset: u32,
        bytes: &[u8],
    ) -> Result<()> {
        let layout = encoder.raster_layout.ok_or(Error::InvalidState)?;
        let push_constants = encoder
            .raster_push_constants
            .as_ref()
            .ok_or(Error::InvalidState)?;
        let native_stages = push_constants.validate(stages, offset, bytes)?;
        // SAFETY: the active pipeline supplied this layout and validation
        // checked the byte range and stage visibility against that layout.
        for (stage, native_offset) in native_stages {
            unsafe {
                encoder.device.device.cmd_push_constants(
                    encoder.command,
                    layout,
                    stage,
                    native_offset,
                    bytes,
                );
            }
        }
        Ok(())
    }
}

fn indirect_stride(indexed: bool) -> u32 {
    if indexed { 20 } else { 16 }
}

fn validate_indirect(
    encoder: &VulkanEncoder,
    arguments: &VulkanBuffer,
    offset: u64,
    count: u32,
    stride: u32,
    indexed: bool,
) -> Result<()> {
    if !encoder.raster || encoder.raster_layout.is_none() || encoder.mesh_active.is_some() {
        return Err(Error::InvalidState);
    }
    validate_argument_buffer(arguments, offset, count, stride, indexed)?;
    if indexed && !encoder.raster_index_bound {
        return Err(Error::InvalidState);
    }
    Ok(())
}

fn validate_argument_buffer(
    arguments: &VulkanBuffer,
    offset: u64,
    count: u32,
    stride: u32,
    indexed: bool,
) -> Result<()> {
    if offset % 4 != 0 {
        return Err(Error::InvalidRange);
    }
    if !arguments.0.usage.contains(api::BufferUsage::INDIRECT) {
        return Err(Error::InvalidState);
    }
    validate_indirect_stride(count, stride, indexed)?;
    let bytes = if count == 0 {
        offset
    } else {
        u64::from(count - 1)
            .checked_mul(u64::from(stride))
            .and_then(|tail| offset.checked_add(tail))
            .and_then(|last| last.checked_add(u64::from(indirect_stride(indexed))))
            .ok_or(Error::InvalidRange)?
    };
    if bytes > arguments.0.size {
        return Err(Error::InvalidRange);
    }
    Ok(())
}

fn validate_indirect_stride(count: u32, stride: u32, indexed: bool) -> Result<()> {
    if count != 0 && (stride < indirect_stride(indexed) || stride % 4 != 0) {
        return Err(Error::InvalidRange);
    }
    Ok(())
}

fn validate_count_buffer(device: &DeviceState, counts: &VulkanBuffer, offset: u64) -> Result<()> {
    if !device.draw_indirect_count {
        return Err(Error::Unsupported("Vulkan draw indirect count"));
    }
    if !counts.0.usage.contains(api::BufferUsage::INDIRECT)
        || offset % 4 != 0
        || offset.checked_add(4).is_none_or(|end| end > counts.0.size)
    {
        return Err(Error::InvalidRange);
    }
    Ok(())
}
