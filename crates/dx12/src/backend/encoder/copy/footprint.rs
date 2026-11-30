//! Native color buffer footprints and terminal padding for volume copies.

use fluxel_rhi_core::api::{self, Error, Result};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_SUBRESOURCE_FOOTPRINT,
};

/// A native buffer footprint covering exactly the copied color rows plus the
/// caller's inter-image padding. Array images occupy consecutive row bands.
pub(in crate::backend::encoder) struct ColorCopyFootprint {
    pub(in crate::backend::encoder) placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(in crate::backend::encoder) byte_end: u64,
    pub(in crate::backend::encoder) copy_height: u32,
    pub(in crate::backend::encoder) array_layer_height: u32,
    padded_volume: Option<PaddedVolume>,
}

struct PaddedVolume {
    slice_stride: u64,
    trailing_padding: u64,
    row_bytes: u64,
    placement_alignment: u64,
}

pub(in crate::backend::encoder) struct VolumeTail {
    pub(in crate::backend::encoder) placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(in crate::backend::encoder) row_bytes: u64,
    byte_len: u64,
    unaligned: bool,
}

impl VolumeTail {
    pub(in crate::backend::encoder) fn size(&self) -> u64 {
        self.byte_len
    }

    pub(in crate::backend::encoder) fn needs_scratch(&self) -> bool {
        self.unaligned
    }
}

impl ColorCopyFootprint {
    /// D3D12 bounds-checks the whole placed footprint, including the final
    /// image's padding. The public layout only requires the copied bytes there.
    /// Keep the original strides for the prefix and trim only its final slice.
    pub(in crate::backend::encoder) fn split_volume_tail(
        &mut self,
        buffer_size: u64,
    ) -> Option<VolumeTail> {
        let volume = self.padded_volume.take()?;
        if self
            .byte_end
            .checked_add(volume.trailing_padding)
            .is_some_and(|end| end <= buffer_size)
        {
            return None;
        }
        let mut placed = self.placed;
        self.placed.Footprint.Depth -= 1;
        placed.Offset += volume.slice_stride * u64::from(self.placed.Footprint.Depth);
        placed.Footprint.Depth = 1;
        placed.Footprint.Height = self.copy_height;
        Some(VolumeTail {
            placed,
            row_bytes: volume.row_bytes,
            byte_len: self.byte_end - placed.Offset,
            unaligned: placed.Offset % volume.placement_alignment != 0,
        })
    }
}

pub(in crate::backend::encoder) fn color_copy_footprint(
    format: api::TextureFormat,
    dimension: api::TextureDimension,
    layout: api::TexelCopyBufferLayout,
    extent: [u32; 3],
    texel_aligned: bool,
) -> Result<ColorCopyFootprint> {
    use crate::backend::texture::{bc_block_bytes, color_texel_bytes, dxgi_format};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    };
    let block = bc_block_bytes(format);
    let block_extent = if block.is_some() { 4 } else { 1 };
    let unit_bytes = block
        .or_else(|| color_texel_bytes(format))
        .ok_or(Error::Unsupported("DX12 color texture copy format"))?;
    let columns = extent[0].div_ceil(block_extent);
    let rows = extent[1].div_ceil(block_extent);
    let tight = columns.checked_mul(unit_bytes).ok_or(Error::InvalidRange)?;
    let (offset_alignment, pitch_alignment) = if texel_aligned {
        (unit_bytes, unit_bytes)
    } else {
        (
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
            D3D12_TEXTURE_DATA_PITCH_ALIGNMENT,
        )
    };
    if layout.offset % u64::from(offset_alignment) != 0
        || layout.bytes_per_row < tight
        || layout.bytes_per_row % pitch_alignment != 0
        || layout.rows_per_image < rows
    {
        return Err(Error::InvalidRange);
    }
    let preceding_rows = u64::from(layout.rows_per_image) * u64::from(extent[2] - 1);
    let byte_end = preceding_rows
        .checked_add(u64::from(rows - 1))
        .and_then(|n| n.checked_mul(u64::from(layout.bytes_per_row)))
        .and_then(|n| n.checked_add(u64::from(tight)))
        .and_then(|n| n.checked_add(layout.offset))
        .ok_or(Error::InvalidRange)?;
    let is_volume = dimension == api::TextureDimension::D3;
    let footprint_rows = if !is_volume {
        u32::try_from(preceding_rows + u64::from(rows)).map_err(|_| Error::InvalidRange)?
    } else if extent[2] > 1 {
        layout.rows_per_image
    } else {
        rows
    };
    let height = footprint_rows
        .checked_mul(block_extent)
        .ok_or(Error::InvalidRange)?;
    let array_layer_height = if !is_volume && extent[2] > 1 {
        layout
            .rows_per_image
            .checked_mul(block_extent)
            .ok_or(Error::InvalidRange)?
    } else {
        0
    };
    let row_pitch = u64::from(layout.bytes_per_row);
    let padded_volume =
        (is_volume && extent[2] > 1 && layout.rows_per_image > rows).then(|| PaddedVolume {
            slice_stride: u64::from(layout.rows_per_image) * row_pitch,
            trailing_padding: u64::from(layout.rows_per_image - rows) * row_pitch,
            row_bytes: u64::from(tight),
            placement_alignment: u64::from(offset_alignment),
        });
    Ok(ColorCopyFootprint {
        placed: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: layout.offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: dxgi_format(format),
                Width: columns * block_extent,
                Height: height,
                Depth: if is_volume { extent[2] } else { 1 },
                RowPitch: layout.bytes_per_row,
            },
        },
        byte_end,
        copy_height: rows * block_extent,
        array_layer_height,
        padded_volume,
    })
}
