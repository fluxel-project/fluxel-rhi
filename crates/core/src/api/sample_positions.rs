//! Explicit graphics encoder sample-position state.

use super::{CommandEncoder, Device, Error, LaneClass, Result};
use crate::backend::RasterBackend;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SamplePositionTier {
    Tier1,
    Tier2,
}

impl SamplePositionTier {
    /// Admits a pattern shape. Attachment and pipeline format support are separate.
    pub fn supports(self, samples: u32, pixels: u32) -> bool {
        match self {
            Self::Tier1 => pixels == 1 && matches!(samples, 2 | 4 | 8),
            Self::Tier2 => match pixels {
                1 => matches!(samples, 1 | 2 | 4 | 8 | 16),
                4 => matches!(samples, 1 | 2 | 4),
                _ => false,
            },
        }
    }
}

/// Offsets in sixteenths of a pixel from its center, with positive X right
/// and positive Y down. Each component must be in `-8..=7`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SamplePosition {
    pub x: i8,
    pub y: i8,
}

/// One repeated pixel pattern or a 2×2 pattern aligned to even framebuffer
/// coordinates. Each pixel stores its samples in sample-index order. A 2×2
/// grid stores pixels left to right, then top to bottom.
#[derive(Clone, Copy, Debug)]
pub struct SamplePositionPattern<'a> {
    pub samples_per_pixel: u32,
    pub pixel_count: u32,
    pub positions: &'a [SamplePosition],
}

impl SamplePositionPattern<'_> {
    #[doc(hidden)]
    pub fn validate(self, tier: SamplePositionTier) -> Result<()> {
        if !matches!(self.samples_per_pixel, 1 | 2 | 4 | 8 | 16)
            || !matches!(self.pixel_count, 1 | 4)
            || self.positions.len() != (self.samples_per_pixel * self.pixel_count) as usize
            || self.positions.len() > 16
            || self
                .positions
                .iter()
                .any(|p| !(-8..=7).contains(&p.x) || !(-8..=7).contains(&p.y))
        {
            return Err(Error::InvalidRange);
        }
        if !tier.supports(self.samples_per_pixel, self.pixel_count) {
            return Err(Error::Unsupported("programmable sample position pattern"));
        }
        Ok(())
    }
}

pub struct SamplePositionDomain<'a, B: RasterBackend> {
    device: &'a Device<B>,
    tier: SamplePositionTier,
}

impl<B: RasterBackend> Device<B> {
    pub fn programmable_sample_positions(&self) -> Option<SamplePositionDomain<'_, B>> {
        self.caps
            .programmable_sample_positions
            .map(|tier| SamplePositionDomain { device: self, tier })
    }
}

impl<B: RasterBackend> SamplePositionDomain<'_, B> {
    pub fn tier(&self) -> SamplePositionTier {
        self.tier
    }

    /// Sets graphics encoder state outside a pass. It persists until changed
    /// or reset with `None`. Draws must match the pattern's sample count.
    ///
    /// The caller sets the pattern before clearing or using a depth target.
    /// Keep the pattern that produced the retained depth for transitions,
    /// resolves, and depth/stencil copies, including on a new encoder.
    pub fn set(
        &self,
        encoder: &mut CommandEncoder<B>,
        pattern: Option<SamplePositionPattern<'_>>,
    ) -> Result<()> {
        if encoder.device != self.device.id {
            return Err(Error::WrongDevice);
        }
        if !self.device.lanes().is_empty()
            && !self
                .device
                .lanes()
                .iter()
                .any(|info| info.id == encoder.lane && info.class == LaneClass::Graphics)
        {
            return Err(Error::WrongLane);
        }
        if let Some(pattern) = pattern {
            pattern.validate(self.tier)?;
        }
        B::set_sample_positions(encoder.ready()?, pattern)
    }
}
