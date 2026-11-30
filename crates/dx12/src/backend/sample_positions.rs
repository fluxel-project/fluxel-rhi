//! Native graphics-list sample positions and the caller's explicit state.

use super::encoder::Dx12Encoder;
use fluxel_rhi_core::api::{Error, Result, SamplePositionPattern, SamplePositionTier};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

pub(super) fn probe(device: &ID3D12Device) -> Option<SamplePositionTier> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
    // SAFETY: the selector names the writable structure below.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS2,
            std::ptr::from_mut(&mut options).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    }
    .ok()?;
    match options.ProgrammableSamplePositionsTier {
        D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_1 => Some(SamplePositionTier::Tier1),
        D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_2 => Some(SamplePositionTier::Tier2),
        _ => None,
    }
}

pub(super) struct State {
    samples: u32,
    pixels: u32,
    positions: [D3D12_SAMPLE_POSITION; 16],
}

fn sample_position_list(list: &ID3D12GraphicsCommandList) -> Result<ID3D12GraphicsCommandList1> {
    list.cast()
        .map_err(|_| Error::Unsupported("DX12 sample position command list"))
}

impl State {
    fn program(&self, list: &ID3D12GraphicsCommandList1) {
        // SAFETY: the current list is a direct graphics list and the validated
        // sample count, pixel count, and array satisfy the device's tier.
        unsafe { list.SetSamplePositions(self.samples, self.pixels, self.positions.as_ptr()) };
    }

    pub(super) fn restore(&self, list: &ID3D12GraphicsCommandList) -> Result<()> {
        self.program(&sample_position_list(list)?);
        Ok(())
    }
}

fn reset(list: &ID3D12GraphicsCommandList1) {
    // SAFETY: zero counts and a null array select the standard sample positions.
    unsafe { list.SetSamplePositions(0, 0, std::ptr::null()) };
}

pub(super) fn set(
    encoder: &mut Dx12Encoder,
    pattern: Option<SamplePositionPattern<'_>>,
) -> Result<()> {
    encoder.device.require_active()?;
    if encoder.is_compute || encoder.raster_state.is_some() {
        return Err(Error::InvalidState);
    }
    let tier = encoder
        .device
        .0
        .programmable_sample_positions
        .ok_or(Error::Unsupported("DX12 programmable sample positions"))?;
    let list = sample_position_list(&encoder.list)?;
    if let Some(pattern) = pattern {
        pattern.validate(tier)?;
        let mut positions = [D3D12_SAMPLE_POSITION::default(); 16];
        for (out, input) in positions.iter_mut().zip(pattern.positions) {
            *out = D3D12_SAMPLE_POSITION {
                X: input.x,
                Y: input.y,
            };
        }
        let state = encoder.sample_positions.get_or_insert_with(|| {
            Box::new(State {
                samples: 0,
                pixels: 0,
                positions,
            })
        });
        state.samples = pattern.samples_per_pixel;
        state.pixels = pattern.pixel_count;
        state.positions = positions;
        state.program(&list);
    } else if encoder.sample_positions.take().is_some() {
        reset(&list);
    }
    Ok(())
}

pub(super) fn check_samples(encoder: &Dx12Encoder, samples: Option<u32>) -> Result<()> {
    if let (Some(state), Some(samples)) = (&encoder.sample_positions, samples) {
        if state.samples != samples {
            return Err(Error::InvalidState);
        }
    }
    Ok(())
}

/// An implementation draw must act like the clear or blit it represents.
pub(super) fn with_standard_positions<T>(
    encoder: &Dx12Encoder,
    record: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let Some(state) = &encoder.sample_positions else {
        return record();
    };
    let list = sample_position_list(&encoder.list)?;
    reset(&list);
    let result = record();
    state.program(&list);
    result
}
