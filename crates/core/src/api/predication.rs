//! Explicit GPU predication from a caller-produced buffer word.

use super::{Buffer, CommandEncoder, ComputePass, Device, Error, RasterPass, Result};
use crate::backend::{CommandBackend, RasterBackend};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PredicateOp {
    SkipIfZero,
    SkipIfNonZero,
}

/// An aligned little-endian 64-bit word in an indirect-usage buffer.
/// Its producer and transition to indirect read are caller-owned.
pub struct Predicate<'a, B: CommandBackend> {
    pub buffer: &'a Buffer<B>,
    pub offset: u64,
    pub op: PredicateOp,
}

#[doc(hidden)]
pub trait PredicationBackend: CommandBackend {
    /// Admission failures must leave native recording unchanged.
    fn set_predication(
        encoder: &mut Self::NativeEncoder,
        predicate: Option<(&Self::NativeBuffer, u64, PredicateOp)>,
    ) -> Result<()>;
}

pub struct PredicationDomain<'a, B: PredicationBackend> {
    device: &'a Device<B>,
}

impl<B: PredicationBackend> Device<B> {
    pub fn predication(&self) -> Option<PredicationDomain<'_, B>> {
        self.caps
            .predication
            .then_some(PredicationDomain { device: self })
    }
}

impl<B: PredicationBackend> PredicationDomain<'_, B> {
    /// Replaces the current predicate or disables it with `None`. The GPU
    /// snapshots the value at this command. Subsequent eligible commands are
    /// conditional until replaced, disabled, or the encoder ends. This
    /// includes eligible pass clears and resolves recorded in that interval.
    /// Clear predication before a native queue boundary, staged readback,
    /// or a command that produces a reusable acceleration input snapshot.
    pub fn set(
        &self,
        encoder: &mut CommandEncoder<B>,
        predicate: Option<Predicate<'_, B>>,
    ) -> Result<()> {
        let predicate = self.validate(encoder, predicate)?;
        B::set_predication(encoder.ready()?, predicate)
    }

    pub fn set_compute(
        &self,
        pass: &mut ComputePass<'_, B>,
        predicate: Option<Predicate<'_, B>>,
    ) -> Result<()> {
        self.set_in_pass(pass.encoder, pass.active, predicate)
    }

    pub fn set_raster(
        &self,
        pass: &mut RasterPass<'_, B>,
        predicate: Option<Predicate<'_, B>>,
    ) -> Result<()>
    where
        B: RasterBackend,
    {
        self.set_in_pass(pass.encoder, pass.active, predicate)
    }

    fn set_in_pass(
        &self,
        encoder: &mut CommandEncoder<B>,
        active: bool,
        predicate: Option<Predicate<'_, B>>,
    ) -> Result<()> {
        let predicate = self.validate(encoder, predicate)?;
        if !active || encoder.poisoned {
            return Err(Error::InvalidState);
        }
        B::set_predication(
            encoder.native.as_mut().ok_or(Error::InvalidState)?,
            predicate,
        )
    }

    fn validate<'b>(
        &self,
        encoder: &CommandEncoder<B>,
        predicate: Option<Predicate<'b, B>>,
    ) -> Result<Option<(&'b B::NativeBuffer, u64, PredicateOp)>> {
        if encoder.device != self.device.id {
            return Err(Error::WrongDevice);
        }
        predicate
            .map(|predicate| {
                if predicate.buffer.device != self.device.id {
                    return Err(Error::WrongDevice);
                }
                if predicate.offset % 8 != 0 || predicate.offset.checked_add(8).is_none() {
                    return Err(Error::InvalidRange);
                }
                Ok((&predicate.buffer.native, predicate.offset, predicate.op))
            })
            .transpose()
    }
}
