//! Real DX12 readback after direct staging writes and recording cancellation.

#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};

#[path = "direct_staging_gpu/buffer.rs"]
mod buffer;
#[path = "support/single_submission.rs"]
mod single_submission;
#[path = "support/mod.rs"]
mod support;
#[path = "direct_staging_gpu/texture.rs"]
mod texture;

use single_submission::submit;
use support::block;
