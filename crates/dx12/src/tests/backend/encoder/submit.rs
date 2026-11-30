//! Submission owner retention when the native device is removed.

use super::retain_after;

#[cfg(feature = "hardware-tests")]
#[path = "submit_multi_tail_gpu.rs"]
mod multi_tail_gpu;

#[cfg(feature = "hardware-tests")]
#[path = "submit_partial_resume_gpu.rs"]
mod partial_resume_gpu;

#[cfg(feature = "hardware-tests")]
#[path = "submit_present_gpu.rs"]
mod submit_present_gpu;

#[cfg(feature = "hardware-tests")]
#[path = "submit/uncertain.rs"]
mod uncertain;

#[cfg(feature = "hardware-tests")]
struct QueueGate(windows::Win32::Graphics::Direct3D12::ID3D12Fence);

#[cfg(feature = "hardware-tests")]
impl QueueGate {
    fn install(
        device: &fluxel_rhi_core::api::Device<crate::Dx12>,
        lane: fluxel_rhi_core::api::LaneId,
    ) -> Self {
        use windows::Win32::Graphics::Direct3D12::D3D12_FENCE_FLAG_NONE;
        assert_eq!(device.id(), lane.device);
        // SAFETY: these fixtures exclusively own their new device and queues.
        // The gate retains its fence, and Drop always lets the lane progress.
        unsafe {
            let state = &device.native_ref().0;
            let queue = match lane.ordinal {
                0 => &state.queue,
                1 => &state.multi_queue.queue,
                _ => panic!("unexpected fixture lane"),
            };
            let fence = state.native.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Wait(&fence, 1).unwrap();
            Self(fence)
        }
    }
}

#[cfg(feature = "hardware-tests")]
impl Drop for QueueGate {
    fn drop(&mut self) {
        // SAFETY: the fixture owns the only host signal for this private fence.
        let _ = unsafe { self.0.Signal(1) };
    }
}

#[test]
fn device_removed_keeps_all_submitted_native_owners() {
    assert!(retain_after(u64::MAX, 1));
    assert!(retain_after(u64::MAX, u64::MAX));
    assert!(retain_after(10, u64::MAX));
    assert!(retain_after(10, 11));
    assert!(!retain_after(10, 10));
}
