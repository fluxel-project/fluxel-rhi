//! Enables GPU-based validation for descriptor fixtures before device creation.

use std::sync::Once;
use windows::Win32::Graphics::Direct3D12::{D3D12GetDebugInterface, ID3D12Debug1};

pub fn enable_gpu_validation() {
    if std::env::var_os("FLUXEL_DX12_DEBUG").is_none() {
        return;
    }
    static ENABLE: Once = Once::new();
    ENABLE.call_once(|| {
        let mut debug: Option<ID3D12Debug1> = None;
        // SAFETY: every test in this binary calls this before opening a
        // device. Once keeps the process-wide setup ahead of all device opens.
        unsafe {
            D3D12GetDebugInterface(&mut debug).expect("D3D12 GPU validation interface");
            let debug = debug.expect("D3D12 debug interface");
            debug.EnableDebugLayer();
            debug.SetEnableGPUBasedValidation(true);
        }
        println!("D3D12 GPU-based validation enabled before device creation");
    });
}
