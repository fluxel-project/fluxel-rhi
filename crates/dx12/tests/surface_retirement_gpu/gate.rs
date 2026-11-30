//! Native shared-fence gate used to hold a surface submission before release.

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12ExternalHandle};
use std::{
    os::windows::io::{FromRawHandle, OwnedHandle},
    sync::mpsc,
    thread::{self, JoinHandle},
    time::Duration,
};
use windows::{
    Win32::{
        Foundation::{GENERIC_ALL, HANDLE},
        Graphics::{Direct3D12::*, Dxgi::Common::*},
    },
    core::{Interface, PCWSTR},
};

/// A one-shot native wait. Dropping it releases the signal so a failed test
/// setup cannot strand the Direct queue behind this fixture-owned fence.
pub(super) struct Gate {
    fence: ID3D12Fence,
    _resource: ID3D12Resource,
    memory: ExternalMemory<Dx12>,
    wait: Option<ExternalSync<Dx12>>,
    released: bool,
    watchdog: Option<(mpsc::Sender<()>, JoinHandle<bool>)>,
}

impl Gate {
    pub(super) fn new(device: &Device<Dx12>) -> Self {
        let native = native_device(device);
        // SAFETY: the device remains alive and the returned fence is owned by this fixture.
        let fence = unsafe { native.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_SHARED) }
            .expect("create shared surface-retirement fence");
        // SAFETY: the fence is live and was allocated with shared-handle support.
        let fence_handle =
            unsafe { native.CreateSharedHandle(&fence, None, GENERIC_ALL.0, PCWSTR::null()) }
                .expect("share surface-retirement fence");
        let (resource, resource_handle) = shared_buffer(&native);
        let external = device.external().expect("DX12 external bridge");
        // SAFETY: this handle owns the 16-byte same-device shared resource created below.
        let memory = unsafe {
            external.import_memory(
                Dx12ExternalHandle::Resource(resource_handle),
                &ExternalResourceDesc {
                    size: 16,
                    offset: 0,
                    usage: BufferUsage::COPY_DST,
                },
            )
        }
        .expect("import surface-retirement dummy resource");
        // SAFETY: the handle transfers ownership and the fixture signals the same fence.
        let wait = unsafe {
            external.import_sync(Dx12ExternalHandle::Fence {
                handle: owned(fence_handle),
                value: 1,
            })
        }
        .expect("import surface-retirement fence");
        Self {
            fence,
            _resource: resource,
            memory,
            wait: Some(wait),
            released: false,
            watchdog: None,
        }
    }

    /// Splits the encoder at a native Queue::Wait before use of the Surface image.
    pub(super) fn record_wait(
        &mut self,
        device: &Device<Dx12>,
        encoder: &mut CommandEncoder<Dx12>,
    ) {
        let wait = self.wait.take().expect("surface gate recorded once");
        device
            .external()
            .expect("DX12 external bridge")
            .acquire(encoder, &self.memory, wait)
            .expect("record native surface-retirement wait");
        let (cancel, stop) = mpsc::channel();
        let fence = self.fence.clone();
        self.watchdog = Some((
            cancel,
            thread::spawn(move || {
                if stop.recv_timeout(Duration::from_secs(10))
                    == Err(mpsc::RecvTimeoutError::Timeout)
                {
                    // SAFETY: the thread retains the fence and only releases
                    // the fixture-owned wait at value 1 if the test stalls.
                    let _ = unsafe { fence.Signal(1) };
                    return true;
                }
                false
            }),
        ));
    }

    pub(super) fn release(&mut self) {
        assert!(
            !self.stop_watchdog(),
            "Surface work exceeded the fence watchdog"
        );
        if !std::mem::replace(&mut self.released, true) {
            // SAFETY: the cancelled watchdog left the signal for this thread.
            unsafe { self.fence.Signal(1) }.expect("release surface-retirement gate");
        }
    }

    fn stop_watchdog(&mut self) -> bool {
        let Some((cancel, worker)) = self.watchdog.take() else {
            return false;
        };
        let _ = cancel.send(());
        worker.join().unwrap_or(true)
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        self.stop_watchdog();
        if !std::mem::replace(&mut self.released, true) {
            // SAFETY: best-effort recovery of the one fence signal during an
            // unwind/device-loss path. The resource/fence fields stay alive
            // through this call and the encoder retains the imported memory.
            let _ = unsafe { self.fence.Signal(1) };
        }
    }
}

fn native_device(device: &Device<Dx12>) -> ID3D12Device {
    let domain = device.native_interop().expect("DX12 native interop");
    // SAFETY: the guard owns the RHI device interface while we clone its COM ref.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .clone()
    }
}

fn shared_buffer(native: &ID3D12Device) -> (ID3D12Resource, OwnedHandle) {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 16,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut resource = None;
    // SAFETY: the descriptors match a default-heap shared buffer and the output is writable.
    unsafe {
        native.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_SHARED,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut resource,
        )
    }
    .unwrap();
    let resource = resource.expect("shared dummy resource");
    // SAFETY: the live resource was allocated on a shared heap.
    let handle =
        unsafe { native.CreateSharedHandle(&resource, None, GENERIC_ALL.0, PCWSTR::null()) }
            .unwrap();
    (resource, owned(handle))
}

fn owned(handle: HANDLE) -> OwnedHandle {
    // SAFETY: CreateSharedHandle returned ownership of this NT handle.
    unsafe { OwnedHandle::from_raw_handle(handle.0) }
}
