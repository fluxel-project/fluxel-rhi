//! Native-profile conformance for explicit custom CPU-visible buffers.

use super::*;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_HEAP_TYPE_READBACK,
    D3D12_HEAP_TYPE_UPLOAD, D3D12_MEMORY_POOL_L0, D3D12_MEMORY_POOL_L1,
};

const MARKER: [u8; 16] = [
    0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xf0, 0x0d,
];

#[derive(Clone, Copy)]
struct Case {
    memory: MemoryClass,
    cache: CpuVisibleBufferCache,
    pool: CpuVisibleBufferPool,
}

impl Case {
    fn placement(self) -> CpuVisibleBufferPlacement {
        CpuVisibleBufferPlacement::Custom {
            cache: self.cache,
            pool: self.pool,
        }
    }

    fn desc(self) -> &'static BufferDesc {
        match self.memory {
            MemoryClass::Upload => &UPLOAD_DESC,
            MemoryClass::Readback => &READBACK_DESC,
            MemoryClass::Device => unreachable!("only CPU-visible memory classes are tested"),
        }
    }
}

#[derive(Clone, Copy)]
enum NativeExpectation {
    Supported(D3D12_HEAP_PROPERTIES),
    Rejected(&'static str),
}

#[test]
fn custom_cpu_visible_placement_matches_native_profiles_and_gpu_visibility() {
    on_default_and_software(assert_custom_placement);
}

fn assert_custom_placement(device: &Device<Dx12>) {
    // SAFETY: the device retains its native handle for this read-only fixture.
    let native = unsafe { device.native_ref() };
    let mut architecture = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    // SAFETY: the output structure is initialized, exclusively borrowed, and
    // remains live for this synchronous feature query on its owning device.
    let architecture_available = unsafe {
        native.0.native.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&mut architecture as *mut D3D12_FEATURE_DATA_ARCHITECTURE).cast(),
            std::mem::size_of_val(&architecture) as u32,
        )
    }
    .is_ok();
    let native_topology = architecture_available.then(|| {
        if architecture.UMA.as_bool() {
            DeviceMemoryTopology::Unified {
                cache_coherent: architecture.CacheCoherentUMA.as_bool(),
            }
        } else {
            DeviceMemoryTopology::Separate
        }
    });
    assert_eq!(device.capabilities().memory_topology, native_topology);
    println!(
        "ARCHITECTURE: available={architecture_available} uma={} cache_coherent_uma={} topology={native_topology:?}",
        architecture.UMA.as_bool(),
        architecture.CacheCoherentUMA.as_bool(),
    );
    let unified = matches!(native_topology, Some(DeviceMemoryTopology::Unified { .. }));
    // SAFETY: node count is an immutable query on this test-owned live device.
    let node_mask = (unsafe { native.0.native.GetNodeCount() } > 1)
        .then_some(1)
        .unwrap_or(0);
    // SAFETY: each custom-profile query is synchronous and only reads the
    // profile of node zero selected above; the native device remains live.
    let upload = unsafe {
        native
            .0
            .native
            .GetCustomHeapProperties(node_mask, D3D12_HEAP_TYPE_UPLOAD)
    };
    let readback = unsafe {
        native
            .0
            .native
            .GetCustomHeapProperties(node_mask, D3D12_HEAP_TYPE_READBACK)
    };
    // SAFETY: as above; OPTIONS16 admission is already represented by the
    // public capability, so query GPU_UPLOAD only when it is advertised.
    let gpu_upload = device.capabilities().gpu_upload_buffers.then(|| unsafe {
        native
            .0
            .native
            .GetCustomHeapProperties(node_mask, D3D12_HEAP_TYPE_GPU_UPLOAD)
    });

    for memory in [MemoryClass::Upload, MemoryClass::Readback] {
        for cache in [
            CpuVisibleBufferCache::WriteCombined,
            CpuVisibleBufferCache::WriteBack,
        ] {
            for pool in [
                CpuVisibleBufferPool::System,
                CpuVisibleBufferPool::DeviceLocal,
            ] {
                let case = Case {
                    memory,
                    cache,
                    pool,
                };
                let expected = expected_profile(case, unified, upload, readback, gpu_upload);
                match expected {
                    NativeExpectation::Supported(profile) => println!(
                        "CUSTOM {memory:?} {cache:?} {pool:?}: admitted page={:?} pool={:?}",
                        profile.CPUPageProperty, profile.MemoryPoolPreference
                    ),
                    NativeExpectation::Rejected(reason) => {
                        println!("CUSTOM {memory:?} {cache:?} {pool:?}: rejected {reason}");
                    }
                }
                match (
                    expected,
                    device.cpu_visible_buffer_support(case.desc(), case.placement()),
                ) {
                    (NativeExpectation::Supported(_), Support::Supported(_)) => {}
                    (NativeExpectation::Rejected(reason), Support::Unsupported(actual)) => {
                        assert_eq!(actual, reason, "{memory:?} {cache:?} {pool:?}");
                    }
                    (NativeExpectation::Supported(_), Support::Unsupported(reason)) => panic!(
                        "native profile admits {memory:?} {cache:?} {pool:?}, support rejected: {reason}"
                    ),
                    (NativeExpectation::Rejected(reason), Support::Supported(_)) => {
                        panic!("native profile rejects {memory:?} {cache:?} {pool:?}: {reason}")
                    }
                }

                match expected {
                    NativeExpectation::Supported(profile) => {
                        let buffer = device
                            .create_cpu_visible_buffer(case.desc(), case.placement())
                            .unwrap_or_else(|error| {
                                panic!("native profile admitted {memory:?} {cache:?} {pool:?}: {error:?}")
                            });
                        assert_actual_profile(&buffer, profile);
                        assert_gpu_visibility(device, case, &buffer);
                    }
                    NativeExpectation::Rejected(reason) => assert!(matches!(
                        device.create_cpu_visible_buffer(case.desc(), case.placement()),
                        Err(Error::Unsupported(actual)) if actual == reason
                    )),
                }
            }
        }
    }
}

fn expected_profile(
    case: Case,
    unified: bool,
    upload: D3D12_HEAP_PROPERTIES,
    readback: D3D12_HEAP_PROPERTIES,
    gpu_upload: Option<D3D12_HEAP_PROPERTIES>,
) -> NativeExpectation {
    let device_local = case.pool == CpuVisibleBufferPool::DeviceLocal && !unified;
    let profile = match (case.memory, device_local) {
        (MemoryClass::Upload, false) => upload,
        (MemoryClass::Readback, false) => readback,
        (MemoryClass::Upload, true) => match gpu_upload {
            Some(profile) => profile,
            None => {
                return NativeExpectation::Rejected("DX12 CPU-visible device-local upload heap");
            }
        },
        (MemoryClass::Readback, true) => {
            return NativeExpectation::Rejected("DX12 custom buffer memory class and pool");
        }
        (MemoryClass::Device, _) => unreachable!("only CPU-visible memory classes are tested"),
    };
    let expected_page = match case.cache {
        CpuVisibleBufferCache::WriteCombined => D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE,
        CpuVisibleBufferCache::WriteBack => D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
    };
    let expected_pool = if device_local {
        D3D12_MEMORY_POOL_L1
    } else {
        D3D12_MEMORY_POOL_L0
    };
    if profile.CPUPageProperty != expected_page || profile.MemoryPoolPreference != expected_pool {
        NativeExpectation::Rejected("DX12 custom buffer cache policy or pool")
    } else {
        NativeExpectation::Supported(profile)
    }
}

fn assert_actual_profile(buffer: &Buffer<Dx12>, expected: D3D12_HEAP_PROPERTIES) {
    let actual = heap_properties(buffer);
    assert_eq!(actual.Type, D3D12_HEAP_TYPE_CUSTOM);
    assert_eq!(actual.CPUPageProperty, expected.CPUPageProperty);
    assert_eq!(actual.MemoryPoolPreference, expected.MemoryPoolPreference);
}

fn assert_gpu_visibility(device: &Device<Dx12>, case: Case, custom: &Buffer<Dx12>) {
    match case.memory {
        MemoryClass::Upload => {
            write_marker(device, custom, &MARKER);
            let readback = device.create_buffer(&READBACK_DESC).unwrap();
            let point = copy_marker(device, custom, &readback);
            assert_readback(device, &readback, &point, &MARKER);
        }
        MemoryClass::Readback => {
            let upload = device.create_buffer(&UPLOAD_DESC).unwrap();
            write_marker(device, &upload, &MARKER);
            let point = copy_marker(device, &upload, custom);
            assert_readback(device, custom, &point, &MARKER);
        }
        MemoryClass::Device => unreachable!("only CPU-visible memory classes are tested"),
    }
}
