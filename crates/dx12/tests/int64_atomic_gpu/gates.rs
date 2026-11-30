//! Native DX12 capability and shader-admission coverage for Int64 atomics.

use super::*;
use std::sync::Arc;
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

const HLSL: &[u8] = b"[numthreads(1, 1, 1)] void main() {}";
const SM60_DXIL: &[u8] = include_bytes!("../assets/texture_atomics/native_uint.dxil");

#[test]
fn int64_atomic_domains_match_options_and_shader_admission() {
    let instance = Dx12Instance::new().unwrap().instance().unwrap();
    let adapters = instance.enumerate().unwrap();
    assert!(!adapters.is_empty());
    for adapter in adapters {
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap_or_else(|error| panic!("{}: {error:?}", adapter.name));
        println!("{}:", adapter.name);
        check_adapter(&device);
    }
}

fn check_adapter(device: &Device<Dx12>) {
    let facts = native_facts(device);
    let caps = device.capabilities();
    let buffer_caps = [
        caps.shader_int64_atomic_buffer_add,
        caps.shader_int64_atomic_buffer_min,
        caps.shader_int64_atomic_buffer_max,
        caps.shader_int64_atomic_buffer_umin,
        caps.shader_int64_atomic_buffer_umax,
        caps.shader_int64_atomic_buffer_and,
        caps.shader_int64_atomic_buffer_or,
        caps.shader_int64_atomic_buffer_xor,
        caps.shader_int64_atomic_buffer_exchange,
        caps.shader_int64_atomic_buffer_compare_exchange,
    ];
    let workgroup_caps = [
        caps.shader_int64_atomic_workgroup_add,
        caps.shader_int64_atomic_workgroup_min,
        caps.shader_int64_atomic_workgroup_max,
        caps.shader_int64_atomic_workgroup_umin,
        caps.shader_int64_atomic_workgroup_umax,
        caps.shader_int64_atomic_workgroup_and,
        caps.shader_int64_atomic_workgroup_or,
        caps.shader_int64_atomic_workgroup_xor,
        caps.shader_int64_atomic_workgroup_exchange,
        caps.shader_int64_atomic_workgroup_compare_exchange,
    ];

    assert_domain(
        device,
        &facts,
        "descriptor-heap buffer",
        super::BUFFER_FEATURES,
        buffer_caps,
        facts.buffer,
    );
    assert_domain(
        device,
        &facts,
        "group-shared workgroup",
        super::WORKGROUP_FEATURES,
        workgroup_caps,
        facts.workgroup,
    );
}

#[test]
fn int64_atomic_buffer_views_reject_misaligned_and_out_of_range_bindings() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let buffer = device
        .create_buffer(&BufferDesc {
            label: None,
            size: 128,
            usage: BufferUsage::STORAGE,
            memory: MemoryClass::Device,
        })
        .unwrap();

    let raw = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![storage_layout_entry(0, 16)],
        })
        .unwrap();
    assert!(
        device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &raw,
                entries: &[storage_resource(0, &buffer, 0..16, StorageBufferView::Raw)],
            })
            .is_ok()
    );
    for range in [2..18, 120..136, 0..12] {
        assert!(
            device
                .create_bind_group(&BindGroupDesc {
                    label: None,
                    layout: &raw,
                    entries: &[storage_resource(0, &buffer, range, StorageBufferView::Raw)],
                })
                .is_err()
        );
    }

    let structured = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: None,
            entries: vec![storage_layout_entry(0, 16)],
        })
        .unwrap();
    assert!(
        device
            .create_bind_group(&BindGroupDesc {
                label: None,
                layout: &structured,
                entries: &[storage_resource(
                    0,
                    &buffer,
                    16..32,
                    StorageBufferView::Structured { stride: 16 },
                )],
            })
            .is_ok()
    );
    for range in [4..20, 0..20, 112..144] {
        assert!(
            device
                .create_bind_group(&BindGroupDesc {
                    label: None,
                    layout: &structured,
                    entries: &[storage_resource(
                        0,
                        &buffer,
                        range,
                        StorageBufferView::Structured { stride: 16 },
                    )],
                })
                .is_err()
        );
    }
}

fn assert_domain(
    device: &Device<Dx12>,
    facts: &NativeFacts,
    name: &str,
    features: [&str; 10],
    reported: [bool; 10],
    native: bool,
) {
    assert_eq!(reported, [native; 10], "{name} capability projection");
    for (feature, supported) in features.into_iter().zip(reported) {
        let admitted = !matches!(
            device.shader_route(&shader_desc(
                ShaderFormat::Hlsl(66),
                ShaderStage::Compute,
                feature
            )),
            ShaderRoute::Unsupported
        );
        assert_eq!(admitted, supported, "{name}: {feature}");
        if !supported {
            assert!(matches!(
                block(device.shader(shader_desc(
                    ShaderFormat::Hlsl(66),
                    ShaderStage::Compute,
                    feature
                ))),
                Err(Error::Unsupported(_))
            ));
        } else {
            let old_dxil = ShaderDesc {
                label: None,
                format: ShaderFormat::Dxil,
                bytes: Arc::from(SM60_DXIL),
                entries: vec![ShaderEntryPoint {
                    name: "main".into(),
                    stage: ShaderStage::Compute,
                    workgroup_size: Some([1, 1, 1]),
                }],
                required_features: vec![feature.into()],
            };
            assert!(matches!(
                block(device.shader(old_dxil)),
                Err(Error::Unsupported(_))
            ));
        }

        for (profile, stage, reason) in [
            (65, ShaderStage::Compute, "SM6.5"),
            (66, ShaderStage::Fragment, "fragment stage"),
            (
                facts.maximum_model.saturating_add(1),
                ShaderStage::Compute,
                "above device maximum",
            ),
        ] {
            let desc = shader_desc(ShaderFormat::Hlsl(profile), stage, feature);
            assert!(
                matches!(device.shader_route(&desc), ShaderRoute::Unsupported),
                "{name}: {feature} must reject {reason} (adapter maximum SM{})",
                facts.maximum_model,
            );
            assert!(
                matches!(block(device.shader(desc)), Err(Error::Unsupported(_))),
                "{name}: {feature} must reject {reason} during shader creation",
            );
        }
    }
}

fn shader_desc(profile: ShaderFormat, stage: ShaderStage, feature: &str) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format: profile,
        bytes: Arc::from(HLSL),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage,
            workgroup_size: (stage == ShaderStage::Compute).then_some([1, 1, 1]),
        }],
        required_features: vec![feature.into()],
    }
}

#[derive(Clone, Copy)]
struct NativeFacts {
    buffer: bool,
    workgroup: bool,
    maximum_model: u16,
}

fn native_facts(device: &Device<Dx12>) -> NativeFacts {
    let domain = device.native_interop().unwrap();
    // SAFETY: the native interop guard retains the borrowed COM device for all
    // synchronous feature queries, and each query receives its matching initialized structure.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        let pointer = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&pointer).unwrap();
        let mut options1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        let mut options9 = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
        let mut options11 = D3D12_FEATURE_DATA_D3D12_OPTIONS11::default();
        let maximum_model = maximum_shader_model(native);
        let sm66 = maximum_model >= 66;
        let int64 = query(native, D3D12_FEATURE_D3D12_OPTIONS1, &mut options1)
            && options1.Int64ShaderOps.as_bool();
        let group_shared = query(native, D3D12_FEATURE_D3D12_OPTIONS9, &mut options9)
            && options9.AtomicInt64OnGroupSharedSupported.as_bool();
        let descriptor_heap = query(native, D3D12_FEATURE_D3D12_OPTIONS11, &mut options11)
            && options11
                .AtomicInt64OnDescriptorHeapResourceSupported
                .as_bool();
        println!(
            "Int64 atomics: maximum SM{maximum_model}, SM6.6={sm66}, Int64ShaderOps={int64}, OPTIONS9 group shared={group_shared}, OPTIONS11 descriptor heap={descriptor_heap}"
        );
        NativeFacts {
            buffer: sm66 && int64 && descriptor_heap,
            workgroup: sm66 && int64 && group_shared,
            maximum_model,
        }
    }
}

fn shader_model_number(model: D3D_SHADER_MODEL) -> u16 {
    let encoded = model.0 as u16;
    (encoded >> 4) * 10 + (encoded & 0x0f)
}

fn maximum_shader_model(native: &ID3D12Device) -> u16 {
    for requested in (60..=69).rev() {
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL(((requested / 10) * 16 + requested % 10).into()),
        };
        // SAFETY: the selector matches the initialized shader model structure.
        if unsafe { query(native, D3D12_FEATURE_SHADER_MODEL, &mut model) } {
            return shader_model_number(model.HighestShaderModel);
        }
    }
    0
}

/// # Safety
/// `value` must be the initialized output structure prescribed by `feature`.
unsafe fn query<T>(native: &ID3D12Device, feature: D3D12_FEATURE, value: &mut T) -> bool {
    // SAFETY: the caller selects the matching feature-data structure and keeps it live.
    unsafe {
        native.CheckFeatureSupport(
            feature,
            std::ptr::from_mut(value).cast(),
            std::mem::size_of::<T>() as u32,
        )
    }
    .is_ok()
}
