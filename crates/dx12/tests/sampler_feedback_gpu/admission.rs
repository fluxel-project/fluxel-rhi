//! Adapter capability and Tier 0.9 sampler-feedback binding admission.

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use windows::{
    Win32::{Foundation::E_INVALIDARG, Graphics::Direct3D12::*},
    core::Interface,
};

use super::support::block;

#[test]
fn sampler_feedback_capability_matches_each_native_adapter() {
    let source = Dx12Instance::new().unwrap();
    let instance = source.instance().unwrap();
    let mut adapters = instance.enumerate().unwrap();
    match instance.request_adapter(AdapterPreference::Software) {
        Ok(adapter) if !adapters.iter().any(|known| known.id == adapter.id) => {
            adapters.push(adapter);
        }
        Ok(_) | Err(_) => {}
    }
    assert!(!adapters.is_empty(), "DX12 fixture requires an adapter");

    let mut unsupported = 0;
    let mut tier09 = 0;
    for adapter in adapters {
        let name = adapter.name;
        let device = block(instance.open(DeviceRequest {
            adapter: adapter.id,
            required_features: vec![],
        }))
        .unwrap();
        let public = device.capabilities().sampler_feedback;
        assert_eq!(
            public,
            native_tier(&device),
            "adapter={name}: public sampler-feedback capability disagrees with OPTIONS7"
        );
        eprintln!("adapter={name}, sampler_feedback={public:?}");
        match public {
            None => {
                unsupported += 1;
                assert!(device.sampler_feedback().is_none());
                assert!(matches!(
                    device.create_bind_group_layout(&BindGroupLayoutDesc {
                        label: None,
                        entries: vec![BindGroupLayoutEntry {
                            binding: 0,
                            visibility: vec![ShaderStage::Fragment],
                            ty: BindingType::SamplerFeedback {
                                mode: SamplerFeedbackMode::MinMip,
                                dimension: TextureViewDimension::D2,
                            },
                            count: BindingCount::One,
                            partially_bound: false,
                            nonuniform_indexing: false,
                        }],
                    }),
                    Err(Error::Unsupported("sampler feedback binding"))
                ));
            }
            Some(SamplerFeedbackTier::Tier09) => {
                tier09 += 1;
                assert_tier09_binding_admission(&device);
            }
            Some(SamplerFeedbackTier::Tier10) => {}
        }
    }
    eprintln!("sampler-feedback adapters: unsupported={unsupported}, tier09={tier09}");
}

/// Tier 0.9 validates only the documented safe binding shape.  Invalid
/// sampler/view combinations remain a caller-side unsafe-contract violation,
/// so this fixture never asks a driver to execute one.
fn assert_tier09_binding_admission(device: &Device<Dx12>) {
    let domain = device.sampler_feedback().unwrap();
    let texture = device
        .create_texture(&TextureDesc {
            label: Some("Tier 0.9 sampler-feedback target".into()),
            dimension: TextureDimension::D2,
            extent: [32, 32, 1],
            array_layers: 2,
            format: TextureFormat::Rgba8Unorm,
            mip_levels: 3,
            samples: 1,
            usage: TextureUsage::TEXTURE_BINDING,
            view_formats: vec![],
        })
        .unwrap();
    let map = domain
        .create_map(
            &texture,
            SamplerFeedbackDesc {
                mode: SamplerFeedbackMode::MinMip,
                mip_region: [4, 4],
            },
        )
        .unwrap();
    let view = device
        .create_view(
            &texture,
            &TextureViewDesc {
                format: TextureFormat::Rgba8Unorm,
                dimension: TextureViewDimension::D2Array,
                aspects: TextureAspects::COLOR,
                mips: 0..3,
                layers: 0..2,
            },
        )
        .unwrap();
    let sampler = device
        .create_sampler(&SamplerDesc {
            label: Some("Tier 0.9 clamp sampler".into()),
            address: [AddressMode::ClampToEdge; 3],
            mag_filter: FilterMode::Nearest,
            min_filter: FilterMode::Nearest,
            mip_filter: FilterMode::Nearest,
            lod: 0.0..3.0,
            anisotropy: 1,
            compare: None,
            border: None,
        })
        .unwrap();
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        ty,
        visibility: vec![ShaderStage::Compute],
        count: BindingCount::One,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let layout = device
        .create_bind_group_layout(&BindGroupLayoutDesc {
            label: Some("Tier 0.9 sampler-feedback layout".into()),
            entries: vec![
                entry(
                    0,
                    BindingType::SampledTexture {
                        sample: TextureSampleType::Float,
                        dimension: TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                ),
                entry(
                    1,
                    BindingType::Sampler {
                        filtering: false,
                        comparison: false,
                    },
                ),
                entry(
                    2,
                    BindingType::SamplerFeedback {
                        mode: SamplerFeedbackMode::MinMip,
                        dimension: TextureViewDimension::D2Array,
                    },
                ),
            ],
        })
        .unwrap();
    device
        .create_bind_group(&BindGroupDesc {
            label: Some("Tier 0.9 sampler-feedback group".into()),
            layout: &layout,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    // SAFETY: this full-mip/layer SRV and clamp sampler satisfy
                    // the Tier 0.9 pairing preconditions for a matching map.
                    resource: BindingResource::SamplerFeedback(unsafe { map.binding() }),
                },
            ],
        })
        .unwrap();
}

fn native_tier(device: &Device<Dx12>) -> Option<SamplerFeedbackTier> {
    let interop = device.native_interop().unwrap();
    // SAFETY: the native guard retains this device for these synchronous feature probes.
    unsafe {
        let guard = interop.acquire(NativeInteropRequest::Device).unwrap();
        let raw = guard.raw_pointer();
        let native = ID3D12Device::from_raw_borrowed(&raw).unwrap();
        if highest_shader_model(native) < 65 || native.cast::<ID3D12Device8>().is_err() {
            return None;
        }
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
        native
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                std::ptr::from_mut(&mut options).cast(),
                std::mem::size_of_val(&options) as u32,
            )
            .ok()?;
        match options.SamplerFeedbackTier {
            D3D12_SAMPLER_FEEDBACK_TIER_0_9 => Some(SamplerFeedbackTier::Tier09),
            D3D12_SAMPLER_FEEDBACK_TIER_1_0 => Some(SamplerFeedbackTier::Tier10),
            _ => None,
        }
    }
}

fn highest_shader_model(device: &ID3D12Device) -> u16 {
    for minor in (0..=9).rev() {
        let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL(0x60 + minor),
        };
        // SAFETY: the feature selector and initialized model record agree.
        let result = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                std::ptr::from_mut(&mut model).cast(),
                std::mem::size_of_val(&model) as u32,
            )
        };
        match result {
            Ok(()) if model.HighestShaderModel.0 >= 0x60 => {
                return 60 + (model.HighestShaderModel.0 - 0x60) as u16;
            }
            Err(error) if error.code() == E_INVALIDARG => {}
            _ => return 0,
        }
    }
    0
}
