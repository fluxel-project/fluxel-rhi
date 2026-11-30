//! Native mip-bit admission must describe the format used for allocation.
//!
//! In particular, reinterpretation and sampled-depth allocations are typeless
//! resources, so their `D3D12_FORMAT_SUPPORT1_MIP` fact is not necessarily the
//! fact reported for the public typed format.

use crate::backend::{Dx12, Dx12Instance};
use fluxel_rhi_core::api::*;
use windows::{
    Win32::Graphics::{Direct3D12::*, Dxgi::Common::*},
    core::Interface,
};

#[path = "../support.rs"]
mod support;
use support::block;

const MIPS: u16 = 2;

struct Case {
    label: &'static str,
    desc: TextureDesc,
    allocation_format: DXGI_FORMAT,
}

#[test]
fn mip_chain_admission_uses_the_native_allocation_format() {
    let device = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let native = native_device(&device);
    let cases = [
        Case {
            label: "typed RGBA8",
            desc: texture(
                TextureFormat::Rgba8Unorm,
                TextureUsage::RENDER_ATTACHMENT,
                vec![],
            ),
            allocation_format: DXGI_FORMAT_R8G8B8A8_UNORM,
        },
        Case {
            label: "typeless RGBA8 reinterpretation",
            desc: texture(
                TextureFormat::Rgba8Unorm,
                TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
                vec![TextureFormat::Rgba8UnormSrgb],
            ),
            allocation_format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
        },
        Case {
            label: "typeless sampled depth",
            desc: texture(
                TextureFormat::Depth32Float,
                TextureUsage::RENDER_ATTACHMENT | TextureUsage::TEXTURE_BINDING,
                vec![],
            ),
            allocation_format: DXGI_FORMAT_R32_TYPELESS,
        },
    ];
    let mut no_mip_case = false;

    for case in cases {
        let one_mip = TextureDesc {
            mip_levels: 1,
            ..case.desc.clone()
        };
        let Support::Supported(one_mip_support) = device.texture_support(&one_mip) else {
            panic!(
                "{} must admit a structurally eligible one-mip allocation",
                case.label
            );
        };
        let one_mip_texture = device.create_texture(&one_mip).unwrap();
        // SAFETY: the texture is owned by this device and its native resource lives for
        // this inspection; `GetDesc` is a read-only COM query.
        let one_mip_native = unsafe { one_mip_texture.native_ref().0.resource.GetDesc() };
        assert_eq!(
            one_mip_native.Format, case.allocation_format,
            "{} one-mip allocation format",
            case.label
        );
        assert_eq!(
            one_mip_native.MipLevels, 1,
            "{} one-mip allocation",
            case.label
        );
        let native_mip = format_support(&native, one_mip_native.Format)
            .unwrap_or_else(|| {
                panic!(
                    "{} allocation format has no native FORMAT_SUPPORT",
                    case.label
                )
            })
            .contains(D3D12_FORMAT_SUPPORT1_MIP);
        assert_eq!(
            one_mip_support.max_mips,
            if native_mip { 4 } else { 1 },
            "{} advertised mip ceiling from its actual allocation format",
            case.label
        );
        match device.texture_support(&case.desc) {
            Support::Supported(facts) => {
                assert!(
                    native_mip,
                    "{} advertised a mip chain without native MIP",
                    case.label
                );
                assert!(
                    facts.max_mips >= u32::from(MIPS),
                    "{} omitted its requested mip chain",
                    case.label
                );
                let texture = device.create_texture(&case.desc).unwrap();
                // SAFETY: the texture is owned by this device and its native resource lives for
                // this inspection; `GetDesc` is a read-only COM query.
                let native_desc = unsafe { texture.native_ref().0.resource.GetDesc() };
                assert_eq!(
                    native_desc.Format, case.allocation_format,
                    "{} allocation format",
                    case.label
                );
                assert_eq!(
                    native_desc.MipLevels, MIPS,
                    "{} native mip count",
                    case.label
                );
                println!(
                    "{}: allocation {:?}, native MIP=true, advertised {}, created {} levels",
                    case.label,
                    one_mip_native.Format,
                    one_mip_support.max_mips,
                    native_desc.MipLevels
                );
            }
            Support::Unsupported(reason) => {
                assert!(
                    !native_mip,
                    "{} has native MIP support but Core rejected its mip chain: {reason}",
                    case.label
                );
                no_mip_case = true;
                assert_eq!(
                    device.create_texture(&case.desc).err(),
                    Some(Error::Unsupported(reason)),
                    "{} creation follows support refusal",
                    case.label
                );
                println!(
                    "{}: allocation {:?}, native MIP=false, advertised {}; Core refused ({reason})",
                    case.label, one_mip_native.Format, one_mip_support.max_mips
                );
            }
        }
    }
    if !no_mip_case {
        println!(
            "no structurally eligible covered allocation format lacks native MIP on this adapter; refusal branch remains device-dependent"
        );
    }
}

fn texture(
    format: TextureFormat,
    usage: TextureUsage,
    view_formats: Vec<TextureFormat>,
) -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [8, 8, 1],
        array_layers: 1,
        format,
        mip_levels: u32::from(MIPS),
        samples: 1,
        usage,
        view_formats,
    }
}

fn native_device(device: &Device<Dx12>) -> ID3D12Device {
    let domain = device.native_interop().unwrap();
    // SAFETY: the guard retains the native device while this helper clones its COM reference.
    unsafe {
        let guard = domain.acquire(NativeInteropRequest::Device).unwrap();
        ID3D12Device::from_raw_borrowed(&guard.raw_pointer())
            .unwrap()
            .clone()
    }
}

fn format_support(device: &ID3D12Device, format: DXGI_FORMAT) -> Option<D3D12_FORMAT_SUPPORT1> {
    let mut facts = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: FORMAT_SUPPORT initializes exactly this stack-owned feature structure.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                std::ptr::from_mut(&mut facts).cast(),
                std::mem::size_of_val(&facts) as u32,
            )
            .ok()
            .map(|()| facts.Support1)
    }
}
