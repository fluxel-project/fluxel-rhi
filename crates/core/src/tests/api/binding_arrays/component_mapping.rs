//! Sampled texture component-mapping admission before backend SPI calls.
use super::{SAMPLED_TEXTURE_VIEW_CREATE_CALLS, SAMPLED_TEXTURE_VIEW_SUPPORT_CALLS};
use crate::api::tests::type_contract_tests::NativeShared;
use crate::{api::*, backend::*};
use std::sync::Arc;

fn device(component_mapping: bool) -> Device<NativeShared> {
    let id = DeviceId::allocate().unwrap();
    let mut caps = DeviceCapabilities::default();
    caps.sampled_texture_component_mapping = component_mapping;
    // SAFETY: this fixture supplies a native handle and capabilities for the same mock device.
    unsafe { Device::from_native(id, Arc::new(()), caps) }
}

fn texture_desc() -> TextureDesc {
    TextureDesc {
        label: None,
        dimension: TextureDimension::D2,
        extent: [4, 4, 1],
        array_layers: 1,
        format: TextureFormat::Rgba8Unorm,
        mip_levels: 1,
        samples: 1,
        usage: TextureUsage::TEXTURE_BINDING,
        view_formats: vec![],
    }
}

fn view_desc() -> TextureViewDesc {
    TextureViewDesc {
        format: TextureFormat::Rgba8Unorm,
        dimension: TextureViewDimension::D2,
        aspects: TextureAspects::COLOR,
        mips: 0..1,
        layers: 0..1,
    }
}

const SWIZZLE_BGR: TextureComponentMapping = TextureComponentMapping([
    TextureComponent::Blue,
    TextureComponent::Green,
    TextureComponent::Red,
    TextureComponent::Alpha,
]);

fn reset_backend_calls() {
    SAMPLED_TEXTURE_VIEW_SUPPORT_CALLS.with(|calls| calls.set(0));
    SAMPLED_TEXTURE_VIEW_CREATE_CALLS.with(|calls| calls.set(0));
}

fn assert_no_backend_calls() {
    SAMPLED_TEXTURE_VIEW_SUPPORT_CALLS.with(|calls| assert_eq!(calls.get(), 0));
    SAMPLED_TEXTURE_VIEW_CREATE_CALLS.with(|calls| assert_eq!(calls.get(), 0));
}

#[test]
fn sampled_texture_component_mapping_rejects_unsupported_capability_before_spi() {
    reset_backend_calls();
    let device = device(false);
    let texture = device.create_texture(&texture_desc()).unwrap();
    let view = view_desc();

    assert!(matches!(
        device.sampled_texture_view_support(&texture, &view, SWIZZLE_BGR),
        Err(Error::Unsupported("sampled texture component mapping"))
    ));
    assert!(matches!(
        device.create_sampled_texture_view(&texture, &view, SWIZZLE_BGR),
        Err(Error::Unsupported("sampled texture component mapping"))
    ));
    assert_no_backend_calls();
}

#[test]
fn sampled_texture_component_mapping_rejects_foreign_texture_before_spi() {
    reset_backend_calls();
    let owner = device(true);
    let foreign_texture = owner.create_texture(&texture_desc()).unwrap();
    let device = device(true);
    let view = view_desc();

    assert!(matches!(
        device.sampled_texture_view_support(&foreign_texture, &view, SWIZZLE_BGR),
        Err(Error::WrongDevice)
    ));
    assert!(matches!(
        device.create_sampled_texture_view(&foreign_texture, &view, SWIZZLE_BGR),
        Err(Error::WrongDevice)
    ));
    assert_no_backend_calls();
}

#[test]
fn sampled_texture_component_mapping_reaches_spi_after_admission() {
    reset_backend_calls();
    let device = device(true);
    let texture = device.create_texture(&texture_desc()).unwrap();
    let view = view_desc();

    device
        .sampled_texture_view_support(&texture, &view, SWIZZLE_BGR)
        .unwrap();
    device
        .create_sampled_texture_view(&texture, &view, SWIZZLE_BGR)
        .unwrap();
    SAMPLED_TEXTURE_VIEW_SUPPORT_CALLS.with(|calls| assert_eq!(calls.get(), 1));
    SAMPLED_TEXTURE_VIEW_CREATE_CALLS.with(|calls| assert_eq!(calls.get(), 1));
}
