//! DXR descriptor admission and creation-only library and root linkage checks.

use super::*;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_MESSAGE_ID_CREATE_STATE_OBJECT_ERROR, D3D12_RAYTRACING_MAX_ATTRIBUTE_SIZE_IN_BYTES,
};

#[path = "../support/linkage.rs"]
mod linkage;

fn nested_descriptor(device: &Device<Dx12>) -> RayPipelineDesc<Dx12> {
    let dispatch = Dispatch::Nested;
    let module = shader(device, ShaderFormat::Dxil, LIBRARY, exports(dispatch)).unwrap();
    pipeline_desc(device, &layout(device), dispatch, module)
}

fn check(
    ray: &RayDomain<'_, Dx12>,
    desc: RayPipelineDesc<Dx12>,
    expected: Result<()>,
    label: &str,
) {
    assert_eq!(ray.pipeline_support(&desc), expected, "{label}: query");
    assert_eq!(
        block(ray.create_pipeline(desc)).map(drop),
        expected,
        "{label}: creation"
    );
}

#[test]
fn ray_query_and_creation_check_ownership_groups_and_limits() {
    let Some(device) = device() else { return };
    let ray = device.ray().unwrap();
    let valid = nested_descriptor(&device);
    check(&ray, valid.clone(), Ok(()), "general and triangle groups");

    let foreign = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let other = nested_descriptor(&foreign);
    let mut candidate = valid.clone();
    candidate.layout = other.layout;
    check(&ray, candidate, Err(Error::WrongDevice), "foreign layout");
    let mut candidate = valid.clone();
    candidate.shaders[0].module = other.shaders[0].module.clone();
    check(&ray, candidate, Err(Error::WrongDevice), "foreign shader");
    let mut candidate = valid.clone();
    candidate.cache = Some(foreign.create_pipeline_cache(None).unwrap());
    check(&ray, candidate, Err(Error::WrongDevice), "foreign cache");
    let local_cache = device.create_pipeline_cache(None).unwrap();
    let mut candidate = valid.clone();
    candidate.cache = Some(local_cache);
    check(
        &ray,
        candidate,
        Err(Error::Unsupported("DX12 ray state object cache")),
        "local cache",
    );

    let mut candidate = valid.clone();
    candidate.shaders[0].entry = "undeclared".into();
    check(
        &ray,
        candidate,
        Err(Error::InvalidState),
        "undeclared library entry",
    );
    let mut candidate = valid.clone();
    candidate.groups[0].general = Some(2);
    check(
        &ray,
        candidate,
        Err(Error::InvalidState),
        "closest hit imported as general",
    );
    let mut candidate = valid.clone();
    candidate.groups[2].closest_hit = Some(0);
    check(
        &ray,
        candidate,
        Err(Error::InvalidState),
        "raygen imported as closest hit",
    );
    let mut candidate = valid.clone();
    candidate.groups[2].intersection = Some(2);
    check(
        &ray,
        candidate,
        Err(Error::InvalidState),
        "closest hit imported as intersection",
    );

    let mut candidate = valid.clone();
    candidate.shaders[0] = PipelineStage {
        module: block(device.shader(ShaderDesc {
            label: None,
            format: ShaderFormat::Wgsl,
            bytes: Arc::from(&b"@compute @workgroup_size(1) fn main() {}"[..]),
            entries: vec![ShaderEntryPoint {
                name: "main".into(),
                stage: ShaderStage::Compute,
                workgroup_size: Some([1, 1, 1]),
            }],
            required_features: vec![],
        }))
        .unwrap(),
        entry: "main".into(),
        constants: vec![],
    };
    check(
        &ray,
        candidate,
        Err(Error::Unsupported("DX12 ray shader stage")),
        "WGSL compute module",
    );

    let mut candidate = valid;
    let max_recursion = device.capabilities().limits.max_ray_recursion_depth;
    candidate.max_recursion = max_recursion;
    candidate.hit_attribute_bytes = D3D12_RAYTRACING_MAX_ATTRIBUTE_SIZE_IN_BYTES;
    check(
        &ray,
        candidate.clone(),
        Ok(()),
        "recursion and attribute ceilings",
    );
    candidate.max_recursion += 1;
    check(
        &ray,
        candidate.clone(),
        Err(Error::InvalidRange),
        "recursion above published ceiling",
    );
    candidate.max_recursion = max_recursion;
    candidate.hit_attribute_bytes += 1;
    check(
        &ray,
        candidate,
        Err(Error::Unsupported("DX12 ray pipeline descriptor")),
        "attributes above native ceiling",
    );
    println!("DXR ownership, group imports, cache and limits matched creation");
}

#[test]
fn native_srv_overlap_is_rejected_before_state_object_creation() {
    let Some(device) = device() else { return };
    if !device.capabilities().binding_arrays {
        eprintln!("SKIP: DXR register overlap needs descriptor arrays");
        return;
    }
    let ray = device.ray().unwrap();
    let module = shader(
        &device,
        ShaderFormat::Dxil,
        LIBRARY,
        exports(Dispatch::Callable),
    )
    .unwrap();
    let mut candidate = pipeline_desc(&device, &layout(&device), Dispatch::Callable, module);
    let entry = |binding, ty, count| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::RayGeneration],
        ty,
        count,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let sampled = BindingType::SampledTexture {
        sample: TextureSampleType::Float,
        dimension: TextureViewDimension::D2,
        multisampled: false,
    };
    for (binding, expected) in [
        (3, Ok(())),
        (
            2,
            Err(Error::Unsupported("DX12 DXIL descriptor register overlap")),
        ),
    ] {
        let group = device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries: vec![
                    entry(
                        0,
                        BindingType::StorageBuffer {
                            dynamic_offset: false,
                            min_size: RESULT_BYTES,
                            access: StorageAccess::ReadWrite,
                        },
                        BindingCount::One,
                    ),
                    entry(1, sampled.clone(), BindingCount::Fixed(2)),
                    entry(binding, sampled.clone(), BindingCount::One),
                ],
            })
            .unwrap();
        candidate.layout = device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[&group],
                push_constants: &[],
            })
            .unwrap();
        check(
            &ray,
            candidate.clone(),
            expected,
            &format!("second SRV at {binding}"),
        );
    }
}

#[test]
fn hlsl_library_exports_are_verified_after_descriptor_admission() {
    let Some(device) = device() else { return };
    let ray = device.ray().unwrap();
    let mut desc = nested_descriptor(&device);
    let entry = "declared_but_missing";
    desc.shaders[0].module = shader(
        &device,
        ShaderFormat::Hlsl(63),
        SOURCE,
        &[(entry, ShaderStage::RayGeneration)],
    )
    .unwrap();
    desc.shaders[0].entry = entry.into();
    assert_eq!(ray.pipeline_support(&desc), Ok(()));
    assert_eq!(
        block(ray.create_pipeline(desc)).err(),
        Some(Error::Shader(format!(
            "missing DXIL library export {entry}"
        )))
    );
}

#[test]
fn native_ray_state_object_creation_checks_global_root_linkage() {
    linkage::check(
        "pipeline_admission::native_ray_state_object_creation_checks_global_root_linkage",
        D3D12_MESSAGE_ID_CREATE_STATE_OBJECT_ERROR.0,
        || {
            let Some(device) = device() else { return };
            let ray = device.ray().unwrap();
            let module = shader(
                &device,
                ShaderFormat::Dxil,
                LIBRARY,
                exports(Dispatch::Callable),
            )
            .unwrap();
            let mut desc = pipeline_desc(&device, &layout(&device), Dispatch::Callable, module);
            check(
                &ray,
                desc.clone(),
                Ok(()),
                "global root includes raygen UAV",
            );
            desc.layout = device
                .create_pipeline_layout(&PipelineLayoutDesc {
                    label: None,
                    groups: &[],
                    push_constants: &[],
                })
                .unwrap();
            assert_eq!(ray.pipeline_support(&desc), Ok(()));
            let error = block(ray.create_pipeline(desc)).err();
            assert!(
                matches!(&error, Some(Error::Backend(message)) if message.starts_with("Direct3D 12:")),
                "native root linkage must fail at state-object creation: {error:?}"
            );
        },
    );
}
