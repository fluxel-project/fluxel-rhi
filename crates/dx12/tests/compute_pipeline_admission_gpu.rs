//! Exact compute descriptor checks and creation-only specialization on DX12.
#![cfg(all(windows, feature = "hardware-tests"))]

use fluxel_rhi_core::api::*;
use fluxel_rhi_dx12::{Dx12, Dx12Instance};
use std::sync::Arc;

#[path = "compute_pipeline_admission_gpu/specialization.rs"]
mod specialization;
#[path = "support/mod.rs"]
mod support;
use support::block;

const HLSL_COMPUTE: &[u8] = b"[numthreads(1, 1, 1)] void main() {}";
const WGSL_WAVE: &[u8] = b"@compute @workgroup_size(128) fn main() {}";

fn device() -> Device<Dx12> {
    block(Dx12Instance::new().unwrap().open_default()).unwrap()
}

fn shader_desc(
    format: ShaderFormat,
    bytes: &[u8],
    kind: ShaderStage,
    workgroup_size: Option<[u32; 3]>,
) -> ShaderDesc {
    ShaderDesc {
        label: None,
        format,
        bytes: Arc::from(bytes),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: kind,
            workgroup_size,
        }],
        required_features: vec![],
    }
}

fn descriptor(device: &Device<Dx12>, shader: ShaderDesc) -> ComputePipelineDesc<Dx12> {
    ComputePipelineDesc {
        label: None,
        layout: device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[],
                push_constants: &[],
            })
            .unwrap(),
        compute: PipelineStage {
            module: block(device.shader(shader)).unwrap(),
            entry: "main".into(),
            constants: vec![],
        },
        cache: None,
        required_subgroup_size: None,
    }
}

fn check(
    domain: &ComputeDomain<'_, Dx12>,
    desc: ComputePipelineDesc<Dx12>,
    expected: Result<()>,
    case: &str,
) {
    assert_eq!(domain.pipeline_support(&desc), expected, "{case}: support");
    assert_eq!(
        block(domain.create_pipeline(desc)).map(drop),
        expected,
        "{case}: creation"
    );
}

fn hlsl_compute(declared: Option<[u32; 3]>) -> ShaderDesc {
    shader_desc(
        ShaderFormat::Hlsl(60),
        HLSL_COMPUTE,
        ShaderStage::Compute,
        declared,
    )
}

#[test]
fn descriptor_admission_checks_provenance_entries_and_workgroup_size() {
    let device = device();
    let domain = device.compute().unwrap();
    let valid = descriptor(&device, hlsl_compute(Some([1, 1, 1])));
    check(
        &domain,
        valid.clone(),
        Ok(()),
        "known compute entry and declared size",
    );
    check(
        &domain,
        descriptor(&device, hlsl_compute(None)),
        Ok(()),
        "native workgroup metadata",
    );

    let foreign = block(Dx12Instance::new().unwrap().open_default()).unwrap();
    let foreign_desc = descriptor(&foreign, hlsl_compute(Some([1, 1, 1])));
    let mut candidate = valid.clone();
    candidate.layout = foreign_desc.layout;
    check(
        &domain,
        candidate,
        Err(Error::WrongDevice),
        "foreign layout",
    );
    let mut candidate = valid.clone();
    candidate.compute.module = foreign_desc.compute.module;
    check(
        &domain,
        candidate,
        Err(Error::WrongDevice),
        "foreign shader",
    );
    let mut candidate = valid.clone();
    candidate.cache = Some(foreign.create_pipeline_cache(None).unwrap());
    check(&domain, candidate, Err(Error::WrongDevice), "foreign cache");

    let entry_error = Error::Shader("DX12 shader has no requested compute entry".into());
    let mut candidate = valid.clone();
    candidate.compute.entry = "missing".into();
    check(
        &domain,
        candidate,
        Err(entry_error.clone()),
        "missing entry",
    );
    let wrong_stage = descriptor(
        &device,
        shader_desc(
            ShaderFormat::Dxil,
            include_bytes!("assets/multi_count/pixel.dxil"),
            ShaderStage::Fragment,
            None,
        ),
    );
    check(&domain, wrong_stage, Err(entry_error), "non-compute entry");

    let limits = device.capabilities().limits;
    for size in [
        [0, 1, 1],
        [limits.max_compute_workgroup_size[0] + 1, 1, 1],
        [33, 33, 1],
    ] {
        check(
            &domain,
            descriptor(&device, hlsl_compute(Some(size))),
            Err(Error::InvalidRange),
            &format!("invalid declared size {size:?}"),
        );
    }
    println!("compute provenance, entry and workgroup admission matched creation");
}

#[test]
fn dxil_specialization_and_implicit_native_register_overlap_are_refused() {
    let device = device();
    let domain = device.compute().unwrap();
    let mut dxil = descriptor(
        &device,
        shader_desc(
            ShaderFormat::Dxil,
            include_bytes!("assets/compute_indirect/producer.dxil"),
            ShaderStage::Compute,
            Some([1, 1, 1]),
        ),
    );
    let entry = |binding, ty, count| BindGroupLayoutEntry {
        binding,
        visibility: vec![ShaderStage::Compute],
        ty,
        count,
        partially_bound: false,
        nonuniform_indexing: false,
    };
    let output = BindingType::StorageBuffer {
        dynamic_offset: false,
        min_size: 16,
        access: StorageAccess::ReadWrite,
    };
    let layout = |entries| {
        let group = device
            .create_bind_group_layout(&BindGroupLayoutDesc {
                label: None,
                entries,
            })
            .unwrap();
        device
            .create_pipeline_layout(&PipelineLayoutDesc {
                label: None,
                groups: &[&group],
                push_constants: &[],
            })
            .unwrap()
    };
    dxil.layout = layout(vec![entry(0, output.clone(), BindingCount::One)]);
    check(
        &domain,
        dxil.clone(),
        Ok(()),
        "native DXIL and matching UAV",
    );

    let mut candidate = dxil.clone();
    candidate
        .compute
        .constants
        .push(("unused_constant".into(), SpecializationValue::U32(1)));
    check(
        &domain,
        candidate,
        Err(Error::Unsupported("DX12 DXIL specialization")),
        "DXIL specialization",
    );
    let mut candidate = dxil.clone();
    candidate.required_subgroup_size = Some(32);
    check(
        &domain,
        candidate,
        Err(Error::Unsupported(
            "DX12 DXIL required subgroup size is immutable in native artifact",
        )),
        "DXIL fixed subgroup metadata",
    );

    if !device.capabilities().binding_arrays {
        eprintln!("SKIP: descriptor arrays unavailable for native compute register overlap");
        return;
    }
    let sampled = BindingType::SampledTexture {
        sample: TextureSampleType::Float,
        dimension: TextureViewDimension::D2,
        multisampled: false,
    };
    let hlsl = descriptor(&device, hlsl_compute(None));
    for (second, expected) in [
        (3, Ok(())),
        (
            2,
            Err(Error::Unsupported("DX12 DXIL descriptor register overlap")),
        ),
    ] {
        let layout = layout(vec![
            entry(0, output.clone(), BindingCount::One),
            entry(1, sampled.clone(), BindingCount::Fixed(2)),
            entry(second, sampled.clone(), BindingCount::One),
        ]);
        let mut candidate = dxil.clone();
        candidate.layout = layout.clone();
        check(
            &domain,
            candidate,
            expected,
            &format!("DXIL second SRV at {second}"),
        );

        let mut candidate = hlsl.clone();
        candidate.layout = layout;
        let expected = if second == 2 {
            Err(Error::Unsupported("DX12 HLSL descriptor register overlap"))
        } else {
            Ok(())
        };
        check(
            &domain,
            candidate,
            expected,
            &format!("HLSL second SRV at {second}"),
        );
    }
    println!("compute native ABI and DXIL specialization admission matched creation");
}

#[test]
fn required_subgroup_size_checks_shape_width_and_hlsl_profile() {
    let device = device();
    let domain = device.compute().unwrap();
    let wgsl = descriptor(
        &device,
        shader_desc(
            ShaderFormat::Wgsl,
            WGSL_WAVE,
            ShaderStage::Compute,
            Some([128, 1, 1]),
        ),
    );
    for size in [0, 3] {
        let mut candidate = wgsl.clone();
        candidate.required_subgroup_size = Some(size);
        check(
            &domain,
            candidate,
            Err(Error::InvalidRange),
            &format!("non-power-of-two width {size}"),
        );
    }

    // Native Shader Model 6.6 routing is independent of the pipeline query.
    let model_66 = shader_desc(
        ShaderFormat::Hlsl(66),
        HLSL_COMPUTE,
        ShaderStage::Compute,
        None,
    );
    let supports_66 = matches!(device.shader_route(&model_66), ShaderRoute::Direct(_));
    let mut candidate = wgsl.clone();
    candidate.required_subgroup_size = Some(256);
    check(
        &domain,
        candidate,
        Err(Error::Unsupported(if supports_66 {
            "DX12 required subgroup size"
        } else {
            "DX12 required subgroup size needs shader model 6.6"
        })),
        "power-of-two width outside the native range",
    );

    if let (true, Some(widths)) = (supports_66, device.capabilities().subgroup_widths) {
        let mut candidate = wgsl;
        candidate.required_subgroup_size = Some(widths.min);
        check(&domain, candidate, Ok(()), "in-range WGSL fixed width");
        let mut candidate = descriptor(&device, hlsl_compute(None));
        candidate.required_subgroup_size = Some(widths.min);
        check(
            &domain,
            candidate,
            Err(Error::Unsupported(
                "DX12 HLSL required subgroup size needs shader model 6.6",
            )),
            "supported width with HLSL SM 6.0",
        );
        println!(
            "compute required subgroup width {} verified against the native range",
            widths.min
        );
    } else {
        eprintln!("SKIP: required subgroup size unavailable on this shader model or adapter");
    }
}
