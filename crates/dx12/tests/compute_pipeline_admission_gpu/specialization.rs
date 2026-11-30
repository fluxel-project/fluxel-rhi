//! Creation-only WGSL specialization and pipeline-cache admission checks.

use super::{block, descriptor, device, shader_desc};
use fluxel_rhi_core::api::*;

const SOURCE: &[u8] = br#"
@id(7) override value: u32 = 1u;
@compute @workgroup_size(1) fn main() { if value == 0u { return; } }
"#;

#[test]
fn wgsl_specialization_is_creation_only_and_failed_variants_do_not_populate_cache() {
    let device = device();
    let base = descriptor(
        &device,
        shader_desc(
            ShaderFormat::Wgsl,
            SOURCE,
            ShaderStage::Compute,
            Some([1, 1, 1]),
        ),
    );
    let compute = device.compute().unwrap();

    let valid_cache = device.create_pipeline_cache(None).unwrap();
    let before_valid_query = device.serialize_pipeline_cache(&valid_cache).unwrap();
    let mut valid = base.clone();
    valid.cache = Some(valid_cache.clone());
    valid.compute.constants = vec![("7".into(), SpecializationValue::U32(64))];
    compute.pipeline_support(&valid).unwrap();
    assert_eq!(
        device.serialize_pipeline_cache(&valid_cache).unwrap(),
        before_valid_query,
        "support query must leave the native PSO cache untouched"
    );
    block(compute.create_pipeline(valid)).unwrap();
    let after_valid_creation = device.serialize_pipeline_cache(&valid_cache).unwrap();
    assert_ne!(
        after_valid_creation, before_valid_query,
        "successful creation must publish a native PSO cache artifact"
    );

    let invalid_cache = device.create_pipeline_cache(None).unwrap();
    let before_invalid_query = device.serialize_pipeline_cache(&invalid_cache).unwrap();
    let mut invalid = base;
    invalid.cache = Some(invalid_cache.clone());
    invalid.compute.constants = vec![("7".into(), SpecializationValue::I32(64))];
    compute.pipeline_support(&invalid).unwrap();
    assert_eq!(
        device.serialize_pipeline_cache(&invalid_cache).unwrap(),
        before_invalid_query,
        "support query must not compile an invalid specialization"
    );
    assert_eq!(
        block(compute.create_pipeline(invalid)).err(),
        Some(Error::Shader("override 7 type mismatch".into()))
    );
    assert_eq!(
        device.serialize_pipeline_cache(&invalid_cache).unwrap(),
        before_invalid_query,
        "failed specialization must not publish a native PSO cache artifact"
    );
    println!("only successful compute creation populated the native PSO cache");
}
