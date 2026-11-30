//! DXC invocation, preprocessing, stage profile, and literal preservation cases.
use super::*;
use fluxel_rhi_core::api::ShaderDiagnosticSeverity;

#[test]
fn definitions_are_finite_and_injection_free() {
    assert_eq!(
        definitions(&[("VALUE".into(), SpecializationValue::U32(7))]).unwrap(),
        ["VALUE=(7u)"]
    );
    assert!(definitions(&[("X -T cs_6_0".into(), SpecializationValue::U32(1))]).is_err());
    assert!(definitions(&[("X".into(), SpecializationValue::F32(f32::NAN))]).is_err());
    assert_eq!(
        definitions(&[("HALF".into(), SpecializationValue::F16Bits(0x3e00))]).unwrap(),
        ["HALF=(1.5)"]
    );
    assert!(definitions(&[("HALF".into(), SpecializationValue::F16Bits(0x7c00))]).is_err());
    assert_eq!(
        definitions(&[("D".into(), SpecializationValue::F64(1.5))]).unwrap(),
        ["D=(1.5L)"]
    );
    assert_eq!(
        definitions(&[("I".into(), SpecializationValue::I64(i64::MIN))]).unwrap(),
        ["I=((-9223372036854775807ll-1ll))"]
    );
}

#[test]
fn direct_hlsl_stage_profiles_compile() {
    let source = "float4 vs(float4 position : POSITION) : SV_Position { return position; }\nfloat4 ps() : SV_Target { return float4(1, 0, 0, 1); }\n[numthreads(1, 1, 1)] void cs() {}";
    for (entry, profile) in [("vs", "vs_6_0"), ("ps", "ps_6_0"), ("cs", "cs_6_0")] {
        assert!(
            compile_hlsl(source, entry, profile, &[])
                .unwrap()
                .starts_with(b"DXBC")
        );
    }
}

#[test]
fn direct_hlsl_preserves_double_and_i64_literals() {
    let source =
        "[numthreads(1,1,1)] void cs() { double value = DOUBLE_VALUE; int64_t minimum = MINIMUM; }";
    let constants = [
        (
            "DOUBLE_VALUE".into(),
            SpecializationValue::F64(16_777_217.0),
        ),
        ("MINIMUM".into(), SpecializationValue::I64(i64::MIN)),
    ];
    assert!(
        compile_hlsl(source, "cs", "cs_6_0", &constants)
            .unwrap()
            .starts_with(b"DXBC")
    );
}

#[test]
fn direct_hlsl_failure_preserves_dxc_error_location_and_raw_output() {
    let report = failed_report(
        "[numthreads(1, 1, 1)]\nvoid cs() {\n    uint value = missing_direct_symbol;\n}",
        "cs",
        ShaderDiagnosticSource::Hlsl,
    );

    assert_eq!(report.source, ShaderDiagnosticSource::Hlsl);
    assert!(!report.rendered.trim().is_empty());
    assert!(report.rendered.contains("missing_direct_symbol"));
    let error = report
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.severity == ShaderDiagnosticSeverity::Error)
        .expect("DXC must report the invalid direct HLSL source as an error");
    let location = error
        .location
        .as_ref()
        .expect("the unresolved identifier must retain DXC's source location");
    assert_eq!(location.line, 3);
    assert!(location.column.is_some());
    assert!(
        location
            .file
            .as_deref()
            .is_some_and(|file| !file.is_empty())
    );
    assert_eq!(location.byte_range, None);
}

#[test]
fn dxc_missing_entry_failure_has_an_unlocated_error() {
    let report = failed_report(
        "[numthreads(1, 1, 1)] void present_entry() {}",
        "missing_entry",
        ShaderDiagnosticSource::Hlsl,
    );

    let error = report
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.severity == ShaderDiagnosticSeverity::Error)
        .expect("DXC must report a missing entry point as an error");
    assert_eq!(error.location, None);
    assert!(!report.rendered.trim().is_empty());
    assert!(report.rendered.to_ascii_lowercase().contains("entry"));
}

#[test]
fn dxc_unprefixed_failure_uses_a_primary_unlocated_error() {
    let report = super::super::diagnostics::dxc_report(
        ShaderDiagnosticSource::Hlsl,
        "compiler failed before producing a formatted diagnostic".into(),
    );

    assert_eq!(report.source, ShaderDiagnosticSource::Hlsl);
    assert_eq!(
        report.rendered,
        "compiler failed before producing a formatted diagnostic"
    );
    assert_eq!(report.diagnostics.len(), 1);
    assert_eq!(
        report.diagnostics[0].severity,
        ShaderDiagnosticSeverity::Error
    );
    assert_eq!(report.diagnostics[0].location, None);
    assert_eq!(
        report.diagnostics[0].message,
        "compiler failed before producing a formatted diagnostic"
    );
}

#[test]
fn generated_hlsl_failure_is_not_reported_as_wgsl() {
    // The Naga lowering path delegates to this boundary after producing HLSL.
    // It has no trustworthy mapping from DXC's HLSL locations back to WGSL.
    let report = failed_report(
        "[numthreads(1, 1, 1)]\nvoid generated_cs() {\n    uint value = missing_generated_symbol;\n}",
        "generated_cs",
        ShaderDiagnosticSource::GeneratedHlsl,
    );

    assert_eq!(report.source, ShaderDiagnosticSource::GeneratedHlsl);
    assert_ne!(report.source, ShaderDiagnosticSource::Wgsl);
    assert!(!report.rendered.trim().is_empty());
    assert!(report.rendered.contains("missing_generated_symbol"));
    let error = report
        .diagnostics
        .iter()
        .find(|diagnostic| diagnostic.severity == ShaderDiagnosticSeverity::Error)
        .expect("DXC must report the invalid generated HLSL source as an error");
    let location = error
        .location
        .as_ref()
        .expect("the generated HLSL error must retain DXC's location");
    assert_eq!(location.line, 3);
    assert_eq!(location.byte_range, None);
}

fn failed_report(
    source: &str,
    entry: &str,
    origin: ShaderDiagnosticSource,
) -> ShaderCompilationReport {
    match compile_hlsl_with_origin(source, entry, "cs_6_0", &[], origin, false) {
        Err(Error::ShaderCompilation(report)) => report,
        Err(error) => panic!("expected a DXC compilation report, got {error:?}"),
        Ok(_) => panic!("expected DXC compilation to fail"),
    }
}
