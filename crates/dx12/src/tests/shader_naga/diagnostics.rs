//! WGSL compiler diagnostic preservation regressions.

use fluxel_rhi_core::api::{
    Error, ShaderDesc, ShaderDiagnosticSeverity, ShaderDiagnosticSource, ShaderEntryPoint,
    ShaderFormat, ShaderStage,
};
use std::sync::Arc;

#[test]
fn wgsl_diagnostics_preserve_multiple_utf8_labels_and_rendered_report() {
    let source = concat!(
        "// π keeps preceding offsets UTF-8\n",
        "@compute @workgroup_size(1)\n",
        "fn main() {\n",
        "    let invalid = select(1u, 2.0, true);\n",
        "}\n",
    );
    let desc = ShaderDesc {
        label: None,
        format: ShaderFormat::Wgsl,
        bytes: Arc::from(source.as_bytes()),
        entries: vec![ShaderEntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            workgroup_size: Some([1, 1, 1]),
        }],
        required_features: vec![],
    };

    let Error::ShaderCompilation(report) = super::validate_source(&desc).unwrap_err() else {
        panic!("expected a structured WGSL diagnostic report");
    };

    assert_eq!(report.source, ShaderDiagnosticSource::Wgsl);
    assert_eq!(
        report.diagnostics[0].severity,
        ShaderDiagnosticSeverity::Error
    );
    assert_eq!(report.diagnostics.len(), 3);
    assert_eq!(
        report.diagnostics[0].location,
        report.diagnostics[1].location
    );
    assert!(report.rendered.contains("error: type mismatch"));
    assert!(report.rendered.contains("select(1u, 2.0, true)"));

    let expected = [(101..103, 26), (105..108, 30)];
    for (diagnostic, (byte_range, column)) in report.diagnostics[1..].iter().zip(expected) {
        assert_eq!(diagnostic.severity, ShaderDiagnosticSeverity::Note);
        let location = diagnostic.location.as_ref().expect("WGSL label location");
        assert_eq!(location.byte_range, Some(byte_range));
        assert_eq!(location.line, 4);
        assert_eq!(location.column, Some(column));
    }
}
