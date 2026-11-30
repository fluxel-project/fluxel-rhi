//! Test-only isolation for deliberately invalid native pipeline linkage.

pub(super) fn check(test_name: &str, id: i32, rejected_pipeline: impl FnOnce()) {
    const CHILD: &str = "FLUXEL_DX12_LINKAGE_TEST_CHILD";
    if std::env::var(CHILD).as_deref() == Ok(test_name) {
        rejected_pipeline();
        return;
    }

    // Keep the deliberately rejected pipeline's debug message separate from
    // validation errors in ordinary hardware runs.
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test_name, "--nocapture"])
        .env(CHILD, test_name)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{test_name} child failed:\n{stdout}\n{stderr}"
    );
    assert!(
        stdout.lines().any(|line| line == "running 1 test"),
        "{test_name} child did not run the named test:\n{stdout}\n{stderr}"
    );

    let errors: Vec<_> = stdout
        .lines()
        .chain(stderr.lines())
        .filter(|line| {
            line.contains("D3D12_MESSAGE_SEVERITY(0)") || line.contains("D3D12_MESSAGE_SEVERITY(1)")
        })
        .collect();
    if let Some(reason) = stderr.lines().find(|line| line.starts_with("SKIP:")) {
        assert!(
            errors.is_empty(),
            "unexpected linkage child errors: {errors:?}"
        );
        eprintln!("{reason}");
        return;
    }
    if std::env::var_os("FLUXEL_DX12_DEBUG").is_none() {
        assert!(
            errors.is_empty(),
            "unexpected linkage child diagnostics: {errors:?}"
        );
        return;
    }

    assert_eq!(errors.len(), 1, "{test_name} child errors: {errors:?}");
    assert!(
        errors[0].contains(&format!("D3D12_MESSAGE_ID({id})")),
        "{}",
        errors[0]
    );
    println!(
        "native pipeline linkage refusal verified by expected diagnostic {id}: {}",
        errors[0].split_once("]: ").unwrap().1
    );
}
