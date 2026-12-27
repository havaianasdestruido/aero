use crate::error::{Result, XtaskError};
use crate::paths;
use crate::runner::Runner;
use crate::tools;
use std::process::Command;

pub fn print_help() {
    println!(
        "\
Build the Rust→WASM packages used by the web app.

Usage:
  cargo xtask wasm [single|threaded|both] [dev|release] [--packages <list>]

Defaults:
  cargo xtask wasm both release

Options:
  --packages <list>   Comma-separated package list to build (default: all).
                      Known packages: core,gpu,d3d11,jit
                      Forwarded to apps/web/scripts/build_wasm.mjs, which
                      validates the ids. Building a subset is much faster
                      when iterating on a single package.

Prerequisites (see `just setup`):
  - Node.js (version checked via scripts/check-node-version.mjs)
  - wasm-pack on PATH (`cargo install --locked wasm-pack`)
  - Threaded builds only: the pinned nightly toolchain from
    scripts/toolchains.json, with rust-src and the
    wasm32-unknown-unknown target installed.
  - Release builds only (optional): wasm-opt (Binaryen) for post-link
    optimization; without it the build still succeeds, just larger.
"
    );
}

struct WasmArgs {
    variant: String,
    mode: String,
    packages: Option<String>,
}

pub fn cmd(args: Vec<String>) -> Result<()> {
    let Some(parsed) = parse_args(args)? else {
        return Ok(());
    };
    let WasmArgs {
        variant,
        mode,
        packages,
    } = parsed;

    let repo_root = paths::repo_root()?;
    let runner = Runner::new();

    let web_build_script = repo_root.join("apps/web/scripts/build_wasm.mjs");

    let variants: Vec<&str> = match variant.as_str() {
        "single" => vec!["single"],
        "threaded" => vec!["threaded"],
        "both" => vec!["single", "threaded"],
        other => {
            return Err(XtaskError::Message(format!(
                "unknown wasm variant `{other}` (expected: single|threaded|both)"
            )));
        }
    };

    let (mode_flag, mode_str) = match mode.as_str() {
        "dev" => ("dev", "dev"),
        "release" => ("release", "release"),
        other => {
            return Err(XtaskError::Message(format!(
                "unknown wasm mode `{other}` (expected: dev|release)"
            )));
        }
    };

    if web_build_script.is_file() {
        let mut cmd = tools::check_node_version(&repo_root);
        runner.run_step("Node: check version", &mut cmd)?;

        for v in variants {
            let mut cmd = Command::new("node");
            cmd.current_dir(&repo_root)
                .arg(&web_build_script)
                .arg(v)
                .arg(mode_flag);
            if let Some(packages) = &packages {
                cmd.arg("--packages").arg(packages);
            }
            runner.run_step(&format!("WASM: build ({v} {mode_str})"), &mut cmd)?;
        }
        return Ok(());
    }

    // Fallback: build directly with wasm-pack (single-threaded only).
    if variants.contains(&"threaded") {
        return Err(XtaskError::Message(
            "threaded wasm builds require `apps/web/scripts/build_wasm.mjs`".to_string(),
        ));
    }
    if packages.is_some() {
        return Err(XtaskError::Message(
            "--packages requires `apps/web/scripts/build_wasm.mjs`".to_string(),
        ));
    }

    let wasm_crate_dir = paths::resolve_wasm_crate_dir(&repo_root, None)?;
    let mut cmd = Command::new("wasm-pack");
    cmd.current_dir(&repo_root)
        .args([
            "build",
            "--target",
            "web",
            if mode_flag == "dev" {
                "--dev"
            } else {
                "--release"
            },
        ])
        .arg(&wasm_crate_dir);
    runner.run_step(
        &format!(
            "WASM: wasm-pack build ({}, {mode_str})",
            wasm_crate_dir.display()
        ),
        &mut cmd,
    )?;

    Ok(())
}

fn parse_args(args: Vec<String>) -> Result<Option<WasmArgs>> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return Ok(None);
    }

    // Extract `--packages <list>` / `--packages=<list>` wherever it appears;
    // the remaining positionals keep their historical meaning.
    let mut packages: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        if arg == "--packages" {
            let Some(value) = iter.next() else {
                return Err(XtaskError::Message(
                    "--packages requires a value (run `cargo xtask wasm --help`)".to_string(),
                ));
            };
            packages = Some(value);
        } else if let Some(value) = arg.strip_prefix("--packages=") {
            packages = Some(value.to_string());
        } else {
            positional.push(arg);
        }
    }
    if packages.as_deref().is_some_and(|p| p.trim().is_empty()) {
        return Err(XtaskError::Message(
            "--packages requires a non-empty value (run `cargo xtask wasm --help`)".to_string(),
        ));
    }

    let (variant, mode) = match positional.as_slice() {
        [] => ("both".to_string(), "release".to_string()),
        [a] => {
            if matches!(a.as_str(), "single" | "threaded" | "both") {
                (a.to_string(), "release".to_string())
            } else if matches!(a.as_str(), "dev" | "release") {
                ("both".to_string(), a.to_string())
            } else {
                return Err(XtaskError::Message(format!(
                    "unknown argument `{a}` (run `cargo xtask wasm --help`)"
                )));
            }
        }
        [variant, mode] => (variant.to_string(), mode.to_string()),
        _ => {
            return Err(XtaskError::Message(
                "too many arguments (run `cargo xtask wasm --help`)".to_string(),
            ));
        }
    };

    Ok(Some(WasmArgs {
        variant,
        mode,
        packages,
    }))
}

#[cfg(test)]
mod tests {
    use super::parse_args;

    fn parse(args: &[&str]) -> (String, String, Option<String>) {
        let parsed = parse_args(args.iter().map(|s| s.to_string()).collect())
            .expect("parse should succeed")
            .expect("help should not trigger");
        (parsed.variant, parsed.mode, parsed.packages)
    }

    #[test]
    fn defaults_unchanged() {
        assert_eq!(
            parse(&[]),
            ("both".to_string(), "release".to_string(), None)
        );
        assert_eq!(
            parse(&["single"]),
            ("single".to_string(), "release".to_string(), None)
        );
        assert_eq!(
            parse(&["dev"]),
            ("both".to_string(), "dev".to_string(), None)
        );
        assert_eq!(
            parse(&["threaded", "dev"]),
            ("threaded".to_string(), "dev".to_string(), None)
        );
    }

    #[test]
    fn packages_flag_forms() {
        assert_eq!(
            parse(&["single", "dev", "--packages", "core,gpu"]),
            (
                "single".to_string(),
                "dev".to_string(),
                Some("core,gpu".to_string())
            )
        );
        assert_eq!(
            parse(&["--packages=jit", "threaded"]),
            (
                "threaded".to_string(),
                "release".to_string(),
                Some("jit".to_string())
            )
        );
    }

    #[test]
    fn packages_requires_value() {
        assert!(parse_args(vec!["--packages".to_string()]).is_err());
        assert!(parse_args(vec!["--packages=".to_string()]).is_err());
    }
}
