"""Attach the standalone controller to a disposable Tessera PR #2848 checkout."""

import argparse
from pathlib import Path
import subprocess

PR_HEAD = "3f3d673ae6ecb641934d0d677e32a1f77879c87d"
SUFFIX = "engine/speculate/core/src/suffix/mod.rs"


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True)


def between(source, start, end):
    first = source.index(start)
    return source[first:source.index(end, first)]


def attach(checkout):
    if git(checkout, "rev-parse", "HEAD").strip() != PR_HEAD:
        raise ValueError(f"Tessera checkout must be at {PR_HEAD}")

    adapter = checkout / SUFFIX
    controller = adapter.with_name("controller.rs")
    pristine = git(checkout, "show", f"HEAD:{SUFFIX}")
    if adapter.read_text() != pristine or controller.exists():
        raise ValueError("Suffix files already contain changes. Use a fresh checkout.")

    prelude = pristine[:pristine.index("/// Initial cold-start")]
    prelude = prelude.replace("use std::collections::HashMap;\n", "")
    imports = """
mod controller;
pub use controller::{SuffixCfg, SuffixState};
use controller::SuffixCost;

impl SuffixCost for SpecLen {
    fn verify_ms(&self, rows: usize) -> f64 {
        SpecLen::verify_ms(self, rows)
    }

    fn draft_ms(&self, drafted: usize) -> f64 {
        SpecLen::draft_ms(self, drafted)
    }

    fn cond(&self, position: usize, log_probability: Option<f32>) -> f64 {
        SpecLen::cond(self, position, log_probability)
    }
}

impl SuffixCfg {
"""
    wire = between(pristine, "    fn default_bypass", "impl Default for SuffixCfg")
    batch = between(
        pristine, "    /// Mode A for `BatchDFlash`", "    /// Proposes direct suffix drafts"
    )
    solo = pristine[pristine.index("/// Solo DFlash state"):]
    source = Path(__file__).resolve().parent / "src" / "suffix.rs"
    controller.write_text(source.read_text())
    adapter.write_text(prelude + imports + wire + "impl SuffixState {\n" + batch + "}\n\n" + solo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    try:
        attach(args.checkout.resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
