# AGENTS.md

## Code checks: clippy and tests

The code is Rust only: `object-finder-rs/` (the pipeline: `find`, `reconcile`),
`sam3-vulkan/` (SAM 3 int8 on Vulkan, used as a library) and `object-finder-ui/` (the
Leptos page, embedded in the binary). In each of the three folders, these must pass:

- lint: `cargo clippy -- -D warnings`;
- tests: `cargo test`.

In `object-finder-ui/`, `trunk build --release` must pass too, and comes first:
`object-finder-rs/` does not compile without its `dist/`.

There is no CI: the checks run locally. A CI is added by updating this file in the same
change.
