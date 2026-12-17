# Vulkan compute shaders

The Rust library includes prebuilt SPIR-V. Using FerrisBoost requires no
shader compiler. The commands below are for contributors working from the
full repository checkout. The crate archive omits the build scripts.

Rebuild from this directory with Naga CLI 31.0.1 and SPIR-V 1.3. Run the
compiler on a changed source and compare the output before replacing its
checked-in binary.

```sh
out=$(mktemp -d)
naga --spirv-version 1.3 quantize.wgsl "$out/quantize.spv"
cmp quantize.spv "$out/quantize.spv"
naga --spirv-version 1.3 root_rows.wgsl "$out/root_rows.spv"
cmp root_rows.spv "$out/root_rows.spv"
```

Use the repository generator for assembled shaders and their variants,
including scoring, traversal and sampling. Run it from the repository root
with Python, Naga and Cargo available. It invokes the checked-in Cargo helper
for batch variants. Compare the generated files before replacing any binaries.

```sh
out=$(mktemp -d)
python3 scripts/build_vulkan_histograms.py naga "$out"
for f in "$out"/*.spv; do
    cmp "$f" "src/backend/vulkan/shaders/$(basename "$f")" || exit 1
done
naga --spirv-version 1.3 src/backend/vulkan/shaders/frontier.wgsl "$out/frontier.spv"
cmp "$out/frontier.spv" src/backend/vulkan/shaders/frontier.spv
```

Use the Python tests in `python/tests/test_vulkan_native.py` for exact model
and prediction comparisons. Generate any new SPIR-V before rebuilding the
extension for a test run.

