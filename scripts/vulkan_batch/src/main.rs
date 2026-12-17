use naga::{
    back::spv,
    valid::{Capabilities, ValidationFlags, Validator},
};
fn main() {
    for p in std::env::args_os().skip(1) {
        let path = std::path::PathBuf::from(p);
        let source = std::fs::read_to_string(&path).unwrap();
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        // Only the batched histogram supplies a complete cooperative
        // clear. Keep the default Naga initialization for every other shader.
        assert!(matches!(
            path.file_stem().and_then(|s| s.to_str()),
            Some(
                "batch"
                    | "batch2"
                    | "batch2_root"
                    | "wide_batch256"
                    | "wide_batch512"
                    | "wide_batch1024"
            )
        ));
        let shared: Vec<_> = module
            .global_variables
            .iter()
            .filter(|(_, var)| var.space == naga::AddressSpace::WorkGroup)
            .map(|(_, var)| var.name.as_deref())
            .collect();
        assert_eq!(shared, [Some("partial")]);
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap();
        let opt = spv::Options {
            lang_version: (1, 3),
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
            ..Default::default()
        };
        let words = spv::write_vec(&module, &info, &opt, None).unwrap();
        let data: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        std::fs::write(path.with_extension("spv"), data).unwrap();
    }
}
