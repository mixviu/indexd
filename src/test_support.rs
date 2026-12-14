// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright 2026 Mark Constable <mc@mixviu.ai>
// Ported from the predecessor indexd's src/main.rs.

pub(crate) fn model_files(config: &crate::config::Config) {
    let dir = std::path::Path::new(&config.service.model_dir);
    std::fs::create_dir_all(dir).unwrap();
    for name in ["config.json", "tokenizer.json", "model.safetensors"] {
        std::fs::write(dir.join(name), "invalid test model").unwrap();
    }
}
pub(crate) fn temp_dir(tag: &str) -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix(&format!("indexd-cfg-{tag}-"))
        .tempdir()
        .expect("create temporary test directory")
}
