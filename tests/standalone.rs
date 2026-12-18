// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright 2026 Mark Constable <mc@mixviu.ai>
#![cfg(all(feature = "cli", not(feature = "mixviu")))]

use serde_json::{Value, json};
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn cli_indexes_directories_and_serves_ndjson() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    let data = dir.path().join("data");
    let docs = dir.path().join("notes");
    std::fs::create_dir_all(docs.join("nested")).unwrap();
    std::fs::create_dir(&model).unwrap();
    for name in ["config.json", "tokenizer.json", "model.safetensors"] {
        std::fs::write(model.join(name), "unused synthetic fixture").unwrap();
    }
    std::fs::write(docs.join("nested/empty.md"), "").unwrap();
    std::fs::write(docs.join("skip.bin"), [0xff]).unwrap();
    std::os::unix::fs::symlink(&docs, docs.join("nested/cycle")).unwrap();

    let command = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_indexd"));
        command
            .arg("--model-dir")
            .arg(&model)
            .env("XDG_DATA_HOME", &data);
        command
    };
    let config = command().arg("check-config").output().unwrap();
    assert!(config.status.success(), "{:?}", config);
    let settings: Value = serde_json::from_slice(&config.stdout).unwrap();
    assert_eq!(
        settings["service"]["vectors_db"],
        json!(data.join("indexd/vectors.db"))
    );
    assert!(!data.exists(), "check-config should not open the store");

    let added = command().arg("add").arg(&docs).output().unwrap();
    assert!(added.status.success(), "{:?}", added);
    assert!(String::from_utf8_lossy(&added.stdout).contains("Indexed 1 files"));

    let mut server = command()
        .args(["serve", "--stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = server.stdin.take().unwrap();
    for request in [
        json!({"id":1,"command":"indexd.stats","body":{}}),
        json!({"id":2,"command":"indexd.store","body":[]}),
        json!({"id":3,"command":"indexd.list","body":{"limit":5}}),
    ] {
        writeln!(input, "{request}").unwrap();
    }
    drop(input);
    let output = server.wait_with_output().unwrap();
    assert!(output.status.success(), "{:?}", output);
    let replies: Vec<Value> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[0]["id"], 1);
    assert_eq!(replies[0]["rc"], 0);
    assert_eq!(replies[0]["body"]["total_vectors"], 0);
    assert_eq!(
        replies[1],
        json!({"id":2,"rc":10,"body":{"error":"request body must be an object"}})
    );
    assert_eq!(
        replies[2],
        json!({"id":3,"rc":0,"body":{"items":[],"total":0}})
    );
}
