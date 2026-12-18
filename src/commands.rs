// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright 2026 Mark Constable <mc@mixviu.ai>

type Command = (&'static str, &'static [&'static str], &'static str, bool);

pub(crate) const COMMANDS: &[Command] = &[
    (
        "indexd.embed",
        &["texts", "prefix"],
        "Embed text locally",
        true,
    ),
    (
        "indexd.store",
        &["texts", "source", "metadata"],
        "Store semantic chunks",
        false,
    ),
    (
        "indexd.search",
        &["query", "limit", "source", "metadata_filter"],
        "Search active chunks",
        true,
    ),
    (
        "indexd.update",
        &["id", "content", "metadata", "source"],
        "Update a chunk",
        false,
    ),
    (
        "indexd.delete",
        &["ids", "filter"],
        "Delete chunks: optional ids and filter, at least one non-empty",
        false,
    ),
    (
        "indexd.list",
        &["source", "limit", "offset"],
        "List chunks",
        true,
    ),
    (
        "indexd.feedback",
        &["id", "useful"],
        "Record retrieval feedback",
        false,
    ),
    (
        "indexd.supersede",
        &["old_id", "new_id", "reason"],
        "Supersede a chunk",
        false,
    ),
    (
        "indexd.stale",
        &[
            "never_retrieved_age_days",
            "low_value_min_retrievals",
            "long_dormant_days",
            "per_bucket_limit",
            "source",
        ],
        "Find stale chunks",
        true,
    ),
    ("indexd.stats", &[], "Read index statistics", true),
    (
        "indexd.index_file",
        &["path", "content", "source", "domain", "background"],
        "Index markdown sections",
        false,
    ),
];

pub(crate) fn contains(action: &str) -> bool {
    COMMANDS
        .iter()
        .any(|(name, _, _, _)| name.strip_prefix("indexd.") == Some(action))
}
