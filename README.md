<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# indexd

indexd is a single Linux binary for local semantic search. It turns text into
Nomic embeddings, stores document chunks and vectors in SQLite, and finds
related text by meaning. Once the model files are on disk, indexing and search
run locally.

## Build and download the model

Build with Rust 1.96 or later and a C toolchain for bundled SQLite, sqlite-vec
and Oniguruma.

```sh
cargo build --locked --release
```

Download [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)
once. With the Hugging Face CLI installed, this puts the three files indexd
needs into a known directory.

```sh
hf download nomic-ai/nomic-embed-text-v1.5 config.json tokenizer.json model.safetensors --local-dir /home/user/models/nomic-embed-text-v1.5
```

You can also point `--model-dir` at the snapshot directory printed by
`hf download` when you omit `--local-dir`. A cached snapshot is typically at
`/home/user/.cache/huggingface/hub/models--nomic-ai--nomic-embed-text-v1.5/snapshots/<revision>`.

## Index and search

Put `target/release/indexd` on your PATH, or run it from the build directory.
Set `--model-dir` on each invocation. The database defaults to
`$XDG_DATA_HOME/indexd/vectors.db`, or `/home/user/.local/share/indexd/vectors.db`
when `XDG_DATA_HOME` is unset. Use `--db` to choose another database and
`--dtype f32` to change the model precision from the default `f16`.

```sh
indexd --model-dir /home/user/models/nomic-embed-text-v1.5 check-config
indexd --model-dir /home/user/models/nomic-embed-text-v1.5 add /home/user/notes
indexd --model-dir /home/user/models/nomic-embed-text-v1.5 add /home/user/notes.txt
indexd --model-dir /home/user/models/nomic-embed-text-v1.5 search "How do I restore a backup?" --limit 5
indexd --model-dir /home/user/models/nomic-embed-text-v1.5 search "restore a backup" --json
indexd --model-dir /home/user/models/nomic-embed-text-v1.5 stats
```

`add` accepts individual UTF-8 files and recursively indexes `.md` and
`.markdown` files in directories. It skips symlinks found during traversal.
Re-adding a file updates its indexed sections.

## JSON over stdio

Start `indexd --model-dir /home/user/models/nomic-embed-text-v1.5 serve --stdio`
and send one JSON request per line. Each reply is a single JSON line with the
request ID. Keep the process open to query the same index repeatedly. Closing
stdin lets it finish accepted background indexing before it exits.

```json
{"id":1,"command":"indexd.search","body":{"query":"restore a backup","limit":5}}
```

The reply has `id`, `rc` and `body`. A successful call has `rc: 0`, an index
error has `rc: 10` and `body.error`, and a protocol error has `rc: -1` and
`error`. An optional `timeout_secs` sets the wait for a reply, up to 600 seconds
(default 60). A timeout does not cancel work already running in the engine.

## MixViu

Build with `cargo build --locked --release --features mixviu` for the MixViu
command line. `indexd serve` opens the store and registers on the local Bus.
`indexd bridge` forwards NDJSON to the running Bus citizen, and `indexd call`
invokes a command in-process using the MixViu configuration.

Use the MixViu release installer to add indexd to a server or desktop
profile with `mix install.mix --with-indexd`. Keep the same release and prefix
options when upgrading. The overlay installs `bin/indexd` and the service,
sysusers and tmpfiles templates under `share/mixviu/units`.

Render the templates with your node's prefix, configuration and state roots.
Use the sysusers and tmpfiles templates to create the service account and
directories. Copy the example from `share/indexd/examples/config.conf.mix`
to `indexd/config.conf.mix` under the configuration root. Set
`service.model_dir` and check the file with
`indexd -c /etc/mix/indexd/config.conf.mix check-config`. Enable the rendered
`indexd.service` once noded is configured for the service.

The Bus and standalone stdio commands share request and response bodies.

| Bus command | Body fields |
| --- | --- |
| `indexd.embed` | `texts`, `prefix` |
| `indexd.store` | `texts`, `source`, `metadata` |
| `indexd.search` | `query`, `limit`, `source`, `metadata_filter` |
| `indexd.update` | `id`, `content`, `metadata`, `source` |
| `indexd.delete` | `ids`, `filter` |
| `indexd.list` | `source`, `limit`, `offset` |
| `indexd.feedback` | `id`, `useful` |
| `indexd.supersede` | `old_id`, `new_id`, `reason` |
| `indexd.stale` | `never_retrieved_age_days`, `low_value_min_retrievals`, `long_dormant_days`, `per_bucket_limit`, `source` |
| `indexd.stats` | Empty object |
| `indexd.index_file` | `path`, `content`, `source`, `domain`, `background` |

## Tests

Unit tests use synthetic weights and throwaway databases. The tokenizer parity
test is ignored unless `MIX_TEST_INDEXD_TOKENIZER` is set when Cargo builds tests.
Stage 7 generates `tests/tokenizer_golden.json` from the pinned predecessor build
using `tests/tokenizer_corpus.txt` (one input per line, excluding the SPDX line).
The parity test must fail if enabled before that golden is supplied.

The MixViu feature tests exercise the real noded broker with synthetic
embeddings. Overlay packaging checks run in the MixViu repository, which
owns the release installer.
