<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
# indexd

Use the MixViu release installer to add indexd to a server or desktop
profile with `mix install.mix --with-indexd`. Keep the same release and
prefix options when upgrading. The overlay installs `bin/indexd` and
the service, sysusers and tmpfiles templates under `share/mixviu/units`.

Render the templates with your node's prefix, configuration and state roots.
Use `indexd.sysusers.conf` and `indexd.tmpfiles.conf` to create the service
account and directories. Copy the example from
`share/indexd/examples/config.conf.mix` to `indexd/config.conf.mix` under the
configuration root, set the local model snapshot path and check it with
`indexd -c /etc/mix/indexd/config.conf.mix check-config` (adjust the path for
your node). Install and enable the rendered `indexd.service` once noded is
configured for the service.

Indexd provides local nomic-bert embeddings, SQLite vector storage and
semantic retrieval. `indexd serve` opens the store and registers its commands
on the Bus. Model loading uses a local snapshot at `service.model_dir`.

Unit tests use synthetic weights and throwaway databases. The tokenizer parity
test is ignored unless `MIX_TEST_INDEXD_TOKENIZER` is set when Cargo builds tests.
Stage 7 generates `tests/tokenizer_golden.json` from the pinned predecessor build
using `tests/tokenizer_corpus.txt` (one input per line, excluding the SPDX line).
The parity test must fail if enabled before that golden is supplied.
