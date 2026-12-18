// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright 2026 Mark Constable <mc@mixviu.ai>
//! Native Bus registration, bounded concurrent dispatch and reconnect.
use crate::Engine;
use ::bus::{CommandDescriptor, RegisterProvenance, native_client::NodedClient};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::watch;

pub const BUS_SERVICE: &str = "indexd";

pub fn command_manifest() -> &'static [CommandDescriptor] {
    static COMMANDS: std::sync::LazyLock<Vec<CommandDescriptor>> = std::sync::LazyLock::new(|| {
        crate::commands::COMMANDS
            .iter()
            .map(|&(name, args, help, read_only)| {
                CommandDescriptor::new(name, args, help, read_only)
            })
            .collect()
    });
    &COMMANDS
}

pub async fn run(engine: Arc<Engine>, mut stop: watch::Receiver<bool>) {
    let bi = buildinfo::build_info!();
    let prov = RegisterProvenance::from_parts(
        bi.pkg,
        bi.version,
        bi.git_sha,
        bi.git_dirty,
        bi.build_time,
        buildinfo::now_rfc3339(),
    );
    let mut delay = Duration::from_secs(1);
    loop {
        if *stop.borrow() {
            break;
        }
        let connected = tokio::select! {
            _ = stop.changed() => break,
            result = ::bus::client_helpers::connect_default_with_provenance(BUS_SERVICE, Some(prov.clone())) => result,
        };
        match connected {
            Ok(client) => {
                let started = Instant::now();
                let client = Arc::new(client.with_commands(command_manifest().to_vec()));
                tracing::info!(service = BUS_SERVICE, "registered on node Bus");
                serve_client(engine.clone(), client.clone(), &mut stop).await;
                client.close().await;
                if started.elapsed() >= Duration::from_secs(30) {
                    delay = Duration::from_secs(1);
                }
            }
            Err(error) => {
                tracing::warn!(%error, retry_secs = delay.as_secs(), "indexd Bus unavailable")
            }
        }
        if *stop.borrow() {
            break;
        }
        tokio::select! { _ = stop.changed() => break, _ = tokio::time::sleep(delay) => {} }
        delay = (delay * 2).min(Duration::from_secs(60));
    }
}

pub(crate) async fn serve_client(
    engine: Arc<Engine>,
    client: Arc<NodedClient>,
    stop: &mut watch::Receiver<bool>,
) {
    let Some(mut incoming) = client.incoming_async().await else {
        return;
    };
    let mut requests = tokio::task::JoinSet::new();
    loop {
        if *stop.borrow() {
            break;
        }
        tokio::select! {
            _ = stop.changed() => break,
            Some(result) = requests.join_next(), if !requests.is_empty() => {
                if let Err(error) = result { tracing::error!(%error, "Bus request task failed"); }
            }
            command = incoming.recv() => {
                let Some(cmd) = command else { break; };
                if cmd.body.len() > engine.max_request_bytes() {
                    let _ = client.respond(&cmd, 10, r#"{"error":"request exceeds configured byte limit"}"#).await;
                    continue;
                }
                if requests.len() >= 64 {
                    let _ = client.respond(&cmd, 10, r#"{"error":"indexd busy"}"#).await;
                    continue;
                }
                let engine = engine.clone();
                let client = client.clone();
                requests.spawn(async move {
                    let body = if cmd.body.is_empty() { serde_json::json!({}) } else {
                        match serde_json::from_str(&cmd.body) {
                            Ok(body) => body,
                            Err(error) => {
                                let _ = client.respond(&cmd, 10, &serde_json::json!({"error":format!("invalid JSON: {error}")}).to_string()).await;
                                return;
                            }
                        }
                    };
                    let reply = engine.call_sized(&cmd.command, body, cmd.body.len()).await;
                    let rc = if reply.get("error").is_some() { 10 } else { 0 };
                    if let Err(error) = client.respond(&cmd, rc, &reply.to_string()).await {
                        tracing::warn!(%error, "Bus reply failed");
                    }
                });
            }
        }
    }
    // Complete accepted calls before closing the connection on SIGTERM.
    while let Some(result) = requests.join_next().await {
        if let Err(error) = result {
            tracing::error!(%error, "Bus request task failed during shutdown");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn oversized_reply_is_rc10_and_connection_survives() {
        let broker = test_broker::Broker::start();
        let root = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.service.vectors_db = root
            .path()
            .join("vectors.db")
            .to_string_lossy()
            .into_owned();
        config.service.model_dir = root.path().join("model").to_string_lossy().into_owned();
        config.service.max_response_bytes = 128;
        crate::test_support::model_files(&config);
        let engine = Arc::new(Engine::open(config).unwrap());
        let client = Arc::new(
            NodedClient::connect(BUS_SERVICE, &broker.url)
                .await
                .unwrap(),
        );
        let (stop_tx, mut stop_rx) = watch::channel(false);
        let task = tokio::spawn(async move {
            serve_client(engine, client.clone(), &mut stop_rx).await;
            client.close().await;
        });
        let caller = NodedClient::connect_anonymous(&broker.url).await.unwrap();
        for _ in 0..2 {
            let (rc, body, _) = caller
                .call_with_headers_raw(BUS_SERVICE, "indexd.stats", &Default::default(), "{}")
                .await
                .unwrap();
            assert_eq!(rc, 10);
            assert!(body.contains("response_too_large"), "{body}");
        }
        caller.close().await;
        let _ = stop_tx.send(true);
        task.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_contract() {
        let broker = test_broker::Broker::start();
        let url = format!("unix://{}", broker.endpoint.display());
        let root = tempfile::tempdir().unwrap();
        let mut config = crate::config::Config::default();
        config.service.vectors_db = root
            .path()
            .join("vectors.db")
            .to_string_lossy()
            .into_owned();
        config.service.model_dir = root.path().join("model").to_string_lossy().into_owned();
        crate::test_support::model_files(&config);
        let engine = Arc::new(Engine::open(config).unwrap());
        {
            let mut guard = engine.state.lock().await;
            for (text, value) in [
                ("alpha", 0.0),
                ("beta", 0.5),
                ("changed", 0.2),
                ("retained", 0.3),
            ] {
                guard.embed_cache.store(
                    text,
                    "search_document: ",
                    vec![value; crate::EMBEDDING_DIM],
                );
            }
            guard
                .embed_cache
                .store("query", "search_query: ", vec![0.0; crate::EMBEDDING_DIM]);
        }
        let client = Arc::new(
            NodedClient::connect(BUS_SERVICE, &url)
                .await
                .unwrap()
                .with_commands(command_manifest().to_vec()),
        );
        let (stop_tx, mut stop_rx) = watch::channel(false);
        let task = tokio::spawn(async move {
            serve_client(engine, client.clone(), &mut stop_rx).await;
            client.close().await;
        });
        use serde_json::{Value, json};

        let caller = NodedClient::connect_anonymous(&url).await.unwrap();
        async fn call(caller: &NodedClient, command: &str, body: Value) -> (u8, Value) {
            let (rc, body, _) = caller
                .call_with_headers_raw(
                    BUS_SERVICE,
                    &format!("indexd.{command}"),
                    &Default::default(),
                    &body.to_string(),
                )
                .await
                .unwrap();
            (rc, serde_json::from_str(&body).unwrap())
        }
        macro_rules! ok {
            ($command:literal, $body:expr) => {{
                let (rc, body) = call(&caller, $command, $body).await;
                assert_eq!(rc, 0, "{}: {body}", $command);
                body
            }};
        }

        assert_eq!(ok!("stats", json!({"action":"stats"}))["total_vectors"], 0);
        let meta = json!({"path":"/srv/project/a.md","domain":"test"}).to_string();
        let stored = ok!(
            "store",
            json!({"action":"store","texts":["alpha","beta"],"source":"doc","metadata":[meta,meta]})
        );
        assert_eq!(stored["stored"], 2);
        let old = stored["ids"][0].as_i64().unwrap();
        let new = stored["ids"][1].as_i64().unwrap();
        assert_eq!(
            ok!("search", json!({"query":"query","limit":10}))["results"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        let listed = ok!("list", json!({"limit":10,"offset":0}));
        assert_eq!(listed["total"], 2);
        assert!(listed["items"][0]["metadata"].is_string());
        let updated = ok!(
            "update",
            json!({"id":old,"content":"changed","metadata":meta})
        );
        assert_eq!(updated, json!({"updated":true,"re_embedded":true}));
        assert_eq!(
            ok!("feedback", json!({"id":old,"useful":true}))["feedback_score"],
            1
        );
        assert_eq!(
            ok!(
                "supersede",
                json!({"old_id":old,"new_id":new,"reason":"newer"})
            )["updated"],
            1
        );
        let active = ok!("search", json!({"query":"query","limit":10}));
        assert_eq!(active["results"].as_array().unwrap().len(), 1);
        assert_eq!(active["results"][0]["id"], new);
        assert_eq!(ok!("stale", json!({}))["total_chunks"], 2);
        assert_eq!(
            ok!("embed", json!({"texts":["alpha"]}))["embeddings"][0]
                .as_array()
                .unwrap()
                .len(),
            768
        );
        assert_eq!(
            ok!(
                "index_file",
                json!({"path":"/srv/project/empty.md","content":""})
            )["sections"],
            0
        );
        assert_eq!(ok!("delete", json!({"ids":[old,new]}))["deleted"], 2);

        let mut observed = Vec::new();
        for (text, domain, observer) in [
            ("alpha", "example.org", "observer-a"),
            ("beta", "example.net", "observer-a"),
            ("changed", "example.org", "observer-b"),
            ("retained", "example.org", "observer-a"),
        ] {
            let meta = json!({"observer":observer,"domain":domain,"tool":"cargo clippy","observed_at":"2026-05-01"}).to_string();
            let stored = ok!(
                "store",
                json!({"texts":[text],"source":"observation","metadata":[meta]})
            );
            observed.push(stored["ids"][0].as_i64().unwrap());
        }
        let doc_meta = json!({"path":"/srv/project/example.md","domain":"example.org","observer":"observer-a"}).to_string();
        let doc = ok!(
            "store",
            json!({"texts":["alpha"],"source":"doc","metadata":[doc_meta]})
        )["ids"][0]
            .as_i64()
            .unwrap();
        let purge = json!({
            "ids": observed[..3],
            "filter": [
                {"field":"observer","op":"eq","value":"observer-a"},
                {"field":"domain","op":"eq","value":"example.org"}
            ]
        });
        assert_eq!(ok!("delete", purge.clone())["deleted"], 1);
        assert_eq!(ok!("delete", purge)["deleted"], 0);
        let remaining = ok!("list", json!({"source":"observation","limit":10}));
        assert_eq!(remaining["items"].as_array().unwrap().len(), 3);
        assert!(
            remaining["items"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["id"] != observed[0])
        );
        let docs = ok!("list", json!({"source":"doc","limit":10}));
        assert_eq!(docs["items"].as_array().unwrap().len(), 1);
        assert_eq!(docs["items"][0]["id"], doc);
        let matches = ok!(
            "search",
            json!({"query":"query","source":"observation","limit":10})
        );
        assert_eq!(matches["results"].as_array().unwrap().len(), 3);
        assert!(
            matches["results"]
                .as_array()
                .unwrap()
                .iter()
                .all(|row| row["id"] != observed[0])
        );
        assert_eq!(ok!("delete", json!({"ids":observed}))["deleted"], 3);
        assert_eq!(ok!("delete", json!({"ids":[doc]}))["deleted"], 1);
        let (rc, body) = call(&caller, "store", json!({"texts":["x"],"metadata":[{}]})).await;
        assert_eq!(rc, 10);
        assert!(body["error"].is_string());
        let (rc, body) = call(&caller, "stats", json!({"action":"search"})).await;
        assert_eq!(rc, 10);
        assert!(body["error"].is_string());

        caller.close().await;
        let _ = stop_tx.send(true);
        task.await.unwrap();
    }
}
