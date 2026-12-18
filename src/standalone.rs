// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright 2026 Mark Constable <mc@mixviu.ai>

use crate::{Engine, config::Config, wire::default_limit};
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs::{File, OpenOptions},
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Local model snapshot containing config.json, tokenizer.json and model.safetensors.
    #[arg(long, global = true)]
    model_dir: Option<String>,
    /// SQLite database (defaults to vectors.db under the XDG data directory for indexd).
    #[arg(long, global = true)]
    db: Option<String>,
    /// Model precision (f16 or f32).
    #[arg(long, global = true)]
    dtype: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Index UTF-8 files or recursively index Markdown files in directories.
    Add {
        #[arg(required = true)]
        paths: Vec<PathBuf>,
    },
    /// Find indexed chunks by semantic similarity.
    Search {
        query: String,
        #[arg(long, default_value_t = default_limit())]
        limit: usize,
        /// Print the full JSON response.
        #[arg(long)]
        json: bool,
    },
    /// Print index statistics.
    Stats,
    /// Validate configuration and model paths without loading weights.
    CheckConfig,
    /// Serve JSON requests over standard input and output.
    Serve {
        #[arg(long, required = true)]
        stdio: bool,
    },
}

pub fn main() -> Result<()> {
    let cli = Cli::parse();
    let mut cfg = Config::default();
    cfg.service.model_dir = cli
        .model_dir
        .context("set --model-dir to the local model snapshot")?;
    if let Some(path) = cli.db {
        cfg.service.vectors_db = path;
    }
    ensure!(
        !cfg.service.vectors_db.is_empty(),
        "set --db or an absolute XDG_DATA_HOME or HOME"
    );
    if let Some(dtype) = cli.dtype {
        cfg.service.dtype = dtype;
    }
    cfg.validate()?;
    if matches!(cli.command, Command::CheckConfig) {
        println!("{}", serde_json::to_string_pretty(&cfg)?);
        return Ok(());
    }

    let _lock = lock_database(Path::new(&cfg.service.vectors_db))?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(async {
        let engine = Engine::open(cfg)?;
        match cli.command {
            Command::Add { paths } => add(&engine, paths).await,
            Command::Search { query, limit, json } => {
                let reply = checked(engine.search(json!({"query": query, "limit": limit})).await)?;
                if json {
                    println!("{reply}");
                } else if let Some(results) = reply["results"].as_array() {
                    for result in results {
                        println!(
                            "{:.4}  {}\n{}\n",
                            result["distance"].as_f64().unwrap_or_default(),
                            result["id"],
                            result["content"].as_str().unwrap_or_default()
                        );
                    }
                }
                Ok(())
            }
            Command::Stats => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&checked(engine.stats(json!({})).await)?)?
                );
                Ok(())
            }
            Command::Serve { stdio: true } => serve(&engine).await,
            Command::Serve { stdio: false } | Command::CheckConfig => unreachable!(),
        }
    });
    runtime.shutdown_timeout(Duration::from_secs(150));
    result
}

fn lock_database(path: &Path) -> Result<File> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    // SQLite uses byte-range locks. This separate flock keeps another CLI's
    // in-memory index from going stale while this process changes the database.
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    file.try_lock().with_context(|| {
        format!(
            "locking {} (stop any other indexd using this database)",
            path.display()
        )
    })?;
    Ok(file)
}

fn checked(reply: Value) -> Result<Value> {
    if let Some(error) = reply.get("error") {
        anyhow::bail!("{}", error.as_str().unwrap_or("indexd request failed"));
    }
    Ok(reply)
}

async fn add(engine: &Engine, paths: Vec<PathBuf>) -> Result<()> {
    let mut pending = Vec::new();
    for path in paths.into_iter().rev() {
        let absolute = path
            .canonicalize()
            .with_context(|| format!("opening {}", path.display()))?;
        pending.push(absolute);
    }
    let mut indexed = 0;
    while let Some(path) = pending.pop() {
        if path.is_dir() {
            let mut children = Vec::new();
            for entry in path
                .read_dir()
                .with_context(|| format!("reading {}", path.display()))?
            {
                let entry = entry?;
                let kind = entry.file_type()?;
                let child = entry.path();
                if kind.is_dir()
                    || (kind.is_file()
                        && child.extension().is_some_and(|ext| {
                            ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("markdown")
                        }))
                {
                    children.push(child);
                }
            }
            children.sort_unstable();
            pending.extend(children.into_iter().rev());
        } else {
            ensure!(path.is_file(), "{} is not a regular file", path.display());
            let name = path.to_str().context("index paths must be UTF-8")?;
            let reply = checked(engine.index_file(json!({"path": name})).await)
                .with_context(|| format!("indexing {name}"))?;
            println!("{name}  ({} sections)", reply["sections"]);
            indexed += 1;
        }
    }
    println!("Indexed {indexed} files");
    Ok(())
}

#[derive(Deserialize)]
struct StdioRequest {
    id: Value,
    command: String,
    body: Value,
    timeout_secs: Option<u64>,
}

async fn serve(engine: &Engine) -> Result<()> {
    let mut input = BufReader::new(tokio::io::stdin());
    let mut output = tokio::io::stdout();
    let mut line = Vec::new();
    let limit = engine.max_request_bytes();
    loop {
        line.clear();
        if (&mut input)
            .take((limit + 1) as u64)
            .read_until(b'\n', &mut line)
            .await?
            == 0
        {
            break;
        }
        let reply = if line.len() > limit {
            while line.last() != Some(&b'\n') {
                line.clear();
                if (&mut input).take(8192).read_until(b'\n', &mut line).await? == 0 {
                    break;
                }
            }
            json!({"id":null,"rc":-1,"error":"request exceeds configured byte limit"})
        } else {
            match serde_json::from_slice::<StdioRequest>(&line) {
                Ok(request) => {
                    let timeout = Duration::from_secs(request.timeout_secs.unwrap_or(60).min(600));
                    let call = engine.call(&request.command, request.body);
                    tokio::pin!(call);
                    match tokio::time::timeout(timeout, &mut call).await {
                        Ok(body) => {
                            let rc = if body.get("error").is_some() { 10 } else { 0 };
                            json!({"id":request.id,"rc":rc,"body":body})
                        }
                        Err(error) => {
                            write_reply(
                                &mut output,
                                json!({"id":request.id,"rc":-1,"kind":"timeout","error":error.to_string()}),
                            )
                            .await?;
                            // Finish the call before admitting another request or draining
                            // the queue. It may still mutate the store or enqueue work.
                            call.await;
                            continue;
                        }
                    }
                }
                Err(error) => {
                    let id = serde_json::from_slice::<Value>(&line)
                        .ok()
                        .and_then(|value| value.get("id").cloned())
                        .unwrap_or(Value::Null);
                    json!({"id":id,"rc":-1,"error":format!("invalid request: {error}")})
                }
            }
        };
        write_reply(&mut output, reply).await?;
    }
    // EOF closes request admission. Let accepted background jobs, including
    // deferred retries, finish before dropping the engine and database lock.
    while !engine.state.lock().await.queue_budget.is_empty() {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Ok(())
}

async fn write_reply(output: &mut (impl AsyncWrite + Unpin), reply: Value) -> Result<()> {
    output.write_all(reply.to_string().as_bytes()).await?;
    output.write_all(b"\n").await?;
    output.flush().await?;
    Ok(())
}
