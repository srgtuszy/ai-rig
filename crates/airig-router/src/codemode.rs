use crate::tools::ToolRegistry;
use crate::workspace_tools::resolve_workspace_path;
use boa_engine::builtins::promise::PromiseState;
use boa_engine::object::builtins::JsPromise;
use boa_engine::{Context, JsArgs, JsObject, JsResult, JsValue, NativeFunction, Source, js_string};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::fs;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::mpsc;
use std::task::Poll;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CodemodeCallRecord {
    pub id: String,
    pub name: String,
    pub args: String,
    pub status: String,
    pub duration_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
struct ToolBatchReq {
    seq: usize,
    name: String,
    args_json: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct JsBatchRespItem {
    seq: usize,
    ok: bool,
    result_json: String,
    error_msg: String,
}

struct ToolBatchResp {
    js: JsBatchRespItem,
    record: CodemodeCallRecord,
}

#[derive(Default)]
struct ThreadLocalHostState {
    queue: Vec<ToolBatchReq>,
    logs: Vec<String>,
}

thread_local! {
    static HOST_STATE: RefCell<ThreadLocalHostState> = RefCell::new(ThreadLocalHostState::default());
}

fn host_enqueue_fn(_this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let seq = args.get_or_undefined(0).to_u32(context)? as usize;
    let name = args
        .get_or_undefined(1)
        .to_string(context)?
        .to_std_string_escaped();
    let args_json = args
        .get_or_undefined(2)
        .to_string(context)?
        .to_std_string_escaped();
    HOST_STATE.with(|st| {
        st.borrow_mut().queue.push(ToolBatchReq {
            seq,
            name,
            args_json,
        });
    });
    Ok(JsValue::undefined())
}

fn host_log_fn(_this: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let prefix = args
        .get_or_undefined(0)
        .to_string(context)?
        .to_std_string_escaped();
    let msg = args
        .get_or_undefined(1)
        .to_string(context)?
        .to_std_string_escaped();
    HOST_STATE.with(|st| {
        st.borrow_mut().logs.push(format!("{prefix}{msg}"));
    });
    Ok(JsValue::undefined())
}

const JS_PRELUDE: &str = r#"
(function(allTools, initialStore) {
  const pendingMap = new Map();
  let nextSeq = 0;

  globalThis.__airig_settle_batch = function(batchJson) {
    const items = JSON.parse(batchJson);
    for (const item of items) {
      const entry = pendingMap.get(item.seq);
      if (!entry) continue;
      pendingMap.delete(item.seq);
      if (item.ok) {
        entry.resolve(JSON.parse(item.resultJson));
      } else {
        entry.reject(new Error(item.errorMsg || "Tool execution failed"));
      }
    }
  };

  function normalizeComparable(s) {
    return String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
  }
  function tokenize(text) {
    return String(text || "").toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  }
  function bm25Search(query, limit) {
    const lim = typeof limit === "number" ? limit : 8;
    const terms = tokenize(query);
    if (terms.length === 0) return allTools.slice(0, lim);
    const scored = [];
    for (const tool of allTools) {
      const hay = (tool.name + " " + tool.name + " " + (tool.server || "") + " " + (tool.description || "")).toLowerCase();
      let score = 0;
      for (const term of terms) {
        if (tool.name.toLowerCase().includes(term)) score += 3;
        if (hay.includes(term)) score += 1;
      }
      if (score > 0) scored.push({ score, tool });
    }
    scored.sort((a, b) => (b.score - a.score) || a.tool.name.localeCompare(b.tool.name));
    return scored.slice(0, lim).map((s) => ({
      name: s.tool.name,
      server: s.tool.server || null,
      exposure: s.tool.exposure || "direct",
      description: s.tool.description,
      parameters: s.tool.parameters,
    }));
  }

  function formatVal(v) {
    if (typeof v === "string") return v;
    if (v === undefined) return "undefined";
    if (v === null) return "null";
    try {
      return JSON.stringify(v, null, 2);
    } catch (_) {
      return String(v);
    }
  }

  const kvStore = Object.assign({}, initialStore || {});
  let storeDirty = false;

  const byExactName = new Map();
  const byComparableName = new Map();
  const byServerNamespace = new Map();

  for (const t of allTools) {
    byExactName.set(t.name, t);
    byComparableName.set(normalizeComparable(t.name), t);
    if (t.name.startsWith("mcp__")) {
      const rest = t.name.slice(5);
      const sep = rest.indexOf("__");
      if (sep > 0) {
        const ns = rest.slice(0, sep);
        const shortTool = rest.slice(sep + 2);
        if (!byServerNamespace.has(ns)) byServerNamespace.set(ns, new Map());
        byServerNamespace.get(ns).set(shortTool, t.name);
        byServerNamespace.get(ns).set(normalizeComparable(shortTool), t.name);
      }
    }
  }

  function resolveToolName(prop) {
    if (byExactName.has(prop)) return prop;
    const comp = normalizeComparable(prop);
    if (byComparableName.has(comp)) return byComparableName.get(comp).name;
    return null;
  }

  function invokeTool(resolvedName, args) {
    const seq = ++nextSeq;
    const argsJson = JSON.stringify(args && typeof args === "object" ? args : {});
    return new Promise((resolve, reject) => {
      pendingMap.set(seq, { resolve, reject });
      __host_enqueue(seq, String(resolvedName), argsJson);
    });
  }

  const toolsProxy = new Proxy({}, {
    get(_target, prop) {
      if (typeof prop !== "string") return undefined;
      const direct = resolveToolName(prop);
      if (direct) {
        return (args = {}) => invokeTool(direct, args);
      }
      const nsKey = prop.replace(/-/g, "_");
      let nsMap = byServerNamespace.get(nsKey);
      if (!nsMap) {
        for (const [k, m] of byServerNamespace.entries()) {
          if (normalizeComparable(k) === normalizeComparable(nsKey)) {
            nsMap = m;
            break;
          }
        }
      }
      if (nsMap) {
        return new Proxy({}, {
          get(_nsTarget, subProp) {
            if (typeof subProp !== "string") return undefined;
            const full = nsMap.get(subProp) || nsMap.get(normalizeComparable(subProp)) || ("mcp__" + nsKey + "__" + subProp);
            return (args = {}) => invokeTool(full, args);
          }
        });
      }
      return (args = {}) => invokeTool(prop, args);
    }
  });

  function describeTool(name) {
    const resolved = resolveToolName(name);
    if (!resolved) return null;
    return byExactName.get(resolved) || null;
  }

  function api(namespace) {
    if (!namespace) {
      return allTools.map((t) => ({
        name: t.name,
        server: t.server || null,
        exposure: t.exposure || "direct",
        description: t.description,
        parameters: t.parameters,
      }));
    }
    const needle = normalizeComparable(String(namespace).replace(/^mcp__/, ""));
    return allTools
      .filter((t) => normalizeComparable(t.server || "") === needle || normalizeComparable(t.name).startsWith("mcp" + needle))
      .map((t) => ({
        name: t.name,
        description: t.description,
        parameters: t.parameters,
      }));
  }

  function store(key, value) {
    storeDirty = true;
    if (value === undefined) {
      delete kvStore[String(key)];
    } else {
      kvStore[String(key)] = value;
    }
    return value;
  }

  function load(key, fallback) {
    const k = String(key);
    return Object.prototype.hasOwnProperty.call(kvStore, k) ? kvStore[k] : fallback;
  }

  class EarlyExit {
    constructor(val) { this.val = val; }
  }
  function exit(val) { throw new EarlyExit(val); }
  function text(val) {
    __host_log("", formatVal(val));
    return val;
  }

  const customConsole = {
    log: (...a) => __host_log("", a.map(formatVal).join(" ")),
    info: (...a) => __host_log("", a.map(formatVal).join(" ")),
    warn: (...a) => __host_log("[warn] ", a.map(formatVal).join(" ")),
    error: (...a) => __host_log("[error] ", a.map(formatVal).join(" ")),
  };

  globalThis.__airig_run_codemode = async function(userCode) {
    const AsyncFunction = Object.getPrototypeOf(async function(){}).constructor;
    let ok = true;
    let returnVal = undefined;
    let errorText = null;
    try {
      const stripped = String(userCode || "").replace(/^\s*\/\/\s*@options:[^\n]*\n?/, "");
      const fn = new AsyncFunction(
        "tools", "ALL_TOOLS", "searchTools", "describeTool",
        "api", "store", "load", "text", "exit", "console",
        stripped
      );
      returnVal = await fn(
        toolsProxy, allTools, bm25Search, describeTool,
        api, store, load, text, exit, customConsole
      );
    } catch (err) {
      if (err instanceof EarlyExit) {
        returnVal = err.val;
      } else {
        ok = false;
        errorText = err && (err.stack || err.message) ? String(err.stack || err.message) : String(err);
      }
    }
    return JSON.stringify({
      ok,
      formattedReturn: returnVal !== undefined ? formatVal(returnVal) : null,
      errorText,
      storeDirty,
      kvStore,
    });
  };
})
"#;

fn load_store_file(store_path: &Path) -> Value {
    fs::read_to_string(store_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}))
}

fn save_store_file(store_path: &Path, data: &Value) {
    if let Some(parent) = store_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(pretty) = serde_json::to_string_pretty(data) {
        let _ = fs::write(store_path, pretty);
    }
}

async fn join_all_futures<'a, T>(
    futs: Vec<Pin<Box<dyn Future<Output = T> + Send + 'a>>>,
) -> Vec<T> {
    let mut slots: Vec<Option<Pin<Box<dyn Future<Output = T> + Send + 'a>>>> =
        futs.into_iter().map(Some).collect();
    let mut results: Vec<Option<T>> = (0..slots.len()).map(|_| None).collect();
    std::future::poll_fn(|cx| {
        let mut all_done = true;
        for (idx, slot) in slots.iter_mut().enumerate() {
            if let Some(fut) = slot {
                match fut.as_mut().poll(cx) {
                    Poll::Ready(val) => {
                        results[idx] = Some(val);
                        *slot = None;
                    }
                    Poll::Pending => {
                        all_done = false;
                    }
                }
            }
        }
        if all_done {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    results.into_iter().flatten().collect()
}

pub async fn execute_codemode_in_rust(
    registry: &ToolRegistry,
    cwd: &Path,
    code: &str,
    all_tools_json: Vec<Value>,
) -> Result<(String, bool, Option<Value>), String> {
    crate::workspace_tools::ensure_pi_gitignore(cwd);
    let store_path = cwd.join(".pi/scratch/codemode-store.json");
    let initial_store = load_store_file(&store_path);

    let (batch_tx, mut batch_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<ToolBatchReq>>();
    let (resp_tx, resp_rx) = mpsc::channel::<Vec<JsBatchRespItem>>();

    let code_owned = code.to_owned();
    let tools_json_str = serde_json::to_string(&all_tools_json).unwrap_or_else(|_| "[]".into());
    let store_json_str = serde_json::to_string(&initial_store).unwrap_or_else(|_| "{}".into());

    let js_handle = tokio::task::spawn_blocking(move || -> Result<(Value, Vec<String>), String> {
        HOST_STATE.with(|st| {
            *st.borrow_mut() = ThreadLocalHostState::default();
        });

        let mut ctx = Context::default();
        ctx.register_global_builtin_callable(
            js_string!("__host_enqueue"),
            3,
            NativeFunction::from_fn_ptr(host_enqueue_fn),
        )
        .map_err(|e| format!("register __host_enqueue: {e}"))?;
        ctx.register_global_builtin_callable(
            js_string!("__host_log"),
            2,
            NativeFunction::from_fn_ptr(host_log_fn),
        )
        .map_err(|e| format!("register __host_log: {e}"))?;

        let init_script = format!("({JS_PRELUDE})({tools_json_str}, {store_json_str});");
        ctx.eval(Source::from_bytes(init_script.as_bytes()))
            .map_err(|e| format!("codemode prelude error: {e}"))?;

        let code_lit = serde_json::to_string(&code_owned).unwrap_or_else(|_| "\"\"".into());
        let invoke_script = format!("globalThis.__airig_run_codemode({code_lit})");
        let top_val = ctx
            .eval(Source::from_bytes(invoke_script.as_bytes()))
            .map_err(|e| format!("codemode launch error: {e}"))?;
        let top_obj: JsObject = top_val
            .as_object()
            .ok_or_else(|| "codemode runner did not return a Promise object".to_owned())?;
        let top_promise = JsPromise::from_object(top_obj)
            .map_err(|e| format!("codemode return is not JsPromise: {e}"))?;

        let _ = ctx.run_jobs();

        let take_logs = || -> Vec<String> {
            HOST_STATE.with(|st| std::mem::take(&mut st.borrow_mut().logs))
        };
        let take_queue = || -> Vec<ToolBatchReq> {
            HOST_STATE.with(|st| std::mem::take(&mut st.borrow_mut().queue))
        };

        loop {
            match top_promise.state() {
                PromiseState::Fulfilled(v) => {
                    let s = v
                        .to_string(&mut ctx)
                        .map_err(|e| format!("codemode result string: {e}"))?
                        .to_std_string_escaped();
                    let parsed: Value = serde_json::from_str(&s)
                        .map_err(|e| format!("codemode JSON decode: {e}"))?;
                    return Ok((parsed, take_logs()));
                }
                PromiseState::Rejected(err_val) => {
                    let _ = take_logs();
                    let s = err_val
                        .to_string(&mut ctx)
                        .map(|j| j.to_std_string_escaped())
                        .unwrap_or_else(|_| "Promise rejected".into());
                    return Err(format!("codemode unhandled rejection: {s}"));
                }
                PromiseState::Pending => {}
            }

            let req_batch = take_queue();
            if req_batch.is_empty() {
                let _ = ctx.run_jobs();
                let retry_batch = take_queue();
                if retry_batch.is_empty() {
                    if let PromiseState::Fulfilled(v) = top_promise.state() {
                        let s = v
                            .to_string(&mut ctx)
                            .map_err(|e| format!("codemode result string: {e}"))?
                            .to_std_string_escaped();
                        let parsed: Value = serde_json::from_str(&s)
                            .map_err(|e| format!("codemode JSON decode: {e}"))?;
                        return Ok((parsed, take_logs()));
                    }
                    let _ = take_logs();
                    return Err("codemode script stalled on an unresolved Promise".into());
                }
                if batch_tx.send(retry_batch).is_err() {
                    return Err("codemode host channel closed".into());
                }
            } else if batch_tx.send(req_batch).is_err() {
                return Err("codemode host channel closed".into());
            }

            let Ok(responses) = resp_rx.recv() else {
                return Err("codemode host response channel closed".into());
            };

            let batch_json = serde_json::to_string(&responses).unwrap_or_else(|_| "[]".into());
            let batch_lit = serde_json::to_string(&batch_json).unwrap_or_else(|_| "\"[]\"".into());
            let settle_call = format!("globalThis.__airig_settle_batch({batch_lit});");
            ctx.eval(Source::from_bytes(settle_call.as_bytes()))
                .map_err(|e| format!("codemode settle batch error: {e}"))?;
            let _ = ctx.run_jobs();
        }
    });

    let mut all_call_records: Vec<CodemodeCallRecord> = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(90);
    let default_cwd: PathBuf = cwd.to_path_buf();

    let outcome = loop {
        tokio::select! {
            _ = tokio::time::sleep_until(deadline) => {
                return Err("codemode script timed out after 90s".into());
            }
            maybe_batch = batch_rx.recv() => {
                let Some(batch) = maybe_batch else {
                    break js_handle.await.map_err(|e| format!("codemode thread panic: {e}"))??;
                };

                let mut futs: Vec<Pin<Box<dyn Future<Output = ToolBatchResp> + Send + '_>>> =
                    Vec::with_capacity(batch.len());
                for req in batch {
                    let base_cwd = default_cwd.clone();
                    futs.push(Box::pin(async move {
                        let t0 = Instant::now();
                        let targs: Value = serde_json::from_str(&req.args_json)
                            .unwrap_or_else(|_| json!({}));
                        let raw_name = req.name.trim();
                        let tname = raw_name
                            .strip_prefix("tools.")
                            .unwrap_or(raw_name)
                            .to_owned();
                        let call_cwd = targs
                            .get("cwd")
                            .and_then(Value::as_str)
                            .and_then(|s| resolve_workspace_path(s, &base_cwd).ok())
                            .filter(|p| p.is_dir())
                            .unwrap_or_else(|| base_cwd.clone());
                        let args_preview: String = req.args_json.chars().take(180).collect();

                        let exec_res = if tname == crate::mcp::CODEMODE_TOOL_NAME || tname.is_empty() {
                            Err(("Nested codemode calls are not allowed".to_owned(), None))
                        } else {
                            registry.execute_for_codemode(&tname, &targs, &call_cwd).await
                        };
                        let duration_ms = t0.elapsed().as_millis() as u64;

                        match exec_res {
                            Ok((output, metadata)) => {
                                let val = metadata
                                    .as_ref()
                                    .and_then(|m| m.get("structured_content"))
                                    .cloned()
                                    .unwrap_or_else(|| Value::String(output));
                                ToolBatchResp {
                                    js: JsBatchRespItem {
                                        seq: req.seq,
                                        ok: true,
                                        result_json: serde_json::to_string(&val)
                                            .unwrap_or_else(|_| "\"\"".into()),
                                        error_msg: String::new(),
                                    },
                                    record: CodemodeCallRecord {
                                        id: format!("cm/{}", req.seq),
                                        name: tname,
                                        args: args_preview,
                                        status: "ok".into(),
                                        duration_ms,
                                        error: None,
                                    },
                                }
                            }
                            Err((msg, metadata)) => {
                                if tname == "bash"
                                    && let Some(sc) = metadata
                                        .as_ref()
                                        .and_then(|m| m.get("structured_content"))
                                    && sc.is_object()
                                {
                                    return ToolBatchResp {
                                        js: JsBatchRespItem {
                                            seq: req.seq,
                                            ok: true,
                                            result_json: serde_json::to_string(sc)
                                                .unwrap_or_else(|_| "{}".into()),
                                            error_msg: String::new(),
                                        },
                                        record: CodemodeCallRecord {
                                            id: format!("cm/{}", req.seq),
                                            name: tname,
                                            args: args_preview,
                                            status: "ok".into(),
                                            duration_ms,
                                            error: None,
                                        },
                                    };
                                }
                                let short_err: String = msg.chars().take(240).collect();
                                ToolBatchResp {
                                    js: JsBatchRespItem {
                                        seq: req.seq,
                                        ok: false,
                                        result_json: String::new(),
                                        error_msg: msg,
                                    },
                                    record: CodemodeCallRecord {
                                        id: format!("cm/{}", req.seq),
                                        name: tname,
                                        args: args_preview,
                                        status: "error".into(),
                                        duration_ms,
                                        error: Some(short_err),
                                    },
                                }
                            }
                        }
                    }));
                }

                let mut resps = join_all_futures(futs).await;
                resps.sort_by_key(|r| r.js.seq);
                let mut js_items = Vec::with_capacity(resps.len());
                for r in resps {
                    all_call_records.push(r.record);
                    js_items.push(r.js);
                }
                let _ = resp_tx.send(js_items);
            }
        }
    };

    let (parsed, logs) = outcome;
    let ok = parsed.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let store_dirty = parsed
        .get("storeDirty")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if ok
        && store_dirty
        && let Some(kv) = parsed.get("kvStore")
    {
        save_store_file(&store_path, kv);
    }

    let mut sections: Vec<String> = Vec::new();
    if !logs.is_empty() {
        sections.push(logs.join("\n"));
    }
    if let Some(ret_str) = parsed.get("formattedReturn").and_then(Value::as_str) {
        sections.push(ret_str.to_owned());
    }
    let body_out = sections.join("\n\n").trim().to_owned();

    let final_output = if ok {
        if body_out.is_empty() {
            "Script completed\n(no output)".into()
        } else {
            format!("Script completed\n{body_out}")
        }
    } else {
        let err_txt = parsed
            .get("errorText")
            .and_then(Value::as_str)
            .unwrap_or("unknown error");
        if body_out.is_empty() {
            format!("Script failed\nScript error: {err_txt}")
        } else {
            format!("Script failed\n{body_out}\nScript error: {err_txt}")
        }
    };

    let total_chars = final_output.chars().count();
    let (clipped, truncated) = if total_chars > 32_000 {
        (
            format!(
                "{}\n...(truncated)",
                final_output.chars().take(32_000).collect::<String>()
            ),
            true,
        )
    } else {
        (final_output, false)
    };

    if !ok {
        return Err(clipped);
    }
    Ok((clipped, truncated, Some(json!({ "calls": all_call_records }))))
}
