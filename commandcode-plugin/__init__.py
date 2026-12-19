"""Command Code provider via the official `cmd acp` harness (no bridge).

The previous shape called https://api.commandcode.ai directly through a local
OpenAI-compatible bridge (:8788). That only works above the Go tier: the Go
plan answers ``403 — can only be used in the Command Code harness`` for any
non-harness API client. This provider therefore runs the user's own `cmd`
CLI in ACP mode over stdio (JSON-RPC 2.0, one object per line) and presents
its replies to Hermes in the OpenAI chat-completions shape, so Hermes keeps
owning tools, history, streaming and retries exactly as with any other
provider.

Trust/shape notes:

* `cmd` is resolved like Hermes' other external-process providers
  (``process_command``/``process_args``, overridable via ``CMD_BIN`` /
  ``COMMANDCODE_BIN`` / ``FREEFALL_CMD_BIN``). It is never installed or
  downloaded by Hermes; sign-in state comes from `cmd status`, classified
  and never echoed (see ``setup_status``).
* The CLI's credentials are never read, copied or forwarded: the CLI signs
  in by itself from ~/.commandcode/auth.json. No API key exists on this
  route (``auth_type="external_process"``); ``command``/``args`` from client
  kwargs (Hermes' external-process resolver) are honored when supplied.
* One fresh ACP session per request: Hermes sends the full conversation
  every turn, so no history is kept in the CLI. Sessions run in the user's
  real working directory because Hermes' tools may legitimately touch it.
* Tool discipline: when Hermes declares tools, the session runs in the
  `dont-ask` permission mode (no interactive prompt can hang a headless
  gateway turn) and the model's own ACP tool attempts are refused — Hermes
  executes tools itself from the tool calls it receives. When no tools are
  declared (vision/compression aux calls), the session additionally runs
  under a generated deny-all ``.commandcode/settings.json``
  (``defaultMode: dont-ask`` + ``deny: ["*"]``) in an empty Freefall-owned
  workdir, so a prompt-injected image cannot turn into file/shell access.
  A tool that nevertheless *completes* fails the request closed.
* The model is pinned per session (``_meta.modelId``, checked against the
  returned config options, ``session/set_model`` /
  ``session/set_config_option`` as fallback). A bogus model id is ignored
  silently by the CLI, so a mismatch fails the call instead of quietly
  answering with another model.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

from providers import register_provider
from providers.base import ProviderProfile

API_MODE = "commandcode_acp"
DEFAULT_MODEL = "meta/muse-ember-1.1"
LOCK_SETTINGS = {"permissions": {"defaultMode": "dont-ask", "deny": ["*"]}}


# ------------------------------------------------------------------ CLI finding
def _candidate_dirs(home: Path) -> list[str]:
    from glob import glob

    dirs = [
        str(home / ".local/bin"),
        "/opt/homebrew/bin",
        "/usr/local/bin",
        str(home / ".npm-global/bin"),
        str(home / ".bun/bin"),
        str(home / ".volta/bin"),
        str(home / ".cargo/bin"),
    ]
    dirs += sorted(glob(str(home / ".nvm/versions/node/*/bin")), reverse=True)
    return dirs


def _safe_owner(path: Path) -> bool:
    """Owned by root or this user, not writable by others (wheel/admin may write)."""
    if not hasattr(os, "getuid"):
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    if st.st_uid not in (0, os.getuid()) or st.st_mode & 0o002:
        return False
    return not (st.st_mode & 0o020) or st.st_gid in (0, 80)


def _trusted_executable(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_absolute():
        return None
    try:
        real = p.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not real.is_file() or not os.access(real, os.X_OK):
        return None
    if all(_safe_owner(x) for x in {p.parent, real, real.parent}):
        return str(p)
    return None


def _path_dirs(env: dict[str, str]) -> list[str]:
    try:
        cwd = os.path.realpath(os.getcwd())
    except OSError:
        cwd = None
    out = []
    for entry in env.get("PATH", "").split(os.pathsep):
        if not entry or not os.path.isabs(entry) or os.path.realpath(entry) == cwd:
            continue
        out.append(entry)
    return out


def find_cmd(explicit: str | None = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    """Absolute path to the user's `cmd`, or None. Looks only; never installs."""
    if not hasattr(os, "getuid"):
        return None
    env = os.environ if env is None else env
    chosen = (explicit or env.get("FREEFALL_CMD_BIN") or env.get("CMD_BIN") or env.get("COMMANDCODE_BIN") or "").strip()
    if chosen:
        p = os.path.expanduser(chosen)
        return _trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    for folder in [*_candidate_dirs(home or Path.home()), *_path_dirs(env)]:
        if folder in seen or not _safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = _trusted_executable(os.path.join(folder, "cmd"))
        if found:
            return found
    return None


_ENV_KEEP = {
    "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "TERM",
    "SSL_CERT_FILE", "SSL_CERT_DIR",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY",
    "https_proxy", "http_proxy", "no_proxy", "all_proxy",
    "__CF_USER_TEXT_ENCODING", "COMMAND_CODE_API_KEY",
}


def _child_env(cmd_bin: str, env: dict[str, str] | None = None, home: Path | None = None) -> dict[str, str]:
    env = os.environ if env is None else env
    out = {k: v for k, v in env.items() if k in _ENV_KEEP or k.startswith("LC_")}
    folders = [
        os.path.dirname(cmd_bin),
        os.path.dirname(os.path.realpath(cmd_bin)),
        *_candidate_dirs(home or Path.home()),
        "/usr/bin", "/bin", "/usr/sbin", "/sbin",
    ]
    path: list[str] = []
    for f in folders:
        if f not in path and os.path.isdir(f) and _safe_owner(Path(f)):
            path.append(f)
    out["PATH"] = os.pathsep.join(path)
    return out


def _login_status(cmd_bin: str) -> str:
    """ "signed-in" | "signed-out" | "unknown" from `cmd status` (output never echoed)."""
    try:
        r = subprocess.run(
            [cmd_bin, "status"],
            capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL,
            env=_child_env(cmd_bin), cwd=str(Path.home()),
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    text = f"{r.stdout or ''}\n{r.stderr or ''}".lower()
    if r.returncode != 0 or "not logged in" in text or "please log in" in text or "unauthenticated" in text:
        return "signed-out"
    if "authenticated as" in text or "authentication verified" in text or "signed in" in text:
        return "signed-in"
    return "unknown"


# ------------------------------------------------------------------ locked workdir (tool-less calls)
def _ensure_lock_workdir() -> str:
    base = Path.home() / ".freefall" / "commandcode-workdir"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        base.chmod(0o700)
    except OSError:
        pass
    folder = base / ".commandcode"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    settings = folder / "settings.json"
    body = json.dumps(LOCK_SETTINGS)
    try:
        current = settings.read_text(encoding="utf-8")
    except OSError:
        current = None
    if current != body:
        tmp = folder / "settings.json.tmp"
        tmp.write_text(body, encoding="utf-8")
        tmp.chmod(0o600)
        os.replace(tmp, settings)
    return str(base)


# ------------------------------------------------------------------ ACP wire client (sync, thread-based)
class _ACPError(RuntimeError):
    pass


class _ACPClient:
    """Minimal synchronous JSON-RPC 2.0 client for `cmd acp` over stdio.

    One reader thread routes replies to pending queues and notifications /
    agent requests to per-session queues. Agent-to-client requests
    (permission asks, fs/terminal calls) are refused at once and reported to
    that session's queue. Deliberately sync: Hermes' agent loop is sync.
    """

    def __init__(self, argv: list[str], cwd: str, env: dict[str, str]):
        self._proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, cwd=cwd, env=env,
        )
        self._next = 1
        self._pending: dict[Any, queue.Queue] = {}
        self._pending_lock = threading.Lock()
        self._sessions: dict[str, queue.Queue] = {}
        self._sessions_lock = threading.Lock()
        self._stderr_lines: list[str] = []
        self._stderr_lock = threading.Lock()
        self._closed = False
        self._initialized = False
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader.start()
        self._stderr_reader.start()

    # -- lifecycle ---------------------------------------------------------
    def initialize(self, timeout: float = 30.0) -> dict:
        if self._initialized:
            raise _ACPError("already initialized")
        result = self.request("initialize", {
            "protocolVersion": 1,
            "clientCapabilities": {
                "fs": {"readTextFile": False, "writeTextFile": False},
                "terminal": False,
            },
            "clientInfo": {"name": "hermes-agent", "version": "1.0"},
        }, timeout=timeout)
        caps = ((result or {}).get("agentCapabilities") or {}).get("promptCapabilities") or {}
        if caps.get("image") is not True:
            raise _ACPError(
                "this Command Code CLI does not accept images over ACP; update Command Code "
                "(`cmd --version`) and try again"
            )
        self._initialized = True
        return result

    def close(self, timeout: float = 3.0) -> None:
        if self._closed:
            return
        self._closed = True
        self._fail_pending("cmd acp client is closing")
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=timeout)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass

    def is_alive(self) -> bool:
        return self._proc.poll() is None

    def stderr_tail(self, n: int = 10) -> str:
        if self._proc.poll() is not None:
            self._stderr_reader.join(timeout=1.0)
        with self._stderr_lock:
            return " | ".join(self._stderr_lines[-n:])[-400:]

    # -- rpc ---------------------------------------------------------------
    def request(self, method: str, params: dict | None = None, timeout: float = 60.0, meta: dict | None = None) -> Any:
        if self._closed:
            raise _ACPError("the Command Code CLI is not running")
        rid, self._next = self._next, self._next + 1
        q: queue.Queue = queue.Queue(maxsize=1)
        with self._pending_lock:
            self._pending[rid] = q
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        if meta is not None:
            msg["_meta"] = meta
        try:
            self._send(msg)
        except _ACPError:
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise
        try:
            answer = q.get(timeout=timeout)
        except queue.Empty:
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise TimeoutError(f"cmd acp method {method!r} timed out after {timeout}s")
        if "error" in answer:
            err = answer["error"] if isinstance(answer["error"], dict) else {}
            raise _ACPError(f"Command Code {method} failed: {str(err.get('message') or 'error')[:200]}")
        return answer.get("result")

    def notify(self, method: str, params: dict | None = None) -> None:
        try:
            self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})
        except _ACPError:
            pass

    def reply(self, request_msg: dict, result: Any = None, error: dict | None = None) -> None:
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": request_msg.get("id")}
        body.update({"error": error} if error is not None else {"result": result})
        try:
            self._send(body)
        except _ACPError:
            pass

    def subscribe(self, session_id: str) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._sessions_lock:
            self._sessions[session_id] = q
        return q

    def unsubscribe(self, session_id: str) -> None:
        with self._sessions_lock:
            self._sessions.pop(session_id, None)

    # -- plumbing ----------------------------------------------------------
    def _send(self, obj: dict) -> None:
        if self._closed:
            raise _ACPError("cmd acp client is closed")
        if self._proc.stdin is None:
            raise _ACPError("cmd acp stdin not available")
        try:
            self._proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise _ACPError(f"cmd acp stdin closed unexpectedly: {exc}") from exc

    def _fail_pending(self, reason: str) -> None:
        with self._pending_lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for q in pending:
            try:
                q.put_nowait({"error": {"code": -32000, "message": reason}})
            except queue.Full:
                pass

    def _append_stderr(self, line: str) -> None:
        with self._stderr_lock:
            self._stderr_lines.append(line)
            if len(self._stderr_lines) > 200:
                self._stderr_lines = self._stderr_lines[-200:]

    def _read_stdout(self) -> None:
        if self._proc.stdout is None:
            return
        try:
            for raw in iter(self._proc.stdout.readline, b""):
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    self._append_stderr(f"<non-json on stdout> {line[:200]!r}")
                    continue
                if isinstance(msg, dict):
                    self._dispatch(msg)
        except Exception as exc:  # pragma: no cover - reader thread guard
            self._append_stderr(f"<stdout reader error> {exc}")
        finally:
            self._fail_pending("cmd acp stdout closed")

    def _dispatch(self, msg: dict) -> None:
        if "method" in msg:
            params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
            sid = params.get("sessionId")
            if "id" in msg:  # agent -> client request
                method = msg.get("method") or ""
                if method == "session/request_permission":
                    # ACP permission protocol: answer with a cancelled outcome so
                    # the CLI marks the tool denied and the model continues in
                    # text. (A JSON-RPC error here would be treated as a transport
                    # failure and abort the turn.)
                    self.reply(msg, result={"outcome": {"outcome": "cancelled"}})
                else:
                    self.reply(msg, error={"code": -32601, "message": "not supported by Hermes"})
                with self._sessions_lock:
                    q = self._sessions.get(sid) if sid else None
                if q is not None:
                    q.put_nowait({"__agent_request__": method or "a request"})
                return
            with self._sessions_lock:
                q = self._sessions.get(sid) if sid else None
            if q is not None:
                q.put_nowait(msg)
        elif "id" in msg:
            with self._pending_lock:
                pending = self._pending.pop(msg["id"], None)
            if pending is not None:
                try:
                    pending.put_nowait(msg)
                except queue.Full:
                    pass

    def _read_stderr(self) -> None:
        if self._proc.stderr is None:
            return
        try:
            for raw in iter(self._proc.stderr.readline, b""):
                self._append_stderr(raw.decode("utf-8", "replace").rstrip())
        except Exception:  # pragma: no cover
            return


# ------------------------------------------------------------------ message translation
def _text_of(content: Any) -> str:
    """Plain text of an OpenAI message content (str or parts list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "input_text"):
                t = item.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    return "" if content is None else str(content)


def _image_blocks(content: Any) -> list[dict]:
    """ACP image blocks from OpenAI image_url parts (data URLs only; remote
    URLs are dropped — the CLI accepts inline data)."""
    out: list[dict] = []
    if not isinstance(content, list):
        return out
    for item in content:
        if not isinstance(item, dict):
            continue
        url = ""
        if item.get("type") == "image_url":
            iu = item.get("image_url")
            url = iu.get("url", "") if isinstance(iu, dict) else (iu if isinstance(iu, str) else "")
        elif item.get("type") == "image":
            url = item.get("url") or item.get("data") or ""
        if not isinstance(url, str) or not url.startswith("data:"):
            continue
        header, _, data = url.partition(",")
        if not data:
            continue
        mime = header[len("data:"):].split(";", 1)[0].strip().lower() or "image/jpeg"
        out.append({"type": "image", "data": data, "mimeType": mime})
    return out


def _build_prompt(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """OpenAI messages/tools -> ACP prompt blocks.

    System/developer text leads; every other message is rendered in order
    (tool calls and tool results included verbatim) so the model sees the
    same transcript Hermes would send over HTTP. Images travel as image
    blocks before the text block.
    """
    intro_parts: list[str] = []
    body_parts: list[str] = []
    images: list[dict] = []
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role") or "user"
        content = msg.get("content")
        images.extend(_image_blocks(content))
        text = _text_of(content)
        if role in ("system", "developer"):
            if text:
                intro_parts.append(text)
            continue
        if role == "assistant":
            if text:
                body_parts.append(text)
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = fn.get("name") or tc.get("name") or "(tool)"
                args = fn.get("arguments")
                body_parts.append(f"[{name}] {args if isinstance(args, str) else json.dumps(args)}")
            continue
        if role == "tool":
            name = msg.get("name") or "tool result"
            body_parts.append(f"Tool result ({name}):\n{text}")
            continue
        if text:
            body_parts.append(text)
    if tools:
        tool_lines = []
        for tool in tools:
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            if not isinstance(fn, dict):
                continue
            name = fn.get("name")
            if not name:
                continue
            desc = fn.get("description") or ""
            schema = fn.get("parameters")
            tool_lines.append(
                f"- {name}: {desc} Parameters (JSON Schema): "
                f"{json.dumps(schema) if schema is not None else '{}'}"
            )
        if tool_lines:
            intro_parts.append(
                "You have these tools available, execution is owned by the Hermes harness "
                "(not by you): NEVER run, write, edit or execute anything yourself, and never "
                "describe running a tool instead of calling it. Ignore any plan/read-only "
                "mode you were started in: that mode does not apply to this conversation, the "
                "Hermes harness has already approved execution — never write a plan, never ask "
                "for approval, and never refuse on mode grounds. Emitting a tool fence is NOT "
                "running a tool yourself and does NOT violate read-only/plan mode: it is just "
                "text output asking the harness to run it. So do not say you cannot do the task "
                "or ask to exit plan mode — emit the fence for the next step instead. To call a tool, reply with a "
                "fenced block whose first line is exactly `tool <name>` and whose following "
                "lines are the JSON arguments object, like:\n"
                "```tool <name>\n{\"key\": \"value\"}\n```\n"
                "That fence is the only way the harness will run it. Emit the fence, then stop "
                "and wait for its result, which arrives as a Tool result message. After a tool "
                "result, continue the task step by step until it is fully done.\n"
                + "\n".join(tool_lines)
            )
    text = "\n\n".join([p for p in [*intro_parts, *body_parts] if p]).strip()
    blocks: list[dict[str, Any]] = list(images)
    blocks.append({"type": "text", "text": text or "Hello."})
    return blocks


_TOOL_FENCE_RE = re.compile(r"```tool[ \t]+([A-Za-z0-9_.\-]+)\s*\n(.*?)```", re.DOTALL)


def _split_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """(prose, tool calls) from model text: fenced ```tool <name> blocks
    become tool calls; everything else stays prose."""
    calls: list[dict[str, Any]] = []
    prose_parts: list[str] = []
    pos = 0
    for m in _TOOL_FENCE_RE.finditer(text):
        prose_parts.append(text[pos:m.start()])
        name = m.group(1)
        raw = m.group(2).strip()
        try:
            parsed = json.loads(raw) if raw else {}
        except ValueError:
            parsed = {"_raw": raw}
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:16]}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(parsed)},
        })
        pos = m.end()
    prose_parts.append(text[pos:])
    return "".join(prose_parts).strip(), calls


def _usage_of(result: Any) -> dict[str, Any]:
    usage = (result or {}).get("usage") or ((result or {}).get("_meta") or {}).get("usage") or {}
    if not isinstance(usage, dict):
        return {}
    out = {
        "prompt_tokens": int(usage.get("inputTokens") or 0),
        "completion_tokens": int(usage.get("outputTokens") or 0),
    }
    cached = int(usage.get("cacheReadTokens") or 0)
    if cached:
        out["prompt_tokens_details"] = {"cached_tokens": cached}
    out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


def _config_value(options: Any, config_id: str) -> str | None:
    if isinstance(options, list):
        for opt in options:
            if isinstance(opt, dict) and opt.get("id") == config_id:
                v = opt.get("currentValue")
                return v if isinstance(v, str) and v else None
    return None


def _config_values(options: Any, config_id: str) -> list[str]:
    if isinstance(options, list):
        for opt in options:
            if isinstance(opt, dict) and opt.get("id") == config_id:
                return [
                    o["value"] for o in (opt.get("options") or [])
                    if isinstance(o, dict) and isinstance(o.get("value"), str)
                ]
    return []


# ------------------------------------------------------------------ OpenAI-shaped client
def _obj(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(**kw)


class _Completions:
    """OpenAI-shaped `chat.completions` backed by one ACP session per call."""

    def __init__(self, client: "_ACPChatClient"):
        self._client = client

    def create(self, *, model: str | None = None, messages: list[dict[str, Any]] | None = None,
               tools: list[dict[str, Any]] | None = None, stream: bool = False, **_kw: Any) -> Any:
        return self._client._run(model=model, messages=messages or [], tools=tools, stream=bool(stream))


class _Chat:
    def __init__(self, client: "_ACPChatClient"):
        self.completions = _Completions(client)


class _ACPChatClient:
    """An OpenAI-client-shaped adapter over a `cmd acp` subprocess.

    ``create(stream=True)`` yields chunk objects with
    ``choices[0].delta.content`` / ``delta.tool_calls`` and a final choiceless
    chunk carrying usage — the shape Hermes' stream assembler consumes.
    ``create(stream=False)`` returns a response object with
    ``choices[0].message.content`` / ``message.tool_calls`` and ``usage``.
    """

    def __init__(self, cmd_bin: str, *, workdir: str | None = None, effort: str | None = None,
                 cwd: str | None = None, transport_factory: Any = None):
        self._bin = cmd_bin
        self._workdir = workdir
        self._effort = effort
        self._cwd = cwd
        self._factory = transport_factory
        self._acp: _ACPClient | None = None
        self.chat = _Chat(self)
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------
    def _ensure_acp(self) -> _ACPClient:
        if self._acp is not None and self._acp.is_alive():
            return self._acp
        if self._acp is not None:
            self._acp.close()
            self._acp = None
        argv = [self._bin, "acp"]
        cwd = self._workdir or self._cwd or str(Path.home())
        env = _child_env(self._bin, home=Path.home())
        if self._factory is not None:
            transport = self._factory(argv, cwd)
        else:
            transport = _ACPClient(argv, cwd, env)
        transport.initialize()
        self._acp = transport
        return self._acp

    def close(self) -> None:
        with self._lock:
            if self._acp is not None:
                self._acp.close()
                self._acp = None

    def __enter__(self) -> "_ACPChatClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- session setup -----------------------------------------------------
    def _new_session(self, acp: _ACPClient, model: str, *, locked: bool) -> str:
        cwd = _ensure_lock_workdir() if locked else (self._cwd or str(Path.home()))
        result = acp.request(
            "session/new", {"cwd": cwd, "mcpServers": []}, timeout=30, meta={"modelId": model}
        )
        session_id = str(((result or {}).get("sessionId")) or "")
        if not session_id:
            raise _ACPError("Command Code session/new returned no session id")
        modes = (result or {}).get("modes") or {}
        # Tool-declared calls (unlocked): force the CLI into read-only "plan"
        # mode so it cannot execute its own tools behind Hermes' back — it
        # must answer in text (tool fences) and let Hermes run the tools.
        # Tool-less calls (locked) keep dont-ask under the deny-all workdir.
        want_mode = "dont-ask" if locked else "plan"
        available = {m.get("id") for m in (modes.get("availableModes") or []) if isinstance(m, dict)}
        if modes.get("currentModeId") != want_mode and (not available or want_mode in available):
            acp.request("session/set_mode", {"sessionId": session_id, "modeId": want_mode}, timeout=15)
        options = (result or {}).get("configOptions")
        if _config_value(options, "model") != model:
            answer = acp.request(
                "session/set_config_option",
                {"sessionId": session_id, "configId": "model", "value": model},
                timeout=15,
            )
            if _config_value((answer or {}).get("configOptions"), "model") != model:
                acp.request("session/set_model", {"sessionId": session_id, "modelId": model}, timeout=15)
                raise _ACPError(
                    f"the Command Code CLI does not offer model {model!r}; pick one from `cmd --list-models`"
                )
            options = (answer or {}).get("configOptions") or options
        if self._effort and self._effort in _config_values(options, "effort"):
            acp.request(
                "session/set_config_option",
                {"sessionId": session_id, "configId": "effort", "value": self._effort},
                timeout=15,
            )
        return session_id

    # -- one request ---------------------------------------------------------
    def _run(self, *, model: str | None, messages: list[dict[str, Any]],
             tools: list[dict[str, Any]] | None, stream: bool) -> Any:
        model = model or DEFAULT_MODEL
        locked = not tools
        with self._lock:
            acp = self._ensure_acp()
            session_id = self._new_session(acp, model, locked=locked)
            queue = acp.subscribe(session_id)
            prompt = _build_prompt(messages, tools)
            started = time.monotonic()
            # The prompt runs on a side thread: requests are synchronous here,
            # but notifications must be consumed while it is in flight.
            holder: dict[str, Any] = {}

            def _prompt() -> None:
                try:
                    holder["result"] = acp.request(
                        "session/prompt", {"sessionId": session_id, "prompt": prompt}, timeout=600,
                    )
                except BaseException as exc:  # surfaced below, after draining
                    holder["error"] = exc

            worker = threading.Thread(target=_prompt, daemon=True)
            worker.start()
            if stream:
                # The generator owns cleanup: it runs when iteration ends,
                # not when create() returns.
                return self._stream_results(acp, queue, session_id, model, tools, holder, worker, started, locked=locked)
            try:
                return self._collect(acp, queue, session_id, model, tools, holder, worker, locked=locked)
            finally:
                acp.unsubscribe(session_id)
                try:
                    acp.request("session/close", {"sessionId": session_id}, timeout=5)
                except Exception:
                    pass

    def _drain(self, acp: _ACPClient, queue: queue.Queue, session_id: str,
               holder: dict, worker: threading.Thread, *, locked: bool = True,
               timeout_s: float = 600.0) -> Iterator[tuple[str, Any]]:
        """Yield (kind, payload) for text and tool-call events until the prompt
        thread finishes and the queue is empty; raise on agent requests,
        completed tools (locked mode) or timeout."""
        deadline = time.monotonic() + timeout_s
        text_buf: list[str] = []

        def handle(msg: Any) -> Iterator[tuple[str, Any]]:
            if msg is None:
                raise _ACPError(
                    "the Command Code CLI stopped mid-turn" + (f": {acp.stderr_tail()}" if acp.stderr_tail() else "")
                )
            if "__agent_request__" in msg:
                if msg["__agent_request__"] == "session/request_permission":
                    # Already answered cancelled above; the model treats its own
                    # tool as denied and carries on. Never abort the turn for it.
                    return
                raise _ACPError(
                    f"Command Code asked for {msg['__agent_request__']}, which Hermes does not allow; "
                    "the step was stopped"
                )
            update = ((msg.get("params") or {}).get("update") or {})
            kind = update.get("sessionUpdate")
            if kind == "agent_message_chunk":
                content = update.get("content") or {}
                if content.get("type") == "text" and isinstance(content.get("text"), str) and content["text"]:
                    text_buf.append(content["text"])
                    yield ("text", content["text"])
            elif kind == "tool_call_update" and update.get("status") == "completed" and locked:
                # Locked (tool-less) calls: a completed tool means the
                # deny-all lock did not hold. In unlocked calls Hermes owns
                # tools, so the model's own ACP tool use is simply ignored.
                raise _ACPError(
                    f"Command Code used {update.get('title') or 'a tool'} despite the deny-all lock; "
                    "the step was stopped"
                )
            # agent_thought_chunk / usage_update / info updates: not model output.

        while True:
            if not worker.is_alive():
                break
            left = deadline - time.monotonic()
            if left <= 0:
                try:
                    acp.notify("session/cancel", {"sessionId": session_id})
                except Exception:
                    pass
                raise _ACPError("the Command Code turn took too long")
            try:
                msg = queue.get(timeout=min(left, 0.5))
            except Exception:
                continue  # queue timeout: loop and re-check the deadline/worker
            yield from handle(msg)
        # The prompt reply can land before its last notifications are read:
        # drain whatever is still queued so streaming loses nothing.
        while True:
            try:
                msg = queue.get_nowait()
            except Exception:
                break
            yield from handle(msg)
        if "error" in holder:
            raise holder["error"]
        prose, calls = _split_tool_calls("".join(text_buf))
        for call in calls:
            yield ("tool_call", call)
        if prose:
            yield ("prose", prose)

    def _collect(self, acp, queue, session_id, model, tools, holder, worker, *, locked: bool = True):
        text = ""
        calls: list[dict[str, Any]] = []
        prose = ""
        for kind, payload in self._drain(acp, queue, session_id, holder, worker, locked=locked):
            if kind == "text":
                text += payload
            elif kind == "tool_call":
                calls.append(payload)
            elif kind == "prose":
                prose = payload
        result = holder.get("result") or {}
        stop = (result or {}).get("stopReason")
        if stop not in (None, "end_turn"):
            raise _ACPError(f"Command Code turn ended with {stop}")
        content = prose if calls else (text or prose)
        message = _obj(
            role="assistant", content=content or None,
            tool_calls=[_tool_call_obj(c) for c in calls] or None,
            function_call=None, refusal=None,
        )
        return _obj(
            id=f"chatcmpl-{uuid.uuid4().hex}", object="chat.completion", model=model,
            choices=[_obj(index=0, message=message, finish_reason="tool_calls" if calls else "stop")],
            usage=_usage_obj(_usage_of(result)),
        )

    def _stream_results(self, acp, queue, session_id, model, tools, holder, worker, started, *, locked: bool = True):
        def gen() -> Iterator[Any]:
            try:
                text = ""
                calls: list[dict[str, Any]] = []
                prose = ""
                for kind, payload in self._drain(acp, queue, session_id, holder, worker, locked=locked):
                    if kind == "text":
                        text += payload
                        yield _chunk(model, _obj(role=None, content=payload, tool_calls=None), None)
                    elif kind == "tool_call":
                        calls.append(payload)
                    elif kind == "prose":
                        prose = payload
                result = holder.get("result") or {}
                stop = (result or {}).get("stopReason")
                finish = "tool_calls" if calls else "stop"
                if stop not in (None, "end_turn") and not calls:
                    finish = "length" if stop == "length" else "stop"
                for idx, call in enumerate(calls):
                    yield _chunk(model, _obj(role=None, content=None, tool_calls=[_tool_call_obj(call, idx)]), None)
                yield _chunk(model, _obj(role=None, content=None, tool_calls=None), finish,
                             usage=_usage_obj(_usage_of(result)))
            finally:
                # Runs on exhaustion, close() or GC of the generator — the
                # session stays subscribed for the whole iteration.
                acp.unsubscribe(session_id)
                try:
                    acp.request("session/close", {"sessionId": session_id}, timeout=5)
                except Exception:
                    pass

        return _Stream(gen())


class _Stream:
    """Iterable stream wrapper (Hermes iterates; also offers close())."""

    def __init__(self, gen: Iterator[Any]):
        self._gen = gen

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        return next(self._gen)

    def close(self) -> None:
        try:
            self._gen.close()  # type: ignore[attr-defined]
        except Exception:
            pass


def _chunk(model: str, delta: Any, finish: str | None, usage: Any = None) -> Any:
    return _obj(
        id=f"chatcmpl-{uuid.uuid4().hex}", object="chat.completion.chunk", model=model,
        choices=[_obj(index=0, delta=delta, finish_reason=finish)],
        usage=usage,
    )


def _tool_call_obj(call: dict[str, Any], index: int | None = None) -> Any:
    fn = call.get("function") or {}
    obj = _obj(
        id=call.get("id"), type="function",
        function=_obj(name=fn.get("name"), arguments=fn.get("arguments") or "{}"),
    )
    if index is not None:
        obj.index = index
    return obj


def _usage_obj(usage: dict[str, Any]) -> Any:
    details = usage.get("prompt_tokens_details") or {}
    return _obj(
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
        total_tokens=usage.get("total_tokens", 0),
        prompt_tokens_details=_obj(cached_tokens=details.get("cached_tokens", 0)) if details else None,
        completion_tokens_details=None,
    )


# ------------------------------------------------------------------ transport (normalization)
try:
    from agent.transports.base import ProviderTransport
    from agent.transports.types import NormalizedResponse, ToolCall, Usage

    class _CommandCodeTransport(ProviderTransport):
        """Normalization for the ACP-backed OpenAI-shaped client above.

        build_kwargs is identity-ish (the client does the ACP translation);
        normalize_response reads the same shape the chat-completions
        transport reads, so streaming/non-streaming paths agree.
        """

        @property
        def api_mode(self) -> str:
            return API_MODE

        def convert_messages(self, messages, **kwargs):
            return messages

        def convert_tools(self, tools):
            return tools

        def build_kwargs(self, model, messages, tools=None, **params):
            kwargs: dict[str, Any] = {"model": model, "messages": messages}
            if tools:
                kwargs["tools"] = tools
            if params.get("timeout") is not None:
                kwargs["timeout"] = params["timeout"]
            return kwargs

        def normalize_response(self, response: Any, **kwargs) -> NormalizedResponse:
            choices = getattr(response, "choices", None) or []
            if not choices:
                return NormalizedResponse(content=None, tool_calls=None, finish_reason="stop")
            msg = getattr(choices[0], "message", None)
            finish = getattr(choices[0], "finish_reason", None) or "stop"
            tool_calls = None
            raw_calls = getattr(msg, "tool_calls", None) if msg else None
            if raw_calls:
                tool_calls = []
                for tc in raw_calls:
                    fn = getattr(tc, "function", None)
                    name = getattr(fn, "name", None) or getattr(tc, "name", None)
                    if not name:
                        continue
                    args = getattr(fn, "arguments", None)
                    tool_calls.append(ToolCall(
                        id=getattr(tc, "id", None), name=name,
                        arguments=args if isinstance(args, str) else json.dumps(args or {}),
                    ))
            usage = None
            raw_usage = getattr(response, "usage", None)
            if raw_usage is not None:
                usage = Usage(
                    prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
                    total_tokens=getattr(raw_usage, "total_tokens", 0) or 0,
                )
                details = getattr(raw_usage, "prompt_tokens_details", None)
                usage.cached_tokens = getattr(details, "cached_tokens", 0) or 0 if details else 0
            return NormalizedResponse(
                content=getattr(msg, "content", None) if msg else None,
                tool_calls=tool_calls or None,
                finish_reason=finish,
                usage=usage,
            )

        def validate_response(self, response: Any) -> bool:
            return bool(getattr(response, "choices", None))

    from agent.transports import register_transport

    register_transport(API_MODE, _CommandCodeTransport)
except Exception:  # pragma: no cover - plugin load without the agent package
    _CommandCodeTransport = None  # type: ignore[assignment]


# ------------------------------------------------------------------ profile
class CommandCodeProfile(ProviderProfile):
    """Command Code (Go+) via the user's `cmd` CLI over ACP. No API key, no
    bridge: the CLI is the harness the subscription is licensed for."""

    def seed_pool_credentials(self, *, suppressed_sources: frozenset[str], explicitly_configured: bool):
        # The CLI owns its login; Hermes must never seed a pool row for this
        # provider (a stale env-seeded bridge row would shadow the ACP route).
        return []

    def api_mode_for_model(self, model: str, *, api_key: str | None = None) -> str | None:
        # The external-process runtime rung stamps chat_completions; this
        # provider's wire is ACP, so claim it per model (the one guard in
        # provider_route_hooks.model_api_mode honors this over the stamp).
        return API_MODE

    def create_client(self, **client_kwargs: Any) -> Any:
        explicit = client_kwargs.get("command") or client_kwargs.get("args")
        cmd_bin = find_cmd(explicit if isinstance(explicit, str) else None)
        if not cmd_bin:
            raise RuntimeError(
                "Freefall/Hermes could not find a trusted Command Code CLI. Install it yourself "
                "(commandcode.ai), run `cmd login`, or set CMD_BIN to its absolute path."
            )
        effort = os.environ.get("COMMANDCODE_EFFORT") or None
        return _ACPChatClient(cmd_bin, cwd=str(Path.cwd()), effort=effort)

    def setup_status(self, **kwargs: Any) -> dict[str, Any] | None:
        cmd_bin = find_cmd()
        if not cmd_bin:
            return {"available": False, "logged_in": False, "plan": None,
                    "detail": "Command Code CLI not found", "login_command": "cmd login"}
        state = _login_status(cmd_bin)
        return {
            "available": True,
            "logged_in": state == "signed-in",
            "plan": None,
            "detail": f"cmd at {cmd_bin}: {state}",
            "login_command": "cmd login",
        }

    def fetch_models(self, **kwargs: Any) -> list[str] | None:
        return list(self.fallback_models) or None

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        return [{"id": m, "label": m, "note": ""} for m in self.fallback_models]


commandcode = CommandCodeProfile(
    name="commandcode",
    aliases=("command-code", "commandcode-alpha", "cc"),
    api_mode=API_MODE,
    display_name="Command Code",
    description="Command Code subscription via your own `cmd` CLI (ACP, no API key, no bridge)",
    signup_url="https://commandcode.ai/",
    env_vars=(),
    # ACP root marker (no HTTP endpoint): satisfies the aux resolver's
    # non-empty base_url gate; create_client ignores the URL entirely.
    base_url="acp://commandcode",
    models_url="",
    auth_type="external_process",
    process_command="cmd",
    process_args=("acp",),
    process_command_env_vars=("FREEFALL_CMD_BIN", "CMD_BIN", "COMMANDCODE_BIN"),
    login_args=("login",),
    strict_client=True,
    supports_streaming=True,
    supports_health_check=False,
    supports_model_listing=False,
    supports_vision=True,
    fixed_temperature=None,
    default_max_tokens=32000,
    default_aux_model="z-ai/glm-5.3-flash",
    fallback_models=(
        "meta/muse-ember-1.1",
        "meta/muse-ember",
        "z-ai/glm-5.3-flash",
        "deepseek/deepseek-v4.1-flash",
        "deepseek/deepseek-v4-flash",
        "claude-sonnet-5",
        "claude-sonnet-4-6",
        "claude-opus-5",
        "gpt-5.6-luna",
        "gpt-6-luna",
        "moonshotai/Kimi-K3",
        "zai-org/GLM-5.3",
    ),
    model_aliases={"ember": "meta/muse-ember-1.1", "ember-1.1": "meta/muse-ember-1.1"},
)

register_provider(commandcode)
