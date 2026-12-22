#!/usr/bin/env python3
"""Stand-in for Claude Code in tests. Standard library only.

FAKE_CLAUDE_MODE     ok (default), logged_out, session_limit, rate_limit, transient, credit, bad_output,
                     no_structured, hang: what `-p` does
FAKE_CLAUDE_AUTH     the `authMethod` that `auth status` reports: claude.ai (default), oauth_token, api_key,
                     api_key_helper, third_party, or none (logged out)
FAKE_CLAUDE_LOG      file that gets one JSON line per run
FAKE_CLAUDE_PIDFILE  where `hang` writes the pid of the grandchild it starts
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from fake_codex import build_reply, input_of

BILLED = ("JELLYFIN_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK",
          "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY")
FLAGS = ("-p", "--safe-mode", "--strict-mcp-config", "--no-session-persistence")
OPTIONS = ("--output-format", "--json-schema", "--tools", "--model", "--effort")
NO_USAGE = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "output_tokens": 0}
FAILURES = {  # mode: (status, text)
    "session_limit": (429, "You've hit your session limit \u00b7 resets 3:45pm (Europe/Madrid)"),
    "rate_limit": (429, "API Error: Request rejected (429)"),
    "transient": (529, "API Error: 529 Overloaded"),
    "credit": (400, "Credit balance is too low"),
}


def _log(**record) -> None:
    if path := os.environ.get("FAKE_CLAUDE_LOG"):
        billed = [name for name in BILLED if name in os.environ]
        record.update(argv=sys.argv[1:], billed_env=billed, config_dir=os.environ.get("CLAUDE_CONFIG_DIR"),
                      cwd=os.getcwd(), cwd_files=os.listdir("."))
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def _result(**fields) -> None:
    print(json.dumps({"type": "result", "subtype": "success", "is_error": False, **fields}))


def _auth_status() -> int:
    method = os.environ.get("FAKE_CLAUDE_AUTH") or "claude.ai"
    _log(command="status")
    print(json.dumps({"loggedIn": method != "none", "authMethod": method, "apiProvider": "firstParty"},
                     indent=2))
    return 1 if method == "none" else 0


def _parse(args: list[str]) -> dict | None:
    options: dict = {}
    index = 0
    while index < len(args):
        if args[index] in FLAGS:
            options[args[index]] = True
            index += 1
        elif args[index] in OPTIONS and index + 1 < len(args):
            options[args[index]] = args[index + 1]
            index += 2
        else:
            print(f"error: unexpected or missing argument near {args[index:]}", file=sys.stderr)
            return None
    return options


def _ask(args: list[str]) -> int:
    options = _parse(args)
    if options is None:
        return 2
    prompt = sys.stdin.buffer.read().decode("utf-8")
    mode = os.environ.get("FAKE_CLAUDE_MODE") or "ok"
    _log(command="ask", prompt=prompt)
    json.loads(options["--json-schema"])
    if mode == "logged_out":  # as the real CLI 2.1.355 reports it
        _result(is_error=True, api_error="no_credential", api_error_status=None,
                result="Not logged in \u00b7 Please run /login", usage=NO_USAGE)
        return 1
    if mode == "hang":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        if pidfile := os.environ.get("FAKE_CLAUDE_PIDFILE"):
            with open(pidfile, "w") as handle:
                handle.write(str(child.pid))
        time.sleep(60)
    if mode in FAILURES:
        status, text = FAILURES[mode]
        _result(is_error=True, api_error_status=status, result=text, usage=NO_USAGE)
        return 1
    if mode == "bad_output":
        print("not json {")
        return 0
    usage = {"input_tokens": 3, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 20,
             "output_tokens": 7}
    if mode == "no_structured":
        _result(result="Here are your glosses.", usage=usage)
        return 0
    data = build_reply(input_of(prompt))
    _result(result=json.dumps(data), structured_output=data, usage=usage)
    return 0


def main(argv: list[str]) -> int:
    if argv == ["--version"]:
        print("2.1.355 (Claude Code)")
        return 0
    if argv == ["auth", "status"]:
        return _auth_status()
    if argv[:1] == ["-p"]:
        return _ask(argv)
    _log(command="unexpected")  # such as `auth login`: the app must never run it
    print(f"error: unrecognized arguments {argv}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
