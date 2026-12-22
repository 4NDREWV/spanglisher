#!/usr/bin/env python3
"""Stand-in for the Codex CLI in tests. Standard library only.

FAKE_CODEX_MODE     ok (default), bad_json, bad_schema, missing_cue, rate_limit, transient,
                    not_logged_in, api_key, hang, hang_rest (answers only the window with cue 1),
                    unsupported_model (refuses any -m), logout_fails
FAKE_CODEX_LOG      file that gets one JSON line per run
FAKE_CODEX_DELAY    seconds `exec` waits before it answers
FAKE_CODEX_PIDFILE  where `hang` and `login` write the pid of the grandchild they start
FAKE_CODEX_AUTH     "file": `login status` reports what `login` and `logout` keep in $CODEX_HOME/auth.json
FAKE_CODEX_LOGIN    what `login --device-auth` does: approve (default: shows a code, then waits for the
                    file $CODEX_HOME/approve, which stands for the user approving), api_key (the same, but
                    it then is an API key login), fail, garbage (shows no code), wrong_host
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path

VERBS = ("walk", "open", "call", "help", "start", "jump")
NOUNS = ("door", "cat", "tree", "book", "road", "stone")
OTHERS = ("old", "new", "quick", "small", "warm", "loud")
FLAGS = {"--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--json"}
OPTIONS = {"--sandbox", "--color", "--output-schema", "-o", "-C", "-m", "-c"}
RATE_LIMIT = "You\u2019ve hit your usage limit. Upgrade to Pro or try again at 3:45 PM."
# What the real CLI prints, colours and all.
DEVICE_PROMPT = """
Welcome to Codex [v\x1b[90m0.179.0\x1b[0m]
\x1b[90mOpenAI's command-line coding agent\x1b[0m

Follow these steps to sign in with ChatGPT using device code authorization:

1. Open this link in your browser and sign in to your account
   \x1b[94m{url}\x1b[0m

2. Enter this one-time code \x1b[90m(expires in 15 minutes)\x1b[0m
   \x1b[94mGH71-TWJVP\x1b[0m

\x1b[90mDevice codes are a common phishing target. Never share this code.\x1b[0m
"""


def input_of(prompt: str) -> dict:
    """The pipeline's input JSON: the last line of the prompt."""
    return json.loads(prompt.rstrip("\n").split("\n")[-1])


def gloss_for(unit: dict) -> str:
    """A made-up but stable gloss whose English form follows the Spanish morphology."""
    pick = zlib.crc32(unit["lemma"].encode("utf-8"))
    form = unit.get("form") or {}
    if unit.get("kind") == "phrase" or unit.get("pos") in ("VERB", "AUX"):
        verb = VERBS[pick % len(VERBS)]
        if form.get("verb_form") == "Ger":
            return f"{verb}ing"
        if form.get("verb_form") == "Part" or form.get("tense") == "Past":
            return f"{verb}ed"
        if form.get("tense") == "Fut":
            return f"will {verb}"
        if form.get("mood") == "Cnd":
            return f"would {verb}"
        if form.get("tense") == "Imp":
            return f"was {verb}ing"
        return f"{verb}s" if (form.get("person"), form.get("number")) == (3, "Sing") else verb
    if unit.get("pos") == "NOUN":
        return NOUNS[pick % len(NOUNS)] + ("s" if form.get("number") == "Plur" else "")
    return OTHERS[pick % len(OTHERS)]


def build_reply(payload: dict) -> dict:
    glosses = {unit["id"]: gloss_for(unit) for unit in payload["units"]}
    cues = []
    for cue in payload["cues"]:
        words = [glosses[unit["id"]] for unit in payload["units"] if unit["cue_id"] == cue["id"]]
        cues.append({"id": cue["id"], "en": "EN: " + (" ".join(words) or f"line {cue['id']}")})
    units = [
        {"id": unit["id"], "gloss": glosses[unit["id"]], "dictionary_form": unit["dictionary_form"],
         "uncommon_sense": False, "en_text": glosses[unit["id"]]}
        for unit in payload["units"]
    ]
    return {"cues": cues, "units": units, "phrases": []}


def _log(**record) -> None:
    if path := os.environ.get("FAKE_CODEX_LOG"):
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def _emit(**event) -> None:
    print(json.dumps(event), flush=True)


def _auth_file() -> Path:
    return Path(os.environ["CODEX_HOME"]) / "auth.json"


def _start_grandchild() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    if pidfile := os.environ.get("FAKE_CODEX_PIDFILE"):
        with open(pidfile, "w") as handle:
            handle.write(str(child.pid))


def _status(mode: str) -> int:
    _log(command="status", billed_env=_billed_env())
    kept = None
    if os.environ.get("FAKE_CODEX_AUTH") == "file":
        kept = _auth_file().read_text() if _auth_file().is_file() else "none"
    if mode == "not_logged_in" or kept == "none":
        print("Not logged in", file=sys.stderr)
        return 1
    api_key = "api_key" in (mode, kept)
    print("API key configured - sk-proj-***00000" if api_key else "Logged in using ChatGPT", file=sys.stderr)
    return 0


def _login() -> int:
    what = os.environ.get("FAKE_CODEX_LOGIN") or "approve"
    home = os.environ["CODEX_HOME"]
    _log(command="login", pid=os.getpid(), billed_env=_billed_env(), codex_home=home,
         stdin=os.readlink("/proc/self/fd/0"), cwd_files=os.listdir("."))
    if os.environ.get("FAKE_CODEX_PIDFILE"):
        _start_grandchild()
    if what == "garbage":
        print("\x1b[31msomething else altogether\x1b[0m", flush=True)
        time.sleep(60)
    host = "evil.example" if what == "wrong_host" else "auth.openai.com"
    print(DEVICE_PROMPT.format(url=f"https://{host}/codex/device"), flush=True)
    if what == "fail":
        print("Error logging in with device code: access denied", file=sys.stderr)
        return 1
    deadline = time.monotonic() + 60
    while not (Path(home) / "approve").exists():
        if time.monotonic() > deadline:
            return 1
        time.sleep(0.02)
    _auth_file().write_text("api_key" if what == "api_key" else "chatgpt")
    print("Successfully logged in", file=sys.stderr)
    return 0


def _logout(mode: str) -> int:
    _log(command="logout")
    if mode == "logout_fails":
        return 1
    _auth_file().unlink(missing_ok=True)
    print("Successfully logged out", file=sys.stderr)
    return 0


def _billed_env() -> list[str]:
    return [name for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "JELLYFIN_API_KEY") if name in os.environ]


def _parse(args: list[str]) -> dict | None:
    options: dict = {}
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in FLAGS:
            options[arg] = True
            index += 1
        elif arg in OPTIONS and index + 1 < len(args):
            options[arg] = args[index + 1]
            index += 2
        elif arg == "-" and index == len(args) - 1:
            return options
        else:
            break
    print(f"error: unexpected or missing argument near {args[index:]}", file=sys.stderr)
    return None


def _exec(args: list[str], mode: str) -> int:
    options = _parse(args)
    if options is None:
        return 2
    started = time.time()
    prompt = sys.stdin.buffer.read().decode("utf-8")
    cwd = os.getcwd()
    cwd_files = os.listdir(cwd)
    time.sleep(float(os.environ.get("FAKE_CODEX_DELAY") or 0))
    _log(command="exec", argv=args, cwd=cwd, cwd_files=cwd_files, billed_env=_billed_env(),
         codex_home=os.environ.get("CODEX_HOME"), prompt=prompt, start=started, end=time.time(), pid=os.getpid())
    with open(options["--output-schema"], encoding="utf-8") as handle:
        json.load(handle)
    open(options["-o"], "w").close()  # the real CLI leaves it empty when a run fails

    if mode == "not_logged_in":
        print("Error: Not logged in. Run `codex login` or set CODEX_API_KEY.", file=sys.stderr)
        return 1
    if mode == "hang" or (mode == "hang_rest" and input_of(prompt)["cues"][0]["id"] > 1):
        _start_grandchild()
        time.sleep(60)

    _emit(type="thread.started", thread_id="fake")
    _emit(type="turn.started")
    failures = {"rate_limit": RATE_LIMIT, "transient": "stream disconnected before completion"}
    if mode == "unsupported_model" and "-m" in options:
        model = options["-m"]
        failures[mode] = f"The '{model}' model is not supported when using Codex with a ChatGPT account."
    if message := failures.get(mode):
        _emit(type="error", message=message)
        _emit(type="turn.failed", error={"message": message})
        return 1

    if mode == "bad_json":
        reply = "not json {"
    elif mode == "bad_schema":
        reply = json.dumps({"answer": "something else"})
    else:
        data = build_reply(input_of(prompt))
        if mode == "missing_cue":
            data["cues"] = data["cues"][:-1]
        reply = json.dumps(data, ensure_ascii=False)
    with open(options["-o"], "w", encoding="utf-8") as handle:
        handle.write(reply)
    _emit(type="item.completed", item={"id": "item_0", "type": "agent_message", "text": reply})
    _emit(type="something.new", detail="unknown events are ignored")
    _emit(type="turn.completed", usage={"input_tokens": len(prompt) // 4, "cached_input_tokens": 0,
                                        "output_tokens": len(reply) // 4})
    return 0


def main(argv: list[str]) -> int:
    mode = os.environ.get("FAKE_CODEX_MODE") or "ok"
    if argv == ["login", "status"]:
        return _status(mode)
    if argv == ["login", "--device-auth"]:
        return _login()
    if argv == ["logout"]:
        return _logout(mode)
    if argv[:1] == ["exec"]:
        return _exec(argv[1:], mode)
    print(f"error: unrecognized subcommand {argv}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
