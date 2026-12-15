"""Reference generations for E3: the same graded prompts sent to the model vendor's API, greedy, with the
same output budget as the laptops, so that analysis/score.py --ref can pair the two answer by answer.

  export DEEPSEEK_API_KEY=...          # read from the environment only, never written anywhere
  python experiments/api_reference.py experiments/data/eval_mix.jsonl --out experiments/results/e3_ref/ref.jsonl

OpenAI-compatible /chat/completions over urllib (no SDK). REF_BASE_URL (default https://api.deepseek.com)
and REF_MODEL (default deepseek-chat, the non-thinking endpoint) select the server; REF_API_KEY is used
when DEEPSEEK_API_KEY is unset. The served model is whatever the vendor maps the name to on the day: its
reported name is stored per row, and the paper must say which version the reference was.

Output, one row per (prompt, sample), appended as answers arrive; a rerun skips rows already present:
  {"id", "sample", "text", "n_tokens", "finished", "model", "prompt_file"}
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fp:
        return [json.loads(x) for x in fp if x.strip()]


def done_keys(out: Path) -> set[tuple[str, str]]:
    if not out.exists():
        return set()
    keys = set()
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("text") is not None:
            keys.add((r["id"], str(r["sample"])))
    return keys


def chat(base: str, key: str, body: dict, timeout: float, retries: int) -> dict:
    req = urllib.request.Request(f"{base.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    delay = 2.0
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code not in (408, 409, 429, 500, 502, 503, 504) or attempt == retries:
                raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
            if attempt == retries:
                raise
        time.sleep(delay * (1 + random.random()))
        delay = min(delay * 2, 120.0)
    raise RuntimeError("unreachable")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=int(os.environ.get("QUALITY_STEPS", "768")) + 1,
                    help="output budget: the laptops' first token + QUALITY_STEPS decode steps")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts only (0 = all)")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("REF_API_KEY")
    base = os.environ.get("REF_BASE_URL", "https://api.deepseek.com")
    model = os.environ.get("REF_MODEL", "deepseek-chat")
    recs = load(args.prompts)
    if args.limit:
        recs = recs[: args.limit]
    try:
        prompt_file = str(args.prompts.resolve().relative_to(REPO))
    except ValueError:
        prompt_file = str(args.prompts.resolve())
    have = done_keys(args.out)
    todo = [(r, s) for r in recs for s in range(args.samples) if (r["id"], str(s)) not in have]
    print(f"{len(recs)} prompts x {args.samples} samples: {len(have)} done, {len(todo)} to request "
          f"({model} at {base}, max_tokens {args.max_tokens}, T={args.temperature})", flush=True)
    if args.dry_run or not todo:
        return
    if not key:
        sys.exit("set DEEPSEEK_API_KEY (or REF_API_KEY) in the environment")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    fp = args.out.open("a", encoding="utf-8")
    t0, n_ok, n_bad = time.time(), 0, 0

    def one(rec: dict, sample: int) -> dict:
        msgs = rec.get("messages") or [{"role": "user", "content": rec["prompt"]}]
        body = {"model": model, "messages": msgs, "max_tokens": args.max_tokens, "temperature": args.temperature,
                "stream": False}
        if args.samples > 1 and args.temperature > 0:
            body["seed"] = sample
        js = chat(base, key, body, args.timeout, args.retries)
        ch = js["choices"][0]
        return {"id": rec["id"], "sample": str(sample), "text": ch["message"].get("content") or "",
                "n_tokens": int(js.get("usage", {}).get("completion_tokens", 0)),
                "finished": ch.get("finish_reason") == "stop", "model": js.get("model", model),
                "prompt_file": prompt_file}

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = {ex.submit(one, r, s): (r["id"], s) for r, s in todo}
        for f in as_completed(futs):
            try:
                row = f.result()
            except Exception as e:  # noqa: BLE001 - one failed prompt must not stop the rest
                n_bad += 1
                print(f"  failed {futs[f]}: {e}", file=sys.stderr, flush=True)
                continue
            with lock:
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                fp.flush()
            n_ok += 1
            if n_ok % 100 == 0:
                print(f"  {n_ok}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    fp.close()
    print(f"done: {n_ok} written, {n_bad} failed (rerun to retry them) -> {args.out}")
    if n_bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
