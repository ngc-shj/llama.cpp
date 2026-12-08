#!/usr/bin/env python3
# requests against a running llama-server for the tuning checks; prints one line per check
#
#   client.py golden   [--prompts FILE] [--n 512]          md5 of the greedy token ids of each prompt (cache off)
#   client.py long     [--chars 440000] [--resend 3]       a long prompt cold, then re-sent: md5 of the text, cached tokens
#   client.py prefill  [--chars 8400,33500,188500,500000]  prompt tok/s per length (cache off, first request a warm-up)
#   client.py ttft     [--chars 8400,33500] [--n 5]        time to the first streamed token, min/median/max
#   client.py gen      [--prompts FILE] [--n 512]          tok/s and accepted/drafted tokens, two runs each
#
# --port (default $PORT or 8191); --corpus (default $CORPUS) is the text the long prompts are cut from; the lengths
# default to $LONG_CHARS, $PREFILL_CHARS and $TTFT_CHARS when set.
# Prompts file: JSON object name -> text. The defaults are three short prompts.
import argparse, hashlib, http.client, json, os, statistics, sys, time

DEFAULT_PROMPTS = {
    "hash":  "Explain how a hash table handles collisions.",
    "prime": "Write a Python function that returns the first n prime numbers, with a short explanation.",
    "press": "Summarize the history of the printing press in a few paragraphs.",
}


def post(port, path, body, timeout=1800):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    if r.status != 200:
        sys.exit("%s %s: HTTP %d %s" % (path, body.get("messages", [{}])[0].get("content", "")[:40], r.status, data[:200]))
    return json.loads(data)


def chat(text):
    return [{"role": "user", "content": text}]


def corpus_prompt(args, chars, offset=0):
    text = open(args.corpus).read()
    return text[offset:offset + chars] + "\n\nSummarize the text above."


def prompts(args):
    return json.load(open(args.prompts)) if args.prompts else DEFAULT_PROMPTS


def cmd_golden(args):
    out = []
    for name, p in prompts(args).items():
        t = post(args.port, "/apply-template", {"messages": chat(p)})["prompt"]
        r = post(args.port, "/completion", {"prompt": t, "n_predict": args.n, "temperature": 0, "return_tokens": True,
                                            "cache_prompt": False})
        out.append("%s %s" % (name, hashlib.md5(json.dumps(r["tokens"]).encode()).hexdigest()[:12]))
    print("golden " + " | ".join(out))


def cmd_long(args):
    # the same prompt again and again: the slot keeps it, so the re-sends reuse part of the cache
    body = {"max_tokens": 256, "temperature": 0, "messages": chat(corpus_prompt(args, args.chars))}
    out = []
    for i in range(1 + args.resend):
        d = post(args.port, "/v1/chat/completions", body)
        m = d["choices"][0]["message"]
        text = (m.get("reasoning_content") or "") + (m.get("content") or "")
        tag = "cold" if i == 0 else "r%d" % d["timings"].get("cache_n", 0)
        out.append("%s %s" % (hashlib.md5(text.encode()).hexdigest()[:8], tag))
    print("long " + " ".join(out))


def cmd_prefill(args):
    out = []
    for chars in [int(c) for c in args.chars.split(",")]:
        body = {"max_tokens": 1, "temperature": 0, "cache_prompt": False, "messages": chat(corpus_prompt(args, chars))}
        post(args.port, "/v1/chat/completions", body)
        t = post(args.port, "/v1/chat/completions", body)["timings"]
        out.append("%d tok %.0f" % (t["prompt_n"], t["prompt_per_second"]))
    print("prefill " + ", ".join(out))


def first_token_ms(args, chars, offset):
    body = json.dumps({"max_tokens": 16, "temperature": 0, "cache_prompt": False, "stream": True,
                       "messages": chat(corpus_prompt(args, chars, offset))})
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=600)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    first = None
    for line in c.getresponse():
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        ch = json.loads(line[6:]).get("choices") or []
        delta = ch[0].get("delta", {}) if ch else {}
        if first is None and (delta.get("content") or delta.get("reasoning_content")):
            first = time.perf_counter() - t0
    return first * 1000


def cmd_ttft(args):
    out = []
    for chars in [int(c) for c in args.chars.split(",")]:
        first_token_ms(args, chars, 0)
        v = sorted(first_token_ms(args, chars, 1000 * (i + 1)) for i in range(args.n))
        out.append("%d chars %.1f/%.1f/%.1f ms" % (chars, v[0], statistics.median(v), v[-1]))
    print("ttft " + ", ".join(out))


def cmd_gen(args):
    out = []
    for name, p in prompts(args).items():
        for _ in range(2):
            t = post(args.port, "/v1/chat/completions", {"max_tokens": args.n, "temperature": 0, "cache_prompt": False,
                                                         "messages": chat(p)})["timings"]
            step = ""
            if t.get("draft_n"):
                step = ", %s/%s accepted" % (t.get("draft_n_accepted"), t.get("draft_n"))
            out.append("%s %.1f%s" % (name, t["predicted_per_second"], step))
    print("gen " + ", ".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["golden", "long", "prefill", "ttft", "gen"])
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8191)))
    ap.add_argument("--corpus", default=os.environ.get("CORPUS", os.path.expanduser("~/work/wikitext-2-raw/wiki.train.raw")))
    ap.add_argument("--prompts")
    ap.add_argument("--n", type=int)
    ap.add_argument("--chars")
    ap.add_argument("--resend", type=int, default=3)
    args = ap.parse_args()
    if args.cmd in ("golden", "gen"):
        args.n = args.n or 512
    if args.cmd == "ttft":
        args.n = args.n or 5
        args.chars = args.chars or os.environ.get("TTFT_CHARS", "8400,33500")
    if args.cmd == "prefill":
        args.chars = args.chars or os.environ.get("PREFILL_CHARS", "8400,33500,188500,500000")
    if args.cmd == "long":
        args.chars = int(args.chars or os.environ.get("LONG_CHARS", 440000))
    globals()["cmd_" + args.cmd](args)


if __name__ == "__main__":
    main()
