import argparse, asyncio, aiohttp, base64, json, random, struct, time, urllib.request, zlib

BASE = "http://127.0.0.1:30069"
URL = f"{BASE}/v1/chat/completions"
MODEL = "muse-glimmer-1.5-30b-nvfp4"

REF_PROMPTS = [
    ("primes", "Count how many prime numbers are strictly less than 100. Think briefly and give the final integer."),
    ("math_alg", "Solve for all real x: x^3 - 6x^2 + 11x - 6 = 0. Show each root."),
    ("code_fib", "Write a Python function matrix_fib(n) using fast doubling in O(log n) time. Code only."),
    ("logic", "Four people (Alice, Bob, Charlie, Dana) finish a race. Alice beats Dana. Charlie beats Bob. Bob beats Alice. List 1st to 4th."),
    ("sql", "Write a PostgreSQL query to find the top 3 customers by total spend in 2026 from orders(id, customer_id, amount, created_at)."),
    ("physics", "A stone is dropped from rest from a 45m cliff with g=10 m/s^2. How long does it take to hit the ground and at what speed?"),
]

def make_png_b64(w=64, h=64, rgb=(220, 30, 30)):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()

def get_spec_metrics():
    try:
        txt = urllib.request.urlopen(f"{BASE}/metrics", timeout=5).read().decode()
        out = {}
        for line in txt.splitlines():
            if line.startswith("#"):
                continue
            for k in ("sglang:spec_accept_length", "sglang:spec_accept_rate", "sglang:gen_throughput", "sglang:token_usage"):
                if line.startswith(k):
                    parts = line.split()
                    out[k] = float(parts[-1])
        return out
    except Exception:
        return {}

async def post_chat(session, payload, stream=False):
    payload = dict(payload)
    payload["stream"] = stream
    if stream:
        payload["stream_options"] = {"include_usage": True}
    t0 = time.perf_counter()
    ttft = None
    content_parts = []
    reasoning_parts = []
    tool_calls = []
    usage = {}
    logprobs = []
    async with session.post(URL, json=payload, timeout=aiohttp.ClientTimeout(total=600)) as r:
        if r.status != 200:
            body = await r.text()
            return {"ok": False, "status": r.status, "err": body[:300], "wall": time.perf_counter() - t0}
        if not stream:
            data = await r.json()
            wall = time.perf_counter() - t0
            ch = data["choices"][0]
            msg = ch["message"]
            lps = []
            if ch.get("logprobs") and ch["logprobs"].get("content"):
                for item in ch["logprobs"]["content"]:
                    lps.append((item["token"], item["logprob"]))
            return {
                "ok": True,
                "wall": wall,
                "ttft": wall,
                "usage": data.get("usage", {}),
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "logprobs": lps,
            }
        async for raw_line in r.content:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content") or delta.get("reasoning")
                if (c or rc) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content_parts.append(c)
                if rc:
                    reasoning_parts.append(rc)
        wall = time.perf_counter() - t0
        return {
            "ok": True,
            "wall": wall,
            "ttft": ttft or wall,
            "usage": usage,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": tool_calls,
            "logprobs": logprobs,
        }

async def run_ref(session, save_ref, compare_ref):
    print("\n=== Reference Greedy Accuracy Check ===", flush=True)
    results = {}
    for name, prompt in REF_PROMPTS:
        r = await post_chat(session, {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128,
            "temperature": 0.0,
            "logprobs": True,
            "reasoning_effort": "low",
        }, stream=False)
        if not r["ok"]:
            print(f"  [{name}] FAIL: {r}", flush=True)
            continue
        results[name] = {
            "content": r["content"],
            "reasoning": r["reasoning"],
            "tokens": [t for t, _ in r["logprobs"]],
            "lps": [lp for _, lp in r["logprobs"]],
        }
        print(f"  [{name:10s}] tok={r['usage'].get('completion_tokens')} wall={r['wall']:.2f}s content={r['content'][:60]!r}", flush=True)
    if save_ref:
        with open(save_ref, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved reference -> {save_ref}", flush=True)
    if compare_ref:
        ref = json.load(open(compare_ref))
        agree = 0
        total = 0
        diffs = []
        for name, cur in results.items():
            if name not in ref:
                continue
            rt, ct = ref[name]["tokens"], cur["tokens"]
            rl, cl = ref[name]["lps"], cur["lps"]
            n = min(len(rt), len(ct))
            prefix = 0
            for i in range(n):
                if rt[i] == ct[i]:
                    prefix += 1
                    diffs.append(abs(rl[i] - cl[i]))
                else:
                    break
            agree += prefix
            total += n
        mean_d = sum(diffs) / max(1, len(diffs))
        max_d = max(diffs) if diffs else 0.0
        print(f"  VS REFERENCE: prefix_agree={agree}/{total} ({100*agree/max(1,total):.2f}%), mean_abs_lp_diff={mean_d:.5f}, max_abs_lp_diff={max_d:.5f}", flush=True)

async def run_caps(session):
    print("\n=== Capabilities (Reasoning / Tools / Vision) ===", flush=True)
    for eff in ["low", "medium", "high", "xhigh"]:
        r = await post_chat(session, {
            "model": MODEL,
            "messages": [{"role": "user", "content": "What is 37 * 43? Reply concisely."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "reasoning_effort": eff,
        }, stream=True)
        ct = r["usage"].get("completion_tokens", 0)
        dec_t = max(0.001, r["wall"] - r["ttft"])
        tps = max(0, ct - 1) / dec_t if ct > 1 else ct / max(0.001, r["wall"])
        print(f"  effort={eff:6s} ok={r['ok']} r_len={len(r['reasoning'])} c_len={len(r['content'])} tok={ct} dec={tps:.1f} tok/s ans={r['content'].strip()[:40]!r}", flush=True)
    r_tool = await post_chat(session, {
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Use the get_weather tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }, stream=False)
    print(f"  tool_calling ({r_tool['wall']:.2f}s): ok={bool(r_tool['tool_calls'])} calls={r_tool['tool_calls']}", flush=True)
    png_b64 = make_png_b64(64, 64, (220, 30, 30))
    r_vis = await post_chat(session, {
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
            {"type": "text", "text": "What single dominant color is this image? Reply in one word."},
        ]}],
        "max_tokens": 64,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }, stream=False)
    print(f"  vision ({r_vis['wall']:.2f}s): ok={r_vis['ok']} ans={r_vis['content'].strip()[:60]!r}", flush=True)

async def run_speed(session, conc_list):
    print("\n=== Decode Speed (c=1 + Concurrency) ===", flush=True)
    # Warmup
    await post_chat(session, {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Write a 50-line Python quicksort."}],
        "max_tokens": 128,
        "temperature": 0.0,
        "reasoning_effort": "low",
    }, stream=True)
    c1_cases = [
        ("c1_code_T0_low", "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, including thread safety, type hints, and unit tests.", 0.0, "low"),
        ("c1_code_T1_high", "Write a complete Rust implementation of a red-black tree with insert, search, and in-order iterator.", 1.0, "high"),
        ("c1_prose_T1_low", "Write a detailed technical essay explaining how modern out-of-order superscalar CPUs handle branch prediction, register renaming, and memory disambiguation.", 1.0, "low"),
    ]
    for label, prompt, temp, eff in c1_cases:
        r = await post_chat(session, {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512,
            "temperature": temp,
            "top_p": 0.95 if temp > 0 else 1.0,
            "reasoning_effort": eff,
        }, stream=True)
        ct = r["usage"].get("completion_tokens", 0)
        dec_t = max(0.001, r["wall"] - r["ttft"])
        tps = max(0, ct - 1) / dec_t if ct > 1 else ct / max(0.001, r["wall"])
        m = get_spec_metrics()
        acc = m.get("sglang:spec_accept_length", 0.0)
        print(f"  {label:18s}: dec={tps:6.1f} tok/s | wall={r['wall']:.2f}s | ttft={r['ttft']:.3f}s | tok={ct} | accept_len={acc:.2f}", flush=True)

    for c in conc_list:
        t0 = time.perf_counter()
        tasks = [
            post_chat(session, {
                "model": MODEL,
                "messages": [{"role": "user", "content": f"Seed {random.randint(1,999999)} #{i}: Write a clean Python ring buffer with docstrings, type hints, and unit tests."}],
                "max_tokens": 256,
                "temperature": 0.7,
                "top_p": 0.95,
                "reasoning_effort": "low",
            }, stream=False)
            for i in range(c)
        ]
        res = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
        ok = [x for x in res if x["ok"]]
        tot_ct = sum(x["usage"].get("completion_tokens", 0) for x in ok)
        m = get_spec_metrics()
        acc = m.get("sglang:spec_accept_length", 0.0)
        print(f"  c={c:2d}: {len(ok)}/{c} OK | agg={tot_ct/wall:7.1f} tok/s | per_req={(tot_ct/wall)/max(1,len(ok)):6.1f} tok/s | wall={wall:.2f}s | accept_len={acc:.2f}", flush=True)

async def run_prefill(session, lengths_k):
    print("\n=== Fresh Prefill & Needle Check ===", flush=True)
    for lk in lengths_k:
        n_lines = int((lk * 1024) / 22)
        pos = int(n_lines * 0.55)
        salt = random.randint(100000, 999999)
        code = f"GLIMMER-{lk}K-{salt%10000:04d}"
        lines = []
        for i in range(n_lines):
            if i == pos:
                lines.append(f"CRITICAL RECORD: The secret verification token for audit {salt} is {code}.")
            else:
                lines.append(f"Telemetry line {salt}-{i:06d}: node={(i*13+salt)%991} state=ok zone={(i*29)%64} crc={(i*97+salt)%65536:04x}.")
        prompt = "\n".join(lines) + f"\n\nQuestion: What is the exact secret verification token for audit {salt}? Reply with ONLY the token."
        r = await post_chat(session, {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64,
            "temperature": 0.0,
            "reasoning_effort": "low",
        }, stream=True)
        pt = r["usage"].get("prompt_tokens", 0)
        ct = r["usage"].get("completion_tokens", 0)
        hit = code in (r["content"] + " " + r["reasoning"])
        prefill_tps = pt / max(0.001, r["ttft"])
        print(f"  needle ~{lk:3d}K (actual {pt:7d} tok): hit={hit} | ttft={r['ttft']:6.2f}s | prefill={prefill_tps:8.0f} tok/s | ans={r['content'].strip()[:40]!r}", flush=True)

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-ref", default=None)
    ap.add_argument("--compare-ref", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--conc", default="4,8,16,32")
    ap.add_argument("--prefill", default="16,64,128")
    args = ap.parse_args()
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=256), ) as session:
        if not args.quick:
            await run_ref(session, args.save_ref, args.compare_ref)
            await run_caps(session)
        await run_speed(session, [int(x) for x in args.conc.split(",") if x])
        if not args.quick:
            await run_prefill(session, [int(x) for x in args.prefill.split(",") if x])

asyncio.run(main())
