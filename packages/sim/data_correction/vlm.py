"""A vision-language model repairs failed demo replays (data correction, step 3), next to search.py's baselines.

Per failed demo (a replay_all.py run's failures): replay it as recorded and save images; then up to --tries times the
VLM (Claude, images only: no metrics) sees the latest replay's images, the task, what is applied now and what was
already tried, and picks ONE correction from search.CORRECTIONS (applied alone to the original demo, like the search)
or abstains. A proposal is invalid when it is not on the menu, was already tried, or the answer cannot be read; an
invalid proposal costs a try. A valid one is replayed (objects never move); the cube in the tray ends that demo.

Every decision goes to OUT/decisions.jsonl (proposal, reason, valid, latency, tokens, outcome); the images of every
replay stay in OUT/frames/. At the end the VLM is compared with search.py's grid (same corrections, same tries):
fixed order, random order (mean over shuffles) and the oracle.

    cd <repo root>     # uv env + anthropic for the API, the sim-policy pixi env's python for the sim
    export IMITATE_DEPLOY_OVERRIDES=config/sim_fp.yaml:config/sim_lab.yaml:config/sim_s2r.yaml:config/sim_s2r_lab.yaml
    export SIM_PYTHON=$PWD/packages/deploy/.pixi/envs/sim-policy/bin/python
    uv run --with anthropic python packages/sim/data_correction/vlm.py --base packages/sim/data_correction/runs/s2r
    ... --episodes 1 2 --dry-run        # no API call: write the first prompt's text + images, check the setup
"""
import argparse
import base64
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_all import demos, run_one  # noqa: E402
from search import CORRECTIONS  # noqa: E402

MODEL = "claude-sonnet-5-5"
N_FRAMES = 10

DESCRIBE = {
    "x": "forward (away from the robot base)", "y": "to the robot's left", "z": "up",
}


def describe(name):
    """Plain words for a correction name (z-2: the whole hand 2 cm down; grasp-4: fingers 0.4 s later)."""
    if name.startswith("grasp"):
        n = int(name[5:])
        return (f"the fingers open and close {abs(n) / 10:.1f} s {'earlier' if n > 0 else 'later'} than recorded "
                f"(the palm's path is unchanged)")
    axis, cm = name[0], int(name[1:])
    words = {"x": ("forward", "backward (toward the robot base)"), "y": ("to the robot's left", "to the robot's right"),
             "z": ("up", "down")}[axis]
    return f"the whole hand trajectory moved {abs(cm)} cm {words[0] if cm > 0 else words[1]}"


SYSTEM = f"""You help repair robot demonstrations that fail when replayed in a physics simulation.

A human picked up a Rubik's cube and put it in a tray; that demonstration succeeded in the real world. We recorded \
the human hand, retargeted it to a robot hand (ORCA, 5 fingers) on a Franka arm and replayed it in simulation with the \
objects where they were. The replay failed: the cube did not end up in the tray. Since the human succeeded, the \
failure comes from an error somewhere in our pipeline (hand tracking, depth estimation, retargeting, arm tracking, or \
the simulation), and a small correction of the replayed hand may fix it. The objects are never moved.

You see images from the latest replay in time order. Each image has two views side by side: left, an overview of the \
whole robot and table; right, a close-up of where the cube started. Frame labels give the time in seconds.

Corrections (each one is applied alone to the original recording, not added to earlier ones):
""" + "\n".join(f"- {n}: {describe(n)}" for n, _ in CORRECTIONS) + """
- abstain: no correction on this list is likely to fix the replay; stop trying.

Base frame: +x points away from the robot base, +y to the robot's left, +z up.

Pick the ONE correction most likely to make the robot pick the cube up and put it in the tray, given what you see \
in the images. Do not repeat a correction that was already tried. Answer with the JSON object only: "correction" is \
exactly one name from the list (or "abstain"), "reason" is one short sentence about what you see that motivates it."""

SCHEMA = {"type": "object", "properties": {"correction": {"type": "string"}, "reason": {"type": "string"}},
          "required": ["correction", "reason"], "additionalProperties": False}


def images(frames_dir):
    """Content blocks: a time label + the image, for every saved frame of one replay, in time order."""
    blocks = []
    for f in sorted(Path(frames_dir).glob("f*.jpg"), key=lambda p: int(p.name.split("_")[0][1:])):
        blocks.append({"type": "text", "text": f"t = {f.stem.split('_t')[1]} s"})
        blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                   "data": base64.standard_b64encode(f.read_bytes()).decode()}})
    return blocks


def prompt(frames_dir, current, tried):
    now = "none (the replay as recorded)" if current is None else f"{current} ({describe(current)})"
    hist = ", ".join(tried) if tried else "nothing yet"
    return images(frames_dir) + [{"type": "text", "text": (
        f"The images above are the latest replay. Correction applied in it: {now}. The cube did NOT end in the tray.\n"
        f"Already tried, all failed: {hist}.\nWhich correction next?")}]


def ask(client, content, timeout_s, system=SYSTEM, schema=SCHEMA):
    """(answer dict, latency s, usage dict, error) from one model call; error set when the model's answer is a
    refusal, unreadable or later than timeout_s (the handout: 30 s per decision, a timeout is a failure). API failures
    (auth, network, after the SDK's retries) raise: they are not the model's."""
    import anthropic

    t0 = time.perf_counter()
    try:
        r = client.with_options(timeout=timeout_s, max_retries=3).messages.create(
            model=MODEL, max_tokens=8000, system=system, messages=[{"role": "user", "content": content}],
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}})
    except anthropic.APITimeoutError:
        return None, time.perf_counter() - t0, {}, f"timeout (> {timeout_s:.0f} s)"
    dt = time.perf_counter() - t0
    usage = {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}
    if r.stop_reason == "refusal":
        return None, dt, usage, "refusal"
    return parse(next((b.text for b in r.content if b.type == "text"), ""), schema, dt, usage)


def ask_ollama(model, content, timeout_s, think=None, system=SYSTEM, schema=SCHEMA, host="http://127.0.0.1:11434"):
    """ask() for a local model served by Ollama: the same prompt, images in order (Ollama takes them as a list beside
    the text, so the time labels go into the text as [image k: t = ...]), the same JSON schema."""
    import urllib.request

    text, imgs = [], []
    for b in content:
        if b["type"] == "image":
            imgs.append(b["source"]["data"])
            text[-1] = f"[image {len(imgs)}: {text[-1]}]"
        else:
            text.append(b["text"])
    body = {"model": model, "stream": False, "format": schema, "options": {"temperature": 0, "num_ctx": 16384},
            **({} if think is None else {"think": think}),
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "\n".join(text), "images": imgs}]}
    t0 = time.perf_counter()
    req = urllib.request.Request(f"{host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            r = json.loads(resp.read())
    except TimeoutError:
        return None, time.perf_counter() - t0, {}, f"timeout (> {timeout_s:.0f} s)"
    dt = time.perf_counter() - t0
    if dt > timeout_s:
        return None, dt, {}, f"timeout (> {timeout_s:.0f} s)"
    usage = {"input_tokens": r.get("prompt_eval_count", 0), "output_tokens": r.get("eval_count", 0)}
    return parse(r["message"]["content"], schema, dt, usage)


def parse(raw, schema, dt, usage):
    try:
        out = json.loads(raw)
        return {k: ([str(x).strip() for x in out[k]] if isinstance(out[k], list) else str(out[k]).strip())
                for k in schema["required"]}, dt, usage, None
    except (ValueError, KeyError, TypeError) as e:
        return None, dt, usage, f"unreadable answer: {e}: {raw[:200]}"


def call(a, client, content, system=SYSTEM, schema=SCHEMA):
    if a.backend == "claude":
        return ask(client, content, a.decision_s, system, schema)
    return ask_ollama(a.ollama_model, content, a.decision_s, None if a.think == "default" else a.think == "on",
                      system, schema)


def frame_args(e, out_dir):
    return ["--frames", str(out_dir), "--n-frames", str(N_FRAMES), "--frames-until", f"{len(e['frames']) / 10 + 1.0:.1f}"]


def repair(ep, e, a, client, log):
    """The loop for one failed demo; its decision rows."""
    menu = dict(CORRECTIONS)
    fdir = a.out / "frames" / f"ep{ep}"
    run_one(ep, e, a, frame_args(e, fdir / "orig"), f"ep{ep}_orig")
    latest, current, tried, rows = fdir / "orig", None, [], []
    for k in range(1, a.tries + 1):
        content = prompt(latest, current, tried)
        (fdir / f"prompt_try{k}.txt").write_text(SYSTEM + "\n\n---\n" + "\n".join(      # the images: `latest`
            b["text"] for b in content if b["type"] == "text") + f"\n\n[images: {latest}]\n")
        if a.dry_run:
            print(f"ep {ep}: dry run, prompt in {fdir / 'prompt_try1.txt'} ({sum(b['type'] == 'image' for b in content)} images)")
            return rows
        out, dt, usage, err = call(a, client, content)
        name, reason = (out["correction"], out["reason"]) if out else (None, None)
        row = {"episode": ep, "try": k, "proposal": name, "reason": reason, "latency_s": round(dt, 2), **usage}
        if err is None and name == "abstain":
            row.update(valid=True, outcome="abstain")
        elif err is not None or name not in menu or name in tried:
            row.update(valid=False, outcome="invalid", error=err or ("already tried" if name in tried else "not on the menu"))
        else:
            res = run_one(ep, e, a, menu[name] + frame_args(e, fdir / name), f"ep{ep}_{name}")
            row.update(valid=True, outcome=res["outcome"], closest_cm=res.get("closest_cm"), lift_cm=res.get("lift_cm"))
            tried.append(name)
            latest, current = fdir / name, name
        rows.append(row)
        log(row)
        if row["outcome"] in ("success", "abstain"):
            break
        if not row["valid"] and name is not None and name not in menu:
            tried.append(name)   # shown back as tried, so it is not repeated
    return rows


FAILURES = {   # what the model may answer -> knob.DIRECTIONS (cant_tell = abstain)
    "closes_too_early": "the fingers close before the hand has reached the cube",
    "closes_too_late": "the hand is at the cube but the fingers close too late (the hand has moved on)",
    "hand_too_high": "the fingers end up above or on top of the cube instead of around its sides",
    "hand_too_low": "the fingers hit the table or push into the cube from below",
    "hand_behind_cube": "the hand stops short, between the robot base and the cube",
    "hand_beyond_cube": "the hand goes past the cube, too far away from the robot base",
    "hand_left_of_cube": "the hand is beside the cube on the robot's left",
    "hand_right_of_cube": "the hand is beside the cube on the robot's right",
}

DIAG_SYSTEM = """You diagnose why a robot grasp failed in a physics simulation.

A human picked up a Rubik's cube and put it in a tray; that demonstration succeeded in the real world. We recorded \
the human hand, retargeted it to a robot hand (ORCA, 5 fingers) on a Franka arm and replayed it in simulation with the \
objects where they were. The replay failed: the cube was not picked up. Since the human succeeded, the error comes \
from our pipeline (hand tracking, retargeting, arm tracking lag, the simulation), not from the plan.

You see images around the moment of the grasp, in time order. Each image has three views side by side: left, an \
overview of the robot and table; middle, a close-up of the cube; right, a side view at the cube's height. The GREEN \
DOTS are where the recorded human hand is at that moment (5 fingertips, wrist, two knuckles): where the robot hand \
should be. The grey robot hand is where it actually is. Compare them.

Answer with what went wrong, from this list:
""" + "\\n".join(f"- {k}: {v}" for k, v in FAILURES.items()) + """
- cant_tell: none of these fits what you see.

Base frame: the robot base is behind the table; +x points away from it, +y to the robot's left, +z up.
Give your best guess as "failure" and a different, less likely one as "second_guess" (or cant_tell), "confidence" as \
low, medium or high, and "reason": one short sentence on what you see in the images."""

DIAG_SCHEMA = {"type": "object", "properties": {k: {"type": "string"} for k in ("failure", "second_guess",
                                                                                  "confidence", "reason")},
               "required": ["failure", "second_guess", "confidence", "reason"], "additionalProperties": False}


MULTI_SYSTEM = DIAG_SYSTEM.split("Give your best guess")[0] + """List EVERY problem from the list that you see, most \
important first, at most 3, as "failures" (a single "cant_tell" when none fits); they are all fixed together in one \
edit. Give "confidence" as low, medium or high, and "reason": one short sentence on what you see in the images."""

MULTI_SCHEMA = {"type": "object", "properties": {"failures": {"type": "array", "items": {"type": "string"}},
                                                 "confidence": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["failures", "confidence", "reason"], "additionalProperties": False}


def grasp_times(base_log, n=5):
    """n image times around the grasp: from 1 s before the fingertips came closest to the cube to 1 s after (n > 5:
    1.5 s before to 1.5 s after)."""
    import numpy as np

    d = np.load(base_log)
    t_star = float(d["t"][np.argmin(np.linalg.norm(d["tips"].mean(1) - d["cube"], axis=1))])
    half = 1.0 if n <= 5 else 1.5
    return sorted({round(max(0.3, t_star + dt), 1) for dt in np.linspace(-half, half, n)})


def diag_frame_args(times, out_dir):
    return ["--frames", str(out_dir), "--frame-times", *map(str, times), "--frames-side", "--frames-targets"]


def diagnose(ep, e, a, client, log):
    """One visual diagnosis of the failed replay, then the knob tuner (knob.py) decides both tries."""
    import knob

    fdir = a.out / "frames" / f"ep{ep}"
    times = grasp_times(a.base / "logs" / f"ep{ep}.npz", a.diag_frames)
    base = run_one(ep, e, a, diag_frame_args(times, fdir / "orig"), f"ep{ep}_orig")
    content = images(fdir / "orig") + [{"type": "text", "text": "What went wrong in this replay?"}]
    (fdir / "prompt.txt").write_text(DIAG_SYSTEM + "\n\n---\n" + "\n".join(
        b["text"] for b in content if b["type"] == "text") + f"\n\n[images: {fdir / 'orig'}]\n")
    if a.dry_run:
        print(f"ep {ep}: dry run, prompt in {fdir / 'prompt.txt'}")
        return []
    multi = a.mode == "diagnose-multi"
    out, dt, usage, err = call(a, client, content, *((MULTI_SYSTEM, MULTI_SCHEMA) if multi else (DIAG_SYSTEM, DIAG_SCHEMA)))
    if multi:   # every listed failure, fixed together; unknown names make the answer invalid
        diags = (out or {}).get("failures") or []
        first = diags[0] if diags and (diags == ["cant_tell"] or all(d in knob.DIRECTIONS for d in diags[:3])) else None
        diags, second = diags[:3], None
    else:
        first, second = (out["failure"], out["second_guess"]) if out else (None, None)
        diags = [first]
    head = {"episode": ep, "diagnosis": first, "second_guess": second, "confidence": out and out["confidence"],
            "reason": out and out["reason"], "latency_s": round(dt, 2), **usage, **({"diagnoses": diags} if multi else {})}
    rows = []
    if err is not None or first not in knob.DIRECTIONS:
        if err is None and first == "cant_tell":
            rows.append({**head, "try": 1, "valid": True, "outcome": "abstain"})
        else:   # an invalid diagnosis uses the first slot; the second try is the knob tuner's default
            rows.append({**head, "try": 1, "valid": False, "outcome": "invalid",
                         "error": err or f"not a listed failure: {first}"})
            first, second, diags = "closes_too_early", None, ["closes_too_early"]
        log(rows[-1])
        if rows[-1]["outcome"] == "abstain":
            return rows
    prev = None
    for k in range(len(rows) + 1, 3):          # the slots left of 2
        if multi:
            e_k = knob.combined(diags) if prev is None else knob.second_combined(diags, base, prev)
        else:
            e_k = knob.edit(first) if prev is None else knob.second_edit(first, second, base, prev)
        name = knob.name_of(e_k)
        res = run_one(ep, e, a, knob.args_for(e_k) + diag_frame_args(times, fdir / name), f"ep{ep}_{name}")
        rows.append({**head, "try": k, "valid": True, "edit": name, "outcome": res["outcome"],
                     "closest_cm": res.get("closest_cm"), "lift_cm": res.get("lift_cm")})
        log(rows[-1])
        prev = res
        if res["outcome"] == "success":
            break
    return rows


def baselines(grid_path, failed, tries, n_shuffles=2000, seed=0):
    """From search.py's grid: (fixed-order repaired, random-order mean repaired, oracle repaired)."""
    ok = {}
    for r in map(json.loads, open(grid_path)):
        ok[r["episode"], r["correction"]] = r["outcome"] == "success"
    names = [n for n, _ in CORRECTIONS]
    fixed = sum(any(ok[ep, n] for n in names[:tries]) for ep in failed)
    rng = random.Random(seed)
    rand = sum(sum(any(ok[ep, n] for n in rng.sample(names, tries)) for _ in range(n_shuffles)) / n_shuffles
               for ep in failed)
    oracle = sum(any(ok[ep, n] for n in names) for ep in failed)
    return fixed, rand, oracle, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="a replay_all.py output folder (its results.jsonl)")
    ap.add_argument("--out", type=Path, help="default: <base>/vlm")
    ap.add_argument("--episodes", type=int, nargs="+", help="default: every failed demo")
    ap.add_argument("--first", type=int, help="only the first N failed demos (sorted)")
    ap.add_argument("--mode", choices=("menu", "diagnose", "diagnose-multi"), default="menu",
                    help="menu: the model picks one of search.CORRECTIONS per try; diagnose: the model says what went "
                         "wrong once and the knob tuner (knob.py) makes both tries (always <= 2); diagnose-multi: "
                         "every problem it sees, fixed together in one edit")
    ap.add_argument("--tries", type=int, default=5, help="correction proposals per demo (the handout: 2)")
    ap.add_argument("--decision-s", type=float, default=600.0,
                    help="a decision slower than this is a timeout = a failed proposal (the handout: 30)")
    ap.add_argument("--workers", type=int, default=6, help="demos in parallel (each: API calls + sim replays)")
    ap.add_argument("--backend", choices=("claude", "ollama"), default="claude",
                    help=f"claude = {MODEL} over the Anthropic API; ollama = a local model (ollama serve on :11434)")
    ap.add_argument("--ollama-model", default="qwen2.5vl:7b")
    ap.add_argument("--think", choices=("default", "on", "off"), default="default",
                    help="ollama: the model's reasoning before answering (Qwen3-VL thinks by default: ~30 s on the 8b)")
    ap.add_argument("--diag-frames", type=int, default=5, help="diagnose modes: images around the grasp")
    ap.add_argument("--dry-run", action="store_true", help="no API call: write the first prompt and stop")
    ap.add_argument("--extra-s", type=float, default=4.0)
    ap.add_argument("--reach-cm", type=float, default=5.0)
    ap.add_argument("--lift-cm", type=float, default=2.0)
    a = ap.parse_args()

    if "SIM_PYTHON" not in os.environ:
        sys.exit("set SIM_PYTHON to the sim-policy pixi env's python (see the docstring)")
    base = {r["episode"]: r for r in map(json.loads, open(a.base / "results.jsonl"))}
    failed = a.episodes or sorted(ep for ep, r in base.items() if r["outcome"] != "success")[:a.first]
    eps = demos(os.environ.get("IMITATE_DEPLOY_OVERRIDES") or sys.exit("set IMITATE_DEPLOY_OVERRIDES"))
    model = MODEL if a.backend == "claude" else a.ollama_model
    a.out = (a.out or a.base / f"vlm_{model.replace(':', '_')}{'' if a.mode == 'menu' else '_' + a.mode.replace('-', '_')}"
                                f"{'_f' + str(a.diag_frames) if a.mode != 'menu' and a.diag_frames != 5 else ''}").resolve()
    (a.out / "logs").mkdir(parents=True, exist_ok=True)

    client = None
    if not a.dry_run and a.backend == "claude":
        import anthropic

        client = anthropic.Anthropic()
        client.models.retrieve(MODEL)   # fail here, before any replay, when there are no working credentials
    f = open(a.out / "decisions.jsonl", "a")

    def log(row):
        f.write(json.dumps(row) + "\n")
        f.flush()
        what = row.get("proposal") if a.mode == "menu" else f"{row.get('diagnoses', row.get('diagnosis'))} -> {row.get('edit', '-')}"
        print(f"ep {row['episode']:3d} try {row['try']}: {str(what):8s} -> {row['outcome']:8s} "
              f"({row['latency_s']:.1f} s) {row.get('reason') or row.get('error', '')}", flush=True)

    with ThreadPoolExecutor(a.workers) as pool:
        loop = repair if a.mode == "menu" else diagnose
        results = list(pool.map(lambda ep: (ep, loop(ep, eps[ep], a, client, log)), failed))
    f.close()
    if a.dry_run:
        return
    if a.mode != "menu":
        return report_diagnose(a, model, failed, results)

    rows = [r for _, rs in results for r in rs]
    repaired = [ep for ep, rs in results if rs and rs[-1]["outcome"] == "success"]
    lat = sorted(r["latency_s"] for r in rows)
    print(f"\nVLM ({model}, images only, <= {a.tries} tries): {len(repaired)}/{len(failed)} repaired, "
          f"tries used {len(rows)} ({sum(len(rs) for ep, rs in results if ep in repaired) / max(1, len(repaired)):.1f} "
          f"per repaired demo), invalid {sum(not r['valid'] for r in rows)}, abstained "
          f"{sum(r['outcome'] == 'abstain' for r in rows)}, latency median {lat[len(lat) // 2]:.1f} s / max {lat[-1]:.1f} s,"
          f" tokens in {sum(r.get('input_tokens', 0) for r in rows)} out {sum(r.get('output_tokens', 0) for r in rows)}")
    grid = a.base / "search" / "grid.jsonl"
    if grid.exists():
        fixed, rand, oracle, ok = baselines(grid, failed, a.tries)
        print(f"search, same {a.tries} tries: fixed order {fixed}/{len(failed)}, random order {rand:.1f}/{len(failed)} "
              f"(mean of 2000 shuffles); oracle (any of {len(CORRECTIONS)}) {oracle}/{len(failed)}")
        diff = [(r["episode"], r["proposal"]) for r in rows if r["valid"] and r["proposal"] != "abstain"
                and (r["outcome"] == "success") != ok.get((r["episode"], r["proposal"]))]
        print(f"replays that disagree with the grid (sim not deterministic?): {diff or 'none'}")


def report_diagnose(a, model, failed, results):
    """The diagnose run next to knob.py's no-model baselines and the menu runs on the same demos (2 tries)."""
    import collections

    repaired = [ep for ep, rs in results if rs and rs[-1]["outcome"] == "success"]
    heads = [rs[0] for _, rs in results if rs]
    lat = sorted(h["latency_s"] for h in heads)
    print(f"\nVLM {a.mode} + knob tuner ({model}, <= 2 tries): {len(repaired)}/{len(failed)} repaired, tries used "
          f"{sum(len(rs) for _, rs in results)}, invalid {sum(not r['valid'] for _, rs in results for r in rs)}, "
          f"abstained {sum(r['outcome'] == 'abstain' for _, rs in results for r in rs)}, one decision per demo: "
          f"latency median {lat[len(lat) // 2]:.1f} s")
    print("diagnoses: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(
        "+".join(h.get("diagnoses") or [str(h["diagnosis"])]) for h in heads).most_common()))
    ks = a.base / "knob" / "grid.jsonl"
    if ks.exists():
        import itertools
        import knob

        grid = collections.defaultdict(dict)
        for r in map(json.loads, open(ks)):
            grid[r["episode"]][r["edit"]] = r
        base = {r["episode"]: r for r in map(json.loads, open(a.base / "results.jsonl"))}
        have = [ep for ep in failed if ep in grid]
        pairs = list(itertools.permutations(knob.DIRECTIONS, 2))
        rand = sum(sum(knob.strategy_outcome(grid[ep], base[ep], d1, d2)[0] for d1, d2 in pairs) / len(pairs)
                   for ep in have)
        oracle = sum(any(r["outcome"] == "success" for r in grid[ep].values()) for ep in have)
        print(f"knob tuner without a model on the same {len(have)} demos: random diagnoses {rand:.1f}, oracle {oracle}")
    for name in sorted(a.base.glob("vlm_*/decisions.jsonl")):
        if "_diagnose" in name.parent.name:
            by = collections.defaultdict(list)
            for r in map(json.loads, open(name)):
                by[r["episode"]].append(r)
            have = [ep for ep in failed if ep in by]
            if name.parent != a.out and have:
                n = sum(any(r["outcome"] == "success" for r in by[ep]) for ep in have)
                print(f"{name.parent.name[4:]}: {n}/{len(have)} (of these demos)")
            continue
        by = collections.defaultdict(list)
        for r in map(json.loads, open(name)):
            by[r["episode"]].append(r)
        have = [ep for ep in failed if ep in by]
        n = sum(any(r["outcome"] == "success" for r in by[ep][:2]) for ep in have)
        print(f"menu mode {name.parent.name[4:]}: {n}/{len(have)} with 2 tries (of these demos)")
    grid = a.base / "search" / "grid.jsonl"
    if grid.exists():
        fixed, rand, oracle, _ = baselines(grid, failed, 2)
        print(f"menu search, 2 tries: fixed order {fixed}, random order {rand:.1f}, oracle {oracle} (of {len(failed)})")


if __name__ == "__main__":
    main()
