"""The VLM coach's decision: prompt (task, edit menu, history, ordered frames) -> one pretrained VLM call -> parsed JSON.
No ROS, no Qt, no SDK: plain HTTPS with urllib (stdlib). Providers: anthropic, openai, fake (offline plumbing test).
The API key comes from the environment (ANTHROPIC_API_KEY / OPENAI_API_KEY), never from a file in the repo.
"""
import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

import cv2

from deploy.coach.edits import FAILURES

SYSTEM = """You are the coach of a robot pick-and-place skill. A Franka arm with a 5-finger ORCA hand runs a frozen \
learned policy: it reaches a small cube on a table, closes the hand, lifts the cube, carries it to a tray and \
releases it inside. You cannot change the policy. After a failed attempt you look at its camera frames and choose \
at most ONE bounded edit of a skill setting from the menu, or abstain. A deterministic validator checks your edit \
before the robot retries; an invalid answer wastes an attempt.

How to read the frames (drawn on every image):
- orange dots and cross: the tracked cube (the cross is its centre); blue dots: the tray
- white triangle and circle: the robot palm (wrist and two knuckles) and its centre; yellow dots: the fingertips
- magenta arrow "+y 3cm": the robot base +y direction, 3 cm long, drawn from the cube centre: use it as the ruler and \
the direction for lateral errors; cyan arrow "+z": up, also 3 cm
- white square: the point straight below the palm centre, at the height of the cube centre (the palm's shadow). \
The thin white line from the palm circle down to the square is the palm's HEIGHT above the cube centre: compare its \
length with the cyan arrow. The thin white line from the orange cross to the square is the LATERAL error: compare its \
direction and length with the magenta arrow (along the arrow = a y error; across it = an error no edit can fix)
- the camera looks at the table at an angle, so "higher in the image" is not "higher above the table": something \
farther from the camera also appears higher. Judge height only from the drop line, lateral error only from the square
- some frames come with a zoomed crop around the cube
The tracked cube points may be a few millimetres off the real cube; trust the real cube in the image when they differ.

Answer with ONE JSON object and nothing else:
{"observations": [{"frame": <n>, "note": "<what you see>"}],
 "failure": one of %s,
 "evidence_frames": [<frame numbers that show the failure>],
 "edit": {"param": "<name>", "steps": <non-zero integer>} or null,
 "reason": "<one sentence: why this edit, and in which direction>"}
Use "success" with edit null if the cube ended inside the tray. Use edit null (abstain) when no edit in the menu \
addresses what you see.""" % (list(FAILURES),)


def _jpeg_b64(img_bgr, quality=90):
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode()


def build_prompt(task, menu, history, frames, reference=None):
    """-> list of parts: ("text", str) | ("image", BGR array). frames: [{"img", "crop" | None, "label"}] in time
    order, numbered from 1; reference: the same for a frozen successful nominal run (optional)."""
    parts = [("text", f"Task: {task}\n\nEdit menu (current values):\n{menu}\n")]
    if history:
        parts.append(("text", "Earlier attempts in this case:\n" + "\n".join(history) + "\n"))
    if reference:
        parts.append(("text", "Reference: frames of a SUCCESSFUL run with nominal settings (not numbered, "
                              "for comparison only):"))
        for f in reference:
            parts.append(("text", f"[reference] {f['label']}"))
            parts.append(("image", f["img"]))
    parts.append(("text", f"The attempt to diagnose: {len(frames)} frames in time order."))
    for i, f in enumerate(frames, 1):
        parts.append(("text", f"Frame {i}: {f['label']}"))
        parts.append(("image", f["img"]))
        if f.get("crop") is not None:
            parts.append(("text", f"Frame {i}, zoom around the cube:"))
            parts.append(("image", f["crop"]))
    parts.append(("text", "Diagnose the attempt and answer with the JSON object."))
    return parts


def prompt_digest(parts):
    """sha256 of the prompt's text and images: logged with every decision (what exactly the model saw)."""
    h = hashlib.sha256(SYSTEM.encode())
    for kind, v in parts:
        h.update(v.encode() if kind == "text" else v.tobytes())
    return h.hexdigest()[:16]


def _post(url, headers, body, timeout_s):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={**headers,
                                 "content-type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}") from None


def call(parts, conf, timeout_s):
    """One model call. conf: provider, model, max_tokens, temperature. -> (raw text, latency s)."""
    provider, model = conf.get("provider", "anthropic"), conf.get("model")
    t0 = time.monotonic()
    if provider == "fake":                  # offline: a fixed, well-formed answer (plumbing tests only)
        text = json.dumps(conf.get("fake_answer") or {"observations": [], "failure": "other",
                                                      "evidence_frames": [1], "edit": None, "reason": "fake"})
    elif provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        content = []
        for kind, v in parts:
            content.append({"type": "text", "text": v} if kind == "text" else
                           {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": _jpeg_b64(v)}})
        body = {"model": model, "max_tokens": int(conf.get("max_tokens", 8000)), "system": SYSTEM,
                "messages": [{"role": "user", "content": content}]}
        if conf.get("temperature") is not None:   # only models that still take it: the current ones answer 400
            body["temperature"] = float(conf["temperature"])
        if conf.get("effort"):                    # low | medium | high | xhigh | max (thinking depth, latency)
            body["output_config"] = {"effort": conf["effort"]}
        r = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": key, "anthropic-version": "2023-06-01"}, body, timeout_s)
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        if r.get("stop_reason") in ("max_tokens", "refusal"):
            raise RuntimeError(f"the model stopped with {r['stop_reason']} (raise vlm.max_tokens?): {text[:200]!r}")
    elif provider == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        content = []
        for kind, v in parts:
            content.append({"type": "text", "text": v} if kind == "text" else
                           {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg_b64(v)}})
        r = _post(conf.get("url", "https://api.openai.com/v1/chat/completions"), {"authorization": f"Bearer {key}"},
                  {"model": model, "max_tokens": int(conf.get("max_tokens", 1500)),
                   "temperature": float(conf.get("temperature", 0.0)),
                   "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]},
                  timeout_s)
        text = r["choices"][0]["message"]["content"]
    else:
        raise ValueError(f"vlm.provider {provider!r}: anthropic, openai or fake")
    return text, time.monotonic() - t0


def parse(text):
    """The first {...} JSON object in the model's text (code fences allowed). -> dict, or raises ValueError."""
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object in the answer")
    obj, _ = json.JSONDecoder().raw_decode(t[start:])
    if not isinstance(obj, dict):
        raise ValueError("the answer is not a JSON object")
    return obj
