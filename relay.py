"""Serial file queue for a local OpenAI-compatible chat endpoint."""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MAX_JOB = 64 * 1024
MAX_RESPONSE = 2 * 1024 * 1024
JOB_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.json")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_json(stream, limit):
    raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("JSON exceeds size limit")
    return json.loads(raw.decode("utf-8-sig"))


def infer(job, endpoint, model, timeout):
    if not isinstance(job, dict) or set(job) != {"prompt"}:
        raise ValueError("expected a JSON object with a prompt field")
    prompt = job["prompt"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be non-empty text")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }).encode("utf-8")
    request = Request(endpoint, body, {"Content-Type": "application/json"})
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        try:
            content = read_json(response, MAX_RESPONSE)["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("invalid backend response") from exc
    if not isinstance(content, str):
        raise RuntimeError("invalid backend response")
    return content


def process(root, job, endpoint, model, timeout):
    result = root / "outbox" / job.name
    if not result.exists():
        started = time.monotonic()
        try:
            with job.open("rb") as stream:
                payload = read_json(stream, MAX_JOB)
            content = infer(payload, endpoint, model, timeout)
            record = {"ok": True, "content": content}
        except ValueError:
            record = {"ok": False, "error": "invalid_job"}
        except HTTPError as exc:
            status = exc.code
            exc.close()
            record = {"ok": False, "error": "backend_http_error", "http_status": status}
        except (URLError, OSError, RuntimeError):
            record = {"ok": False, "error": "backend_or_io_error"}
        record.update(job_id=job.stem, elapsed_s=round(time.monotonic() - started, 3))
        temporary = result.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=True) + "\n", encoding="utf-8")
        temporary.replace(result)
    with result.open("rb") as stream:
        record = read_json(stream, 16 * 1024 * 1024)
    archive = root / ("processed" if record["ok"] else "failed") / job.name
    if archive.exists():
        raise RuntimeError("job filename was reused")
    job.rename(archive)


def run(root, endpoint, model, timeout, once):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".worker-lock"
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise SystemExit("Queue locked. Verify the worker has stopped before clearing a stale lock.") from exc
    try:
        for name in ("inbox", "outbox", "processed", "failed"):
            (root / name).mkdir(exist_ok=True)
        while True:
            jobs = sorted(
                (job.stat().st_mtime_ns, job.name, job)
                for job in (root / "inbox").iterdir()
                if JOB_NAME.fullmatch(job.name) and not job.is_symlink() and job.is_file()
            )
            for _, _, job in jobs:
                if any((root / name / job.name).exists() for name in ("processed", "failed")):
                    print(f"Skipping reused filename: {job.name}", flush=True)
                    continue
                process(root, job, endpoint, model, timeout)
            if once:
                break
            time.sleep(1)
    finally:
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=os.environ.get("RELAY_ROOT", "./queue"), type=Path)
    parser.add_argument("--once", action="store_true", help="process files currently queued and exit")
    args = parser.parse_args()
    endpoint = os.environ.get("RELAY_URL", "http://127.0.0.1:8080/v1/chat/completions")
    model = os.environ.get("RELAY_MODEL", "local-model")
    try:
        url = urlsplit(endpoint)
        timeout = float(os.environ.get("RELAY_TIMEOUT", "120"))
        valid = (
            url.scheme == "http" and url.hostname in {"127.0.0.1", "::1"}
            and url.port is not None and url.username is None and url.password is None
            and not url.query and not url.fragment and math.isfinite(timeout) and timeout > 0
            and bool(model.strip())
        )
    except ValueError:
        valid = False
    if not valid:
        parser.error("set a loopback HTTP URL with an explicit port, a model, and a positive timeout")
    try:
        run(args.root, endpoint, model, timeout, args.once)
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
