"""Run paired Tessera /v1/completions requests and report draft acceptance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen


def completion(server, payload, timeout):
    request = Request(
        server.rstrip("/") + "/v1/completions",
        data=json.dumps(dict(payload, stream=False)).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    usage = result["usage"]
    if usage["prompt_tokens_details"]["cached_tokens"] != 0:
        raise ValueError("Expected cached_tokens=0 for every measured request")
    spec = usage["speculative"]
    steps, drafted, accepted = (spec[key] for key in ("steps", "drafted", "accepted"))
    if not 0 <= accepted <= drafted or not 0 <= steps <= drafted or (drafted and not steps):
        raise ValueError(f"Invalid speculative counters: {spec!r}")
    choice, = result["choices"]
    return {
        "steps": steps,
        "drafted": drafted,
        "accepted": accepted,
        "completion_tokens": usage["completion_tokens"],
        "prompt_tokens": usage["prompt_tokens"],
        "output": choice["text"],
        "finish_reason": choice["finish_reason"],
    }


def load_cells(manifest_bytes):
    cells = json.loads(manifest_bytes)
    if not isinstance(cells, list) or not cells:
        raise ValueError("Expected a nonempty JSON array of request groups")
    for requests in cells:
        if not isinstance(requests, list) or not requests:
            raise ValueError("Each group must contain at least one request")
        for request in requests:
            if not isinstance(request, dict):
                raise ValueError("Expected OpenAI completion request objects")
            required = {"model", "prompt", "max_tokens", "seed", "temperature"}
            if missing := required.difference(request):
                raise ValueError(f"Request parameters missing: {', '.join(sorted(missing))}")
            if not isinstance(request["seed"], int) or not isinstance(
                request["temperature"], (int, float)
            ):
                raise ValueError("Each request must set an integer seed and numeric temperature")
        if len({r["temperature"] for r in requests}) != 1:
            raise ValueError("Every request in a group must use the same temperature")
    return cells


def aggregate(runs):
    totals = {
        key: sum(run[key] for run in runs)
        for key in ("steps", "drafted", "accepted")
    }
    if not totals["steps"]:
        raise ValueError("No speculative verification steps in this arm")
    return {
        **totals,
        "drafted_per_step": totals["drafted"] / totals["steps"],
        "accepted_per_step": totals["accepted"] / totals["steps"],
        "acceptance_rate": totals["accepted"] / totals["drafted"],
    }


def run_cell(requests, legacy, high_m, timeout):
    legs = {}
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        for label, server in (
            ("A1", legacy), ("B1", high_m), ("B2", high_m), ("A2", legacy)
        ):
            futures = [pool.submit(completion, server, req, timeout) for req in requests]
            legs[label] = [future.result() for future in futures]
    a = aggregate(legs["A1"] + legs["A2"])
    b = aggregate(legs["B1"] + legs["B2"])
    gain = None
    if a["accepted_per_step"]:
        gain = b["accepted_per_step"] / a["accepted_per_step"] - 1
    parity = [
        all(
            (row["output"], row["completion_tokens"], row["finish_reason"])
            == (rows[0]["output"], rows[0]["completion_tokens"], rows[0]["finish_reason"])
            for row in rows[1:]
        )
        for rows in zip(*legs.values())
    ]
    return {
        "temperature": requests[0]["temperature"],
        "concurrency": len(requests),
        "legacy": a,
        "high_m": b,
        "accepted_per_step_relative_gain": gain,
        "decoded_output_parity": parity,
        "legs": legs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON array of concurrent request groups")
    parser.add_argument("--legacy", required=True, help="Tessera URL with spec:suffix_max=15")
    parser.add_argument("--high-m", required=True, help="Tessera URL with spec:suffix_max=128")
    parser.add_argument("--timeout", type=float, default=600, help="Per-request timeout in seconds")
    args = parser.parse_args()
    if args.legacy.rstrip("/") == args.high_m.rstrip("/"):
        parser.error("A and B must use distinct server endpoints")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")

    data = args.manifest.read_bytes()
    cells = load_cells(data)
    results = []
    for i, requests in enumerate(cells, start=1):
        print(f"ABBA {i}/{len(cells)}, concurrency={len(requests)}", file=sys.stderr)
        results.append(run_cell(requests, args.legacy, args.high_m, args.timeout))
    report = {"manifest_sha256": hashlib.sha256(data).hexdigest(), "results": results}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError) as exc:
        sys.exit(f"ABBA failed: {exc}")
