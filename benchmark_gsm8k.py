"""Run one vLLM decoding configuration on the pinned GSM8K test split."""

import argparse
import faulthandler
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
PROMPT = "Solve the following problem. Put the final numerical answer on a new line as #### <number>.\n\n"
WARMUP_QUESTIONS = (
    "There are 6 boxes and each box holds 7 pencils. How many pencils are there?",
    "Add 31 and 45, then subtract 7. What is the result?",
    "A route is 84 km long. A cyclist has covered one quarter. How far remains?",
    "Three tickets cost $12 each. What is the total price?",
)
NUMBER = r"[+-]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[ \t]*/[ \t]*[+-]?\d+(?:\.\d+)?)?"
STRICT_ANSWER = re.compile(rf"(?m)^[ \t]*####[ \t]*\$?[ \t]*({NUMBER})")
LABELED_ANSWER = re.compile(
    rf"(?:\b(?:final )?answer(?: is|:)[ \t]*\$?[ \t]*|\\boxed\{{[ \t]*)({NUMBER})",
    re.IGNORECASE,
)


def answers(text):
    text = text.replace("−", "-")
    # Prefer the GSM8K marker for strict scoring. Relaxed scoring also accepts
    # an explicit answer label or a LaTeX box.
    for pattern in (STRICT_ANSWER, LABELED_ANSWER):
        matches = pattern.findall(text)
        if matches:
            try:
                # Normalize integers, decimals, and fractions for exact comparison.
                value = str(Fraction(re.sub(r"[, \t]", "", matches[-1])))
            except (ValueError, ZeroDivisionError):
                continue
            return (value if pattern is STRICT_ANSWER else None), value
    return None, None


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="One JSON config")
    parser.add_argument(
        "--limit", type=positive_int, help="Use the first N test questions"
    )
    parser.add_argument("--asset-dir", type=Path, default=ROOT / "assets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "gsm8k")
    parser.add_argument(
        "--run-dir", type=Path, help="Reuse a shared benchmark directory"
    )
    parser.add_argument(
        "--local-only", action="store_true", help="Require downloaded assets"
    )
    parser.add_argument(
        "--library", type=Path, help="Use an existing Tessera shared library"
    )
    parser.add_argument("--max-tokens", type=positive_int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dtype", choices=("auto", "bfloat16", "float16"), default="auto"
    )
    parser.add_argument("--max-model-len", type=positive_int, default=4096)
    parser.add_argument(
        "--max-num-seqs",
        type=positive_int,
        help="Override max_num_seqs from the config",
    )
    parser.add_argument("--max-num-batched-tokens", type=positive_int, default=8192)
    parser.add_argument("--tensor-parallel-size", type=positive_int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--warmup-requests", type=int, default=len(WARMUP_QUESTIONS))
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()
    if args.warmup_requests < 0:
        parser.error("--warmup-requests must be nonnegative")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization must be greater than 0 and at most 1")
    return args


def load_configuration(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"name", "speculative_config"}
    if not isinstance(config, dict) or config.keys() not in (
        required,
        required | {"max_num_seqs"},
    ):
        raise ValueError(
            "The config must contain name and speculative_config, with optional max_num_seqs"
        )
    max_num_seqs = config.get("max_num_seqs", 16)
    if type(max_num_seqs) is not int or max_num_seqs < 1:
        raise ValueError("max_num_seqs must be a positive integer")
    name = config["name"]
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("The config name must use lowercase letters, numbers, _ or -")
    # Each mode uses its name for output files alongside the shared report files.
    if name in {"config", "prompts", "summary"}:
        raise ValueError(f"The config name {name!r} is reserved for reports")
    spec = config["speculative_config"]
    if spec is not None:
        if not isinstance(spec, dict) or spec.get("method") not in (
            "dflash",
            "tessera_dflash",
            "suffix",
            "tessera_suffix",
        ):
            raise ValueError(
                "speculative_config must be null or select dflash, tessera_dflash, suffix or tessera_suffix"
            )
        tokens = spec.get("num_speculative_tokens")
        if type(tokens) is not int or tokens < 1:
            raise ValueError("num_speculative_tokens must be a positive integer")
    return name, spec, max_num_seqs


def model_available(path, needs_tokenizer):
    if not (path / "config.json").is_file():
        return False
    if needs_tokenizer and not (path / "tokenizer.json").is_file():
        return False
    # Sharded checkpoints are usable only when every file in the index is present.
    index = path / "model.safetensors.index.json"
    if index.is_file():
        shards = set(json.loads(index.read_text())["weight_map"].values())
    else:
        shards = {"model.safetensors"}
    return bool(shards) and all(
        (path / name).is_file() and (path / name).stat().st_size > 0 for name in shards
    )


def asset_available(name, path):
    if name == "gsm8k":
        return path.is_file() and path.stat().st_size > 0
    return model_available(path, name == "target")


def prepare_assets(args, speculative):
    from download_benchmark_assets import ASSETS, download

    root = args.asset_dir.expanduser().resolve()
    paths = {}
    names = ["gsm8k", "target"]
    # Fetch the pinned draft checkpoint only for DFlash with no custom model path.
    if speculative and speculative["method"] in ("dflash", "tessera_dflash") and "model" not in speculative:
        names.append("draft")
    for name in names:
        asset = ASSETS[name]
        directory = root / asset.destination
        path = directory / asset.allow_patterns if asset.allow_patterns else directory
        if not asset_available(name, path) and not args.local_only:
            download(asset, root, dry_run=False)
        if not asset_available(name, path):
            raise ValueError(f"Missing or incomplete benchmark asset: {path}")
        paths[name] = str(path)
    return paths


def prepare_library(path):
    if path is None:
        # Each Colab shell starts with its own PATH. Look in the Rustup bin directory.
        cargo_home = Path(
            os.environ.get("CARGO_HOME") or Path.home() / ".cargo"
        ).absolute()
        rustup_cargo = cargo_home / "bin" / "cargo"
        cargo = (
            str(rustup_cargo)
            if os.access(rustup_cargo, os.X_OK)
            else shutil.which("cargo")
        )
        if cargo is None:
            raise ValueError(
                "Cargo is required to build Tessera. Run install_benchmark_deps.sh "
                "--rust-only or pass an existing library with --library."
            )
        crate = ROOT / "high_m_suffix" / "vllm_ffi"
        target = crate / "target"
        subprocess.run(
            [
                cargo,
                "build",
                "--release",
                "--locked",
                "--offline",
                "--target-dir",
                str(target),
            ],
            cwd=crate,
            check=True,
        )
        extension = ".dylib" if sys.platform == "darwin" else ".so"
        path = target / "release" / f"libtessera_suffix_vllm{extension}"
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Cannot find Tessera shared library: {path}")
    return str(path)


def resolve_configuration(spec, paths, args):
    if spec is None:
        return None
    spec = spec.copy()
    if spec["method"] in ("dflash", "tessera_dflash"):
        location = spec.get("model", paths.get("draft"))
        if not isinstance(location, str) or not location:
            raise ValueError("DFlash model must be a local path")
        draft = (args.asset_dir.expanduser() / Path(location).expanduser()).resolve()
        if not model_available(draft, needs_tokenizer=False):
            raise ValueError(f"Missing or incomplete DFlash model: {draft}")
        draft_config = json.loads((draft / "config.json").read_text(encoding="utf-8"))
        # The benchmark's DFlash checkpoint reserves one slot for the anchor.
        draft_steps = spec["num_speculative_tokens"]
        if spec["method"] == "tessera_dflash":
            draft_steps = (spec.get("speculator_options") or {}).get("draft_tokens", 15)
        if draft_steps >= draft_config["block_size"]:
            raise ValueError(
                "num_speculative_tokens must be smaller than the DFlash block_size"
            )
        spec["model"] = str(draft)
    if spec["method"] in ("tessera_suffix", "tessera_dflash"):
        options = dict(spec.get("speculator_options") or {})
        library = options.get("library")
        if library is not None:
            library = args.config.resolve().parent / Path(library).expanduser()
        # An explicit CLI path takes priority over the preset and the default build.
        options["library"] = prepare_library(args.library or library)
        spec["speculator_options"] = options
    return spec


def prepare_prompts(paths, limit, warmup_count):
    import pyarrow.parquet as pq
    from tqdm import tqdm
    from transformers import AutoTokenizer

    records = pq.read_table(paths["gsm8k"], columns=["question", "answer"])
    # A limited run uses the first N rows so each mode sees the same subset.
    records = records.slice(0, limit).to_pylist()
    if not records:
        raise ValueError("The GSM8K test split is empty")
    tokenizer = AutoTokenizer.from_pretrained(paths["target"], local_files_only=True)

    def tokenize(questions):
        # Use the Qwen chat template with thinking mode disabled for every decoder.
        return tokenizer.apply_chat_template(
            [
                [{"role": "user", "content": PROMPT + question}]
                for question in questions
            ],
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )["input_ids"]

    inputs = []
    # Keep tokenization batched while reporting progress for completed questions.
    batch_size = 64
    with tqdm(
        total=len(records), desc="Tokenizing GSM8K prompts", unit="prompt"
    ) as progress:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            token_ids = tokenize([row["question"] for row in batch])
            for index, (record, ids) in enumerate(
                zip(batch, token_ids, strict=True), start
            ):
                expected, _ = answers(record["answer"])
                if expected is None:
                    raise ValueError(
                        f"Invalid ground-truth answer for GSM8K row {index}"
                    )
                inputs.append(
                    {"id": index, "expected": expected, "prompt_token_ids": ids}
                )
            progress.update(len(batch))
    warmups = [WARMUP_QUESTIONS[i % len(WARMUP_QUESTIONS)] for i in range(warmup_count)]
    return inputs, tokenize(warmups) if warmups else []


def score(inputs, outputs, verify_metrics):
    results = []
    # vLLM returns completions in input order. Strict zip catches a missing result.
    for entry, output in zip(inputs, outputs, strict=True):
        (completion,) = output.outputs
        strict_answer, prediction = answers(completion.text)
        metrics = completion.spec_decode_metrics
        if verify_metrics and metrics is None:
            raise RuntimeError(
                f"vLLM returned no speculative metrics for row {entry['id']}"
            )
        results.append(
            {
                "id": entry["id"],
                "expected": entry["expected"],
                "prediction": prediction,
                "correct": prediction == entry["expected"],
                "strict_correct": strict_answer == entry["expected"],
                "text": completion.text,
                "token_ids": list(completion.token_ids),
                "finish_reason": completion.finish_reason,
                "speculative_decoding": metrics.to_dict()
                if metrics is not None
                else None,
            }
        )
    return results


def summarize(results, elapsed, model_load_seconds):
    tokens = sum(len(row["token_ids"]) for row in results)
    stats = [
        row["speculative_decoding"]
        for row in results
        if row["speculative_decoding"] is not None
    ]
    # Aggregate raw counters across requests before calculating acceptance ratios.
    # Accepted per step counts draft tokens only. Acceptance uses proposed tokens.
    totals = {
        key: sum(row[key] for row in stats)
        for key in (
            "num_spec_steps",
            "num_draft_tokens",
            "num_accepted_draft_tokens",
            "num_verified_draft_tokens",
        )
    }
    accepted_per_step = (
        totals["num_accepted_draft_tokens"] / totals["num_spec_steps"]
        if totals["num_spec_steps"]
        else None
    )
    return {
        "questions": len(results),
        "accuracy": sum(row["correct"] for row in results) / len(results),
        "strict_accuracy": sum(row["strict_correct"] for row in results) / len(results),
        "length_stops": sum(row["finish_reason"] == "length" for row in results),
        "output_tokens": tokens,
        "model_load_seconds": model_load_seconds,
        "generation_seconds": elapsed,
        "output_tokens_per_second": tokens / elapsed,
        "requests_per_second": len(results) / elapsed,
        "speculative_decoding": {
            **totals,
            "accepted_per_step": accepted_per_step,
            "mean_acceptance_length": (
                1 + accepted_per_step if accepted_per_step is not None else None
            ),
            "acceptance_rate": (
                totals["num_accepted_draft_tokens"] / totals["num_draft_tokens"]
                if totals["num_draft_tokens"]
                else None
            ),
        }
        if stats
        else None,
    }


def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def run_mode(run_dir, mode, config, data, speculative):
    import vllm
    from vllm import LLM, SamplingParams

    print(f"vLLM {vllm.__version__} from {vllm.__file__}", flush=True)
    print(
        f"[{mode}] Initializing vLLM for target {config['engine']['model']}", flush=True
    )
    if speculative and speculative["method"] in ("dflash", "tessera_dflash"):
        print(f"[{mode}] DFlash draft checkpoint {speculative['model']}", flush=True)
    start = perf_counter()
    # Startup includes model registry inspection before the GPU workers load weights.
    faulthandler.dump_traceback_later(120)
    try:
        llm = LLM(
            **config["engine"],
            speculative_config=speculative,
            per_request_spec_decode_metrics="summary" if speculative else "none",
            use_tqdm_on_load=True,
        )
    finally:
        faulthandler.cancel_dump_traceback_later()
    load_time = perf_counter() - start
    print(f"[{mode}] Models and engine ready in {load_time:.1f} s", flush=True)
    sampling = config["sampling"]
    # Exercise the engine with short generations before starting the timed run.
    if data["warmup"]:
        print(f"[{mode}] Warming up on {len(data['warmup'])} requests", flush=True)
        llm.generate(
            [{"prompt_token_ids": ids} for ids in data["warmup"]],
            SamplingParams(
                **(sampling | {"max_tokens": min(32, sampling["max_tokens"])})
            ),
            use_tqdm=False,
        )
    hybrid = speculative and speculative["method"] == "tessera_dflash"
    if hybrid:
        llm.collective_rpc("read_tessera_dflash_metrics", kwargs={"reset": True})
    prompts = [{"prompt_token_ids": row["prompt_token_ids"]} for row in data["inputs"]]
    params = SamplingParams(**sampling)
    print(f"[{mode}] Generating answers for {len(prompts)} GSM8K questions", flush=True)
    start = perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=True)
    elapsed = perf_counter() - start
    results = score(data["inputs"], outputs, verify_metrics=speculative is not None)
    # Save token IDs and raw per-request counters for reports and later inspection.
    with (run_dir / f"{mode}.jsonl").open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
    metrics = summarize(results, elapsed, load_time)
    if hybrid:
        (metrics["tessera_dflash"],) = llm.collective_rpc("read_tessera_dflash_metrics")
    print(
        f"[{mode}] Generated {metrics['output_tokens']:,} tokens in {elapsed:.1f} s "
        f"({metrics['output_tokens_per_second']:.1f} output tok/s)",
        flush=True,
    )
    return metrics


def read_token_outputs(run_dir, mode):
    with (run_dir / f"{mode}.jsonl").open(encoding="utf-8") as file:
        return {row["id"]: row["token_ids"] for row in map(json.loads, file)}


def write_report(run_dir, configs, metrics, failures):
    # The first successful non-speculative mode provides the comparison reference.
    baseline_name = next(
        (
            name
            for name in configs
            if name in metrics and metrics[name]["speculative_decoding"] is None
        ),
        None,
    )
    if baseline_name is not None:
        baseline = metrics[baseline_name]
        reference = read_token_outputs(run_dir, baseline_name)
        base_rate = baseline["output_tokens_per_second"]
        for mode, row in metrics.items():
            tokens = read_token_outputs(run_dir, mode)
            row["speedup_vs_baseline"] = (
                row["output_tokens_per_second"] / base_rate if base_rate else None
            )
            # Compare the entire generated token sequence for each question ID.
            row["exact_token_matches_vs_baseline"] = sum(
                reference.get(i) == ids for i, ids in tokens.items()
            )
    save_json(
        run_dir / "summary.json",
        {
            "configs": configs,
            "baseline": baseline_name,
            "results": metrics,
            "failures": failures,
        },
    )
    lines = [
        "# GSM8K offline benchmark",
        "",
        "| Mode | Accuracy | Strict accuracy | Output tok/s | Speedup | Accepted/step | MAL | Acceptance | Exact token matches |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in configs:
        if mode not in metrics:
            log = failures[mode]["log"]
            status = f"Failed ([log]({log}))" if log else "Failed"
            lines.append(f"| {mode} | {status} | — | — | — | — | — | — | — |")
            continue
        row = metrics[mode]
        spec = row["speculative_decoding"] or {}
        accepted = spec.get("accepted_per_step")
        mal = spec.get(
            "mean_acceptance_length", 1 + accepted if accepted is not None else None
        )
        rate = spec.get("acceptance_rate")
        speedup = row.get("speedup_vs_baseline")
        speedup_text = f"{speedup:.2f}x" if speedup is not None else "—"
        matches = (
            f"{row['exact_token_matches_vs_baseline']}/{row['questions']}"
            if baseline_name is not None
            else "—"
        )
        lines.append(
            f"| {mode} | {row['accuracy']:.2%} | {row['strict_accuracy']:.2%} | "
            f"{row['output_tokens_per_second']:.2f} | {speedup_text} | "
            f"{f'{accepted:.2f}' if accepted is not None else '—'} | "
            f"{f'{mal:.2f}' if mal is not None else '—'} | "
            f"{f'{rate:.2%}' if rate is not None else '—'} | {matches} |"
        )
    lines.extend(
        [
            "",
            "MAL (Mean Acceptance Length) includes one target token per speculative step.",
            "`MAL = 1 + Accepted/step`.",
        ]
    )
    hybrids = [(mode, row["tessera_dflash"]) for mode, row in metrics.items()
               if "tessera_dflash" in row]
    if hybrids:
        lines.extend([
            "",
            "## Tessera DFlash",
            "",
            "| Mode | DFlash verified | DFlash accepted | Suffix verified | Suffix accepted | DFlash launches | DFlash query rows | Bypass rounds |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        columns = ("dflash_verified", "dflash_accepted", "suffix_verified",
                   "suffix_accepted", "dflash_launches", "dflash_rows", "bypass_rounds")
        for mode, counters in hybrids:
            lines.append("| " + " | ".join(
                [mode, *(str(counters.get(key, 0)) for key in columns)]
            ) + " |")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def benchmark_configuration(args, run_dir, mode, speculative):
    import torch

    if not torch.cuda.is_available():
        raise ValueError("This benchmark requires a CUDA device visible to PyTorch")
    if args.tensor_parallel_size > torch.cuda.device_count():
        raise ValueError("--tensor-parallel-size exceeds the visible CUDA devices")
    if args.local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if speculative and speculative["method"] == "tessera_dflash" and (
        not args.enforce_eager or args.temperature != 0 or args.tensor_parallel_size != 1
    ):
        raise ValueError("tessera_dflash requires --enforce-eager, greedy sampling and TP=1")
    paths = prepare_assets(args, speculative)
    spec = resolve_configuration(speculative, paths, args)
    # Once the assets are resolved, model and tokenizer loading use local files.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    config = {
        "assets": {key: paths[key] for key in ("gsm8k", "target")},
        "data": {"limit": args.limit, "warmup_requests": args.warmup_requests},
        "engine": {
            "model": paths["target"],
            "async_scheduling": False,
            "enable_prefix_caching": False,
            "generation_config": "vllm",
            **{
                key: getattr(args, key)
                for key in (
                    "dtype",
                    "seed",
                    "max_model_len",
                    "max_num_seqs",
                    "max_num_batched_tokens",
                    "tensor_parallel_size",
                    "gpu_memory_utilization",
                    "enforce_eager",
                )
            },
        },
        "sampling": {
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        },
    }
    common_file = run_dir / "config.json"
    prompts_file = run_dir / "prompts.json"
    # The shell launches a separate process per mode. Share inputs only when
    # dataset selection, engine options, and sampling settings match the first run.
    if common_file.is_file():
        if json.loads(common_file.read_text(encoding="utf-8")) != config:
            raise ValueError("Shared run settings differ; use a new run directory")
        data = json.loads(prompts_file.read_text(encoding="utf-8"))
        print(
            f"[{mode}] Reusing {len(data['inputs'])} prepared GSM8K prompts", flush=True
        )
    else:
        print(f"[{mode}] Preparing GSM8K prompts", flush=True)
        inputs, warmup = prepare_prompts(paths, args.limit, args.warmup_requests)
        longest = max(len(row["prompt_token_ids"]) for row in inputs)
        if longest + args.max_tokens > args.max_model_len:
            raise ValueError(
                f"The longest prompt uses {longest} tokens, leaving too little context"
            )
        data = {"inputs": inputs, "warmup": warmup}
        save_json(prompts_file, data)
        save_json(common_file, config)
    save_json(
        run_dir / f"{mode}.config.json",
        {
            "source": str(args.config.resolve()),
            "speculative_config": spec,
        },
    )
    return run_mode(run_dir, mode, config, data, spec)


def main():
    args = arguments()
    mode, spec, configured_max_num_seqs = load_configuration(args.config)
    if args.max_num_seqs is None:
        args.max_num_seqs = configured_max_num_seqs
    # The parent probes CUDA before starting EngineCore. Workers need a fresh
    # interpreter so they can initialize their own CUDA state.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    # The script's directory contains a vllm namespace that can shadow an
    # editable-install finder. Give the actual package priority in every process.
    checkout = ROOT / "vllm"
    if not (checkout / "vllm" / "__init__.py").is_file():
        raise ValueError(f"Local vLLM package not found in {checkout}")
    sys.path.insert(0, str(checkout))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(checkout), os.environ.get("PYTHONPATH")))
    )
    if args.run_dir is None:
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-")
        run_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=output_dir))
    else:
        run_dir = args.run_dir.expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
    summary = run_dir / "summary.json"
    # Merge this invocation into the report written by earlier modes.
    previous = (
        json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {}
    )
    configs = previous.get("configs", [])
    metrics = previous.get("results", {})
    failures = previous.get("failures", {})
    if mode in configs:
        raise ValueError(f"Config name {mode!r} already used in {run_dir}")
    configs.append(mode)
    try:
        metrics[mode] = benchmark_configuration(args, run_dir, mode, spec)
        save_json(run_dir / f"{mode}.json", metrics[mode])
    except Exception as exc:
        failures[mode] = {"error": str(exc), "log": os.environ.get("GSM8K_CONFIG_LOG")}
        write_report(run_dir, configs, metrics, failures)
        # Preserve the failure status for the shell launcher after writing the report.
        raise
    write_report(run_dir, configs, metrics, failures)
    print(run_dir / "summary.md")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"GSM8K benchmark failed: {exc}")
