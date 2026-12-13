"""Zero-shot HellaSwag continuation scoring on the first 256 validation examples."""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
from datasets import load_dataset
from lm_eval.tasks.hellaswag.utils import process_docs
from transformers import AutoTokenizer

from run_fp8 import Engine, ARTIFACT, MODEL, prepare


def examples(batch_size):
    docs, candidates, data = prepare(batch_size)
    return docs, candidates, data


def score(model, data):
    scores = []
    for ids, owners, positions, targets in data:
        # Causal attention makes trailing right padding invisible to scored tokens.
        logits = model(ids, (owners, positions))
        loss = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")
        sums = torch.zeros(len(ids), device=ids.device)
        scores.append(sums.scatter_add_(0, owners, -loss))
    return torch.cat(scores)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark-results.json"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    docs, rows, _ = examples(16)
    gold = torch.tensor(docs["gold"])
    lengths = torch.tensor([length for _, _, length in rows])
    scored_tokens = sum(len(tokens) - prefix for tokens, prefix, _ in rows)
    report = dict(gpu=torch.cuda.get_device_name(), samples=len(gold), candidates=len(rows),
                  fewshot=0, scored_tokens=scored_tokens, results=[])
    for precision in ("fp16", "fp8"):
        model = Engine(ARTIFACT.parent / (precision + "-onnx") / "model.onnx")
        # Check one ending token by token through the normal next-token API.
        tokens, prefix, _ = rows[0]
        reference = 0.0
        for j in range(prefix, len(tokens)):
            ids = torch.tensor([tokens[:j]], device="cuda")
            logits = model(ids)
            reference += logits.float().log_softmax(-1)[0, tokens[j]].item()
        baseline = None
        for size in (16, 32, 64):
            _, _, data = examples(size)
            score(model, data)  # Warm every shape, including Triton compilation.
            torch.cuda.synchronize()
            times = []
            for _ in range(args.repeats):
                begin = time.perf_counter()
                scores = score(model, data)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - begin)
            scores = scores.cpu()
            if not scores.isfinite().all():
                raise ValueError("Nonfinite candidate score")
            token_counts = torch.tensor([len(ids) - prefix for ids, prefix, _ in rows])
            reference_error = abs(scores[0].item() - reference) / token_counts[0].item()
            if reference_error > 0.15:
                raise ValueError(f"Single-ending reference differs by {reference_error} nats/token")
            if baseline is None:
                baseline = scores.clone()
            max_delta = ((scores - baseline).abs() / token_counts).max().item()
            predictions = (scores / lengths).reshape(-1, 4).argmax(1)
            changes = (predictions != (baseline / lengths).reshape(-1, 4).argmax(1)).sum().item()
            correct = (predictions == gold).sum().item()
            acc = correct / len(gold)
            seconds = statistics.median(times)
            row = dict(precision=precision, batch_size=size, seconds=times, median=seconds,
                       correct=correct, questions_per_second=len(gold)/seconds,
                       scored_tokens_per_second=scored_tokens/seconds, acc_norm=acc,
                       reference_error_per_token=reference_error, max_batch_delta_per_token=max_delta,
                       changed_answers_vs_16=changes)
            report["results"].append(row)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(row, flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
