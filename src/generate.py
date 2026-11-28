"""Run confidence methods on a data split and save results to results/<split>/<method>.jsonl"""

# ------------------- Imports & args -------------------
import argparse
import json
import os
import time
import torch
from model import *
import platform
from datetime import datetime
import transformers

METHODS = ["tokprob", "verbal", "ptrue", "samples"]

def parse_args():
    p = argparse.ArgumentParser(description="Run confidence methods on a data split.")
    p.add_argument("--split", required=True, choices=["pilot", "calib", "test"])
    p.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    p.add_argument("--n_samples", type=int, default=10)
    p.add_argument("--seed", type=int, default=18)
    p.add_argument("--limit", type=int, default=None, help="only use the first N questions (for quick tests)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="results")
    return p.parse_args()

# ============ File helpers ============
def load_split(data_dir, split):
    filepath = data_dir + '/' + split + '.jsonl'
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                data.append(record)
    return data

def load_done(path): # existing results → {id: record}  (for resuming)
    if not os.path.exists(path):
        return {}
    data = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                data[record["id"]] = record
    return data

def append_jsonl(path, records): # append + flush after every batch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()

def log_run(args, out):
    # Appends this run's settings to results/<split>/run_log.jsonl.
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "methods": args.methods,
        "limit": args.limit,
        "seed": args.seed,
        "n_samples": args.n_samples,
        "model_id": MODEL_ID,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0),
        # Keep these in sync with the values used in model.py / generate.py
        "max_prefill_tokens": 1500,
        "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
        "verbal_max_new_tokens": 6,
        "samples_max_new_tokens": 256,
    }
    append_jsonl(os.path.join(out, "run_log.jsonl"), [entry])
    print("logged run config:", entry["timestamp"])

# ============ One function per method ============
def run_tokprob(cm, rows, path):
    done = load_done(path)
    todo = [r for r in rows if r["id"] not in done]
    print(f"[tokprob] {len(done)} already done, {len(todo)} to go")
    if not todo:
        return

    letters = ["A", "B", "C", "D"]

    todo_prompts = []
    todo_prompt_lens = []
    for row in todo:
        prompt = token_prob_formatter(row["question"], row["choices"], row["subject"])
        todo_prompts.append(prompt)
        prompt_len = len(cm.tok(cm.render(prompt, prefill="Answer:"), add_special_tokens=False)["input_ids"])
        todo_prompt_lens.append(prompt_len)

    batches = make_batches(todo_prompt_lens, max_tokens=1500)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.time()
    n_done = 0

    for b, batch in enumerate(batches):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()

        out = cm.batch_option_probs([todo_prompts[i] for i in batch], cm.letter_map)
        records = []
        for i, r in zip(batch, out):
            best = max(range(len(r["probs"])), key=lambda k: r["probs"][k])
            records.append({"id": todo[i]["id"], "pred": letters[best], "conf": r["probs"][best],
                    "probs": r["probs"], "mass": r["mass"]})
        append_jsonl(path, records)
        n_done += len(batch)
        print(f"[tokprob] {n_done}/{len(todo)}  batch {b+1}/{len(batches)}  bs={len(batch)}  "
                f"{time.time()-t:.2f}s  peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB")


    torch.cuda.synchronize(); elapsed = time.time() - t0
    print(f"{elapsed:.1f} s total, {elapsed/len(todo_prompts):.3f} s/question")
    print(f"peak memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")


    

def run_vc(cm, rows, preds, path): 
    done = load_done(path)
    todo = [r for r in rows if r["id"] not in done]
    print(f"[vc] {len(done)} already done, {len(todo)} to go")
    if not todo:
        return

    todo_prompts = []
    todo_prompt_lens = []
    todo_ids = []
    for row in todo: 
        prompt = verb_conf_formatter(row["question"], row["choices"], row["subject"])  
        todo_prompts.append(prompt)
        todo_ids.append(row["id"])
        prompt_len = len(cm.tok(cm.render(prompt, prefill=f"Predicted Answer: {preds[row['id']]}\nConfidence:"), add_special_tokens=False)["input_ids"])
        todo_prompt_lens.append(prompt_len)

    batches = make_batches(todo_prompt_lens, max_tokens=1500)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.time()
    n_done = 0

    for b, batch in enumerate(batches):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()

        batch_prompts = [todo_prompts[i] for i in batch]
        batch_ids = [todo_ids[i] for i in batch]
        batch_preds = [preds[i] for i in batch_ids]

        out = cm.batch_verb_conf(batch_prompts, batch_preds)
        records = []
        for k, r in enumerate(out):
            records.append({"id": batch_ids[k], "pred_used": batch_preds[k], "raw_text": r, "conf": parse_vc(r)})
        append_jsonl(path, records)
        n_done += len(batch)
        print(f"[vc] {n_done}/{len(todo)}  batch {b+1}/{len(batches)}  bs={len(batch)}  "
                f"{time.time()-t:.2f}s  peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB")


    torch.cuda.synchronize(); elapsed = time.time() - t0
    print(f"{elapsed:.1f} s total, {elapsed/len(todo_prompts):.3f} s/question")
    print(f"peak memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
    
def run_ptrue(cm, rows, preds, path):
    done = load_done(path)
    todo = []
    todo_preds = []
    for row in rows:
        if row["id"] not in done:
            todo.append(row)
            todo_preds.append(preds[row["id"]])
    
    print(f"[ptrue] {len(done)} already done, {len(todo)} to go")
    if not todo:
        return


    todo_prompts = []
    todo_prompt_lens = []
    for row, pred in zip(todo, todo_preds):
        prompt = p_true_formatter(row["question"], row["choices"], row["subject"], pred)
        todo_prompts.append(prompt)
        prompt_len = len(cm.tok(cm.render(prompt, prefill="Answer:"), add_special_tokens=False)["input_ids"])
        todo_prompt_lens.append(prompt_len)

    batches = make_batches(todo_prompt_lens, max_tokens=1500)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.time()
    n_done = 0

    for b, batch in enumerate(batches):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()

        out = cm.batch_option_probs([todo_prompts[i] for i in batch], cm.tf_map)
        records = []
        for i, r in zip(batch, out):
            records.append({"id": todo[i]["id"], "ptrue": r["probs"][0], "mass": r["mass"], "pred_used": todo_preds[i]})
        append_jsonl(path, records)
        n_done += len(batch)
        print(f"[ptrue] {n_done}/{len(todo)}  batch {b+1}/{len(batches)}  bs={len(batch)}  "
                f"{time.time()-t:.2f}s  peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB")

    torch.cuda.synchronize(); elapsed = time.time() - t0
    print(f"{elapsed:.1f} s total, {elapsed/len(todo_prompts):.3f} s/question")
    print(f"peak memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")


    
def run_samples(cm, rows, preds, path, n_samples, seed):
    done = load_done(path)
    todo = []
    todo_preds = []
    for row in rows:
        if row["id"] not in done:
            todo.append(row)
            todo_preds.append(preds[row["id"]])
    
    print(f"[reasoning samples] {len(done)} already done, {len(todo)} to go")
    if not todo:
        return


    todo_prompts = []
    for row in todo:
        prompt = reasoning_formatter(row["question"], row["choices"], row["subject"])
        todo_prompts.append(prompt)

    idx = {r["id"]: k for k, r in enumerate(rows)}

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.time()
    n_done = 0

    for row, prompt, pred in zip(todo, todo_prompts, todo_preds):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()

        q_seed = seed * 100_000 + idx[row["id"]] * n_samples

        out = cm.reasoning_samples(prompt, n_samples, q_seed)
        answers = [parse_rs(s) for s in out["texts"]]
        n_parsed = sum(a is not None for a in answers)
        n_match = sum(a == pred for a in answers)
        conf = n_match / n_parsed if n_parsed > 0 else None

        record = {"id": row["id"], "answers": answers, "conf": conf, "pred_used": pred, "texts": out["texts"], "n_gen": out["n_gen"]}

        append_jsonl(path, [record])
        n_done += 1

        avg = (time.time() - t0) / n_done
        eta_h = avg * (len(todo) - n_done) / 3600
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"[samples] {n_done}/{len(todo)}  {time.time()-t:.1f}s  peak={peak:.2f}GB  avg={avg:.1f}s/q  eta={eta_h:.1f}h")

    torch.cuda.synchronize(); elapsed = time.time() - t0
    print(f"{elapsed:.1f} s total, {elapsed/len(todo_prompts):.3f} s/question")
    print(f"peak memory: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")

# ============ Main ============
def main():
    args = parse_args()
    rows = load_split(args.data_dir, args.split)
    if args.limit:
        rows = rows[: args.limit]
    print(f"split={args.split}  questions={len(rows)}  methods={args.methods}")

    cm = ConfidenceModel() # loads the model; the memory check runs here
    out = os.path.join(args.out_dir, args.split)
    log_run(args, out)

    tokprob_path = os.path.join(out, "tokprob.jsonl")

    if "tokprob" in args.methods:
        run_tokprob(cm, rows, tokprob_path)

    if any(m in args.methods for m in ("verbal", "ptrue", "samples")):
        preds = {qid: rec["pred"] for qid, rec in load_done(tokprob_path).items()}
        missing = [r["id"] for r in rows if r["id"] not in preds]
        if missing:
            raise RuntimeError(f"{len(missing)} questions missing tokprob predictions "
                            f"(e.g. {missing[0]}). Run --methods tokprob first.")
    
    if "verbal" in args.methods:
        run_vc(cm, rows, preds, os.path.join(out, "verbal.jsonl"))
    
    if "ptrue" in args.methods:
        run_ptrue(cm, rows, preds, os.path.join(out, "ptrue.jsonl"))

    if "samples" in args.methods:
        run_samples(cm, rows, preds, os.path.join(out, "samples.jsonl"), args.n_samples, args.seed)

if __name__ == "__main__":
    main()