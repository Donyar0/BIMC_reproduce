"""Frozen CLIP semantic probes. From repository root:
python scripts/eval_knowledge_e0.py --dataset all

Pilot only: class-name embeddings retrieve phrases from fixed, hand-written
banks. Retrieval is a hypothesis, not ground truth. No support or test image
selects phrases. To use independent descriptions, edit descriptions.json and
pass --descriptions FILE with one dataset. Each row must retain its class name
and contain exactly --k distinct phrases per bank, without the class label.
Use --self-test to exercise the evaluation without torch, weights or data.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np


BANKS = {
    "attribute": "brown feathers|black markings|white patches|a pointed tip|a curved outline|a rough surface|a smooth surface|bright colors|dark stripes|a round shape|a long tail|a short beak|a red crown|a yellow belly|a narrow body|a wide body|a glossy finish|a spotted pattern|a flat surface|a blue back",
    "hierarchy": "a living organism|an animal|a mammal|a bird|a reptile|a fish|an insect|a plant|a tree|a flower|a food item|a vehicle|a household object|a tool|a building|a natural formation|a waterbird|a songbird|a seabird|a bird of prey",
    "scene": "in a forest|on a beach|near a lake|in a wetland|in a garden|in a field|in the mountains|in the sky|on a road|in a city|inside a building|in a kitchen|in a bedroom|at a farm|in the ocean|in a desert|in a park|on a river|in a workshop|in a snowy landscape",
    "relation": "perched on a branch|floating on water|standing on rocks|nesting in a tree|hiding in grass|flying above water|sitting on a wire|clinging to a trunk|surrounded by leaves|resting on sand|held in a hand|placed on a table|attached to a wall|carrying a person|next to a building|inside a container|above a road|under a roof|beside a person|among flowers",
    "action_function": "flying in the air|swimming in water|running on land|hunting for prey|eating seeds|catching fish|digging in soil|climbing trees|singing a song|gathering nectar|walking on land|feeding young|used for transport|used for cooking|used for storage|used for cleaning|providing shelter|providing light|used for cutting|used for recreation",
}
BANKS = {key: value.split("|") for key, value in BANKS.items()}
DATASETS = ("cifar100", "cub200", "miniimagenet")


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def retrieve(names, text, encode, k):
    rows = [{"class": name} for name in names]
    for key, bank in BANKS.items():
        probes = encode(["a photo of a subject, " + item + "." for item in bank])
        ranks = np.argsort(-(text @ probes.T), axis=1, kind="stable")
        for row, rank in zip(rows, ranks):
            row[key] = [bank[j] for j in rank[:k]]
    return rows


def validate(rows, names, k):
    if [row["class"] for row in rows] != names:
        raise ValueError("Description class names/order differ from dataset")
    for row in rows:
        for key in BANKS:
            items = row[key]
            if (not isinstance(items, list) or len(items) != k or
                    not all(isinstance(x, str) and x.strip() for x in items)
                    or len(set(items)) != k):
                raise ValueError((row["class"], key, items))


def shuffle_sources(tasks, seed):
    # Within arrival cohorts: even control prompts never use a future label.
    rng = np.random.default_rng(seed)
    result = np.arange(sum(map(len, tasks)))
    for task in tasks:
        if len(task) < 2:
            raise ValueError("Derangement needs at least two classes per cohort")
        order = rng.permutation(task)
        result[order] = np.roll(order, 1)
    return result


def measure(scores, baseline, labels, tasks, method, out):
    summary = []
    base = len(tasks[0])
    for session, end in enumerate(np.cumsum(list(map(len, tasks)))):
        ix = np.flatnonzero(labels < end)
        y = labels[ix]
        s = scores[ix, :end]
        old = baseline[ix, :end].argmax(1)
        pred = s.argmax(1)
        top = s.max(1, keepdims=True)
        ties = (s == top).sum(1)
        true = s[np.arange(len(y)), y].copy()
        credit = (true == top[:, 0]) / ties
        s[np.arange(len(y)), y] = -np.inf
        rival = s.argmax(1)
        best = s.max(1)
        ok, was = pred == y, old == y
        fixed, broken = ok & ~was, was & ~ok
        novel = y >= base
        def rate(event, mask):
            return float(100 * event[mask].mean()) if mask.any() else None
        summary.append(dict(method=method, session=session, n=len(y),
                            tie_pct=float(100*(ties > 1).mean()), tie_adjusted_acc=float(100*credit.mean()),
                            acc=float(100 * ok.mean()), base_acc=rate(ok, ~novel),
                            novel_acc=rate(ok, novel), novel_to_base=rate(pred < base, novel),
                            base_to_novel=rate(pred >= base, ~novel),
                            true_score=float(true.mean()), rival_score=float(best.mean()),
                            margin=float((true - best).mean()), corrected=int(fixed.sum()),
                            damaged=int(broken.sum()), delta_pp=float(100*(ok.mean()-was.mean()))))
        if out is not None:
            np.savez_compressed(out / f"{method}_s{session:02}.npz", index=ix, label=y,
                                ties=ties, baseline=old, pred=pred, rival=rival, true_score=true,
                                rival_score=best, margin=true-best)
    return summary


def evaluate(names, tasks, x, y, text, rows, encode, lengths, args, out):
    validate(rows, names, args.k)
    if not np.array_equal(np.concatenate(tasks), np.arange(len(names))):
        raise ValueError("Expected consecutive session labels")
    if not np.array_equal(np.unique(y), np.arange(len(names))):
        raise ValueError("Unexpected test labels")
    baseline = x @ text.T
    detail = out / "samples" if args.samples else None
    if detail:
        detail.mkdir()
    stats = measure(baseline, baseline, y, tasks, "classname", detail)
    audit = []
    identity = np.arange(len(names))
    controls = [("matched", identity)] + [
        (f"shuffle{i}", shuffle_sources(tasks, args.seed+i)) for i in range(args.shuffles)]
    for key in BANKS:
        desc = [", ".join(row[key]) for row in rows]
        for control, src in controls:
            # One vector per class. Descriptor-only shuffled scores can reuse columns.
            for mode in ("only", "added"):
                method = f"{key}_{mode}_{control}"
                prompts = ["a photo of a " + (names[c] if mode == "added" else "subject")
                           + ", " + desc[j] + "." for c, j in enumerate(src)]
                tokens = lengths(prompts)
                for c, j in enumerate(src):
                    audit.append(dict(method=method, class_id=c, source_id=int(j),
                                      tokens=int(tokens[c]), changed=desc[c] != desc[j],
                                      prompt=prompts[c]))
                if mode == "only":
                    if control == "matched":
                        only_scores = x @ encode(prompts).T
                    scores = only_scores[:, src]
                else:
                    scores = x @ encode(prompts).T
                result = measure(scores, baseline, y, tasks, method, detail)
                stats.extend(result)
                print(method, "Final %.2f" % result[-1]["acc"], flush=True)
    save_csv(out / "sessions.csv", stats)
    save_csv(out / "prompts.csv", audit)
    summary = []
    for method in dict.fromkeys(r["method"] for r in stats):
        group = [r for r in stats if r["method"] == method]
        prompts = [r for r in audit if r["method"] == method]
        summary.append(dict(method=method, final=group[-1]["acc"],
                            avg=float(np.mean([r["acc"] for r in group])),
                            final_tie_adjusted=group[-1]["tie_adjusted_acc"],
                            final_tie_pct=group[-1]["tie_pct"],
                            final_delta_pp=group[-1]["delta_pp"],
                            distinct_prompts=len(set(r["prompt"] for r in prompts)) if prompts else len(names),
                            changed_fraction=float(np.mean([r["changed"] for r in prompts])) if prompts else 0,
                            mean_tokens=float(np.mean([r["tokens"] for r in prompts])) if prompts else None))
    save_csv(out / "summary.csv", summary)
    return stats


def run(dataset, args):
    import random
    import torch
    import torch.nn.functional as F
    from eval_clip_failure import (config, features, DatasetManager, clip,
                                   load_clip_to_cpu, PROMPT)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cfg = config(dataset, args)
    dm = DatasetManager(cfg)
    names = [n.replace("_", " ").replace("-", " ") for n in dm.class_names]
    tasks = dm.class_index_in_task
    expected = [100]+[10]*10 if dataset == "cub200" else [60]+[5]*8
    if list(map(len, tasks)) != expected:
        raise ValueError("Unexpected dataset schedule")
    z = features(dm, cfg, args)
    if not np.array_equal(z["test_y"], dm.test_targets):
        raise ValueError("Test cache order mismatch")
    model = load_clip_to_cpu(cfg).float().eval().requires_grad_(False).to(args.device)

    @torch.inference_mode()
    def encode(prompts):
        tokens = clip.tokenize(prompts)
        return torch.cat([F.normalize(model.encode_text(t.to(args.device)).float(), dim=-1).cpu()
                          for t in tokens.split(args.batch)]).numpy()

    def lengths(prompts):
        return (clip.tokenize(prompts).argmax(1) + 1).tolist()

    text = z["text"]
    check = encode([PROMPT.format(n) for n in names])
    if not np.allclose(check, text, atol=1e-4):
        raise ValueError("Cached class prompts differ from current encoder. Try --rebuild-cache")
    rows = (json.loads(Path(args.descriptions).read_text(encoding="utf8"))
            if args.descriptions else retrieve(names, text, encode, args.k))
    out = Path(args.output) / dataset / datetime.now().strftime("seed_" + str(args.seed) + "_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(dataset, out, flush=True)
    dump(out / "descriptions.json", rows)
    dump(out / "metadata.json", dict(args=vars(args), dataset=dataset, banks=BANKS,
         source="user" if args.descriptions else "class_text_retrieval",
         baseline=PROMPT, sizes=list(map(len, tasks)), protocol="zero-shot expanding labels"))
    evaluate(names, tasks, z["test"], z["test_y"], text, rows, encode, lengths, args, out)
    print("Completed", out, flush=True)


def self_test(args):
    from tempfile import TemporaryDirectory
    from hashlib import sha256
    def encode(prompts):
        x = np.array([list(sha256(p.encode()).digest()) for p in prompts], dtype=float)-128
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    names = list("abcdef")
    tasks = [np.arange(3), np.arange(3, 6)]
    text = encode(names)
    y = np.arange(6)
    src = shuffle_sources(tasks, 1)
    assert np.all(src != y) and np.all(src//3 == y//3)
    ties = measure(np.ones((6, 6)), np.eye(6), y, tasks, "ties", None)[-1]
    assert ties["tie_pct"] == 100 and np.isclose(ties["tie_adjusted_acc"], 100/6)
    flipped = text.copy()
    flipped[[0, 4]] = flipped[[4, 0]]
    test = measure(flipped @ text.T, np.eye(6), y, tasks, "test", None)[-1]
    assert test["damaged"] == 2 and test["corrected"] == 0
    assert np.isclose(test["novel_to_base"], 100/3)
    with TemporaryDirectory() as folder:
        args.samples = True
        out = Path(folder)
        rows = retrieve(names, text, encode, args.k)
        stats = evaluate(names, tasks, text, y, text, rows, encode,
                         lambda p: list(map(len, p)), args, out)
        assert stats[0]["acc"] == stats[1]["acc"] == 100
        assert len(stats) == 2*(1+2*len(BANKS)*(1+args.shuffles))
        for row in stats:
            assert np.isclose(row["delta_pp"], 100*(row["corrected"]-row["damaged"])/row["n"])
        with np.load(out / "samples/classname_s00.npz") as data:
            assert np.all(data["margin"] > 0) and len(data["index"]) == 3
    print("Self-test passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=(*DATASETS, "all"), default="all")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--backbone", default="ViT-B/16")
    p.add_argument("--cache-dir", default="output/clip_failure_cache")
    p.add_argument("--output", default="output/knowledge_e0")
    p.add_argument("--data-root")
    p.add_argument("--descriptions")
    p.add_argument("--samples", action="store_true", help="Save per-session sample diagnostics")
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--self-test", action="store_true")
    for name, default in dict(k=3, seed=1, workers=4, batch=64, shuffles=3).items():
        p.add_argument("--"+name, type=int, default=default)
    args = p.parse_args()
    if not 1 <= args.k <= min(map(len, BANKS.values())) or args.shuffles < 1:
        p.error("Invalid k or shuffles")
    if args.batch < 1 or args.workers < 0 or args.seed < 0:
        p.error("Invalid batch, workers or seed")
    if args.self_test:
        self_test(args)
    else:
        if args.dataset == "all" and (args.descriptions or args.data_root):
            p.error("Choose one dataset for custom descriptions or data root")
        for dataset in DATASETS if args.dataset == "all" else [args.dataset]:
            run(dataset, args)
