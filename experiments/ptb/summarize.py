"""
Collect results of all runs (``<runs_dir>/*/results.json``) into one table (markdown), together with the baselines.

Usage::

    python summarize.py <runs_dir> <baselines.json> [prefix ...]
"""
import glob
import json
import os
import sys


def fmt(x):
    return f"{100 * x:.1f}"


def main(runs_dir, baselines_file, *prefixes):
    rows = []
    for f in sorted(glob.glob(os.path.join(runs_dir, "*", "results.json"))):
        name = os.path.basename(os.path.dirname(f))
        if prefixes and not any(name.startswith(p) for p in prefixes):
            continue
        with open(f) as fh:
            r = json.load(fh)
        fin = r["final"]
        rows.append((name, r, fin))
    print("| run | input | D | M | maps | best ep | dev LL/word | WSJ10 F1 (init) | WSJ10 F1 | WSJ10 sent-F1 | "
          "WSJ10 sent-F1 (Kim) | test F1 | dev F1 | dev MBR F1 |")
    print("|" + "---|" * 14)
    for name, r, fin in rows:
        a = r["args"]
        emb = os.path.basename(a["emb"]).replace(".pkl", "")
        mbr = fmt(fin["dev_mbr"]["corpus_f1"]) if "dev_mbr" in fin else "-"
        print(f"| {name} | {emb} | {a['dim']} | {a.get('components', 'neural')} | {'fixed' if a.get('fixed_maps') else 'learned'} | "
              f"{fin['best_epoch']} | {fin['dev']['ll_per_word']:.2f} | {fmt(fin['wsj_all_init']['corpus_f1'])} | "
              f"{fmt(fin['wsj_all']['corpus_f1'])} | {fmt(fin['wsj_all']['sentence_f1'])} | "
              f"{fmt(fin['wsj_all'].get('sentence_f1_kim', float('nan')))} | {fmt(fin['test']['corpus_f1'])} | {fmt(fin['dev']['corpus_f1'])} | {mbr} |")
    with open(baselines_file) as fh:
        b = json.load(fh)
    print()
    print("| baseline | WSJ10 F1 | WSJ10 sent-F1 | WSJ10 sent-F1 (Kim) | test F1 | dev F1 |")
    print("|---|---|---|---|---|---|")
    for k in b["wsj_all"]:
        if k == "n":
            continue
        print(f"| {k} | {fmt(b['wsj_all'][k]['corpus_f1'])} | {fmt(b['wsj_all'][k]['sentence_f1'])} | "
              f"{fmt(b['wsj_all'][k].get('sentence_f1_kim', float('nan')))} | {fmt(b['test'][k]['corpus_f1'])} | {fmt(b['dev'][k]['corpus_f1'])} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
