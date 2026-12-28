import json, os
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)  # notes.py, meta.json and manifest.tsv sit next to this script
exec(open('notes.py').read())
root = os.path.normpath(os.path.join(here, "..", "..", "..", "papers"))
m = {p['id']: p for p in json.load(open('meta.json'))}
titles = {
 "01-hybrid-linear-backbones": "Hybrid linear-attention backbones (cost and memory)",
 "02-sparse-attention": "Native and trainable sparse attention, index and route reuse (cost and memory)",
 "03-learned-local-global-routing": "Learned local/global routing: the closest rivals to the Scope Planner",
 "04-summaries-and-kv-compression": "Segment summaries and KV/state compression (GLOBAL mode, serving)",
 "05-adaptive-compute-looping-moe": "Adaptive compute: skipping, looping, MoE (wasted compute per token)",
 "06-memory-and-hallucination": "Memory layers and hallucination theory",
}
rows = [l.rstrip('\n').split('\t') for l in open('manifest.tsv')]
out = ["# Paper library for Skimmer", "",
 "Downloaded 2026-12-28 from arXiv (export.arxiv.org). All entries are preprints unless noted. BibTeX: [../docs/research/references.bib](../docs/research/references.bib). Review: [../docs/research/2026-12-28-literature-review.md](../docs/research/2026-12-28-literature-review.md).", "",
 "**Relevance** to Skimmer: H = must read and cite, M = cite or borrow a detail, L = background. **[F]** = full text read; others screened by title and abstract.", ""]
missing = []
for cat, title in titles.items():
    out += [f"## {cat}: {title}", "", "| ID | Title | First author, date | Rel. | Takeaway | File |", "|---|---|---|---|---|---|"]
    for i, c, f in rows:
        if c != cat: continue
        p = m[i]; rel, note = N[i]; path = os.path.join(root, c, f)
        ok = os.path.exists(path)
        if not ok: missing.append(i)
        link = f"[pdf]({c}/{f.replace(' ', '%20')})" if ok else "missing"
        out.append(f"| [{i}](https://arxiv.org/abs/{i}) | {p['title'].replace('|','/')} | {p['authors'][0]}, {p['date']} | {rel} | {note.replace('|','/')} | {link} |")
    out.append("")
out += ["## Already in the project root", "", "- `NIPS-2017-attention-is-all-you-need-Paper.pdf`: the original Transformer.",
        "- `Language Models Can Control Their Own Attention.pdf`: same paper as 2609.02737.", "- `Dream-RSI.pdf`: user-added paper.", ""]
open(os.path.join(root, "README.md"), "w").write("\n".join(out))
print("missing:", missing)
