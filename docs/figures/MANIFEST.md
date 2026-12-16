# MORPH Figure Archive

Rendered PNG previews live at the top of `docs/figures/` for quick browsing
(one file per diagram, no `-1` suffixes). TikZ sources, PDFs, and LaTeX sidecar
files (`.aux`, `.log`) are grouped by topic.

## Topic Index

| Topic | Diagrams | Preview |
|---|---|---|
| Branding | — | `hydra.png` |
| Architecture | [MORPH overview](architecture/morph_overview.tex), [MORPH block](architecture/morph_block.tex), [TUL mechanism](architecture/tul_mechanism.tex) (simple, README), [TUL mechanism, detailed](architecture/tul_mechanism_detailed.tex) (train-only heads, pointer, DITTO, code notes; PDF only), [TUL results](architecture/tul_results.tex) | `morph_overview.png`, `morph_block.png`, `tul_mechanism.png`, `tul_results.png` |
| Attention | [Attention stack](attention/morph_attention.tex) | `morph_attention.png` |
| Embeddings | [Hybrid embeddings](embeddings/morph_embeddings.tex) | `morph_embeddings.png` |
| Memory | [Memory behavior](memory/morph_memory.tex), [Context coverage](memory/morph_context_coverage.tex) | `morph_memory.png`, `morph_context_coverage.png` |
| TUL | [State count and moving attention](architecture/plot_tul_wave.py) | [December 15 results](tul-wave-2026-12-15.png) |
| TUL | [Selection and loss by position](architecture/plot_tul_focus.py) | [December 16 results](tul-focus-2026-12-16.png) |
| TUL | [Late writes and 16-hop answers](architecture/plot_tul_writes.py) | [December 16 cache substitutions](tul-writes-2026-12-16.png) |
| Sparsity & routing | [CMS lifecycle](sparsity-routing/morph_cms_lifecycle.tex) | `morph_cms_lifecycle.png` |
| Deployment | [Deploy stack](deployment/morph_deploy_stack.tex) | `morph_deploy_stack.png` |

## Regeneration

To render the TUL charts from the Parcae filings, run these commands at the MORPH root.

```sh
python docs/figures/architecture/plot_tul_wave.py /home/wolfe/clones/parcae/parcae-wt-pcalm/docs/experiments/results docs/figures/tul-wave-2026-12-15.png
python docs/figures/architecture/plot_tul_focus.py /home/wolfe/clones/parcae/parcae-wt-pcalm/docs/experiments/results docs/figures/tul-focus-2026-12-16.png
python docs/figures/architecture/plot_tul_writes.py /home/wolfe/clones/parcae/parcae-wt-pcalm/docs/experiments/results/2026-12-16-late-writes-on-remaining-bindings docs/figures/tul-writes-2026-12-16.png
```

Run from the folder that contains the target `.tex` so LaTeX writes sidecars
next to the source, then emit a single PNG into `docs/figures/`:

```bash
cd docs/figures/<topic>
pdflatex -interaction=nonstopmode -halt-on-error <name>.tex
pdftoppm -png -r 200 -singlefile <name>.pdf ../<name>
```

Use `-singlefile` so previews are named `<name>.png`, not `<name>-1.png`.
The TUL figures (`tul_mechanism`, `tul_results`) render at `-r 220`, as their `.tex`
headers state; `tul_mechanism_detailed` keeps no PNG preview.
Do not keep both an old `<name>.png` and a newer `<name>-1.png`.

Deprecated: `architecture/tul_overview_deprecated.tex` (old stack dump) → use
`tul_mechanism.tex` / `tul_mechanism.png`. The stale preview `tul_overview.png`
may remain until cleaned; do not point new docs at it.

When editing captions, prefer content-sized boxes (`text width` + `inner sep`)
over fixed `minimum height` panels, and place border labels with a white fill
above the border — text renames must not clip.
