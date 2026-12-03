# Build the LeanNiche methods note

Install Git, uv, Pandoc 3.14 with its matching pandoc-crossref 0.3.26b release,
and XeLaTeX. The pinned Template renderer uses Python 3.14 or later. The Lean
and Python checks in the setup guide use their own environment.
[Renderer prerequisites](https://github.com/docxology/template/blob/87704feae0a4490ef7dad9c931d268e8c30273c2/docs/usage/output-formats.md)
· [Native verification](deployment.md)

From a clean LeanNiche checkout, put a detached copy under the pinned
renderer. Run both stages so the rendered files travel with their validation
and provenance reports.

```sh
project_root="$(git rev-parse --show-toplevel)"
work_directory="$(mktemp -d)"
renderer="$work_directory/template"
git clone https://github.com/docxology/template.git "$renderer"
git -C "$renderer" checkout --detach 87704feae0a4490ef7dad9c931d268e8c30273c2
mkdir -p "$renderer/projects/working"
project_copy="$renderer/projects/working/lean_niche"
git clone --no-hardlinks "$project_root" "$project_copy"
git -C "$project_copy" checkout --detach "$(git -C "$project_root" rev-parse HEAD)"

cd "$renderer"
uv sync --locked --no-dev
uv run --no-sync python scripts/pipeline/stage_03_render.py --project working/lean_niche
uv run --no-sync python scripts/pipeline/stage_04_validate.py --project working/lean_niche
```

Keep the registered checkout directory named `lean_niche`. The renderer uses
that name for the project-specific combined PDF checked by Stage 04.

Open `output/pdf/lean_niche_combined.pdf` and `output/web/index.html` within
`"$project_copy"`. Look for the exact models, runtime evidence, interpretation
and limits, and both bibliography entries. `output/reports/validation_report.json`
and `output/reports/rendered_provenance.json` record validation and the
inputs for those readers. Reproduce any individual proof claim with the native
compiler checks. [Manuscript sections](manuscript/README.md)
