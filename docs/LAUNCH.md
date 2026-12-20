# SplatSqueeze — Sales Message, Launch Targets, and Kill Criterion

## Sales message (one paragraph, for a developer community)

> I built **SplatSqueeze**, a one-command compressor for 3DGS PLY files. Point it at a trained or scanned `.ply` and get a smaller PlayCanvas `.compressed.ply` that opens in SuperSplat and the PlayCanvas engine, plus a JSON report that proves the output decoded correctly. On the bundled SH3 sample, `--preset web` cuts 2.91 MB to 183 KB (16.28x, −93.86%); `--preset quality` keeps full SH3 and still cuts 4.06x. It ships with a pinned CUDA 12.8 + PyTorch Dockerfile and CPU fallback, so you do not assemble PyTorch, CUDA, and splat libraries yourself. Presets cover web, balanced, and quality exports; `check` and exit codes make it usable in a batch script or CI. It is a one-time **$149 per seat**; your compute is separate. The bundled sample runs in minutes. If you export 3DGS assets more than once a week, try it on one of your scenes and tell me where it breaks.

## First 5 targets (places and people to show it to first)

1. **SuperSplat Discord** (invite linked from the `playcanvas/supersplat` GitHub README and PlayCanvas blog): ask 3DGS creators and the PlayCanvas/SuperSplat maintainers to try one scene that is slow to upload. This is the highest-fit audience because `.compressed.ply` is native to their editor and engine.
2. **r/GaussianSplatting** on Reddit: post the before/after table and the bundled sample, and ask for one real SH3 PLY to test. This is where independent 3DGS practitioners and freelancers gather.
3. **PlayCanvas forum, Gaussian Splatting category** (`forum.playcanvas.com`): target web developers shipping splat viewers. Ask what they currently use for multi-scene pipelines and offer a free run on one of their assets.
4. **SuperSplat GitHub Discussions** (`github.com/playcanvas/supersplat/discussions`): share the CLI, the format notes, and the validation report; ask the maintainers whether a batch-friendly compressed-PLY path is useful to their users.
5. **gsplat community** (`github.com/nerfstudio-project/gsplat`, issues/discussions): target teams training and exporting 3DGS who complain about PLY size. Ask one pipeline owner to run the Docker image on a training export and report the report JSON and timing.

### Outreach checklist (for each conversation)

- Ask for their scene: splat count, SH degree, input size, source trainer.
- Run SplatSqueeze with `web`, `balanced`, and `quality`; ask which output they would ship.
- Ask one question only: "Would you pay $149 one-time for this today: yes or no?" Record the answer and any price objection.
- Do not count friends, the maintainers of the free tools, or anyone who has not seen their own output.

## Kill criterion

**Primary:** stop if, within **5 business days** of showing the tool to **20 targeted 3DGS users or teams**, fewer than **3** say they would pay **$149 one-time** after running their own PLY (or fewer than 3 pre-orders at that price).

**Secondary:** stop if fewer than 4 of the first 5 trial users who accept help succeed in producing a validated compressed output in under 10 minutes without help (that is, 2 or more fail).

Record every conversation in a sheet with: name, role, scene size, preset result, validation OK, would pay (yes/no), and quoted price. If the primary or secondary criterion fails, stop selling and do not invest in SOG/SPZ or a GUI.

## Pricing rationale

- One-time **$149 per seat**, including 1.0.x updates.
- At the stated market rate of $30/hour for 3DGS pipeline setup, the price equals under 5 hours of work. A freelancer typically bills 4–8 hours ($120–$240) to assemble a comparable export pipeline.
- One property scan is quoted at $300–$800, so the price is below half of one scan's value.
- Buyer's compute cost (own GPU, electricity, or rented GPU hours) is separate and is not included in the price.
