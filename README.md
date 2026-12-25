# When do separate key and value tests miss a joint effect?

**A reproducible case study of attention interventions in Qwen3-4B-Instruct-2507.**

A table says Nick's code is **F**. Replace the source token with a candidate for **Y**, and ask for Nick's code. Can an observer predict the result of replacing the key and value together from tests that replace them separately?

In one deliberately constructed example, three inputs agree on all **30 isolated scores** after FP16 export. With the rest of the cache fixed, their joint answers are **Y, F, F**. Recomputing the downstream context makes all three answer **Y**.

![Isolated observations and joint outcomes](result.svg)

[Run the example](#run-the-example) · [Read the experiment](#the-experiment) · [Inspect the search](search.py) · [Explore in Workbench](#explore-in-workbench)

## Run the example

Use Python 3.10+ from this directory. The archive demo and verifier use only the standard library and run offline.

```bash
python -I -B demo.py
python -I -B demo.py --format FP32 --scores
python -I -B demo.py --case Mike
python -I -B verify.py
```

The first command reads the archived Nick example at angle 0.58, layout 0. The second exposes the differences hidden by rounding. Use `--case all` to inspect all 24 settings, or `--case Nick --angle 0.50 --layout 0 --format D2` for a partial collision. The verifier checks the pinned archive, 72 input arms, 720 readouts, 3,456 layer measurements and the expected focus cases.

## The experiment

1. **Fix the question.** Use a small lookup table and hold the answer prefix (`Nick:` or `Mike:`) fixed. Score the next token at the colon. Each candidate token includes a leading space.
2. **Construct three source inputs.** T is the actual embedding of the replacement word. P and M are continuous embeddings found by a targeted gradient search. Each has the same nearest vocabulary embedding as T. Each input produces its own keys and values by a forward pass.
3. **Collect isolated observations.** Keep the other cache entries fixed. Take six raw logits for each of five conditions, one baseline, two key-only substitutions and two value-only substitutions. Each observation contains 30 numbers. Eighteen are invariant by construction. The search targets the remaining twelve.
4. **Test the prediction.** At the source position in every layer, supply both the key and the value from the same donor. Preserve the other cached positions. Compare the full-vocabulary winner and the new-minus-old logit margin.
5. **Change the causal intervention.** Replace the source embedding and let every later position update. Check the answer prefix and score the next token again.

| Nick, 0.58, layout 0 | P | M | T |
|---|---:|---:|---:|
| Baseline | F | F | F |
| Target key only | F | F | F |
| Target value only | Y | Y | Y |
| Joint, fixed cache | **Y** | **F** | **F** |
| Joint margin, Y minus F | +1.3027077 | −1.3221626 | −0.1476135 |
| Winning token probability | 78.63% | 78.95% | 53.68% |
| Recomputed downstream | Y | Y | Y |

A second prompt asks what Mike bought. At angle 0.43, layout 2, the fixed-cache answers are **stone, fish, fish**. Recalculation gives **stone** in all three cases.

### What the counterexample establishes

An observer who sees only the identical exported records must make the same deterministic prediction for P and M. Their true joint margins differ by 2.6248703. By the triangle inequality, at least one absolute error must be **at least 1.31243515 logits**. A classifier restricted to the same observations must misclassify at least one arm. `verify.py` also handles partial collisions by computing a separate range for each group of identical records.

**Important limits.** All model evaluations used FP32. Rounding applies only to the observer's isolated scores. At full precision, 12 of 30 entries differ across the three Nick inputs. The collision survives FP16, BF16 and independent rounding to two or three decimal places for this example. The observer has no access to the donor identity, hidden vectors, joint outcome or layer traces. The search used the joint gradient. These are selected existence examples. The fraction of settings that split cannot estimate prevalence on unseen prompts.

### What remains open

Which downstream positions carry enough information to erase the split? A proposed next experiment would restore them one at a time and in groups, compare matched random positions, and test whether the effect persists across held-out prompts and models. No cross-model replication of this particular counterexample is claimed.

## Repeat the search with a model

[search.py](search.py) contains the experimental code for computing donor trajectories, applying cache interventions, projecting joint gradients and refining candidates. It also includes the full downstream control. The input tables are read from [r79.json](r79.json). For the search, use a separate Python environment from the optional Workbench UI.

```bash
python -m pip install torch==2.8.0 transformers==4.57.6 numpy
python -I -B search.py --smoke
```

The smoke test creates a tiny random CPU model locally and exercises the search without downloading a checkpoint. The original experiments used PyTorch 2.8.0+cu128, Transformers 4.57.6, SDPA and FP32 computation. For the full run, use a CUDA-compatible PyTorch build and obtain the [Qwen checkpoint at the recorded revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) separately. Set `MODEL` to the snapshot directory. The command requires a fresh output path.

```bash
python -I -B search.py --model "$MODEL" --case both --out ./new-results
```

The script processes the four layouts together, writes pre-search diagnostics and per-case NumPy arrays, and reports the new margins alongside the archived ones. A change in hardware, arithmetic or library version may alter the optimization trajectory and the rounded scores. A fresh run is a replication attempt. Use the archived measurements to check the published arithmetic exactly.

## Explore in Workbench

The optional extension uses the upstream [Interpretability Workbench](https://github.com/Death-Raider/Interpretability-Workbench/tree/435df0cf4f1c0c915777a4ebeaaa78f32b8bbbfc) tool registry, inspector, lessons, history and 3D scene. The UI labels in this extension are in Chinese. On Linux, start from this directory in a clean environment with Git and symlink support.

```bash
WB=../Interpretability-Workbench
git clone https://github.com/Death-Raider/Interpretability-Workbench.git "$WB"
git -C "$WB" checkout --detach 435df0cf4f1c0c915777a4ebeaaa78f32b8bbbfc
python -m pip install -e "$WB" httpx
python -I -B install.py "$WB" --check
python -I -B install.py "$WB"
python -I -B test_native.py
WB_AUTOLOAD=0 WB_HOST=127.0.0.1 WB_PORT=8770 interpretability-workbench
```

Open `http://127.0.0.1:8770/ui?tool=r79`. Click **Run**, then try the seven steps in **Learn → R79**. `联合读取` selects the fixed-cache joint intervention. `整段重算` selects downstream recomputation. `单项分数` displays all 30 scores. `导出` changes their rounding. The table and plots need no loaded weights. The 3D canvas needs a loaded model structure. The independent 36-layer trace represents archived relative K/V differences from T. The active model and intervention stack do not affect the archive. Stop the server before uninstalling with `python -I -B install.py "$WB" --remove`.

## Evidence and provenance

- `r79.json` contains the prompts, token IDs, candidate hashes, logits, full-vocabulary winner IDs, log normalizers and relative K/V measurements. Its SHA-256 is `89e6f78f90f3970cf2d3ffdd63fbc858ec297abe2328675915eb0eb83ab2dd46`.
- Each arm uses two digits for key and value sources. Zero denotes the baseline. One and two correspond to the last two entries in `words`. The five isolated axes are `00, 10, 20, 01, 02`. The primary joint read is `11` for Nick and `22` for Mike. `full` is the downstream control.
- `extract.py` documents the conversion of the original runs 3353536 and 3353511 to this archive. It requires the original private run directories. The demo, verifier and fresh search do not require them.
- The public release includes only the experiment, compact observations and optional integration. Model weights, private run logs, credentials and unrelated project materials are excluded.

The Workbench integration modifies the upstream tool, lesson, inspector and scene interfaces. Credit to **Death-Raider / Interpretability-Workbench**. See [LICENSE](LICENSE) for the GNU GPL v2 text. Model weights are distributed separately by their publisher.
