# KVScope

I’m studying what a change to the key–value cache tells us about how [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) retrieves a fact from a prompt.

One of my prompts lists six people and their codes. The fifth row reads `5. Nick: F.` The question is “What is the code for Nick?” I supply the prefix `Nick:` and score the next token.

Changing the fifth row to `Nick: Y` and rerunning the prompt gives **Y**, as expected. But when I copy the keys and values for `Y` into the original cache at the position of `F` in every layer, the model still answers **F**. The later cache entries still come from a prompt in which Nick’s code was F.

You can check the numbers with Python 3.10 or later. These commands read the [saved model outputs](r79.json) and run offline on a CPU.

```bash
python -I -B demo.py
python -I -B verify.py
```

## Key-only and value-only swaps

Could I have predicted `F` from a key-only swap and a value-only swap? I used a gradient search to look for a case where the two tests would leave the answer ambiguous.

In the table, **T** uses the actual embedding of the token ` Y` (including the leading space). **P** and **M** are two continuous vectors found by [the search](search.py). The closest vocabulary embedding to each is still ` Y`. A forward pass on each input supplies its keys and values.

| Nick, layout 0, search angle 0.58 | P | M | T |
| :--- | ---: | ---: | ---: |
| Original prompt | F | F | F |
| Swap the key | F | F | F |
| Swap the value | Y | Y | Y |
| Swap both, keep the rest of the cache fixed | **Y** | **F** | **F** |
| Replace the source embedding and recompute | Y | Y | Y |

The value swap alone makes all three inputs answer Y. For M and T, adding the corresponding key changes the answer back to F.

Two predictions can agree on a token and still assign it very different scores. For each input I kept six next-token logits under five conditions (the original cache, two key swaps and two value swaps). Eighteen of the 30 scores are shared by construction. The search tries to match the other twelve while pushing the joint outcomes apart.

For this example, **all 30 scores match after FP16 export**. In FP32, twelve differ. The model ran in FP32 throughout. You can see exactly which entries change by running the two commands below.

```bash
python -I -B demo.py --format FP16 --scores
python -I -B demo.py --format FP32 --scores
```

<details>
<summary>What can a predictor infer from the 30 exported scores?</summary>

For the fixed-cache joint swap, take the logit of Y minus the logit of F. The margins for P and M are +1.3027077 and −1.3221626. A deterministic predictor given only their identical FP16 records has to predict the same number for both. At least one prediction will be off by half the gap or more, about **1.3124 logits**. A predictor of the winning token has to get at least one wrong.

The restriction on the predictor matters. Full-precision scores already separate these inputs. The search itself had access to the joint gradient. [verify.py](verify.py) checks the bound directly from the archived scores.

</details>

## Reordering the list

The Nick example above uses one of four orders of the same six rows. With the rest of the cache fixed, P and M gave different answers at all four search angles in that order. In the other three orders, they agreed every time. The second prompt uses a shopping list where Mike bought `fish` and the replacement was `stone`. Here the two disagreements occurred in layout 2. Recomputing the later positions gave the replacement word in all 24 settings.

![All 24 settings grouped by prompt layout. The six disagreements occur in Nick layout 0 and Mike layout 2. Recomputing the later positions gives the new answer in every case.](result.svg)

*Left, each row groups the search angles for one ordering of the list. Some points overlap. Right, the six settings where P and M disagree, labelled by search angle. Positive margins favour Y over F for Nick, or stone over fish for Mike.*

The search explicitly favoured disagreements, and several settings share the same prompt. I wouldn’t use 6 out of 24 to estimate how often this happens in ordinary text.

I’d like to take the Nick example and restore the later cache entries from the edited prompt one position at a time. Would restoring a single position bring back Y for all three inputs? That experiment and a test on a second model are still open.

```bash
python -I -B demo.py --case Mike
python -I -B demo.py --case all
```

## Running the experiments

<details>
<summary>Repeat the search with model weights</summary>

Use a separate Python environment for [search.py](search.py). The smoke test builds a tiny random model on the CPU and exercises the intervention and search code without downloading any weights.

```bash
python -m pip install torch==2.8.0 transformers==4.57.6 numpy
python -I -B search.py --smoke
```

The original runs used Qwen3-4B-Instruct-2507, PyTorch 2.8.0+cu128, Transformers 4.57.6, SDPA and FP32. To repeat the search, install a CUDA-compatible build of PyTorch and set `MODEL` to the local [checkpoint directory](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554). Choose an output directory that doesn't already exist.

```bash
python -I -B search.py --model "$MODEL" --case both --out ./new-results
```

The script reads the prompts from `r79.json`, runs the four layouts together and writes diagnostics and NumPy arrays. The optimization path can change with hardware and library versions. For an exact check of the reported numbers, use `verify.py` on the archive.

</details>

<details>
<summary>Inspect the archived runs in Interpretability Workbench</summary>

The optional R79 extension adds an inspector and a seven-step walkthrough to [Death-Raider's Interpretability Workbench](https://github.com/Death-Raider/Interpretability-Workbench/tree/435df0cf4f1c0c915777a4ebeaaa78f32b8bbbfc). The extension's controls are in Chinese. Run the following from the KVScope directory in a clean Linux environment with Git and symlink support.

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

Open `http://127.0.0.1:8770/ui?tool=r79`, click **Run** and open **Learn → R79**. Compare `联合读取` (joint swap) with `整段重算` (recomputation). Choose `单项分数` to inspect the 30 scores and `导出` to change the rounding.

The plots and tables work without model weights. The 3D view needs a model structure. The separate 36-layer trace shows the archived K/V deviations from T. Changing the active model or intervention stack leaves those measurements unchanged.

To remove the extension, stop the server and run `python -I -B install.py "$WB" --remove`.

</details>

<details>
<summary>Archive format and provenance</summary>

[R79](r79.json) is the experiment record for these two tasks. It contains the prompts, token IDs, candidate hashes, logits, winning token IDs, log normalizers and relative K/V measurements for 72 inputs across 24 settings. [verify.py](verify.py) checks 720 readouts and 3,456 layer measurements.

The two digits in a record identify the key source and the value source. Zero selects the original entry. One and two select the last two entries of `words`, respectively. The five separate observations are `00`, `10`, `20`, `01` and `02`. The joint swaps are `11` for Nick and `22` for Mike. The recomputed answer is under `full`.

[extract.py](extract.py) documents how the archive was built from the original runs (3353536 and 3353511). Only that conversion needs the private run directories. The archive SHA-256 is `89e6f78f90f3970cf2d3ffdd63fbc858ec297abe2328675915eb0eb83ab2dd46`.

</details>

The Workbench patch modifies the upstream inspector, scene, tool help and lesson interfaces. See the [GNU GPL v2 license](LICENSE). Model weights are distributed separately by their publisher.
