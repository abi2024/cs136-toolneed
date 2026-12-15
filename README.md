# cs136-toolneed

**Can a small language model's hidden state tell us when it needs a calculator?**

Final project for Tufts CS 136 (Statistical Pattern Recognition), Fall 2026.

## The question in one paragraph

Qwen3-4B was asked 4,000 arithmetic questions, 10 times each, without a calculator. Let **k** be how many of the 10 tries were right. A question "needs the tool" when k ≤ 8. This repo fits a simple linear probe on the model's frozen hidden state (2,560 numbers, taken at the last prompt token) to predict that label. The project then asks one thing: does it help to model the count k itself, instead of only the yes/no label?

| Model | What it predicts | Role |
|---|---|---|
| Bernoulli (logistic regression) | the label, 1 if k ≤ 8 | baseline |
| Binomial | the count k out of 10 | upgrade, step 1 |
| Beta-binomial | the count k, with extra spread φ | upgrade, step 2 |

All three use a Normal prior on the weights (MAP estimation). The count models give the label as P(k ≤ 8 | x), so all three are scored the same way: **mean log likelihood of the label on held-out questions** (higher is better).

**Hypothesis.** The beta-binomial should beat the baseline on that score, most of all near the cut (k = 7 to 10).

## Result

**The hypothesis is not supported at the pre-chosen layer (27).**

Layer 27, cut k ≤ 8, every fit run to convergence with L-BFGS, mean over 5 random splits (2,400 train / 800 validation / 800 test). Source: `results/run_07c1cc7f/table2_lbfgs.csv`.

| Model | Test log lik of label | Paired difference vs baseline | AUROC | Test log lik of k |
|---|---|---|---|---|
| Bernoulli (baseline) | -0.2653 | 0 | 0.9293 | n/a |
| Binomial | -0.3078 | -0.0425 | 0.9291 | -1.203 |
| Beta-binomial | -0.2703 | -0.0049 | 0.9276 | -0.866 |

Beta-binomial minus baseline, split by split: +0.0036, -0.0091, -0.0014, -0.0057, -0.0118.

What else the files show:

| Finding | Numbers | File |
|---|---|---|
| The early "win" was an optimiser effect. With plain gradient descent capped at 5,000 steps the beta-binomial led by +0.0253 ± 0.0070. At 50,000 steps the lead was +0.0042 ± 0.0068. With L-BFGS to convergence it is -0.0049 on average. | split 0, layer 27 | `table2.csv`, `table2_iter50000.csv`, `table2_lbfgs.csv` |
| The Binomial is worse than the baseline everywhere. The counts are more spread out than a Binomial allows (fitted φ is 2.6 to 4.6 at layer 27). | see table above | `table2_lbfgs.csv` |
| The beta-binomial describes the count k far better than the Binomial. | -0.866 vs -1.203 | `table2_lbfgs.csv` |
| At other layers the beta-binomial is slightly ahead on 4 of 5 splits. These layers were not the pre-chosen one. | layer 18: +0.0109, layer 9: +0.0099, all three layers stacked: +0.0046 | `table2_lbfgs_l9l18.csv`, `table2_lbfgs_hall.csv` |
| Less training data does not help the count models. | 600 questions: -0.2982 vs -0.2938. 1,200 questions: -0.2837 vs -0.2761 (beta-binomial vs baseline) | `table2_lbfgs_n600.csv`, `table2_lbfgs_n1200.csv` |
| The probes do not transfer to an unseen question family. Scores are near a coin flip (-0.693) or worse. | baseline: -0.63 to -0.83 on the four held-out families | `table2_family.csv` |
| A Laplace (sparse) prior keeps 155 to 187 of 2,560 weights and is slightly worse than the Normal prior on all 5 splits. | -0.0010 to -0.0080 | `table4.csv` |
| With the stricter cut k ≤ 9 (5,000-step gradient descent, split 0): baseline -0.3060, Binomial -0.4043, beta-binomial -0.2970. | layer 27 | `table2_tau9.csv` |

**Caveats.** The cut (8), the 10 tries, the prompt and the grader are settings of the dataset, not properties of the model. The count models often chose the smallest prior width on the grid (σ² = 0.001), so the grid may limit them. All results are for one model and one dataset.

## Files

| File | What it does |
|---|---|
| `models.py` | Everything statistical: the three likelihoods, gradients, optimisers, the split, the metrics, and the commands that write each table |
| `features.py` | Builds `questions.csv` (k, question family, simple surface features) from the dataset files |
| `loop.py` | Runs the pipeline steps in order and skips finished ones |
| `config.yaml` | The settings (model, dataset commit, layers, token position) and the list of steps |
| `REPO_GUIDE.md` | How `loop.py` works. Written on Dec 4, before `models.py` existed, so its "who writes it" column is out of date. The AI use section below is correct. |
| `results/run_07c1cc7f/` | Every result table as CSV, plus `settings.json` for that run |

Result tables:

| CSV | Experiment |
|---|---|
| `table1.csv` | Baseline: no input, surface features, hidden states at layers 9 / 18 / 27, shuffled-label control |
| `table2.csv`, `table2_by_k.csv` | Three likelihoods, gradient descent capped at 5,000 steps |
| `table2_tau9.csv` | Same, with the cut k ≤ 9 |
| `table2_seeds.csv` | Same, 5 splits |
| `table2_iter50000.csv` | Same, 50,000 steps |
| `table2_family.csv` | Leave one question family out |
| `table4.csv` | Normal prior vs Laplace prior |
| `table2_lbfgs.csv` | **Main result.** L-BFGS to convergence, layer 27, 5 splits |
| `table2_lbfgs_l9l18.csv`, `table2_lbfgs_hall.csv` | L-BFGS at layers 9 and 18, and all three layers stacked |
| `table2_lbfgs_n600.csv`, `table2_lbfgs_n1200.csv` | L-BFGS with 600 and 1,200 training questions |

## How to reproduce

You need a GPU with about 24 GB of memory (an RTX 4090 was used), Python 3.12, `torch`, `numpy`, `pyyaml` and `transformers>=4.51,<5`.

**Step 1. Build the data.** This downloads the dataset code, counts k, and extracts the hidden states.

```
python loop.py --no-fix
```

It writes a run folder `runs/run_<hash of the settings>/` and finishes with `table1.csv`. Edit `paths` in `config.yaml` first if you are not using `/workspace`.

**Step 2. Check the gradients.**

```
python models.py gradcheck
```

**Step 3. Make the tables.** Set `R` to your run folder.

| Command | Writes |
|---|---|
| `python models.py table2 --run $R` | `table2.csv`, `table2_by_k.csv` |
| `python models.py table2 --run $R --tau 9` | `table2_tau9.csv` |
| `python models.py table2 --run $R --layers 27 --inputs h --seeds 0,1,2,3,4 --tag _seeds` | `table2_seeds.csv` |
| `python models.py table2 --run $R --layers 27 --inputs h --max_iter 50000 --tag _iter50000` | `table2_iter50000.csv` |
| `python models.py table2 --run $R --layers 27 --inputs h --family --tag _family` | `table2_family.csv` |
| `python models.py table4 --run $R --seeds 0,1,2,3,4` | `table4.csv` |
| `python models.py table2 --run $R --solver lbfgs --layers 27 --inputs h --seeds 0,1,2,3,4 --tag _lbfgs` | `table2_lbfgs.csv` |
| `python models.py table2 --run $R --solver lbfgs --layers 9,18 --inputs h --seeds 0,1,2,3,4 --tag _lbfgs_l9l18` | `table2_lbfgs_l9l18.csv` |
| `python models.py table2 --run $R --solver lbfgs --inputs hall --seeds 0,1,2,3,4 --tag _lbfgs_hall` | `table2_lbfgs_hall.csv` |
| `python models.py table2 --run $R --solver lbfgs --layers 27 --inputs h --seeds 0,1,2,3,4 --n_train 600 --tag _lbfgs_n600` | `table2_lbfgs_n600.csv` |
| `python models.py table2 --run $R --solver lbfgs --layers 27 --inputs h --seeds 0,1,2,3,4 --n_train 1200 --tag _lbfgs_n1200` | `table2_lbfgs_n1200.csv` |

The hidden states and `questions.csv` are not in this repo. Step 1 rebuilds them from the public dataset.

## Data and credit

The questions, the 10 tries per question and the extraction script come from **chengez/Tool-Cognition-Action** (arXiv 2605.14038), at commit `d521b3b`, subset `math_arithmetic_union`. The model is `Qwen/Qwen3-4B`. This repo adds only the probes and their evaluation.

## AI use

Code in this repo was written with Claude (Anthropic) at my request. Claude also ran the Dec 14 experiments on my GPU pod and copied the result CSVs into `results/`.

| File | AI-written parts |
|---|---|
| `models.py` | All of it: baseline, Binomial and beta-binomial likelihoods and gradients, Laplace prior, family hold-out, L-BFGS refit, stacked-layer input, training-size option |
| `features.py`, `loop.py`, `REPO_GUIDE.md` | All of it |
| `config.yaml` | The template. I chose the setting values. |
| `README.md` | Drafted by Claude from the result CSVs |

The L-BFGS optimiser is the package `torch.optim.LBFGS`. Everything else in `models.py` is written from scratch with NumPy and PyTorch tensors.
