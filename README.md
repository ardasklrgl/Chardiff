# Chardiff

Can a small language model write a story by filling in 256 blank character positions? Chardiff trains two discrete diffusion models and a causal Transformer from scratch on the same subset of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).

In this experiment, the **autoregressive Transformer generated the most readable text**. The revising diffusion model often scrambled words even after a fixed opening. The masked model recovered 96.2% of hidden characters when only about 6% of the text was missing. With every position masked, its top prediction matched the original character only 18.9% of the time.

[Results](#results) · [Generated text](#generated-text) · [Train locally](#train-locally) · [Notebooks](#notebooks)

## Models

| Model | How it generates text | Python | Notebook |
| --- | --- | --- | --- |
| Masked D3PM | Starts with 256 masks. A bidirectional Transformer fills positions over 128 steps. Each revealed character stays fixed. | [train_d3pm.py](train_d3pm.py) | [Masked diffusion](Simple_Character_D3PM.ipynb) |
| Autoregressive Transformer | Uses causal attention to predict the next character, starting from a beginning-of-sequence token. | [train_ar.py](train_ar.py) | [Autoregressive baseline](Autoregressive_Character_Transformer.ipynb) |
| Revising D3PM | Trains on masks and random character substitutions. During generation it can replace or re-mask previously revealed characters. | [train_revising.py](train_revising.py) | [Revising diffusion](Revising_Character_D3PM.ipynb) |

All three models use six Transformer blocks, width 256, eight attention heads and 256-character windows. The diffusion models add a timestep embedding.

## Results

The masked and autoregressive runs each completed **81,704 optimizer updates** with 64 windows per update. Each processed 1,338,638,336 character positions, including repeated draws from the training corpus. The reported times are cumulative training session times from the saved checkpoints.

| Model | Parameters | Updates | Time | Final validation (bits per character) | Monte Carlo SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Masked D3PM | 4,984,157 | 81,704 | 135 min | 1.931 (variational bound) | 0.069 |
| Autoregressive Transformer | 4,852,573 | 81,704 | 178 min | 0.898 (next-character NLL) | 0.009 |
| Revising D3PM | 4,984,157 | 78,190 | 135 min | 3.107 (variational bound) | 0.055 |

The autoregressive model gives an exact negative log-likelihood (NLL) for each sampled window. Diffusion estimates an upper bound on NLL by sampling noise levels and corruptions. **The difference between these scores cannot establish a likelihood gap.** Each standard error measures sampling variation across 16 validation batches of 32 windows. There was one training run per model.

The revising experiment used fewer updates, a different noise process and an auxiliary cross-entropy loss during training. Its validation bound excludes that auxiliary term. The experiment leaves open whether allowing revision alone improves generation.

### Shared-window evaluation

The [comparison notebook](Compare_Character_Models.ipynb) evaluated all three best checkpoints on the same 256 held-out windows (65,536 characters). Both diffusion models used the same sampled timesteps and their own corruption processes. This evaluation used a separate draw from the training logs.

| Model | Score on shared windows |
| --- | ---: |
| Masked D3PM | 1.815 bound BPC |
| Revising D3PM | 3.125 bound BPC |
| Autoregressive Transformer | 0.896 NLL BPC |

The [full comparison record](results/character_model_comparison.json) includes the corpus fingerprint, checkpoint steps, metrics, 12 unconditional samples and three prefix completions. The evaluation ran on CPU with PyTorch 2.10.0.

## Generated text

Each row shows excerpts from two 256-character samples at temperature 1.0. Free generation uses seed 123. Prefix completion uses seed 42 and the same opening words for all three models. Both diffusion samplers keep those words fixed.

| Model | Free generation | Prefix completion |
| --- | --- | --- |
| Masked D3PM | “d stuck, and yumm back. They pendlesh more thi the truck the ant was flawing noise saw it again!” | “Once upon a time, there was a little betters about the point abount a toy veryone her full and every slittle with othere 3 yater.” |
| Revising D3PM | “eh eht r!" ThT ,yas daciede.yponnit sdnas wahts dar os smu hacene Sared tong mot or! cea ndenu keppuy” | “Once upon a time, there was a little tllad psepy thgeioh, wa nd hero tnve wial,y bciekorf tit wsaw s him os hicpuc olce.” |
| Autoregressive Transformer | “his surprise!<br><br>The guard had learnt how to play and he decided to enjoy the curious cat.” | “Once upon a time, there was a little boy who wanted to sleep with his family. One day he was walking sleeping in the park when he was a special girl who was playing outside.” |

In the seed-123 sample, the revising model replaced visible characters 70 times and re-masked them 61 times across 128 steps. It still produced many scrambled words. The autoregressive model wrote clearer sentences but lost track of the story. Random training windows can start or end mid-word.

## Train locally

Each training file runs independently of Jupyter and the other Python files. Install the dependencies in a Python environment with PyTorch support.

```bash
python -m pip install -r requirements.txt
```

### Quick CPU check

These commands use a tiny built-in corpus, a one-layer model and two updates. They work offline after installation and save under separate run names ending in `_smoke`.

```bash
python train_d3pm.py --smoke
python train_ar.py --smoke
python train_revising.py --smoke
```

### TinyStories training

Use a CUDA GPU for full training. Run masked diffusion first so the autoregressive trainer can copy its verified corpus and vocabulary. These commands set the update counts from the reported runs and pin the dataset revision.

```bash
python train_d3pm.py --updates 81704 --dataset-revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
python train_ar.py --updates 81704
python train_revising.py --updates 78190 --dataset-revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
```

The original cache contains 20,000,269 training characters, 1,000,058 validation characters and a 93-character vocabulary. The trainers normalize text, remove duplicate stories and exclude validation stories from training. Compare the printed corpus fingerprint with the [saved record](results/character_model_comparison.json) to check the selection.

By default each session lasts up to 135 minutes. Rerun the same command to resume from the latest verified checkpoint. The saved plan determines the learning-rate schedule. Without `--updates`, the diffusion scripts benchmark the GPU to choose a target, while the autoregressive script targets 81,704 updates.

- Use `--root` to change the storage directory from `./character_d3pm_runs`. Use a fresh `--run-name` when changing the training plan or corpus.
- Use `--micro-batch 16` to accumulate four passes per update if GPU memory is tight.
- Use `--text story.txt` for a UTF-8 file. The trainers split the normalized text 90/10 and require at least one full window per split. For a custom masked run, use `--reference-run NAME` in the AR script to copy its cache.
- Use `--help` to see all options.

### Generate from a checkpoint

```bash
python train_d3pm.py --sample-only --prefix "Once upon a time, there was a little " --seed 42
python train_revising.py --sample-only --prefix "Once upon a time, there was a little " --seed 42
python train_ar.py --sample-only --checkpoint latest --temperature 0.85
```

Sampling defaults to the best validation checkpoint. The scripts and notebooks share the same checkpoint format. Model weights and cached datasets are stored locally and excluded from Git.

## Notebooks

In Colab, select a GPU runtime and run all cells. The training notebooks save under `MyDrive/CharD3PM`. For local Jupyter, install `notebook` and `matplotlib` alongside the requirements. Copy the complete run folders, including `data` and `checkpoints`, into the local run root to reuse Colab runs.

Set `TRAIN=False` to inspect a saved run. After training all three models, run [Compare_Character_Models.ipynb](Compare_Character_Models.ipynb) to produce `character_model_comparison.json` in the run root. Set `REVISING_RUN = None` to compare only masked diffusion and the autoregressive baseline.

To run the notebook tests locally, install `pytest`, `nbformat`, `ipython` and `matplotlib`, then run `python -m pytest -q tests`.

## References

[Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) · [TinyStories](https://arxiv.org/abs/2305.07759) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
