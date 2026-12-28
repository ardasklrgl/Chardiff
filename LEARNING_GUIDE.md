# Learning guide: character diffusion language models

This guide starts with the ideas needed to read the project and ends with the exact training and sampling processes in its two small Colab notebooks. It assumes you can read basic Python and have seen probabilities such as `P(A | B)` (“the probability of A given B”). You can skip the equations on a first pass and return to them after running the notebooks.

The central question is: **Can a small model learn to generate text by turning a fixed canvas of masked characters into a passage?** The original notebook tests progressive unmasking. The revising notebook tests whether a similar model benefits from changing or re-masking characters it has already revealed. Neither notebook uses word tokens, a pretrained language model, or an autoregressive generator hidden inside the sampler.

## A map of the project

| File | Purpose |
|---|---|
| [Simple_Character_D3PM.ipynb](Simple_Character_D3PM.ipynb) | The main, absorbing-mask experiment. A revealed character stays fixed. |
| [Revising_Character_D3PM.ipynb](Revising_Character_D3PM.ipynb) | Same Transformer architecture with a different corruption process. Visible characters can be replaced or re-masked. |
| [Autoregressive_Character_Transformer.ipynb](Autoregressive_Character_Transformer.ipynb) | A causal next-character baseline of similar size, using the diffusion run's exact cached corpus and a comparable update budget. |
| [Compare_Character_Models.ipynb](Compare_Character_Models.ipynb) | Evaluates masked D3PM and AR checkpoints on shared windows and saves the samples. |
| [train_d3pm.py](train_d3pm.py), [train_revising.py](train_revising.py), [train_ar.py](train_ar.py) | Standalone Python trainers with the same model and checkpoint formats as the notebooks. |
| [tests/](tests/) | Checks the objectives, sampling, checkpoint recovery and CPU training. |
| [README.md](README.md) | Training commands, evaluation results and generated examples. |

Read the notebooks in this order: configuration → data preparation → `CharacterD3PM` → `q_sample` → loss → `reverse_step` → `sample` → `Trainer`. The storage code matters when running Colab, but it is easier to understand after the model.

## 1. What a language model learns

Take a string such as `The cat slept.`. A character model sees a sequence of symbols:

```text
T h e ␠ c a t ␠ s l e p t .
```

Here `␠` is just a display convention for a real space. In the model, space is another character with an integer ID. Newline and punctuation also have IDs. A word is not a separate object unless the model learns to represent word boundaries internally.

If the alphabet contains `K` characters, a passage of length `L` has `L` positions, each holding an integer from `0` through `K−1`. A language model assigns probabilities to such sequences. It should give relatively high probability to passages resembling its training data and lower probability to implausible combinations. **Sampling** from the model turns that learned distribution into an example passage.

This project fixes `L = 256` by default. It models a distribution over *exactly 256 character positions*. A sample may begin or end in the middle of a word because training windows are also sampled from packed text at arbitrary offsets. Spaces are predicted, and the number of positions cannot grow during generation. A model can change `playe` to `playd` by replacing a character, but producing `played ` in place of `playe ` needs an insertion and a shift of later positions. Neither notebook performs that shift.

### Autoregressive and diffusion factorizations

An autoregressive character Transformer models a passage left to right:

```text
P(full passage) = P(character 1)
                × P(character 2 | character 1)
                × P(character 3 | characters 1–2)
                × ...
```

It generates a character, appends it, then generates the next. A causal attention mask stops a position from seeing future characters during training. This gives an exact log-likelihood for the model's distribution and a natural way to grow a passage. The original [Transformer paper](https://arxiv.org/abs/1706.03762) introduced the attention architecture; causal decoding is one way to use it.

A diffusion model builds a *sequence* of noisy versions of the whole passage:

```text
clean text x₀ → slightly noisy x₁ → ... → maximally noisy x_T
```

At training time, `x₀` is real text and `xₜ` is a corrupted version. At generation time, the model starts from a simple noisy state `x_T` and learns reverse transitions:

```text
all masks x_T → less noisy x_(T−1) → ... → generated text x₀
```

The model can look both left and right at each character position. It has to learn how characters agree across a fixed canvas instead of receiving a completed prefix as its only context. A token-level view of the reverse process is useful, but the whole sequence matters because the Transformer predicts each position using all currently visible positions.

## 2. Four probability ideas that make the notebooks readable

**Conditional probability.** `P(a | b)` means the probability of `a` given `b`. Here the denoiser predicts a clean character given a noisy sequence and a noise level: `P(clean character at position i | noisy passage, timestep)`. The symbol `θ` in research notation denotes the model's learned parameters.

**Categorical distribution.** At a character position, the network outputs one score, or *logit*, for each clean character. Softmax turns these scores into nonnegative probabilities that sum to one. Cross-entropy for the correct character `c` is `−log P(c | noisy passage, timestep)`. Predicting `c` with probability `0.8` costs about `0.223` nats; predicting it with probability `0.01` costs about `4.605` nats.

**Expectation.** Training does not enumerate every possible corrupted passage. It samples clean text, a noise level, and random corruption, then averages a loss. This is a Monte Carlo estimate of an expectation. Two evaluations can differ even if the model weights are identical unless they reuse the same random windows and seeds.

**Bayes' rule.** The forward process tells us how likely a noisy state is given a clean state. Bayes' rule lets us calculate how likely a previous state is when we know the current noisy state *and* the original clean state. During generation we do not know the clean state, so the model predicts a distribution over clean characters and uses it to form a reverse transition.

The training process uses one randomly selected timestep `t` per example. It does **not** run a 128-step noising chain every optimizer update. The exact formulas make direct sampling of `xₜ` possible. Generation does run the reverse steps sequentially.

```text
TRAINING:   real text ──corrupt at one chosen t──> noisy text
                        model(noisy text, t) ──> clean-character probabilities ──> loss

GENERATION: all masks ──reverse step T──> ... ──reverse step 1──> sampled text
```

### How probabilities become learned behavior

A neural network is a function with many adjustable numbers called *parameters* or *weights*. Initially, its character probabilities are close to arbitrary. A loss measures how far its predictions are from the training target. Backpropagation computes derivatives of that loss with respect to the weights, and an optimizer changes the weights in directions that usually reduce future loss. A single such change is an **optimizer update**. Repeating this across different text windows and noise levels lets the model learn patterns such as common spelling, spaces after words, and which words tend to fit a sentence.

The loss never contains an explicit rule saying “make a grammatical story.” It rewards probability assignments that explain examples from the corpus under the chosen corruption process. Fluent free generation is a consequence we hope emerges from that statistical training, and must be evaluated separately.

## 3. The Transformer inside both notebooks

Both notebooks use essentially the same bidirectional `CharacterD3PM` network. Default settings are six Transformer blocks, width 256, eight attention heads, a feed-forward width of `4 × 256 = 1024`, learned position embeddings for 256 positions, and a small timestep embedding. This is roughly a five-million-parameter model; the exact count depends slightly on the dataset's character vocabulary.

The input is a tensor of shape `[batch, length]` containing character IDs or the special `[MASK]` ID. The output is `[batch, length, K]`: `K` logits at each position, one for each *clean* character. `[MASK]` is a valid **input** symbol but is not a clean output character.

For a concrete shape, an effective batch of 64 and length 256 means the clean training tensor is `[64, 256]`. If the selected corpus has `K = 80` clean characters, the model output is `[64, 256, 80]`. These are 64 passages and 256 predicted character distributions per passage, not 64 separate models.

At each position, the model adds three vectors:

```text
input vector at position i
    = embedding(current character or MASK)
    + embedding(position i)
    + embedding(timestep t)
```

The character embedding says what is currently present. The position embedding distinguishes, for example, the first character from the hundredth. The timestep embedding tells the model whether it is seeing a nearly clean sequence or one with little information.

### What attention computes

For one attention head, each position makes three vectors: query `qᵢ`, key `kᵢ`, and value `vᵢ`. Position `i` scores every position `j` using a scaled dot product, then forms a weighted average of their values:

```text
score(i, j) = dot(query_i, key_j) / sqrt(head_width)
weight(i, j) = softmax over all j of score(i, j)
new_value_i = sum over j of weight(i, j) × value_j
```

If a masked position sits in `The ▮at slept`, attention can look at `The ` and `at slept` simultaneously. Multiple heads provide different sets of attention weights. A feed-forward network then transforms each position's representation; residual connections and layer normalization make deeper training practical. The code calls PyTorch's `scaled_dot_product_attention` with `is_causal=False`, so positions may use context on either side.

The logits are predictions about the *clean passage*, not the next character to append. The Transformer does not choose which positions change at a reverse step. The diffusion sampler combines its logits with the mathematically specified transition probabilities.

Bidirectional attention can use whatever characters are currently visible. At the start, almost all inputs are identical masks, so the model relies mostly on position, time, and patterns learned from training. As text emerges, its predictions become more specific. This changing context explains why the model is run again at every reverse step.

The input labels `t` are integers from 1 to 128. The actual proportion of damaged positions depends on the chosen corruption process. At `t = 128` both notebooks start from all masks.

## 4. Original notebook: absorbing-mask diffusion

Open the `definitions_diffusion` cell in [Simple_Character_D3PM.ipynb](Simple_Character_D3PM.ipynb) while reading this section. Denote the number of reverse steps by `T = 128`, and let `M` be the mask symbol.

At noise level `t`, each original character independently becomes a mask with probability `t/T`:

```text
For each character position:
P(still original at t) = 1 − t/T
P(MASK at t)           = t/T
P(any other character) = 0
```

Thus `t = 0` means clean text, `t = T/2` means about half the characters are masked, and `t = T` means all masks. The function `q_sample` implements this with random numbers and `masked_fill`. The masks are independent *given* clean text; the resulting text characters remain strongly dependent through language.

The useful property of an absorbing mask is that a visible character at time `t` must already be correct. Its exact reverse transition copies it. For a masked character, the linear schedule yields

```text
P(reveal at the next reverse step | currently MASK at t) = 1/t
```

If it reveals, the sampler draws a clean character from the Transformer distribution. Otherwise it stays masked. At `t = 1`, every remaining mask reveals. That is the entire `reverse_step` logic.

For example, with `T = 4`, a masked position at `t = 4` has reveal probability `1/4`. At `t = 2`, a position *still masked* reveals with probability `1/2`. This conditional rule produces the desired gradual increase in visible positions, but the revealed characters are model guesses. **A wrong revealed character cannot change later** in this notebook.

### Why the loss has an unusual weight

The model predicts the clean character at a masked position using cross-entropy. The loss function is, per example,

```text
loss at timestep t
    = (T/t) × average over L positions of:
      [1 if position is MASK, otherwise 0]
      × [−log P(correct clean character | noisy passage, t)]
```

Only masked positions contribute. Since a position is masked with probability `t/T`, the factor `T/t` compensates for how often it is observed in that condition. Averaging this quantity over a uniformly drawn timestep estimates the model-dependent part of the diffusion negative evidence lower bound, or negative ELBO. For this absorbing process, visible positions contribute no reverse error because they are copied exactly. The notebook's test enumerates a tiny categorical reverse transition to verify the formula.

`Trainer.train_update` draws a batch of clean 256-character windows, samples a timestep for each example, corrupts the windows, runs the Transformer, computes this loss, backpropagates, and updates the weights. The sampler and the objective are linked: if you changed the reverse rule without changing the objective, the reported bound would no longer describe the same probabilistic model.

### What happens during free generation

`sample` creates a canvas of 256 masks. It calls `reverse_step` for `t = 128, 127, ..., 1`. Each call sees the *whole current canvas*. A still-masked position gets a new prediction at each step as other characters become visible, even though previously revealed positions stay fixed. The table of snapshots is a view of that evolution, not an extra training technique.

The optional `template` argument starts from some fixed characters plus masks. It makes prefix completion and infilling possible. Those modes are approximate conditioning because the model was trained on randomly corrupted data, not on a separate task that guarantees an arbitrary user prefix.

## 5. Revising notebook: masks and random character replacements

The first model was trained to trust every visible character. To give it an opportunity to revise, [Revising_Character_D3PM.ipynb](Revising_Character_D3PM.ipynb) trains **new weights** on inputs containing both masks and incorrect visible characters. It uses the same Transformer shape and a different D3PM forward process. A masked-only checkpoint cannot be repurposed simply by changing its sampler.

Let `s_t = 1 − t/T`, let `power = 1.5`, and define `a_t = s_t^power`. For one clean character, the revising notebook's `q_sample` does one of three things:

| Outcome | Probability |
|---|---:|
| Keep the original | `a_t` |
| Draw a uniform random clean character | `s_t − a_t` |
| Use `[MASK]` | `1 − s_t = t/T` |

A uniform draw can happen to equal the original, so the probability of **observing** the original character is a little greater than `a_t`. At the midpoint, `t = T/2`, the three branch probabilities are about 35.4% retained, 14.6% random draw, and 50% masked. At `t = T` the state is all masks. At intermediate times, a visible character might be right or wrong.

The notebook writes the cumulative one-character transition as a matrix:

```text
cumulative_transition(t) = a_t × identity + shared_reset_vector(t)
```

Here the shared reset vector has `K` clean-character entries, each `(s_t − a_t)/K`, and a final mask entry `1 − s_t`. In matrix notation, the reset vector is repeated in every row. This is a compact way to say: keep your input with probability `a_t`, otherwise use a reset distribution shared by all starting characters.

For the step from `t−1` to `t`, define `c_t = a_t/a_(t−1)` and `d_t = v_t − c_t × v_(t−1)`. Then

```text
step_transition(t) = c_t × identity + d_t repeated in every row
cumulative_transition(t) = cumulative_transition(t−1) × step_transition(t)
```

The first identity describes a valid categorical transition: rows sum to one and entries are nonnegative for this schedule. The second identity says repeated single-step corruption produces the direct `P(xₜ | x₀)` used in training. The notebook tests both identities against independently built dense matrices.

Because an intermediate `[MASK]` can transition to a visible random character in the forward process, its reverse can turn a visible character **back into `[MASK]`**. A visible character can also turn into another visible character. Those are real possible reverse events, not post-processing applied after sampling. The optional `return_stats=True` path counts reveals, replacements, and re-masks during generation.

### The reverse distribution

Suppose we know the clean character `x₀` and observe a noisy character `xₜ`. Bayes' rule gives an exact distribution over the previous character `y = x_(t−1)`:

```text
P(previous y | current xₜ, original x₀)
    = P(previous y | original x₀) × P(current xₜ | previous y)
      / P(current xₜ | original x₀)
```

The clean character is unknown when generating. The Transformer gives probabilities for every candidate clean character. The revising sampler mixes their **individually normalized** posteriors:

```text
model P(previous y | current passage xₜ, t)
    = sum over possible clean characters c of:
      model P(clean c | current passage xₜ, t)
      × exact P(previous y | current xₜ, clean c)
```

The denominator inside each exact posterior is important. Normalizing *after* mixing unnormalized numerators would define a different reverse model. `posterior_terms` and `reverse_probabilities` implement the normalized mixture without forming large dense transition matrices for every position. At `t = 1`, the previous state is clean, so the reverse distribution over clean characters reduces to the model's predicted clean-character distribution.

The sampler draws a new state at every position on every step. In a typical trajectory, many positions remain unchanged; some reveal, some are replaced, and some become masks again. The process ends with no masks. Supplied prompt characters can be explicitly clamped when sampling a template. In the held-out reconstruction demo, `freeze_visible=False` instead allows visible errors to change.

### The revising training objective

For each sampled timestep, the notebook compares the true reverse posterior with the model reverse distribution. For `t > 1`, it uses categorical Kullback–Leibler divergence (KL divergence):

```text
KL(true previous-character probabilities || model previous-character probabilities)
    = sum over possible previous characters y of:
      true_P(y) × log[true_P(y) / model_P(y)]
```

At `t = 1` it uses clean-character cross-entropy. Multiplying the selected timestep term by `T` makes its expected value estimate the sum over all timesteps. The model is trained with a further `0.01` times clean-character cross-entropy at the sampled timestep. This auxiliary term helps train the clean-character predictor and is **excluded** from the reported validation bound. The terminal-prior term is zero because `x_T` is deterministically all masks in both the forward process and the model prior.

The exact form of this mixed-noise schedule is a design choice for this project. It is an instance of the general discrete-state diffusion framework in the [D3PM paper](https://arxiv.org/abs/2107.03006); the paper does not establish that this particular schedule improves text quality. The revising notebook is meant to test that question.

## 6. Why learning and free generation can look different

A denoiser often gets a useful partial passage during training. At 6.25% masking, most words are visible, so restoring a missing character can be easy. At 100% masking, the same model has no story-specific evidence and can only model general character patterns and its learned prior over passages.

Even if the model is good at predicting each missing character *individually*, a generated passage requires many predictions to agree. Several positions may be sampled during one reverse step before any of them becomes context for the others. An early letter or space can steer future predictions toward a bad phrase. The absorbing sampler cannot correct that letter. The revising sampler can change it, but revision can also damage an initially sensible choice. **Revision events are a capability, not a quality guarantee.**

The independent random masks are a way to define a tractable forward process. The reverse distribution can still depend on the whole sequence through attention. However, a sample drawn at one position does not automatically coordinate with a separate sample at another position during the same step.

The fixed canvas adds another constraint. A 256-character sample has limited room for a complete story, and neither notebook implements general insertion or deletion. The model can revise symbols inside the canvas; it cannot create a 257th position.

## 7. Data: what exactly gets learned

The default corpus is [TinyStories](https://arxiv.org/abs/2305.07759), a collection of simple synthetic children's stories. The notebooks stream a bounded sample: about 20 million training characters and one million validation characters. They use separate dataset splits, normalize text, remove duplicate normalized stories from the selected subset, pack stories with blank lines, and draw random 256-character windows. The selected corpus and vocabulary are cached with a fingerprint so a resumed run reads the same data.

The clean vocabulary is built from characters seen in the selected training text, plus `?` as a fallback for unseen validation characters. `[MASK]` gets a separate input ID. Unlike a byte tokenizer, this is a dataset-specific character vocabulary: text containing a new character at generation time cannot represent it directly without a vocabulary change and retraining.

The normalization maps curly quotation marks to straight quotes, changes long dashes to `-`, unifies line endings, and cleans some whitespace. It **does not repair every encoding artifact**. A prior run reported thousands of `â€` occurrences in cached text; the notebook prints a count as a diagnostic. If such artifacts remain in training text, the model can learn and reproduce them. A new cleaned corpus needs a new run name because the cached data fingerprint and vocabulary are part of the training state.

Packed windows may cross story boundaries or begin halfway through a sentence. This trains a model of local text windows rather than an explicit complete-story distribution. The blank lines give it some evidence of boundaries, but the notebook does not add start-of-story and end-of-story tokens.

## 8. One complete optimizer update

In either notebook, `Trainer.train_update` has the same outer structure:

1. Draw random clean windows `x₀` from the cached training character stream.
2. Draw a random timestep `t` for each example.
3. Create noisy windows `xₜ` with that notebook's `q_sample`.
4. Run `CharacterD3PM(x_t,t)` to get clean-character logits.
5. Compute the notebook's diffusion loss and its gradient by backpropagation.
6. Clip gradients, update weights with AdamW, advance the learning-rate schedule after a successful update, and record progress.

The default effective batch is 64 windows. If GPU memory requires a smaller microbatch, gradient accumulation uses several microbatches before one optimizer update. For example, microbatch 16 with four accumulation passes still processes 64 windows per update. It costs more sequential work, so the notebook benchmarks the assigned GPU before planning how many updates fit in its default 135-minute session.

The width, layer count, attention heads, sequence length, and timestep horizon are separate choices. The timestep horizon `T = 128` is the number of reverse passes at generation time; it is not the number of optimizer steps. The optimizer can make many thousands of weight updates while using the same 128-level noise schedule.

The learning rate starts with a warmup and then follows a cosine decay. CUDA training uses FP16 autocast and a gradient scaler. The loss uses float32 calculations for stability. None of these changes the conceptual model; they make a bounded Colab run more practical.

## 9. Validation: what the numbers mean

The notebooks report a Monte Carlo estimate of a **negative-ELBO upper bound** in bits per character, abbreviated *bound BPC*. The diffusion model's exact negative log-likelihood may be lower than this bound. Smaller is better when comparing checkpoints using the same evaluation method and dataset. The estimate also has sampling error; the displayed Monte Carlo standard error measures only that evaluation noise.

Do not directly rank a TinyStories bound BPC against a text8 BPC from a paper: the corpora and alphabets differ. Also distinguish the diffusion *bound* from an autoregressive model's *exact* negative log-likelihood. The comparison notebook reports both on the same windows and saves generated samples for inspection.

The original notebook reports cross-entropy and accuracy only on masked positions at several noise levels. The revising notebook separates masked, wrong-visible, and correct-visible positions. A high correct-visible accuracy is unsurprising because the input already contains the target; wrong-visible accuracy is more relevant to the ability to repair errors. At 100% masking, recovery of one particular held-out original character is inherently ambiguous, so accuracy there is not a measure of whether free samples are plausible.

The reconstruction demo has access to surviving characters from a real held-out passage. Free generation starts with no text at all. The former can look much better without contradicting poor free samples. Inspect many seeds for spelling, sentence structure, repetitions, variety, and coherence. Low sample overlap with training windows can flag verbatim copying, but absence of exact 64-character matches does not prove that the model generalized well.

The masked model reached 81,704 updates and a validation bound of 1.931 BPC. It predicted 96.2% of hidden characters correctly with about 6% of the input masked, but only 18.9% with every position masked. The revising model reached 78,190 updates and a bound of 3.107 BPC. See the [results](README.md#results) for the different objectives and training budgets.

## 10. Checkpoints and Colab sessions

All three training notebooks save to Google Drive in Colab and to local storage in Jupyter, under separate run names. They first try to load the **latest verified checkpoint** on startup. A checkpoint includes model weights, optimizer state, scheduler state, scaler state, RNG state, update count, configuration, vocabulary, and data fingerprint. This is why resuming can continue training rather than merely loading weights for a demo.

Saves happen after 500 successful updates or about five minutes, whichever comes first, as well as on validation improvement and a normal stop. The store writes a payload, checks its length and SHA-256 digest, then publishes a JSON manifest as the completion marker. A partially copied payload has no valid manifest. If the newest checkpoint is corrupt, loading tries older verified checkpoints. It retains the three newest and the best evaluated snapshot.

`latest` and `best` answer different questions. Training resumes from `latest` to preserve progress. Demo generation loads `best` by default according to the lowest recorded validation score; the notebook also offers a same-seed best/latest comparison. A Colab runtime killed abruptly cannot execute a final save, so updates since the last completed Drive save may be lost. Changing `RUN_NAME` begins a separate experiment and creates a separate cache; retaining it resumes the existing run.

To inspect a completed run, set `TRAIN=False` and execute the notebook from the top. To train on a different corpus or change the diffusion process, use a new run name. The two notebooks' checkpoints have the same Transformer parameter shapes but different learned tasks; they should not be swapped.

## 11. Questions you can answer by experimenting

The two diffusion notebooks make a useful comparison because their Transformer architecture and nominal context size match. They still have different losses and reverse transition rules. To ask whether the ability to revise helps, use the same dataset selection, budget, evaluation windows, sample count, and temperature convention where possible. Report measured runtime and processed characters, not only update count.

The [autoregressive baseline](Autoregressive_Character_Transformer.ipynb) is a third point of comparison. It copies the selected diffusion run's exact cached character vocabulary and corpus, uses the same 256-character target windows and six width-256 Transformer blocks, and defaults to 81,704 completed updates with effective batch 64. Removing the timestep embedding network makes it about 2.6% smaller. A BOS input plus shifted targets and causal attention prevents future-character leakage. Its exact NLL BPC on evaluated windows, diffusion bound BPC, and sample quality should be reported separately. The notebook records the corpus fingerprint, elapsed time, update count, and all comparison samples in `comparison_summary.json`.

Questions worth asking in order:

1. Does the revising model actually replace and re-mask characters during free generation? The trajectory counters answer this directly.
2. Does it correct deliberately corrupted *visible* characters on held-out text? Check the wrong-visible accuracy and the reconstruction example.
3. Does it produce more readable free passages across many seeds? This requires human inspection or a clearly defined external evaluation, not just correction accuracy.
4. How much of any difference comes from data quality, model capacity, or the sampler? Change one factor at a time.

If a sampler produces more common phrases but also repeats them, local confidence may have improved while passage quality fell. Earlier experiments with confidence-first unmasking showed exactly that pattern on the masked-only checkpoint. Temperature changes can shift variety and error rate, but do not teach the model missing structure.

## 12. Small exercises, with answers

**Exercise 1.** In the masked-only notebook, what is the probability that a character is still masked at `t = 32` when `T = 128`? What is its reveal probability in the next reverse step *given that it is masked*?

**Answer:** The probability of being masked is `32/128 = 0.25`. The reveal probability from `t = 32` to `31`, conditional on still being masked, is `1/32`.

**Exercise 2.** Why does a visible `e` in the original notebook stay `e`, even if the model later predicts `d` for that position?

**Answer:** The absorbing forward process never creates a wrong visible character. Its exact reverse distribution for a visible position is therefore a point mass on that visible character. The sampler only applies model draws to masked positions.

**Exercise 3.** In revising diffusion with `power = 1.5`, what fraction of positions take the random-character branch at `t = T/2`? Does that equal the fraction of positions visibly wrong?

**Answer:** `s = 0.5` and `a = s^1.5 ≈ 0.3536`, so the random branch has probability `s − a ≈ 0.1464`. Some random draws equal the original character, so the visibly wrong fraction is slightly lower.

**Exercise 4.** Why can a model achieve good 6.25%-masked reconstruction accuracy and still generate weak passages from all masks?

**Answer:** At 6.25% masking the model sees most of a genuine passage. At 100% masking it has no passage-specific context, and generation requires many sampled decisions to agree while constructing that context. Reconstruction and free generation are different tests.

**Exercise 5.** Which number would you use to resume training: the `best` checkpoint step or the `latest` checkpoint step? Why?

**Answer:** Resume from `latest`, because it contains the most recent optimizer and scheduler progress. `best` is chosen by an estimated validation bound and is useful for inspecting or sampling a model; it can be older.

## Further reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): original Transformer architecture and attention.
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239): the continuous-data diffusion framework that motivated later discrete methods. Its Gaussian noise is different from character masking and replacement.
- [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006): D3PM transitions, absorbing states, variational objectives, and character-level experiments.
- [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759): motivation and context for the dataset used here. Its results for small models do not directly predict the performance of these notebooks.

For a first pass, focus on Sections 1–4 and run the original notebook's sampling cells. Then read Section 5 with the revising notebook's `definitions_diffusion` cell open. Sections 7–10 explain what a Colab training run actually measures and saves.
