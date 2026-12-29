# Code behind the week-1 animations (lecture 2)

Every clip in `../renders/w01/` has a runnable file here. The Manim scenes import these files (BackpropFlow and
SpaceWarping use the same constants inline), so each script prints
the numbers its clip shows and saves a static version of the clip to `figures/`. Run from this folder with the
course venv, e.g.

    ../../.venv/bin/python optim_real.py

Clean versions for the slides (no title, captions or numbers; to embed in place of the GIFs) live in `../renders/w01/clean/`: the same code, rendered with `DLC_CLEAN=1`.

Data: CIFAR-10 from `tutorials/data/cifar-10-batches-py` (downloaded on first use by `cifar_experiment.py`), and the
diabetes data from scikit-learn (442 patients, Efron et al. 2004, "Least Angle Regression"; bundled, no download):
bmi (kg/m²) and s5 (log serum triglycerides) predicting disease progression after one year.

| Clip | Code | Function | What to change |
|---|---|---|---|
| SpaceWarping | `space_warping.py` | `hidden`, `best_linear_accuracy` | remove the ReLU (`h = z`): no line separates the classes any more |
| BackpropFlow | `backprop_flow.py` | `forward_backward`, `numeric_gradient`, `check_with_autograd` | other inputs; each gate only needs its local derivative |
| TrainingLoop | `training_loop.py` | `train`, `load_cifar10` | `train(data, lr=1e-1)` or `lr=1e-4`; the 2-layer MLP instead of `nn.Linear(3072, 10)`: the loop stays the same |
| MatrixBackprop | `matrix_backprop.py` | `backward`, `check`, `rejected_product` | `dS @ X` raises a shape error, `dS.T @ X` fits |
| AdamBiasCorrection | `adam_bias_correction.py` | `adam_constant_gradient` | `beta2 = 0.99` or `0.9999`; a noisy gradient `dw` |
| LearningRateRegimes | `optim_real.py` | `learning_rate_regimes(factors, num_steps, w0)` | `factors=(2.0,)`: exactly on the threshold 2/a, w bounces between two points forever |
| IllConditioning | `optim_real.py` | `ill_conditioning`, `bowl`, `sgd` | a smaller lr than 2/(λmin + λmax): the zigzag goes, the crawl gets slower |
| NoisyGradients | `optim_real.py` | `noisy_gradients(batch_sizes, learning_rate, num_steps, seed)`, `minibatches` | `learning_rate=0.025`: the B = 1 loss floor drops from 78 to 46; another `seed` |
| SaddlePoint | `optim_real.py` | `saddle_point(start, learning_rate, rho, num_steps)`, `saddle_gradient` | `start=(0, 0)`: zero gradient, neither method moves; `start=(0.05, -0.05)`: GD needs 174 steps instead of 52 |
| MomentumNesterov | `optim_real.py` | `momentum_nesterov(learning_rate, rho, num_steps)`, `sgd_momentum`, `nesterov` | `learning_rate=0.07`: Nesterov diverges (its limit for ρ = 0.9 is 0.069); `rho=0.5` or `0.99` |
| MomentumOvershoot, NesterovLookAhead | `nesterov_damping.py` (the MomentumNesterov runs from `optim_real.py`, projected on the eigenvectors of H) | `steep_cut(learning_rate, rho, num_steps)`, `recurrence`, `roots`, `look_ahead`, `run_1d` | `learning_rate=0.03`: Nesterov's swing shrinks ×0.61 per step, momentum's still ×0.949 (√ρ, whatever the lr, as long as it swings); `rho=0.5`: ×0.71 vs ×0.11; `learning_rate=0.07`: Nesterov's steep root is −1.02, it diverges across the valley |
| AdaptiveMethods | `optim_real.py` | `adaptive_methods(num_steps, lr_grid, window)`, `adagrad`, `rmsprop`, `adam` | `decay_rate=0.9` in `rmsprop`; delete Adam's two bias-correction lines; `window=None` lets the sweep pick lr = 100 for AdaGrad; not on the slide any more: with exact gradients Adam's momentum only overshoots and RMSProp wins, the opposite of the slide's point |
| MuonOrthogonalize | `muon_demo.py` (wrapper around `muon_cifar.py`) | `muon_iterations(steps)`, `ns_map`; `momentum_buffer`, `zeropower_via_newtonschulz5` | `steps=10`: the values keep moving inside a band around 1; coefficients (1.5, −0.5, 0) converge to exactly 1 but need many more steps |
| ConvRunningExample | `conv_running_example.py` | `conv2d(image, kernel, stride, padding)`, `check_with_torch` | `stride=2`: 2×2 output [[4, 4], [2, 4]]; `padding=1`: 5×5 output, the same size as the input; the flipped kernel `kernel[::-1, ::-1]` (textbook convolution) gives the same output here, because this filter is symmetric |
| Muon slides (static, no clip) | `muon_explained.py` (uses `muon_cifar.py`, `muon_demo.py`) | `update_spectrum`, `one_minibatch`, `sign_example`, `same_output_budget`, `newton_schulz_curves` | `same_output_budget(torch.randn(100, 3072))`: a flat spectrum, U Vᵀ gains 1.2× instead of 3.1×; `one_minibatch(N=16)`: 16 outer products, rank at most 16 |
| Adam slide (chart, no clip) | `adaptive_cifar.py` (uses `muon_cifar.train`) | `sweep(epochs, seeds)` | `epochs=20`: the gaps shrink; `batch=32` in `train` for noisier gradients |

`optim_real.py` writes the optimizers as on the slides (`sgd`, `sgd_momentum`, `nesterov`, `adagrad`, `rmsprop`, `adam`);
each takes `compute_gradient(w)` and returns the whole path. `cifar_experiment.py` and `muon_cifar.py` are the code of the
lecture-2 slides (CIFAR-10 loss curves; Muon vs SGD-momentum vs AdamW). `zeropower_via_newtonschulz5` is Keller Jordan's
(github.com/KellerJordan/Muon, MIT license).

## Lecture 3 (architectures)

Clean clips for these slides are in `../renders/w04/clean/` and `../renders/w02/clean/` (captioned versions one folder up).

| Slide | Code | Function | What to change |
|---|---|---|---|
| "GPT-2 showed - autoregressive decoding is all you need" (clip AutoregressiveDecoding, `../w04_transformers.py`) | `gpt2_decoding.py` | the main loop: forward pass, softmax, argmax, append | sample instead of the argmax (`torch.multinomial(p, 1)`), divide the logits by a temperature, or run 40 steps: greedy decoding starts repeating itself |
| "Batch normalization, step by step" (clip BatchNormSteps, `../w02_cnns.py`) | `batchnorm_steps.py` (data and split from `cifar_experiment.py`) | `mlp_bn`, `train`, `batch_norm_train`, `batch_norm_test` | `momentum=0.5` in `BatchNorm1d`: the running mean follows only the last few batches; a batch of 2 or 64: the batch statistics move away from / towards the running ones; `BatchNorm2d` after a conv layer: one mean and std per channel, over N × H × W |
| "Plain vs residual on CIFAR-10" (chart, no clip) | `resnet_degradation.py` (data and split from `cifar_experiment.py`) | `Net(n, residual)`, `Block`, `run(n, residual, lr, epochs)` | `n=18` (110 layers); remove the batch norm from the plain nets; random crop + flip and 160 epochs for the paper's test errors |
| "Count the parameters" (no clip) | `count_params.py` | `count(module)` | `nhead=8` or a 200-token input: same count; `nn.LSTM(12, 20, bias=False)`: 2,560; `nn.GRU(32, 64)`: three gates instead of four |

## Lecture 7 (generative image models)

| Slide | Code | Function | What to change |
|---|---|---|---|
| "Interpolating a GAN" (clip GANInterpolation in `../renders/w08/clean/`, and the six-image strip) | `gan_interpolation.py` (needs NVIDIA's stylegan3 code and the `stylegan3-r-afhqv2-512x512.pkl` weights, not in this repo: see its docstring) | `line(z1, z2, n)`, `draw(G, z)`, `clip`, `strip`, `sheet` | `--sheet 0 32` to see other codes, then new `SEEDS`; `PSI = 1.0`: more variety and more odd animals; `ease=False` in `line`: constant speed, no pause at each code |
| "The Gumbel softmax: a soft sample", "The KL term: use every code" (charts, no clip) | `gumbel_softmax.py` | `gumbel`, `soft_sample`, `kl_to_uniform` | `SEED = 3`: this draw picks code 2 (40% of draws); `TAUS = (5.0,)`: the weights flatten toward the uniform 0.25; the sampling check prints the argmax frequencies, which match q |

## Lecture 9 (post-training: SFT and RLHF)

| Slide | Code | Function | What to change |
|---|---|---|---|
| "SFT: the loss is on the answer tokens only" (native slide; the numbers go to `data/post_training_examples.json`, which the deck build checks) | `post_training_examples.py` | `PROMPT`, `ANSWER` | another prompt and answer: the mask stays 0 on every prompt token and 1 on every answer token |
| "Labeling pay spans two orders of magnitude" (native chart; a static copy in `figures/labeler_pay.png`; the bar ends go to `data/labeler_pay.json`, which the deck build checks) | `labeler_pay.py` | `ROWS`, `AXIS`, `x_of` | add a reported range as one more row of `ROWS` (label, low, high, source): the printout gives its bar ends in inches and the new top-over-bottom ratio (now 125 / 1.32 = 94.7) |

## Lecture 10 (PPO in practice, DPO, GRPO and reasoning)

| Slide | Code | Function | What to change |
|---|---|---|---|
| "KL per token, the score at the end", "Advantage = reward to go − the critic’s guess", "Four 7B models: PPO needs 196 GB" (native slides) | `post_training_examples.py` | `LOG_RATIO`, `RM_SCORE`, `VALUES`, `MODELS` | `BETA_PPO = 0.02` (AlpacaFarm's value): the KL costs shrink five-fold and the return becomes 0.8 − 0.032 = 0.768; `N = 70e9`: the four models need 1,960 GB |
| "One DPO step: misranked pairs weigh more", "Kimi’s length reward: short wins if right" (native slides) | `post_training_examples.py` | `PAIRS`, `BETA_DPO`, `GROUP` | `BETA_DPO = 0.5`: the weights become 0.00 / 0.50 / 1.00, so a pair already ranked right stops counting; answer A right in `GROUP`: its length reward goes from 0 to +0.50 |
| "All-right or all-wrong groups teach nothing" (native chart; a static copy in `figures/grpo_zero_signal.png`) | `grpo_zero_signal.py` | `advantages`, `no_signal`, `simulate` | `P_MARK = 0.95`: the marked share of groups with no signal goes from 0.43 to 0.66 (G = 8), and from 0.19 to 0.44 with G = 16; `ddof=1` in `advantages` (the sample std, torch.std's default): the 5-of-8 group gets +0.72 / −1.21 instead of +0.77 / −1.29 |
| "Lean: checking every step" (no chart) | `lean_reward.lean` (paste into live.lean-lang.org) | `even_add_even`, the two proofs | make the claim false (`2 * m + 2 * n + 1 = 2 * k`): no `k` works, and Lean rejects every proof (reward 0) |
| "Proving theorems with Lean" (chart) | `putnambench.py` | `RESULTS` | add a newer system as one more row (date, solved, total); the benchmark grew from 658 to 672 problems, so compare the trend, not small gaps |
| "Flow-GRPO: GRPO for image generators" (figure `figures/flow_grpo_sde_path.png`: lecture 8's two clean images at ±1, the ODE from one noise, two SDE runs from the same noise, one step enlarged) | `flow_grpo_sde_path.py` | `sde_step` (flow step, score pull, kick), `sde_paths`, `figure` | `A = 0`: no pull and no kick, every run from the noise ends at +1, like the ODE; `EPS = 0.9`: the ODE still ends at +1 and the SDE ends on the +1 side in 0.61 of runs (0.52 from `EPS = 0.2`); `steps=100` in the marginals check: the SDE's spread at t = 0.8 goes from 0.897 (10 steps) to 0.842, exact 0.824 |
| "Pre-training didn’t die", "Do we need RL at all?", "How RL got into pre-training", "RLP: a reward inside pre-training" (native slides and charts; the numbers go to `data/pretraining_and_rl.json`, which the deck build checks; a static copy of the loss chart in `figures/pretraining_loss.png`) | `pretraining_and_rl.py` | `LOSS`, `PERIODS`, `SAMPLING`, `WRITERS`, `rlp_reward` | `P_NO_THOUGHT = 0.5` (an easy token): the same good thought earns +0.47 instead of +2.77; `PERIODS` from GPT-3.5: its first year alone fell by 0.073, more than all of GPT-4 to GPT-5.2 |
| The 19 Dec insert's Flow-GRPO toy (figure `figures/flow_grpo_toy_clean.png`; no longer in the lecture, the same run as tutorial 11, section 9) | `flow_grpo_toy.py` | `sde_step`, `step_logprobs`, `flow_grpo`, `grpo_loss` | `--beta 0`: prompt-following still reaches 1.00, but on-mode falls from 0.95 to 0.87 (samples leave the data and stay in the prompted mode's region, which the reward cannot tell apart); `0.2` instead of `0.5` random labels in `train_flow`: the model starts at 0.8 + 0.2/8 = 0.825 |

## Lecture 11 (agents)

| Slide | Code | Function | What to change |
|---|---|---|---|
| "A real run", "The whole agent in 10 lines" (native slides) | `agent_loop.py` (replays six recorded replies of the model; the commands are real and run on a temporary copy of the repo) | `agent`, `replay`, `RUN` | `max_steps=4` in `agent`: the loop stops before the fix, returns `None`, and one test still fails; your own `llm(messages, tools)` in place of the recording: a live model |
| "Every step resends everything", "The KV cache saves most of it", "Reward hacking: change the test" (native slides) | `agent_loop.py` | `tokens`, `PRICE`; `three_fixes`, `HACKS` | `"cache read": 0.4` in `PRICE` (a tenth of the input price, not a twentieth): the input costs $0.47 instead of $0.41; `abs(...)` around the difference as a fourth entry of `HACKS`: 1,350 is not 90, so the test still fails |
| "BM25: count the shared words", "BM25 in one line", "ColBERT: word by word", "Is the right passage near the top?" (native slides; the cross-encoder's scores are in the notes) | `retrieval_bike.py` (downloads three small models on the first run) | `bm25`, `dense`, `cross`, `colbert`, `metrics` | `Q = "Are bicycles allowed on the night train?"`: now the words match, and BM25 puts the right passage first (5.82, the next one 3.04) |
| "How long a task?", "Small errors add up" and the other charts (native; the numbers go to `data/agents_numbers.json`, which the deck build reads; the docstring says where each one was read) | `agents_numbers.py` | `doubling_days`, `all_right` | `doubling_days(METR, date(2019, 1, 1))`: 188 days per doubling instead of 132, because the years before 2023 were slower; `all_right(0.995, 100)`: 0.61 |
