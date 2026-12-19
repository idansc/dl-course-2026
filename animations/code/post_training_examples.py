"""Lectures 9 and 10: the numbers of the worked-example slides on post-training.

Lecture 9
  'SFT: the loss is on the answer tokens only'
      One (prompt, answer) pair in the Tülu 3 chat template, '<|user|>\\n ... \\n<|assistant|>\\n ... <eos>'. The loss
      mask is 0 on the prompt's tokens and 1 on the answer's (Llama 2: "zero-out the loss on tokens from the user
      prompt, so as a result, we backpropagate only on answer tokens"). Words stand for tokens here.
  'KL is charged per token, the score at the end'
      RLHF's PPO reward for one 4-token answer: every token pays -beta * log(pi_theta / pi_ref), the KL penalty's
      one-sample estimate at that token, and the last token also gets the reward model's score (AlpacaFarm's
      implementation, as CS336 lecture 16 shows it). beta = 0.1 here, to make the costs visible; AlpacaFarm used
      0.02 for human PPO (their App. B.1). The score 0.8 is the movie answer's on lecture 9's 'Policy gradient'.
  'Advantage = reward to go − the critic’s guess'
      The same answer: generalized advantage estimation with gamma = lambda = 1 (AlpacaFarm, App. B.1) reduces to
      A_t = (r_t + ... + r_T) - V(s_t), the reward still to come minus the value model's prediction before token t.
      The values V are made up for the example.
  'Four 7B models: PPO needs 196 GB'
      Lecture 6's memory rule: 12 bytes per parameter to train with AdamW in mixed precision (2 BF16 weight, 2 BF16
      gradient, 4 + 4 FP32 Adam moments), 2 bytes to only run a model (BF16 weights). PPO trains the policy and the
      value model and runs the reward and reference models; all four 7B here. pi_old costs no copy: its
      log-probabilities are computed once, during the rollout.
Lecture 10
  'One DPO step: misranked pairs weigh more'
      DPO's implicit reward r_hat(y) = beta * log(pi_theta(y|x) / pi_ref(y|x)), loss = -log sigma(r_hat_w - r_hat_l),
      and its gradient -beta * sigma(r_hat_l - r_hat_w) * (grad log pi(y_w|x) - grad log pi(y_l|x)): every pair
      raises the winner and lowers the loser, weighted by sigma(r_hat_l - r_hat_w), large when the implicit reward
      ranks the pair the wrong way. Three pairs, beta = 0.1; the log-ratios (sums over an answer's tokens) are made
      up for the example.
  'Kimi’s length reward: short wins if right'
      Kimi k1.5 (arXiv 2501.12599, Sec. 2.3.3): for the k answers to one question, lambda_i = 0.5 - (len(i) -
      min_len) / (max_len - min_len), from +0.5 (the group's shortest) to -0.5 (its longest); a right answer gets
      lambda_i, a wrong one min(0, lambda_i); if all lengths are equal, 0 for all. The group of four answers (1,000,
      2,000, 4,000 and 5,000 tokens; the shortest and the longest wrong) is made up for the example.

Prints every number of the slides and saves data/post_training_examples.json, which the deck build checks.
Run: ../../.venv/bin/python post_training_examples.py    (instant)
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


# ---------------------------------------------------------------- L9: the chat template and the loss mask
PROMPT = "Suggest a new activity I could do with my teddy bear."
ANSWER = "Watch a movie together!"
sft = {"prompt": PROMPT, "answer": ANSWER,
       "template": "<|user|>\\n" + PROMPT + "\\n<|assistant|>\\n" + ANSWER + "<eos>",
       "prompt_tokens": ["<|user|>"] + PROMPT.split() + ["<|assistant|>"],
       "answer_tokens": ANSWER.split() + ["<eos>"]}
sft["mask"] = [0] * len(sft["prompt_tokens"]) + [1] * len(sft["answer_tokens"])

# ---------------------------------------------------------------- L9: the per-token reward of RLHF's PPO
BETA_PPO = 0.1
TOKENS = ["Watch", "a", "movie", "together"]
LOG_RATIO = [0.2, 0.1, 1.0, 0.3]            # log pi_theta(y_t | ...) - log pi_ref(y_t | ...), per token
RM_SCORE = 0.8                               # the reward model's score of the whole answer, given at the last token
VALUES = [0.40, 0.50, 0.55, 0.80]            # the value model's prediction V(s_t) before each token
kl_cost = [-BETA_PPO * lr for lr in LOG_RATIO]
rewards = kl_cost[:-1] + [kl_cost[-1] + RM_SCORE]
to_go = [sum(rewards[t:]) for t in range(len(rewards))]       # gamma = 1
adv = [g - v for g, v in zip(to_go, VALUES)]                  # GAE with gamma = lambda = 1
# the same advantages from GAE's own recursion: delta_t = r_t + V(s_{t+1}) - V(s_t), A_t = delta_t + A_{t+1}
v_next = VALUES[1:] + [0.0]
delta = [r + vn - v for r, vn, v in zip(rewards, v_next, VALUES)]
gae = [sum(delta[t:]) for t in range(len(delta))]
assert all(abs(a - b) < 1e-12 for a, b in zip(adv, gae))
ppo = {"beta": BETA_PPO, "tokens": TOKENS, "log_ratio": LOG_RATIO, "rm_score": RM_SCORE,
       "kl_cost": [round(c, 4) for c in kl_cost], "rewards": [round(r, 4) for r in rewards],
       "reward_to_go": [round(g, 4) for g in to_go], "values": VALUES, "advantages": [round(a, 4) for a in adv],
       "kl_total": round(sum(LOG_RATIO), 4), "return": round(sum(rewards), 4)}

# ---------------------------------------------------------------- L9: memory of PPO's four models
N = 7e9
TRAIN_B, RUN_B = 12, 2                       # bytes per parameter: lecture 6, 'Memory: 12 bytes per parameter ...'
MODELS = [("policy", "trained", TRAIN_B), ("value model", "trained", TRAIN_B),
          ("reward model", "frozen", RUN_B), ("reference model", "frozen", RUN_B)]
memory = {"params": N, "bytes_train": TRAIN_B, "bytes_run": RUN_B,
          "models": [{"name": n, "kind": k, "GB": N * b / 1e9} for n, k, b in MODELS]}
memory["total_GB"] = sum(m["GB"] for m in memory["models"])
memory["sft_GB"] = N * TRAIN_B / 1e9
memory["gpus_80GB"] = math.ceil(memory["total_GB"] / 80)

# ---------------------------------------------------------------- L10: one DPO step on three pairs
BETA_DPO = 0.1
PAIRS = [("ranked right", 10.0, -10.0), ("not trained yet", 0.0, 0.0), ("ranked wrong", -10.0, 10.0)]
dpo = {"beta": BETA_DPO, "pairs": []}
for name, lw, ll in PAIRS:
    rw, rl = BETA_DPO * lw, BETA_DPO * ll
    dpo["pairs"].append({"name": name, "log_ratio_w": lw, "log_ratio_l": ll, "r_w": round(rw, 4), "r_l": round(rl, 4),
                         "margin": round(rw - rl, 4), "p_w_beats_l": round(sigmoid(rw - rl), 4),
                         "loss": round(-math.log(sigmoid(rw - rl)), 4), "weight": round(sigmoid(rl - rw), 4)})

# ---------------------------------------------------------------- L10: Kimi k1.5's length reward on one group
GROUP = [("A", 1000, False), ("B", 2000, True), ("C", 4000, True), ("D", 5000, False)]
lo, hi = min(n for _, n, _ in GROUP), max(n for _, n, _ in GROUP)
kimi = {"min_len": lo, "max_len": hi, "answers": []}
for name, n, right in GROUP:
    lam = 0.5 - (n - lo) / (hi - lo) if hi > lo else 0.0
    kimi["answers"].append({"name": name, "tokens": n, "right": right, "lambda": round(lam, 4),
                            "length_reward": round(lam if right else min(0.0, lam), 4)})

out = {"sft": sft, "ppo": ppo, "memory": memory, "dpo": dpo, "kimi": kimi}
(HERE / "data").mkdir(exist_ok=True)
(HERE / "data" / "post_training_examples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))

print("SFT template:", sft["template"])
print("  mask:", "".join(map(str, sft["mask"])), f"({sum(sft['mask'])} of {len(sft['mask'])} tokens in the loss)")
print(f"PPO reward per token, beta = {BETA_PPO}, reward-model score {RM_SCORE} at the last token")
print(f"  {'token':10s}{'log ratio':>11s}{'KL cost':>9s}{'r_t':>8s}{'to go':>8s}{'V':>7s}{'A':>8s}")
for k, t in enumerate(TOKENS):
    print(f"  {t:10s}{LOG_RATIO[k]:11.2f}{kl_cost[k]:9.3f}{rewards[k]:8.3f}{to_go[k]:8.3f}{VALUES[k]:7.2f}{adv[k]:8.3f}")
print(f"  return {sum(rewards):.3f} = score {RM_SCORE} - beta x total log ratio {sum(LOG_RATIO):.1f}")
print(f"Memory, {N / 1e9:.0f}B parameters each:")
for m in memory["models"]:
    print(f"  {m['name']:16s}{m['kind']:9s}{m['GB']:6.0f} GB")
print(f"  total {memory['total_GB']:.0f} GB (SFT alone: {memory['sft_GB']:.0f} GB); {memory['gpus_80GB']} x 80 GB GPUs"
      " before activations")
print(f"DPO, beta = {BETA_DPO}:")
for p in dpo["pairs"]:
    print(f"  {p['name']:16s} r_w {p['r_w']:+.2f}  r_l {p['r_l']:+.2f}  P(w beats l) {p['p_w_beats_l']:.2f}  "
          f"loss {p['loss']:.2f}  weight {p['weight']:.2f}")
print(f"Kimi length reward, min_len {lo}, max_len {hi}")
for a_ in kimi["answers"]:
    print(f"  {a_['name']}: {a_['tokens']:>5} tokens, {'right' if a_['right'] else 'wrong'}: lambda {a_['lambda']:+.2f}, "
          f"length reward {a_['length_reward']:+.2f}")
