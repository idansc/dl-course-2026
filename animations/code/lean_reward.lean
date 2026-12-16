/-
Lecture 9, 'Lean: checking every step': the same claim with a right and a wrong proof.

Lean compiles the first proof (reward 1) and rejects the second at `omega` (reward 0):
    omega could not prove the goal: a possible counterexample may satisfy the constraints ...

`use` supplies the k of `∃ k`; `omega` decides linear arithmetic over the integers and the natural numbers.
This is the reward DeepSeek-Prover-V2 trains with (GRPO; 1 if Lean accepts the proof, 0 otherwise).

Run: paste into https://live.lean-lang.org (tested with Lean 4.37.0 and Mathlib).
-/
import Mathlib

theorem even_add_even (m n : Nat) :
    ∃ k, 2 * m + 2 * n = 2 * k := by
  use m + n   -- take k = m + n
  omega       -- check the arithmetic

theorem even_add_even_wrong (m n : Nat) :
    ∃ k, 2 * m + 2 * n = 2 * k := by
  use m * n   -- take k = m * n
  omega       -- check the arithmetic
