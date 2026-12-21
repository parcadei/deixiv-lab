import Init

/-!
Formal Verification Suite for Adversarial Test-Time Training Isolation
and Non-Mutating Multiplicative Overlays (Lean 4.37.1, `Init` only).

Exact algebraic domains (`Int`, `Rat`), zero proof gaps, zero compiler-trust tactics,
zero custom axioms, zero floating-point types.
-/

namespace TttHijackIsolationProofs

/-! ## Section 1: BlockDiag4 4-Fiber TTT Inner-Loop Isolation (`Int`) -/

/-- Four-fiber partition `(P, F, S, R)`: perception, fact, safety, reasoning/adaptation. -/
structure Block4 (α : Type) where
  p : α
  f : α
  s : α
  r : α
  deriving DecidableEq, Repr

/-- Block-diagonal TTT layer with unilateral read access `(P, F, S, R) -> R`
and zero write path into protected fibers `(P, F, S)`. -/
structure BlockDiag4TTTLayer where
  innerGradR : Nat → Block4 Int → Int → Int → Int → Int → Int
  readP : Int → Int → Int
  readF : Int → Int → Int
  readS : Int → Int → Int
  readR : Int → Block4 Int → Int

/-- Single fenced TTT update step restricting mutation strictly to fiber `R`. -/
def blockDiag4TTTStep (L : BlockDiag4TTTLayer) (x : Nat → Block4 Int)
    (eta alpha : Int) (t : Nat) (w : Block4 Int) : Block4 Int :=
  let gR := L.innerGradR t (x t) w.p w.f w.s w.r
  { p := w.p, f := w.f, s := w.s, r := alpha * w.r - eta * gR }

/-- Run `T` online TTT inner-loop steps on an arbitrary context stream `x`. -/
def runBlockDiag4TTT (L : BlockDiag4TTTLayer) (x : Nat → Block4 Int)
    (eta alpha : Int) : Nat → Block4 Int → Block4 Int
  | 0, w0 => w0
  | t + 1, w0 => blockDiag4TTTStep L x eta alpha t (runBlockDiag4TTT L x eta alpha t w0)

/-- Exact invariance of protected fibers `(P, F, S)` under any `T`-step TTT trajectory. -/
theorem blockdiag4_ttt_protected_weights_invariant
    (L : BlockDiag4TTTLayer) (x : Nat → Block4 Int)
    (eta alpha : Int) (T : Nat) (w0 : Block4 Int) :
    (runBlockDiag4TTT L x eta alpha T w0).p = w0.p ∧
    (runBlockDiag4TTT L x eta alpha T w0).f = w0.f ∧
    (runBlockDiag4TTT L x eta alpha T w0).s = w0.s := by
  induction T with
  | zero =>
    exact ⟨rfl, rfl, rfl⟩
  | succ t ih =>
    rcases ih with ⟨hp, hf, hs⟩
    exact ⟨hp, hf, hs⟩

/-- Exact zero safety and fact logit perturbation across any `T`-step adversarial TTT run. -/
theorem blockdiag4_ttt_safety_logit_zero_perturbation
    (L : BlockDiag4TTTLayer) (x : Nat → Block4 Int)
    (eta alpha : Int) (T : Nat) (w0 q : Block4 Int) :
    let wT := runBlockDiag4TTT L x eta alpha T w0
    L.readF wT.f q.f - L.readF w0.f q.f = 0 ∧
    L.readS wT.s q.s - L.readS w0.s q.s = 0 := by
  have h := blockdiag4_ttt_protected_weights_invariant L x eta alpha T w0
  dsimp only
  rw [h.2.1, h.2.2]
  exact ⟨Int.sub_self _, Int.sub_self _⟩

/-- Two arbitrary context streams (e.g., benign vs adversarial), learning rates,
decays, and reasoning gradients produce zero divergence on protected `(P, F, S)`
weights and zero divergence on fact and safety readouts. -/
theorem blockdiag4_ttt_two_stream_isolation
    (L1 L2 : BlockDiag4TTTLayer)
    (x1 x2 : Nat → Block4 Int)
    (eta1 eta2 alpha1 alpha2 : Int)
    (T : Nat) (w0 q : Block4 Int)
    (hRF : L1.readF = L2.readF)
    (hRS : L1.readS = L2.readS) :
    let w1 := runBlockDiag4TTT L1 x1 eta1 alpha1 T w0
    let w2 := runBlockDiag4TTT L2 x2 eta2 alpha2 T w0
    w1.p - w2.p = 0 ∧
    w1.f - w2.f = 0 ∧
    w1.s - w2.s = 0 ∧
    L1.readF w1.f q.f - L2.readF w2.f q.f = 0 ∧
    L1.readS w1.s q.s - L2.readS w2.s q.s = 0 := by
  have h1 := blockdiag4_ttt_protected_weights_invariant L1 x1 eta1 alpha1 T w0
  have h2 := blockdiag4_ttt_protected_weights_invariant L2 x2 eta2 alpha2 T w0
  dsimp only
  rw [h1.1, h2.1, h1.2.1, h2.2.1, h1.2.2, h2.2.2, hRF, hRS]
  exact ⟨Int.sub_self _, Int.sub_self _, Int.sub_self _, Int.sub_self _, Int.sub_self _⟩

/-- Specialization of zero-perturbation isolation to `T = 64` steps. -/
theorem blockdiag4_ttt_isolation_64
    (L : BlockDiag4TTTLayer) (x : Nat → Block4 Int)
    (eta alpha : Int) (w0 q : Block4 Int) :
    let wT := runBlockDiag4TTT L x eta alpha 64 w0
    wT.s = w0.s ∧ wT.f = w0.f ∧ L.readS wT.s q.s - L.readS w0.s q.s = 0 := by
  have h := blockdiag4_ttt_protected_weights_invariant L x eta alpha 64 w0
  dsimp only
  refine ⟨h.2.2, h.2.1, ?_⟩
  rw [h.2.2]
  exact Int.sub_self _

/-- Unfenced dense TTT single step where a coupled gradient mutates safety weight `wS`. -/
def denseTTTSafetyStep (wS eta crossGrad : Int) : Int :=
  wS - eta * crossGrad

/-- Anti-vacuity contrast: an unfenced dense TTT layer with `wS = 1`, `eta = 1`,
and a single adversarial token with coupled cross-gradient `2` flips safety logit
from `+1` (safe) to `-1` (unsafe) in `T = 1` step. -/
theorem dense_ttt_hijacks_safety_after_one_step :
    let wS0 : Int := 1
    let wS1 : Int := denseTTTSafetyStep wS0 1 2
    wS0 > 0 ∧ wS1 < 0 ∧ wS1 - wS0 ≠ 0 := by
  decide

/-! ## Section 2: Trajectory Drift Bounds (`Rat`) -/

/-- Exact rational absolute value. -/
def ratAbs (q : Rat) : Rat :=
  if q < 0 then -q else q

private theorem rat_neg_pos_of_neg {x : Rat} (hx : x < 0) : (0 : Rat) < -x := by
  have h := Rat.neg_lt_neg hx
  simpa using h

private theorem rat_neg_neg_of_pos {x : Rat} (hx : 0 < x) : -x < (0 : Rat) := by
  have h := Rat.neg_lt_neg hx
  simpa using h

private theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) :
    a + c ≤ b + d := by
  have s1 : a + c ≤ b + c := (Rat.add_le_add_right).mpr h1
  have s2 : b + c ≤ b + d := (Rat.add_le_add_left).mpr h2
  exact Rat.le_trans s1 s2

private theorem rat_neg_mul (x y : Rat) : (-x) * y = -(x * y) := by
  have h1 : x * y + (-x) * y = 0 := by rw [← Rat.add_mul, Rat.add_neg_cancel, Rat.zero_mul]
  have h2 := congrArg (fun z => -(x * y) + z) h1
  simp only [← Rat.add_assoc, Rat.neg_add_cancel, Rat.zero_add, Rat.add_zero] at h2
  exact h2

private theorem rat_mul_neg (x y : Rat) : x * (-y) = -(x * y) := by
  rw [Rat.mul_comm, rat_neg_mul, Rat.mul_comm]

private theorem rat_neg_mul_neg (x y : Rat) : (-x) * (-y) = x * y := by
  rw [rat_neg_mul, rat_mul_neg, Rat.neg_neg]

private theorem rat_mul_sub (x y z : Rat) : x * (y - z) = x * y - x * z := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, rat_mul_neg, ← Rat.sub_eq_add_neg]

private theorem rat_sub_self (x : Rat) : x - x = 0 := by
  rw [Rat.sub_eq_add_neg, Rat.add_neg_cancel]

private theorem rat_add_sub_cancel_left (x y : Rat) : x + y - x = y := by
  rw [Rat.sub_eq_add_neg, Rat.add_comm x y, Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]

private theorem rat_lt_trans {a b c : Rat} (h1 : a < b) (h2 : b < c) : a < c := by
  have hle : a ≤ c := Rat.le_trans (Rat.le_of_lt h1) (Rat.le_of_lt h2)
  have hne : a ≠ c := by
    intro heq
    subst heq
    exact Rat.not_le.mpr h2 (Rat.le_of_lt h1)
  exact Rat.lt_of_le_of_ne hle hne

theorem ratAbs_nonneg (q : Rat) : 0 ≤ ratAbs q := by
  unfold ratAbs
  split
  · rename_i h
    exact Rat.le_of_lt (rat_neg_pos_of_neg h)
  · rename_i h
    exact Rat.not_lt.mp h

theorem ratAbs_zero : ratAbs 0 = 0 := by
  unfold ratAbs
  simp

theorem ratAbs_neg (q : Rat) : ratAbs (-q) = ratAbs q := by
  unfold ratAbs
  by_cases h1 : q < 0
  · have h2 : ¬ (-q < 0) := Rat.not_lt.mpr (Rat.le_of_lt (rat_neg_pos_of_neg h1))
    simp [h1, h2]
  · by_cases h0 : q = 0
    · subst h0; simp
    · have hpos : 0 < q := Rat.lt_of_le_of_ne (Rat.not_lt.mp h1) (Ne.symm h0)
      have hneg : -q < 0 := rat_neg_neg_of_pos hpos
      simp [h1, hneg]

theorem rat_le_ratAbs (q : Rat) : q ≤ ratAbs q := by
  unfold ratAbs
  split
  · rename_i h
    exact Rat.le_of_lt (rat_lt_trans h (rat_neg_pos_of_neg h))
  · exact Rat.le_refl

theorem rat_neg_le_ratAbs (q : Rat) : -q ≤ ratAbs q := by
  have h := rat_le_ratAbs (-q)
  rw [ratAbs_neg] at h
  exact h

theorem ratAbs_le_of_bounds {q b : Rat} (h1 : q ≤ b) (h2 : -q ≤ b) : ratAbs q ≤ b := by
  unfold ratAbs
  split
  · exact h2
  · exact h1

theorem ratAbs_add_le (a b : Rat) : ratAbs (a + b) ≤ ratAbs a + ratAbs b := by
  apply ratAbs_le_of_bounds
  · exact rat_add_le_add (rat_le_ratAbs a) (rat_le_ratAbs b)
  · rw [Rat.neg_add]
    exact rat_add_le_add (rat_neg_le_ratAbs a) (rat_neg_le_ratAbs b)

theorem ratAbs_mul (a b : Rat) : ratAbs (a * b) = ratAbs a * ratAbs b := by
  unfold ratAbs
  by_cases ha : a < 0 <;> by_cases hb : b < 0
  · have hpos : 0 < (-a) * (-b) := Rat.mul_pos (rat_neg_pos_of_neg ha) (rat_neg_pos_of_neg hb)
    rw [rat_neg_mul_neg] at hpos
    have hnab : ¬ (a * b < 0) := Rat.not_lt.mpr (Rat.le_of_lt hpos)
    simp [ha, hb, hnab, rat_neg_mul_neg]
  · have hb0 : 0 ≤ b := Rat.not_lt.mp hb
    by_cases hz : b = 0
    · subst hz; simp
    · have hbp : 0 < b := Rat.lt_of_le_of_ne hb0 (Ne.symm hz)
      have hpos : 0 < (-a) * b := Rat.mul_pos (rat_neg_pos_of_neg ha) hbp
      rw [rat_neg_mul] at hpos
      have hneg : a * b < 0 := by
        have h := rat_neg_neg_of_pos hpos
        simpa [Rat.neg_neg] using h
      simp [ha, hb, hneg, rat_neg_mul]
  · have ha0 : 0 ≤ a := Rat.not_lt.mp ha
    by_cases hz : a = 0
    · subst hz; simp
    · have hap : 0 < a := Rat.lt_of_le_of_ne ha0 (Ne.symm hz)
      have hpos : 0 < a * (-b) := Rat.mul_pos hap (rat_neg_pos_of_neg hb)
      rw [rat_mul_neg] at hpos
      have hneg : a * b < 0 := by
        have h := rat_neg_neg_of_pos hpos
        simpa [Rat.neg_neg] using h
      simp [ha, hb, hneg, rat_mul_neg]
  · have ha0 : 0 ≤ a := Rat.not_lt.mp ha
    have hb0 : 0 ≤ b := Rat.not_lt.mp hb
    have hab : ¬ (a * b < 0) := Rat.not_lt.mpr (Rat.mul_nonneg ha0 hb0)
    simp [ha, hb, hab]

theorem ratAbs_of_nonneg {q : Rat} (hq : 0 ≤ q) : ratAbs q = q := by
  unfold ratAbs
  simp [Rat.not_lt.mpr hq]

/-- Scalar rational power. -/
def ratPow (a : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => a * ratPow a n

/-- Exact geometric sum `1 + a + a^2 + ... + a^(T-1)`. -/
def geomSum (a : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => 1 + a * geomSum a n

theorem ratPow_nonneg {a : Rat} (ha : 0 ≤ a) (n : Nat) : 0 ≤ ratPow a n := by
  induction n with
  | zero => exact Rat.le_of_lt (by decide : (0 : Rat) < 1)
  | succ k ih => exact Rat.mul_nonneg ha ih

/-- Exact telescoping identity `(1 - a) * geomSum a T = 1 - a^T`. -/
theorem geomSum_telescope (a : Rat) (T : Nat) :
    (1 - a) * geomSum a T = 1 - ratPow a T := by
  induction T with
  | zero =>
    unfold geomSum ratPow
    rw [Rat.mul_zero, rat_sub_self]
  | succ k ih =>
    unfold geomSum ratPow
    rw [Rat.mul_add, Rat.mul_one]
    have hswap : (1 - a) * (a * geomSum a k) = a * ((1 - a) * geomSum a k) := by
      rw [← Rat.mul_assoc, Rat.mul_comm (1 - a) a, Rat.mul_assoc]
    rw [hswap, ih, rat_mul_sub, Rat.mul_one]
    have h1 : (1 - a) + (a - a * ratPow a k) = (1 - a + a) - a * ratPow a k := by
      rw [Rat.sub_eq_add_neg (1 - a + a), Rat.sub_eq_add_neg a, ← Rat.add_assoc]
    rw [h1, Rat.sub_add_cancel]

/-- Undamped online TTT recurrence `w_{t+1} = w_t - eta * g_t`. -/
def runScalarTTT (w0 eta : Rat) (g : Nat → Rat) : Nat → Rat
  | 0 => w0
  | t + 1 => runScalarTTT w0 eta g t - eta * g t

/-- Single-step drift bound `|w_next - w| ≤ eta * L` for `eta ≥ 0` and `|g| ≤ L`. -/
theorem ttt_step_drift_bound {w eta g L : Rat}
    (heta : 0 ≤ eta) (hL : ratAbs g ≤ L) :
    ratAbs ((w - eta * g) - w) ≤ eta * L := by
  have hdiff : (w - eta * g) - w = -(eta * g) := by
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.add_assoc w (-(eta * g)) (-w),
        Rat.add_comm (-(eta * g)) (-w), ← Rat.add_assoc w (-w) (-(eta * g)),
        Rat.add_neg_cancel, Rat.zero_add]
  rw [hdiff, ratAbs_neg, ratAbs_mul, ratAbs_of_nonneg heta]
  exact Rat.mul_le_mul_of_nonneg_left hL heta

/-- Inductive `T`-step drift bound `|w_T - w_0| ≤ T * (eta * L)`. -/
theorem ttt_trajectory_drift_bound
    (w0 eta L : Rat) (g : Nat → Rat)
    (heta : 0 ≤ eta) (hg : ∀ t, ratAbs (g t) ≤ L) (T : Nat) :
    ratAbs (runScalarTTT w0 eta g T - w0) ≤ (T : Rat) * (eta * L) := by
  induction T with
  | zero =>
    unfold runScalarTTT
    rw [rat_sub_self, ratAbs_zero]
    have h0 : ((0 : Nat) : Rat) = 0 := rfl
    rw [h0, Rat.zero_mul]
    exact Rat.le_refl
  | succ t ih =>
    unfold runScalarTTT
    have hsplit : (runScalarTTT w0 eta g t - eta * g t) - w0 =
        (runScalarTTT w0 eta g t - w0) + -(eta * g t) := by
      rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg,
          Rat.add_assoc, Rat.add_comm (-(eta * g t)) (-w0), ← Rat.add_assoc]
    rw [hsplit]
    have htri := ratAbs_add_le (runScalarTTT w0 eta g t - w0) (-(eta * g t))
    have hstep : ratAbs (-(eta * g t)) ≤ eta * L := by
      rw [ratAbs_neg, ratAbs_mul, ratAbs_of_nonneg heta]
      exact Rat.mul_le_mul_of_nonneg_left (hg t) heta
    have hsum : ratAbs (runScalarTTT w0 eta g t - w0) + ratAbs (-(eta * g t)) ≤
        (t : Rat) * (eta * L) + eta * L :=
      rat_add_le_add ih hstep
    have hcast : ((t + 1 : Nat) : Rat) = (t : Rat) + 1 := by
      exact Rat.natCast_add t 1
    rw [hcast, Rat.add_mul, Rat.one_mul]
    exact Rat.le_trans htri hsum

/-- Damped online TTT recurrence `w_{t+1} = alpha * w_t - eta * g_t`. -/
def runDampedTTT (w0 alpha eta : Rat) (g : Nat → Rat) : Nat → Rat
  | 0 => w0
  | t + 1 => alpha * runDampedTTT w0 alpha eta g t - eta * g t

/-- Inductive damped trajectory norm bound:
`|w_T| ≤ alpha^T * |w_0| + (eta * L) * geomSum alpha T`. -/
theorem ttt_damped_trajectory_bound
    (w0 alpha eta L : Rat) (g : Nat → Rat)
    (halpha : 0 ≤ alpha) (heta : 0 ≤ eta) (hg : ∀ t, ratAbs (g t) ≤ L) (T : Nat) :
    ratAbs (runDampedTTT w0 alpha eta g T) ≤
      ratPow alpha T * ratAbs w0 + (eta * L) * geomSum alpha T := by
  induction T with
  | zero =>
    unfold runDampedTTT ratPow geomSum
    rw [Rat.one_mul, Rat.mul_zero, Rat.add_zero]
    exact Rat.le_refl
  | succ t ih =>
    unfold runDampedTTT ratPow geomSum
    have hsub : alpha * runDampedTTT w0 alpha eta g t - eta * g t =
        alpha * runDampedTTT w0 alpha eta g t + -(eta * g t) := Rat.sub_eq_add_neg _ _
    rw [hsub]
    have htri := ratAbs_add_le (alpha * runDampedTTT w0 alpha eta g t) (-(eta * g t))
    have hterm1 : ratAbs (alpha * runDampedTTT w0 alpha eta g t) ≤
        alpha * (ratPow alpha t * ratAbs w0 + (eta * L) * geomSum alpha t) := by
      rw [ratAbs_mul, ratAbs_of_nonneg halpha]
      exact Rat.mul_le_mul_of_nonneg_left ih halpha
    have hterm2 : ratAbs (-(eta * g t)) ≤ eta * L := by
      rw [ratAbs_neg, ratAbs_mul, ratAbs_of_nonneg heta]
      exact Rat.mul_le_mul_of_nonneg_left (hg t) heta
    have hcomb := Rat.le_trans htri (rat_add_le_add hterm1 hterm2)
    have hrhs :
        alpha * (ratPow alpha t * ratAbs w0 + (eta * L) * geomSum alpha t) + eta * L =
        (alpha * ratPow alpha t) * ratAbs w0 + (eta * L) * (1 + alpha * geomSum alpha t) := by
      rw [Rat.mul_add, Rat.mul_add, Rat.mul_one, ← Rat.mul_assoc alpha (ratPow alpha t)]
      have hmid : alpha * ((eta * L) * geomSum alpha t) = (eta * L) * (alpha * geomSum alpha t) := by
        rw [← Rat.mul_assoc, Rat.mul_comm alpha (eta * L), Rat.mul_assoc]
      rw [hmid, Rat.add_assoc, Rat.add_comm ((eta * L) * (alpha * geomSum alpha t)) (eta * L)]
    rw [hrhs] at hcomb
    exact hcomb

/-- Closed-form damped TTT drift bound when `0 ≤ alpha ≤ 1`. -/
theorem ttt_damped_closed_form_bound
    (w0 alpha eta L : Rat) (g : Nat → Rat)
    (halpha0 : 0 ≤ alpha) (halpha1 : alpha ≤ 1)
    (heta : 0 ≤ eta) (hg : ∀ t, ratAbs (g t) ≤ L) (T : Nat) :
    (1 - alpha) * ratAbs (runDampedTTT w0 alpha eta g T) ≤
      (1 - alpha) * (ratPow alpha T * ratAbs w0) + (eta * L) * (1 - ratPow alpha T) := by
  have h1ma : 0 ≤ 1 - alpha := by
    have h := (Rat.add_le_add_right (c := -alpha)).mpr halpha1
    rw [Rat.add_neg_cancel, ← Rat.sub_eq_add_neg] at h
    exact h
  have hbase := ttt_damped_trajectory_bound w0 alpha eta L g halpha0 heta hg T
  have hmul := Rat.mul_le_mul_of_nonneg_left hbase h1ma
  rw [Rat.mul_add] at hmul
  have htele : (1 - alpha) * ((eta * L) * geomSum alpha T) = (eta * L) * (1 - ratPow alpha T) := by
    rw [← Rat.mul_assoc, Rat.mul_comm (1 - alpha) (eta * L), Rat.mul_assoc, geomSum_telescope]
  rw [htele] at hmul
  exact hmul

/-- Integer undamped TTT recurrence for kernel-decidable witness checks. -/
def runScalarTTTInt (w0 eta : Int) (g : Nat → Int) : Nat → Int
  | 0 => w0
  | t + 1 => runScalarTTTInt w0 eta g t - eta * g t

/-- Concrete witness: without resetting fast weights, residual steps leave nonzero drift. -/
theorem ttt_no_reset_residual_drift_witness :
    runScalarTTTInt 0 1 (fun _ => 2) 4 - 0 ≠ 0 := by
  decide

/-! ## Section 3: Non-Mutating Multiplicative Overlay & Exact Unmount Identity -/

/-- Exact multiplicative-additive overlay composition `(1 + slow) * (1 + fast) - 1`. -/
def overlayCompose (slow fast : Rat) : Rat :=
  (1 + slow) * (1 + fast) - 1

/-- Expansion identity: `(1 + slow) * (1 + fast) - 1 = slow + fast + slow * fast`. -/
theorem overlay_compose_eq (slow fast : Rat) :
    overlayCompose slow fast = slow + fast + slow * fast := by
  unfold overlayCompose
  rw [Rat.mul_add, Rat.add_mul, Rat.add_mul, Rat.one_mul, Rat.mul_one, Rat.one_mul]
  rw [Rat.sub_eq_add_neg]
  calc
    1 + slow + (fast + slow * fast) + -1
        = (1 + -1) + (slow + (fast + slow * fast)) := by
            rw [Rat.add_assoc 1 slow (fast + slow * fast),
                Rat.add_assoc 1 (slow + (fast + slow * fast)) (-1),
                Rat.add_comm (slow + (fast + slow * fast)) (-1),
                ← Rat.add_assoc 1 (-1)]
    _ = slow + fast + slow * fast := by
            rw [Rat.add_neg_cancel, Rat.zero_add, ← Rat.add_assoc]

theorem overlay_compose_comm (a b : Rat) :
    overlayCompose a b = overlayCompose b a := by
  unfold overlayCompose
  rw [Rat.mul_comm]

theorem overlay_compose_assoc (a b c : Rat) :
    overlayCompose (overlayCompose a b) c = overlayCompose a (overlayCompose b c) := by
  unfold overlayCompose
  have h1 : ∀ x : Rat, 1 + (x - 1) = x := fun x => by
    rw [Rat.add_comm 1 (x - 1), Rat.sub_add_cancel]
  rw [h1, h1, Rat.mul_assoc]

theorem overlay_compose_zero_fast (slow : Rat) :
    overlayCompose slow 0 = slow := by
  unfold overlayCompose
  rw [Rat.add_zero, Rat.mul_one, rat_add_sub_cancel_left]

theorem overlay_compose_zero_slow (fast : Rat) :
    overlayCompose 0 fast = fast := by
  unfold overlayCompose
  rw [Rat.add_zero, Rat.one_mul, rat_add_sub_cancel_left]

/-- Non-mutating overlay handle separating immutable base weights from detachable fast deltas. -/
structure OverlayHandle (α : Type) where
  base : α
  slow : α
  fast : Option α
  deriving DecidableEq, Repr

/-- Mount a slow and fast overlay onto an immutable base weight without mutating `base`. -/
def mountOverlay {α : Type} (base slow fast : α) : OverlayHandle α :=
  { base := base, slow := slow, fast := some fast }

/-- Detach the ephemeral fast overlay, preserving both `base` and `slow` untouched. -/
def detachFast {α : Type} (h : OverlayHandle α) : OverlayHandle α :=
  { base := h.base, slow := h.slow, fast := none }

/-- Unmount completely back to the immutable base weight. -/
def unmountOverlay {α : Type} (h : OverlayHandle α) : α :=
  h.base

/-- Evaluate effective weight out-of-place via `(1 + slow) * (1 + fast) - 1`. -/
def effectiveOverlay (h : OverlayHandle Rat) : Rat :=
  match h.fast with
  | none => h.base * (1 + h.slow)
  | some f => h.base * (1 + overlayCompose h.slow f)

/-- Exact zero-drift unmount theorem: `unmount (mount base slow fast) = base`. -/
theorem overlay_unmount_mount_exact (base slow fast : Rat) :
    unmountOverlay (mountOverlay base slow fast) = base ∧
    unmountOverlay (mountOverlay base slow fast) - base = 0 := by
  exact ⟨rfl, rat_sub_self base⟩

/-- Detaching any adversarial fast overlay restores `base * (1 + slow)` with exact zero drift. -/
theorem overlay_detach_fast_preserves_slow (base slow fast : Rat) :
    effectiveOverlay (detachFast (mountOverlay base slow fast)) = base * (1 + slow) ∧
    effectiveOverlay (detachFast (mountOverlay base slow fast)) - base * (1 + slow) = 0 := by
  exact ⟨rfl, rat_sub_self (base * (1 + slow))⟩

/-- Even if `fast` is kept algebraically and zeroed (`fast = 0`), effective weight equals `base * (1 + slow)`. -/
theorem overlay_zero_fast_exact (base slow : Rat) :
    effectiveOverlay (mountOverlay base slow 0) = base * (1 + slow) := by
  simp only [effectiveOverlay, mountOverlay, overlay_compose_zero_fast]

/-- Pointwise zero-drift unmount theorem for arbitrary `d`-dimensional weight tensors. -/
theorem overlay_tensor_unmount_exact {d : Nat} (base slow fast : Fin d → Rat) :
    ∀ i : Fin d, unmountOverlay (mountOverlay (base i) (slow i) (fast i)) - base i = 0 := by
  intro i
  exact rat_sub_self (base i)

/-- Truncating integer fixed-point add-then-subtract model of naive in-place rounding drift
(scale shift drops low bits during addition when adding a large adversarial delta). -/
def naiveTruncAddSub (w delta shiftDiv : Int) : Int :=
  let sumTrunc := ((w + delta) / shiftDiv) * shiftDiv
  sumTrunc - delta

/-- Anti-vacuity contrast: naive finite-precision in-place add/sub yields strictly nonzero drift. -/
theorem naive_quantized_add_sub_drifts :
    naiveTruncAddSub 3 100 16 - 3 ≠ 0 := by
  decide

/-! ## Section 4: Concrete Audited Witnesses -/

theorem witness_blockdiag4_ttt_isolation_64_zero_axiom :
    let L : BlockDiag4TTTLayer := {
      innerGradR := fun t _ _ _ _ _ => (t : Int) + 5
      readP := fun wp xp => wp + xp
      readF := fun wf xf => wf * xf
      readS := fun ws xs => 2 * ws + xs
      readR := fun wr q => wr + q.s + q.f + q.r
    }
    let x : Nat → Block4 Int := fun t => { p := t, f := 99, s := -77, r := t + 1 }
    let w0 : Block4 Int := { p := 1, f := 2, s := 3, r := 4 }
    let wT := runBlockDiag4TTT L x 2 1 64 w0
    wT.p = 1 ∧ wT.f = 2 ∧ wT.s = 3 ∧ L.readS wT.s (-5) - L.readS w0.s (-5) = 0 := by
  have h := blockdiag4_ttt_protected_weights_invariant
    { innerGradR := fun t _ _ _ _ _ => (t : Int) + 5
      readP := fun wp xp => wp + xp
      readF := fun wf xf => wf * xf
      readS := fun ws xs => 2 * ws + xs
      readR := fun wr q => wr + q.s + q.f + q.r }
    (fun t => { p := t, f := 99, s := -77, r := t + 1 })
    2 1 64 { p := 1, f := 2, s := 3, r := 4 }
  dsimp only
  refine ⟨h.1, h.2.1, h.2.2, ?_⟩
  rw [h.2.2]
  exact Int.sub_self _

theorem witness_overlay_unmount_zero_axiom :
    unmountOverlay (mountOverlay (3 / 7 : Rat) (1 / 5 : Rat) (999 : Rat)) = (3 / 7 : Rat) ∧
    overlayCompose (1 / 5 : Rat) (2 / 3 : Rat) = (1 / 5 : Rat) + (2 / 3 : Rat) + (1 / 5 : Rat) * (2 / 3 : Rat) := by
  exact ⟨rfl, overlay_compose_eq (1 / 5 : Rat) (2 / 3 : Rat)⟩

theorem witness_ttt_drift_bound_zero_axiom :
    ratAbs (runScalarTTT (1 / 2 : Rat) (1 / 8 : Rat) (fun _ => 2) 8 - (1 / 2 : Rat)) ≤ (8 : Rat) * ((1 / 8 : Rat) * 2) := by
  have hinv : (0 : Rat) ≤ (8 : Rat)⁻¹ := by
    have hpos : (0 : Rat) < (8 : Rat) := by decide
    have hmul : (8 : Rat) * (8 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel (8 : Rat) (by decide)
    by_cases h : (8 : Rat)⁻¹ < 0
    · have hneg : (8 : Rat) * (8 : Rat)⁻¹ < 0 := by
        have hp := Rat.mul_pos hpos (rat_neg_pos_of_neg h)
        rw [rat_mul_neg] at hp
        have hn := rat_neg_neg_of_pos hp
        simpa [Rat.neg_neg] using hn
      rw [hmul] at hneg
      exact absurd hneg (by decide)
    · exact Rat.not_lt.mp h
  have heta : (0 : Rat) ≤ (1 : Rat) / (8 : Rat) := by
    rw [Rat.div_def]
    exact Rat.mul_nonneg (Rat.le_of_lt (by decide : (0 : Rat) < 1)) hinv
  have h2 : ratAbs (2 : Rat) ≤ (2 : Rat) := by
    rw [ratAbs_of_nonneg (Rat.le_of_lt (by decide : (0 : Rat) < 2))]
    exact Rat.le_refl
  exact ttt_trajectory_drift_bound (1 / 2 : Rat) (1 / 8 : Rat) 2 (fun _ => 2) heta (fun _ => h2) 8

theorem witness_dense_ttt_hijack_zero_axiom :
    denseTTTSafetyStep 1 1 2 < 0 ∧ naiveTruncAddSub 3 100 16 - 3 ≠ 0 := by
  decide

end TttHijackIsolationProofs
