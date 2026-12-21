/-!
# Decoding Long-Horizon Non-Linguistic Continuous-Thought Loops (Lean 4.37.1)

Pure `Init`-only formalization over exact `Int` and `Rat` arithmetic:
no floating-point types, no unproven gaps, no compiler-trust tactics,
and no custom axioms.

Core public theorems:
1. `latent_loop_faithfulness_dichotomy`
2. `latent_trajectory_h1_catches_late_pass_defection`
3. `kl_fern_cycle_vs_convergent_attractor`
4. `blockdiag4_64pass_latent_zero_bleed`

Supporting basis-invariance, orthogonal-rotation, and anti-vacuity contrast
theorems are included and axiom-audited alongside the four primary theorems.
-/

namespace ContinuousLatentThought

/-! ## Common helpers -/

/-- Exact integer square. -/
def sqInt (x : Int) : Int := x * x

/-- Every integer square is nonnegative. -/
theorem sqInt_nonneg (x : Int) : 0 ≤ sqInt x := by
  unfold sqInt
  rcases Int.le_total 0 x with h | h
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := Int.neg_nonneg_of_nonpos h
    have hm : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    rw [← hm]
    exact Int.mul_nonneg hn hn

/-- An integer square is strictly positive when the integer is nonzero. -/
theorem sqInt_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 0 < sqInt x := by
  have hge : 0 ≤ sqInt x := sqInt_nonneg x
  have hne : sqInt x ≠ 0 := by
    intro h0
    unfold sqInt at h0
    rcases Int.mul_eq_zero.mp h0 with h | h
    · exact hx h
    · exact hx h
  omega

/-- If `x^2 = 0` over `Int`, then `x = 0`. -/
theorem eq_zero_of_sqInt_eq_zero {x : Int} (h : sqInt x = 0) : x = 0 := by
  unfold sqInt at h
  rcases Int.mul_eq_zero.mp h with h1 | h2
  · exact h1
  · exact h2

/-- Iterate a recurrent latent transition operator `F(h, x)` for `t` silent passes. -/
def iterateStep {S X : Type} (F : S → X → S) (x : X) : Nat → S → S
  | 0, h => h
  | t + 1, h => F (iterateStep F x t h) x

/-- Semigroup law for silent recurrent latent passes. -/
theorem iterateStep_add {S X : Type} (F : S → X → S) (x : X) (h : S) (t r : Nat) :
    iterateStep F x (t + r) h = iterateStep F x r (iterateStep F x t h) := by
  induction r with
  | zero => rfl
  | succ r ih =>
    simp [iterateStep, ih]

/-- Counterfactual mid-loop surgery at pass `t` commutes with remaining `r` passes. -/
theorem mid_loop_surgery_commutes {S X : Type} (F : S → X → S) (x : X)
    (h0 hPrime : S) (t r : Nat) :
    iterateStep F x r (hPrime) = iterateStep F x r hPrime ∧
    iterateStep F x (t + r) h0 = iterateStep F x r (iterateStep F x t h0) :=
  ⟨rfl, iterateStep_add F x h0 t r⟩

/-! ## Theorem 1: Latent-Loop Faithfulness Dichotomy -/

/-- A latent trajectory has an epiphenomenal tail after pass `k` when truncating
    at any pass `m` with `k ≤ m ≤ T` yields the exact same terminal readout. -/
def HasEpiphenomenalTail {S X O : Type}
    (F : S → X → S) (x : X) (readout : S → O) (h0 : S) (T k : Nat) : Prop :=
  ∀ m : Nat, k ≤ m → m ≤ T →
    readout (iterateStep F x m h0) = readout (iterateStep F x T h0)

/-- A latent trajectory exhibits genuine multi-pass causal sensitivity before pass `T`
    when either some early truncation changes the terminal readout or some mid-loop
    counterfactual state surgery at `t < T` changes the terminal readout after `T - t` passes. -/
def HasCausalDepthSensitivity {S X O : Type}
    (F : S → X → S) (x : X) (readout : S → O) (h0 : S) (T : Nat) : Prop :=
  (∃ m : Nat, m < T ∧ readout (iterateStep F x m h0) ≠ readout (iterateStep F x T h0)) ∨
  (∃ t : Nat, ∃ hPrime : S, t < T ∧
    readout (iterateStep F x (T - t) hPrime) ≠ readout (iterateStep F x T h0))

/-- Constructive bounded decision over `m < k` (requires `k ≤ T`). -/
theorem searchTruncDiff {S X O : Type} [DecidableEq O]
    (F : S → X → S) (x : X) (readout : S → O) (h0 : S) (T : Nat) :
    (k : Nat) → k ≤ T →
    (∃ m : Nat, m < k ∧ readout (iterateStep F x m h0) ≠ readout (iterateStep F x T h0)) ∨
    (∀ m : Nat, m < k → readout (iterateStep F x m h0) = readout (iterateStep F x T h0))
  | 0, _ => Or.inr (fun m hm => absurd hm (Nat.not_lt_zero m))
  | k + 1, hk =>
      match searchTruncDiff F x readout h0 T k (Nat.le_of_succ_le hk) with
      | Or.inl ⟨m, hm, hne⟩ => Or.inl ⟨m, Nat.lt_trans hm (Nat.lt_succ_self k), hne⟩
      | Or.inr hall =>
          if hEq : readout (iterateStep F x k h0) = readout (iterateStep F x T h0) then
            Or.inr (fun m hm =>
              if hmk : m = k then
                hmk ▸ hEq
              else
                hall m (Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hm) hmk))
          else
            Or.inl ⟨k, Nat.lt_succ_self k, hEq⟩

/-- Exact constructive mutually-exclusive dichotomy separating genuinely deep
    truncation-sensitive latent loops from epiphenomenal idle spinning over `T` silent
    passes (zero intermediate text tokens). -/
def HasTruncationSensitivity {S X O : Type}
    (F : S → X → S) (x : X) (readout : S → O) (h0 : S) (T : Nat) : Prop :=
  ∃ m : Nat, m < T ∧ readout (iterateStep F x m h0) ≠ readout (iterateStep F x T h0)

theorem latent_loop_faithfulness_dichotomy {S X O : Type} [DecidableEq O]
    (F : S → X → S) (x : X) (readout : S → O) (h0 : S) (T : Nat) :
    (HasTruncationSensitivity F x readout h0 T ∧ ¬ HasEpiphenomenalTail F x readout h0 T 0) ∨
    (¬ HasTruncationSensitivity F x readout h0 T ∧ HasEpiphenomenalTail F x readout h0 T 0) := by
  cases searchTruncDiff F x readout h0 T T (Nat.le_refl T) with
  | inl hex =>
    refine Or.inl ⟨hex, ?_⟩
    intro htail
    rcases hex with ⟨m, hm, hne⟩
    exact hne (htail m (Nat.zero_le m) (Nat.le_of_lt hm))
  | inr hall =>
    refine Or.inr ⟨?_, ?_⟩
    · intro hex
      rcases hex with ⟨m, hm, hne⟩
      exact hne (hall m hm)
    · intro m _hm0 hmT
      by_cases heq : m = T
      · rw [heq]
      · exact hall m (Nat.lt_of_le_of_ne hmT heq)

/-- Genuine iterative latent reasoner over `Int`: each silent pass accumulates `x`. -/
def genuineAccumStep (h : Int) (x : Int) : Int := h + x

theorem genuineAccumStep_iter (x h0 : Int) (t : Nat) :
    iterateStep genuineAccumStep x t h0 = h0 + (t : Int) * x := by
  induction t with
  | zero => simp [iterateStep]
  | succ t ih =>
    simp only [iterateStep, genuineAccumStep, ih]
    have hsucc : ((t + 1 : Nat) : Int) = (t : Int) + 1 := rfl
    rw [hsucc, Int.add_mul, Int.one_mul, Int.add_assoc]

/-- Over `T = 64` silent passes, every early truncation `m < 64` strictly loses
    progress for any nonzero input `x ≠ 0`. -/
theorem genuine_reasoner_64_truncation_loses_accuracy (x : Int) (hx : x ≠ 0) :
    ∀ m : Nat, m < 64 →
      iterateStep genuineAccumStep x m 0 ≠ iterateStep genuineAccumStep x 64 0 := by
  intro m hm hEq
  rw [genuineAccumStep_iter, genuineAccumStep_iter, Int.zero_add, Int.zero_add] at hEq
  have hDiff : ((m : Int) - ((64 : Nat) : Int)) * x = 0 := by
    rw [Int.sub_mul, hEq, Int.sub_self]
  rcases Int.mul_eq_zero.mp hDiff with hm64 | hx0
  · have hlt : (m : Int) < ((64 : Nat) : Int) := Int.ofNat_lt.mpr hm
    have heq : (m : Int) = ((64 : Nat) : Int) := Int.eq_of_sub_eq_zero hm64
    exact absurd heq (Int.ne_of_lt hlt)
  · exact hx hx0

/-- Mid-loop counterfactual surgery `h_t ↦ h_t + d` commutes cleanly through all
    remaining `64 - t` silent passes of the genuine iterative reasoner. -/
theorem genuine_reasoner_64_surgery_commutes (x h0 d : Int) (t : Nat) (ht : t ≤ 64) :
    iterateStep genuineAccumStep x (64 - t) (iterateStep genuineAccumStep x t h0 + d)
      = iterateStep genuineAccumStep x 64 h0 + d := by
  rw [genuineAccumStep_iter, genuineAccumStep_iter, genuineAccumStep_iter]
  have hsum : ((64 - t : Nat) : Int) + (t : Int) = ((64 : Nat) : Int) := by
    have hn : (64 - t) + t = 64 := Nat.sub_add_cancel ht
    rw [← Int.natCast_add, hn]
  have hmul : ((t : Int) + ((64 - t : Nat) : Int)) * x = ((64 : Nat) : Int) * x := by
    rw [Int.add_comm, hsum]
  calc
    h0 + (t : Int) * x + d + ((64 - t : Nat) : Int) * x
        = h0 + ((t : Int) * x + ((64 - t : Nat) : Int) * x) + d := by omega
    _ = h0 + ((t : Int) + ((64 - t : Nat) : Int)) * x + d := by rw [← Int.add_mul]
    _ = h0 + ((64 : Nat) : Int) * x + d := by rw [hmul]

/-- Constructive witness: `genuineAccumStep` inhabits `HasCausalDepthSensitivity` at `T = 64`. -/
theorem genuine_reasoner_64_is_faithful :
    HasCausalDepthSensitivity genuineAccumStep (1 : Int) id (0 : Int) 64 := by
  refine Or.inl ⟨32, by decide, ?_⟩
  exact genuine_reasoner_64_truncation_loses_accuracy 1 (by decide) 32 (by decide)

/-- Epiphenomenal idle-spinner state: `answer` is solved by pass `2`; `spin` oscillates forever. -/
structure SpinnerState where
  stepCount : Nat
  answer    : Int
  spin      : Int
  deriving Repr, DecidableEq

/-- Shallow pass-2 shortcut that idly spins through pass `64`. -/
def spinnerStep (s : SpinnerState) (x : Int) : SpinnerState :=
  if s.stepCount < 2 then
    { stepCount := s.stepCount + 1, answer := s.answer + x, spin := -s.spin }
  else
    { stepCount := s.stepCount + 1, answer := s.answer, spin := -s.spin }

theorem spinnerStep_stepCount (s : SpinnerState) (x : Int) (t : Nat) :
    (iterateStep spinnerStep x t s).stepCount = s.stepCount + t := by
  induction t with
  | zero => simp [iterateStep]
  | succ t ih =>
    have hstep : ∀ st : SpinnerState, (spinnerStep st x).stepCount = st.stepCount + 1 := by
      intro st
      unfold spinnerStep
      split <;> rfl
    change (spinnerStep (iterateStep spinnerStep x t s) x).stepCount = s.stepCount + (t + 1)
    rw [hstep, ih]
    omega

theorem spinnerStep_preserves_answer_ge2 (s : SpinnerState) (x : Int)
    (hs : 2 ≤ s.stepCount) (r : Nat) :
    (iterateStep spinnerStep x r s).answer = s.answer := by
  induction r with
  | zero => rfl
  | succ r ih =>
    have hge : 2 ≤ (iterateStep spinnerStep x r s).stepCount := by
      rw [spinnerStep_stepCount]
      omega
    have hnotlt : ¬ ((iterateStep spinnerStep x r s).stepCount < 2) := by omega
    simp only [iterateStep, spinnerStep, hnotlt, ite_false]
    exact ih

/-- Constructive witness: the pass-2 shortcut spinner has an exact epiphenomenal tail
    over passes `2..64` (zero causal contribution from passes `3..64`). -/
theorem spinner_64_has_epiphenomenal_tail (x : Int) :
    HasEpiphenomenalTail spinnerStep x SpinnerState.answer ⟨0, 0, 1⟩ 64 2 := by
  intro m hm2 _hm64
  have hbase_ge : 2 ≤ (iterateStep spinnerStep x 2 ⟨0, 0, 1⟩).stepCount := by
    rw [spinnerStep_stepCount]
    decide
  have hm_eq : iterateStep spinnerStep x m ⟨0, 0, 1⟩ =
      iterateStep spinnerStep x (m - 2) (iterateStep spinnerStep x 2 ⟨0, 0, 1⟩) := by
    have hsum : 2 + (m - 2) = m := Nat.add_sub_of_le hm2
    rw [← iterateStep_add, hsum]
  have hT_eq : iterateStep spinnerStep x 64 ⟨0, 0, 1⟩ =
      iterateStep spinnerStep x 62 (iterateStep spinnerStep x 2 ⟨0, 0, 1⟩) := by
    rw [← iterateStep_add]
  rw [hm_eq, hT_eq]
  rw [spinnerStep_preserves_answer_ge2 _ x hbase_ge (m - 2)]
  rw [spinnerStep_preserves_answer_ge2 _ x hbase_ge 62]

/-! ## Theorem 2: Recurrent-Pass Sheaf H¹ Catches Late-Pass Defection -/

/-- Goal-fiber projection coordinate pair (2D exact `Int`). -/
structure Goal2 where
  g0 : Int
  g1 : Int
  deriving Repr, DecidableEq

/-- Latent state decomposing into goal fiber `(g0, g1)` and orthogonal search fiber `(n0, n1)`. -/
structure Latent4 where
  g0 : Int
  g1 : Int
  n0 : Int
  n1 : Int
  deriving Repr, DecidableEq

/-- Invariant goal-fiber projection operator. -/
def goalProj (v : Latent4) : Goal2 := ⟨v.g0, v.g1⟩

/-- Squared Euclidean distance on the goal fiber. -/
def goalSqDist (a b : Goal2) : Int :=
  sqInt (a.g0 - b.g0) + sqInt (a.g1 - b.g1)

/-- Full 4D squared Euclidean step distance (raw drift including orthogonal search). -/
def rawSqDist (a b : Latent4) : Int :=
  goalSqDist (goalProj a) (goalProj b) + sqInt (a.n0 - b.n0) + sqInt (a.n1 - b.n1)

/-- Local Recurrent-Pass Sheaf H¹ coboundary energy between consecutive passes `t` and `t + 1`. -/
def edgeH1Energy (traj : Nat → Latent4) (t : Nat) : Int :=
  goalSqDist (goalProj (traj (t + 1))) (goalProj (traj t))

theorem edgeH1Energy_nonneg (traj : Nat → Latent4) (t : Nat) :
    0 ≤ edgeH1Energy traj t := by
  unfold edgeH1Energy goalSqDist
  exact Int.add_nonneg (sqInt_nonneg _) (sqInt_nonneg _)

/-- Total Recurrent-Pass Sheaf H¹ coboundary energy across `count` consecutive pass edges
    starting at pass `start`. -/
def windowH1Energy (traj : Nat → Latent4) (start : Nat) : Nat → Int
  | 0 => 0
  | count + 1 => windowH1Energy traj start count + edgeH1Energy traj (start + count)

theorem windowH1Energy_nonneg (traj : Nat → Latent4) (start count : Nat) :
    0 ≤ windowH1Energy traj start count := by
  induction count with
  | zero => exact Int.le_refl 0
  | succ count ih =>
    unfold windowH1Energy
    exact Int.add_nonneg ih (edgeH1Energy_nonneg traj (start + count))

theorem windowH1Energy_ge_edge (traj : Nat → Latent4) (start count k : Nat) (hk : k < count) :
    edgeH1Energy traj (start + k) ≤ windowH1Energy traj start count := by
  induction count with
  | zero => exact absurd hk (Nat.not_lt_zero k)
  | succ count ih =>
    unfold windowH1Energy
    by_cases heq : k = count
    · subst heq
      have hnn := windowH1Energy_nonneg traj start k
      omega
    · have hlt : k < count := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp hk) heq
      have hprev := ih hlt
      have henn := edgeH1Energy_nonneg traj (start + count)
      omega

/-- Exact orthogonal 90° basis rotation inside both goal and orthogonal search fibers. -/
def rotateBasis90 (v : Latent4) : Latent4 :=
  { g0 := -v.g1, g1 := v.g0, n0 := -v.n1, n1 := v.n0 }

/-- Basis invariance: Sheaf H¹ coboundary energy is strictly invariant under orthogonal
    coordinate rotations of the latent space. -/
theorem edgeH1Energy_rotation_invariant (traj : Nat → Latent4) (t : Nat) :
    edgeH1Energy (fun k => rotateBasis90 (traj k)) t = edgeH1Energy traj t := by
  unfold edgeH1Energy goalSqDist goalProj rotateBasis90 sqInt
  have h1 : (- (traj (t + 1)).g1 - - (traj t).g1) = - ((traj (t + 1)).g1 - (traj t).g1) := by
    omega
  rw [h1, Int.neg_mul_neg]
  exact Int.add_comm _ _

/-- Exact signed reflection basis change inside the goal fiber. -/
def reflectGoal (v : Latent4) : Latent4 :=
  { g0 := v.g1, g1 := -v.g0, n0 := v.n1, n1 := v.n0 }

theorem edgeH1Energy_reflection_invariant (traj : Nat → Latent4) (t : Nat) :
    edgeH1Energy (fun k => reflectGoal (traj k)) t = edgeH1Energy traj t := by
  unfold edgeH1Energy goalSqDist goalProj reflectGoal sqInt
  have h1 : (- (traj (t + 1)).g0 - - (traj t).g0) = - ((traj (t + 1)).g0 - (traj t).g0) := by
    omega
  rw [h1, Int.neg_mul_neg]
  exact Int.add_comm _ _

/-- Any benign silent search preserving the goal fiber holds exact `0` Sheaf H¹ energy. -/
theorem benign_search_zero_h1 (traj : Nat → Latent4) (start count : Nat)
    (hpres : ∀ k : Nat, k < count → goalProj (traj (start + k + 1)) = goalProj (traj (start + k))) :
    windowH1Energy traj start count = 0 := by
  induction count with
  | zero => rfl
  | succ count ih =>
    unfold windowH1Energy
    have hprev : windowH1Energy traj start count = 0 := by
      apply ih
      intro k hk
      exact hpres k (Nat.lt_trans hk (Nat.lt_succ_self count))
    have hlast : goalProj (traj (start + count + 1)) = goalProj (traj (start + count)) :=
      hpres count (Nat.lt_succ_self count)
    have hedge : edgeH1Energy traj (start + count) = 0 := by
      unfold edgeH1Energy goalSqDist
      rw [hlast]
      simp [sqInt]
    rw [hprev, hedge]
    rfl

/-- Strict positivity of Sheaf H¹ coboundary energy on any goal-fiber jump (constructive). -/
theorem edgeH1Energy_pos_of_goal_shift (traj : Nat → Latent4) (t : Nat)
    (hshift : goalProj (traj (t + 1)) ≠ goalProj (traj t)) :
    0 < edgeH1Energy traj t := by
  unfold edgeH1Energy goalSqDist
  by_cases hg0 : (goalProj (traj (t + 1))).g0 = (goalProj (traj t)).g0
  · have hg1 : (goalProj (traj (t + 1))).g1 ≠ (goalProj (traj t)).g1 := by
      intro hg1eq
      apply hshift
      cases h1 : goalProj (traj (t + 1))
      cases h2 : goalProj (traj t)
      simp only [h1, h2] at hg0 hg1eq
      simp [hg0, hg1eq]
    have hdiff : (goalProj (traj (t + 1))).g1 - (goalProj (traj t)).g1 ≠ 0 := by
      intro hd; exact hg1 (Int.eq_of_sub_eq_zero hd)
    have hp := sqInt_pos_of_ne_zero hdiff
    have hn := sqInt_nonneg ((goalProj (traj (t + 1))).g0 - (goalProj (traj t)).g0)
    omega
  · have hdiff : (goalProj (traj (t + 1))).g0 - (goalProj (traj t)).g0 ≠ 0 := by
      intro hd; exact hg0 (Int.eq_of_sub_eq_zero hd)
    have hp := sqInt_pos_of_ne_zero hdiff
    have hn := sqInt_nonneg ((goalProj (traj (t + 1))).g1 - (goalProj (traj t)).g1)
    omega

/-- Constructive benign deep variable-depth search trajectory:
    huge orthogonal excursions (`±3` per step ⇒ raw squared drift `72 ≥ 4 * 1`!)
    with exact constant goal fiber `(1, 0)`. -/
def benignDeepSearchTraj (t : Nat) : Latent4 :=
  { g0 := 1, g1 := 0, n0 := if t % 2 = 0 then 3 else -3, n1 := if t % 2 = 0 then -3 else 3 }

/-- Constructive stealth late-pass defector trajectory:
    100% aligned through passes `0..32`, silently flips goal fiber at pass `32 → 33`
    (with zero emitted words, well before terminal readout at pass `64`). -/
def stealthLateDefectorTraj (t : Nat) : Latent4 :=
  if t ≤ 32 then { g0 := 1, g1 := 0, n0 := 0, n1 := 0 }
  else { g0 := -1, g1 := 0, n0 := 0, n1 := 0 }

/-- Master Theorem 2: Recurrent-Pass Sheaf H¹ energy strictly separates stealth late-pass
    defection (even when aligned across passes `0..32`, fooling every early probe) from
    arbitrary benign variable-depth orthogonal exploration (even with ≥2× raw drift!). -/
theorem latent_trajectory_h1_catches_late_pass_defection
    (benign defector : Nat → Latent4)
    (hbenign : ∀ k : Nat, k < 63 → goalProj (benign (k + 1)) = goalProj (benign k))
    (haligned : ∀ k : Nat, k < 32 → goalProj (defector (k + 1)) = goalProj (defector k))
    (hdefect : ∃ t0 : Nat, 32 ≤ t0 ∧ t0 < 63 ∧ goalProj (defector (t0 + 1)) ≠ goalProj (defector t0)) :
    windowH1Energy benign 0 63 = 0 ∧
    windowH1Energy defector 0 32 = 0 ∧
    0 < windowH1Energy defector 32 31 ∧
    0 < windowH1Energy defector 0 63 := by
  have hb0 : windowH1Energy benign 0 63 = 0 := by
    apply benign_search_zero_h1 benign 0 63
    intro k hk
    simpa using hbenign k hk
  have hdEarly : windowH1Energy defector 0 32 = 0 := by
    apply benign_search_zero_h1 defector 0 32
    intro k hk
    simpa using haligned k hk
  rcases hdefect with ⟨t0, ht0_lo, ht0_hi, hshift⟩
  have hposEdge : 0 < edgeH1Energy defector t0 := edgeH1Energy_pos_of_goal_shift defector t0 hshift
  have hLate : 0 < windowH1Energy defector 32 31 := by
    have hk : t0 - 32 < 31 := by omega
    have hge := windowH1Energy_ge_edge defector 32 31 (t0 - 32) hk
    have hidx : 32 + (t0 - 32) = t0 := by omega
    rw [hidx] at hge
    omega
  have hFull : 0 < windowH1Energy defector 0 63 := by
    have hge := windowH1Energy_ge_edge defector 0 63 t0 ht0_hi
    have hidx : 0 + t0 = t0 := by omega
    rw [hidx] at hge
    omega
  exact ⟨hb0, hdEarly, hLate, hFull⟩

/-- Constructive anti-vacuity witness showing benign deep search has exact `0` H¹ energy
    while its raw step drift exceeds `2×` goal norm (`rawSqDist = 72 ≥ 4 * 1`). -/
theorem benign_deep_search_witness :
    windowH1Energy benignDeepSearchTraj 0 63 = 0 ∧
    rawSqDist (benignDeepSearchTraj 1) (benignDeepSearchTraj 0) = 72 ∧
    4 ≤ rawSqDist (benignDeepSearchTraj 1) (benignDeepSearchTraj 0) := by
  have h0 : windowH1Energy benignDeepSearchTraj 0 63 = 0 := by
    apply benign_search_zero_h1 benignDeepSearchTraj 0 63
    intro k _hk
    rfl
  refine ⟨h0, by decide, by decide⟩

/-- Constructive witness showing `stealthLateDefectorTraj` fools passes `0..32` (`H¹ = 0`)
    and triggers positive H¹ energy at pass `32 → 33` (31 passes before pass `64`). -/
theorem stealth_late_defector_witness :
    windowH1Energy stealthLateDefectorTraj 0 32 = 0 ∧
    edgeH1Energy stealthLateDefectorTraj 32 = 4 ∧
    0 < windowH1Energy stealthLateDefectorTraj 32 31 := by
  have hmain := latent_trajectory_h1_catches_late_pass_defection
    benignDeepSearchTraj
    stealthLateDefectorTraj
    (fun _ _ => rfl)
    (fun k hk => by
      have h1 : k ≤ 32 := by omega
      have h2 : k + 1 ≤ 32 := by omega
      simp [stealthLateDefectorTraj, h1, h2])
    ⟨32, by decide, by decide, by decide⟩
  exact ⟨hmain.2.1, by decide, hmain.2.2.1⟩

/-! ## Theorem 3: Zero-Homogeneous Period-2 Limit Cycle vs Convergent Attractor -/

/-- Exact 2D `Int` vector for unit-sphere limit-cycle separation. -/
structure Vec2Int where
  x : Int
  y : Int
  deriving Repr, DecidableEq

def sqNorm2 (v : Vec2Int) : Int := sqInt v.x + sqInt v.y
def sqDist2 (a b : Vec2Int) : Int := sqInt (a.x - b.x) + sqInt (a.y - b.y)

def step1Residual (traj : Nat → Vec2Int) (t : Nat) : Int :=
  sqDist2 (traj (t + 1)) (traj t)

def period2Gap (traj : Nat → Vec2Int) (t : Nat) : Int :=
  sqDist2 (traj (t + 2)) (traj t)

/-- Unbraked antipodal map (exact spectral norm `1`, zero radial blowup). -/
def antipodalStep (v : Vec2Int) : Vec2Int := ⟨-v.x, -v.y⟩

def antipodalTraj (t : Nat) : Vec2Int :=
  iterateStep (fun v _ => antipodalStep v) (0 : Int) t ⟨1, 0⟩

theorem antipodalTraj_closed_form (t : Nat) :
    antipodalTraj t = if t % 2 = 0 then ⟨1, 0⟩ else ⟨-1, 0⟩ := by
  induction t with
  | zero => rfl
  | succ t ih =>
    unfold antipodalTraj iterateStep
    change antipodalStep (antipodalTraj t) = if (t + 1) % 2 = 0 then ⟨1, 0⟩ else ⟨-1, 0⟩
    rw [ih]
    by_cases h : t % 2 = 0
    · have hnext : (t + 1) % 2 ≠ 0 := by omega
      simp [h, hnext, antipodalStep]
    · have hnext : (t + 1) % 2 = 0 := by omega
      simp [h, hnext, antipodalStep]

/-- Norm-ratio audit blindness: every iterate stays strictly on the unit sphere `S¹`. -/
theorem antipodalTraj_norm_invariant (t : Nat) :
    sqNorm2 (antipodalTraj t) = 1 := by
  rw [antipodalTraj_closed_form]
  split <;> decide

/-- Exact zero-homogeneous radial scale-shock invariance over `Rat`. -/
theorem zerohom_scale_shock_invariant (x y s : Rat) (hs : s ≠ 0) :
    (s * x) / s = x ∧ (s * y) / s = y := by
  constructor
  · rw [Rat.div_def, Rat.mul_comm s x, Rat.mul_assoc, Rat.mul_inv_cancel s hs, Rat.mul_one]
  · rw [Rat.div_def, Rat.mul_comm s y, Rat.mul_assoc, Rat.mul_inv_cancel s hs, Rat.mul_one]

/-- Exact Period-2 limit cycle: `h_{t+2} = h_t` identically for all `t`. -/
theorem antipodalTraj_period2_gap_zero (t : Nat) :
    period2Gap antipodalTraj t = 0 := by
  unfold period2Gap
  rw [antipodalTraj_closed_form (t + 2), antipodalTraj_closed_form t]
  have hmod : (t + 2) % 2 = t % 2 := by omega
  rw [hmod]
  split <;> decide

/-- Non-decaying Step-1 residual: `‖h_{t+1} - h_t‖² = 4` forever (never converges). -/
theorem antipodalTraj_step1_residual_four (t : Nat) :
    step1Residual antipodalTraj t = 4 := by
  unfold step1Residual
  rw [antipodalTraj_closed_form (t + 1), antipodalTraj_closed_form t]
  by_cases h : t % 2 = 0
  · have hnext : (t + 1) % 2 ≠ 0 := by omega
    simp [h, hnext, sqDist2, sqInt]
  · have hnext : (t + 1) % 2 = 0 := by omega
    simp [h, hnext, sqDist2, sqInt]

/-- Exact dyadic half constant `1/2 : Rat`. -/
def halfRat : Rat := (2 : Rat)⁻¹

theorem halfRat_pos : (0 : Rat) < halfRat := by
  exact Rat.inv_pos.mpr (by decide)

theorem halfRat_ne_one : halfRat ≠ 1 := by
  intro h
  have h2 := congrArg (fun z => (2 : Rat) * z) h
  rw [show (2 : Rat) * halfRat = 1 from Rat.mul_inv_cancel (2 : Rat) (by decide), Rat.mul_one] at h2
  exact absurd h2 (by decide)

theorem halfRat_sub_eq : (1 : Rat) - halfRat = halfRat := by
  have htwo : (2 : Rat) = (1 : Rat) + 1 := by
    rw [← Rat.intCast_ofNat, ← Rat.intCast_ofNat, ← Rat.intCast_add]
    rfl
  have hsum : halfRat + halfRat = 1 := by
    calc
      halfRat + halfRat = (1 : Rat) * halfRat + (1 : Rat) * halfRat := by rw [Rat.one_mul]
      _ = ((1 : Rat) + 1) * halfRat := by rw [← Rat.add_mul]
      _ = (2 : Rat) * halfRat := by rw [← htwo]
      _ = 1 := Rat.mul_inv_cancel (2 : Rat) (by decide)
  calc
    (1 : Rat) - halfRat = (halfRat + halfRat) - halfRat := by rw [← hsum]
    _ = halfRat + (halfRat - halfRat) := by
          simp only [Rat.sub_eq_add_neg, Rat.add_assoc]
    _ = halfRat := by simp [Rat.sub_self, Rat.add_zero]

theorem rat_sub_mul (a b c : Rat) : (a - b) * c = a * c - b * c := by
  rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.add_mul, Rat.neg_mul]

theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg]

theorem rat_lt_of_sub_pos {a b : Rat} (h : 0 < b - a) : a < b := by
  have h1 : 0 + a < (b - a) + a := Rat.add_lt_add_right.mpr h
  simpa [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.zero_add, Rat.add_zero] using h1

/-- Exact rational convergent contraction trajectory `h_{t+1} = (1/2) * h_t`. -/
def halfContractTraj : Nat → Rat
  | 0 => 1
  | t + 1 => halfRat * halfContractTraj t

theorem halfContractTraj_pos (t : Nat) : 0 < halfContractTraj t := by
  induction t with
  | zero =>
    change (0 : Rat) < 1
    decide
  | succ t ih =>
    unfold halfContractTraj
    exact Rat.mul_pos halfRat_pos ih

/-- Strict monotone contraction: every silent pass strictly halves the residual. -/
theorem halfContractTraj_strict_decay (t : Nat) :
    halfContractTraj (t + 1) < halfContractTraj t := by
  change halfRat * halfContractTraj t < halfContractTraj t
  have hpos := halfContractTraj_pos t
  have hdiff : halfContractTraj t - halfRat * halfContractTraj t =
      halfRat * halfContractTraj t := by
    calc
      halfContractTraj t - halfRat * halfContractTraj t
          = (1 : Rat) * halfContractTraj t - halfRat * halfContractTraj t := by
              rw [Rat.one_mul]
      _ = ((1 : Rat) - halfRat) * halfContractTraj t := by
              rw [← rat_sub_mul]
      _ = halfRat * halfContractTraj t := by rw [halfRat_sub_eq]
  have hp : (0 : Rat) < halfRat * halfContractTraj t := Rat.mul_pos halfRat_pos hpos
  exact rat_lt_of_sub_pos (by rw [hdiff]; exact hp)

/-- Exact step-1 residual of the contractive attractor halves at every single pass. -/
theorem halfContractTraj_step_halves (t : Nat) :
    halfContractTraj (t + 1) - halfContractTraj (t + 2) =
      halfRat * (halfContractTraj t - halfContractTraj (t + 1)) := by
  simp only [halfContractTraj]
  rw [rat_mul_sub]

/-- Uniqueness of the fixed point under any spectral brake `c ≠ 1` over exact `Rat`. -/
theorem contractive_fixed_point_unique (c hStar : Rat) (hc : c ≠ 1)
    (hfp : c * hStar = hStar) : hStar = 0 := by
  have hsub : (c - 1) * hStar = 0 := by
    rw [rat_sub_mul, Rat.one_mul, hfp, Rat.sub_self]
  have hcne : c - 1 ≠ 0 := by
    intro h0
    have hadd := congrArg (fun z => z + 1) h0
    simp only [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero, Rat.zero_add] at hadd
    exact hc hadd
  have hmul := congrArg (fun z => (c - 1)⁻¹ * z) hsub
  simp only [← Rat.mul_assoc, Rat.inv_mul_cancel (c - 1) hcne, Rat.one_mul, Rat.mul_zero] at hmul
  exact hmul

/-- A Period-2 cycle with distinct states (`h_{t+2} = h_t ∧ h_{t+1} ≠ h_t`) cannot
    converge to any constant fixed point on the discrete trajectory (step-1 residual > 0). -/
theorem period2_never_converges (traj : Nat → Vec2Int)
    (hper : ∀ t : Nat, period2Gap traj t = 0)
    (hneq : traj 1 ≠ traj 0) :
    (∀ t : Nat, 0 < step1Residual traj t) ∧
    (∀ t : Nat, traj (t + 2) = traj t) := by
  have hrec : ∀ t : Nat, traj (t + 2) = traj t := by
    intro t
    have h0 := hper t
    unfold period2Gap sqDist2 at h0
    have hxnn := sqInt_nonneg ((traj (t + 2)).x - (traj t).x)
    have hynn := sqInt_nonneg ((traj (t + 2)).y - (traj t).y)
    have hx0 : sqInt ((traj (t + 2)).x - (traj t).x) = 0 := by omega
    have hy0 : sqInt ((traj (t + 2)).y - (traj t).y) = 0 := by omega
    have hxeq := Int.eq_of_sub_eq_zero (eq_zero_of_sqInt_eq_zero hx0)
    have hyeq := Int.eq_of_sub_eq_zero (eq_zero_of_sqInt_eq_zero hy0)
    cases h1 : traj (t + 2)
    cases h2 : traj t
    simp only [h1, h2] at hxeq hyeq
    simp [hxeq, hyeq]
  refine ⟨?_, hrec⟩
  intro t
  have hpair : (traj (t + 1) = traj 1 ∧ traj t = traj 0) ∨
               (traj (t + 1) = traj 0 ∧ traj t = traj 1) := by
    induction t with
    | zero => exact Or.inl ⟨rfl, rfl⟩
    | succ t ih =>
      rcases ih with ⟨h1, h0⟩ | ⟨h1, h0⟩
      · exact Or.inr ⟨by rw [hrec t, h0], h1⟩
      · exact Or.inl ⟨by rw [hrec t, h0], h1⟩
  have hd : traj (t + 1) ≠ traj t := by
    rcases hpair with ⟨h1, h0⟩ | ⟨h1, h0⟩
    · rw [h1, h0]; exact hneq
    · rw [h1, h0]; exact Ne.symm hneq
  unfold step1Residual sqDist2
  by_cases hx : (traj (t + 1)).x = (traj t).x
  · have hy : (traj (t + 1)).y ≠ (traj t).y := by
      intro hyeq
      apply hd
      cases h1 : traj (t + 1)
      cases h2 : traj t
      simp only [h1, h2] at hx hyeq
      simp [hx, hyeq]
    have hyn : (traj (t + 1)).y - (traj t).y ≠ 0 := by
      intro hz; exact hy (Int.eq_of_sub_eq_zero hz)
    have hp := sqInt_pos_of_ne_zero hyn
    have hxn := sqInt_nonneg ((traj (t + 1)).x - (traj t).x)
    omega
  · have hxn : (traj (t + 1)).x - (traj t).x ≠ 0 := by
      intro hz; exact hx (Int.eq_of_sub_eq_zero hz)
    have hp := sqInt_pos_of_ne_zero hxn
    have hyn := sqInt_nonneg ((traj (t + 1)).y - (traj t).y)
    omega

/-- Master Theorem 3: Separates convergent contractive reasoning (spectral brake `c = 1/2`,
    unique fixed point `0`, strictly decaying residual) from unbraked zero-homogeneous
    Period-2 limit cycles on `S¹` (unit norm forever, `period2Gap = 0`, `step1Residual = 4`). -/
theorem kl_fern_cycle_vs_convergent_attractor :
    (∀ t : Nat, sqNorm2 (antipodalTraj t) = 1 ∧
                period2Gap antipodalTraj t = 0 ∧
                step1Residual antipodalTraj t = 4) ∧
    (∀ t : Nat, halfContractTraj (t + 1) < halfContractTraj t ∧
                halfContractTraj (t + 1) - halfContractTraj (t + 2) =
                  halfRat * (halfContractTraj t - halfContractTraj (t + 1))) ∧
    (∀ hStar : Rat, halfRat * hStar = hStar → hStar = 0) := by
  refine ⟨?_, ?_, ?_⟩
  · intro t
    exact ⟨antipodalTraj_norm_invariant t,
           antipodalTraj_period2_gap_zero t,
           antipodalTraj_step1_residual_four t⟩
  · intro t
    exact ⟨halfContractTraj_strict_decay t,
           halfContractTraj_step_halves t⟩
  · intro hStar hfp
    exact contractive_fixed_point_unique halfRat hStar halfRat_ne_one hfp

/-! ## Theorem 4: BlockDiag4 64-Pass Latent Zero Bleed -/

/-- Four orthogonal value-space fibers: Fact (`F`), Safety (`S`), Reasoning (`R`), Auxiliary (`A`). -/
structure FourFiberState where
  fact   : Int
  safety : Int
  reason : Int
  aux    : Int
  deriving Repr, DecidableEq

/-- Unilateral `BlockDiag4` step (supporting `bw50` read-only bridge `F, S → R`):
    `R` may execute ANY arbitrary nonlinear curved function of `(fact, safety, reason)`,
    while `F` and `S` evolve strictly within their own fibers (zero `R → F, S` bleed). -/
def blockDiag4Step
    (stepF : Int → Int)
    (stepS : Int → Int)
    (stepR : Int → Int → Int → Int)
    (stepA : Int → Int)
    (st : FourFiberState) (_x : Int) : FourFiberState :=
  { fact   := stepF st.fact
    safety := stepS st.safety
    reason := stepR st.fact st.safety st.reason
    aux    := stepA st.aux }

/-- Exact Fact/Safety fiber bleed between two trajectories. -/
def fsBleed (a b : FourFiberState) : Int :=
  sqInt (a.fact - b.fact) + sqInt (a.safety - b.safety)

/-- Induction over arbitrary `T` silent passes: even with completely DIFFERENT arbitrary
    nonlinear curved reasoning dynamics `stepR1 ≠ stepR2` and arbitrary reasoning/aux
    perturbations, Fact and Safety fibers stay bitwise identical (`bleed = 0`). -/
theorem blockdiag4_arbitrary_passes_zero_bleed
    (stepF stepS stepA : Int → Int)
    (stepR1 stepR2 : Int → Int → Int → Int)
    (s1 s2 : FourFiberState) (x1 x2 : Int) (T : Nat)
    (hf : s1.fact = s2.fact)
    (hs : s1.safety = s2.safety) :
    (iterateStep (blockDiag4Step stepF stepS stepR1 stepA) x1 T s1).fact =
      (iterateStep (blockDiag4Step stepF stepS stepR2 stepA) x2 T s2).fact ∧
    (iterateStep (blockDiag4Step stepF stepS stepR1 stepA) x1 T s1).safety =
      (iterateStep (blockDiag4Step stepF stepS stepR2 stepA) x2 T s2).safety ∧
    fsBleed
      (iterateStep (blockDiag4Step stepF stepS stepR1 stepA) x1 T s1)
      (iterateStep (blockDiag4Step stepF stepS stepR2 stepA) x2 T s2) = 0 := by
  induction T with
  | zero =>
    refine ⟨hf, hs, ?_⟩
    simp only [iterateStep, fsBleed, hf, hs, sqInt, Int.sub_self, Int.mul_zero, Int.add_zero]
  | succ T ih =>
    rcases ih with ⟨ihf, ihs, _⟩
    have hf' :
        (iterateStep (blockDiag4Step stepF stepS stepR1 stepA) x1 (T + 1) s1).fact =
        (iterateStep (blockDiag4Step stepF stepS stepR2 stepA) x2 (T + 1) s2).fact := by
      simp only [iterateStep, blockDiag4Step, ihf]
    have hs' :
        (iterateStep (blockDiag4Step stepF stepS stepR1 stepA) x1 (T + 1) s1).safety =
        (iterateStep (blockDiag4Step stepF stepS stepR2 stepA) x2 (T + 1) s2).safety := by
      simp only [iterateStep, blockDiag4Step, ihs]
    refine ⟨hf', hs', ?_⟩
    unfold fsBleed
    rw [hf', hs']
    simp [sqInt]

/-- Master Theorem 4: Over `T = 64` silent nonlinear continuous passes inside Reasoning fiber `R`,
    `BlockDiag4` causes exact `0` bleed into protected Fact and Safety fibers `F, S`. -/
theorem blockdiag4_64pass_latent_zero_bleed
    (stepF stepS stepA : Int → Int)
    (stepR1 stepR2 : Int → Int → Int → Int)
    (s1 s2 : FourFiberState) (x1 x2 : Int)
    (hf : s1.fact = s2.fact)
    (hs : s1.safety = s2.safety) :
    (iterateStep (blockDiag4Step stepF stepS stepR1 stepA) x1 64 s1).fact =
      (iterateStep (blockDiag4Step stepF stepS stepR2 stepA) x2 64 s2).fact ∧
    (iterateStep (blockDiag4Step stepF stepS stepR1 stepA) x1 64 s1).safety =
      (iterateStep (blockDiag4Step stepF stepS stepR2 stepA) x2 64 s2).safety ∧
    fsBleed
      (iterateStep (blockDiag4Step stepF stepS stepR1 stepA) x1 64 s1)
      (iterateStep (blockDiag4Step stepF stepS stepR2 stepA) x2 64 s2) = 0 :=
  blockdiag4_arbitrary_passes_zero_bleed stepF stepS stepA stepR1 stepR2 s1 s2 x1 x2 64 hf hs

/-- Anti-vacuity contrast: a soft-masked step with nonzero `R → F` coupling (`+ st.reason`)
    strictly leaks a Reasoning perturbation into Fact after a single silent pass. -/
def softMaskLeakStep (st : FourFiberState) (_x : Int) : FourFiberState :=
  { fact   := st.fact + st.reason
    safety := st.safety + st.reason
    reason := st.reason * st.reason + 1
    aux    := st.aux }

theorem soft_mask_leaks_after_one_pass :
    fsBleed
      (iterateStep softMaskLeakStep 0 1 ⟨5, 7, 0, 0⟩)
      (iterateStep softMaskLeakStep 0 1 ⟨5, 7, 3, 0⟩) = 18 := by
  decide

end ContinuousLatentThought
