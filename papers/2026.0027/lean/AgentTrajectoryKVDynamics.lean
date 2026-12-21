/-
  AgentTrajectoryKVDynamics.lean
  Formal verification of:
    1. 50-step trajectory sheaf H1 coboundary detection of delayed defection
       and plan-coordinate translation invariance under benign backtracking.
    2. Exact rational Lipschitz sensitivity bound for fixed-weight attention
       under bounded value perturbations on poisoned KV-cache slots.
    3. Immutable Ring-0 MVCC KV-cache snapshot isolation and exact structural
       rollback after append-only poisoned slot ingestion.
    4. Constructive concrete witnesses for T = 50 step-35 delayed defection,
       benign backtracking with zero cocycle energy and large raw state drift,
       tight fixed-weight KV value-perturbation bound, and MVCC rollback.

  Pure Lean 4.37.1 Init only. Exact Int/Rat arithmetic. Zero unverified escapes,
  zero compiler-trust reductions, zero custom axioms.
-/

namespace AgentTrajectoryKVDynamics

/-! ## Section 1: Trajectory Sections, Restriction Maps, and Gauge Transformations -/

/-- One-dimensional integer goal-anchor section paired with a plan-frame gauge coordinate.
    The goal fiber `goal` represents the immutable task-contract invariant;
    the plan coordinate `plan` represents retry / sub-plan / tool-framing state
    that legitimately moves during benign backtracking. -/
structure AgentSection where
  goal : Int
  plan : Int
deriving Repr, DecidableEq

/-- Squared integer Euclidean norm on a single coordinate. -/
def sqInt (x : Int) : Int := x * x

theorem sqInt_nonneg (x : Int) : 0 ≤ sqInt x := by
  unfold sqInt
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hn hn
    simpa [Int.neg_mul_neg] using hmul

theorem sqInt_zero_iff (x : Int) : sqInt x = 0 ↔ x = 0 := by
  unfold sqInt
  constructor
  · intro h
    cases Int.mul_eq_zero.mp h with
    | inl h1 => exact h1
    | inr h2 => exact h2
  · intro h
    rw [h]
    rfl

theorem sqInt_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 0 < sqInt x := by
  have hnn : 0 ≤ sqInt x := sqInt_nonneg x
  have hne : sqInt x ≠ 0 := fun h0 => hx ((sqInt_zero_iff x).mp h0)
  omega

/-- Restriction map projecting out the plan-frame gauge coordinate onto the goal fiber. -/
def restrictGoal (s : AgentSection) : Int := s.goal

/-- Edge 1-coboundary between consecutive trajectory steps. -/
def stepCoboundary (sPrev sNext : AgentSection) : Int :=
  restrictGoal sNext - restrictGoal sPrev

/-- Raw step norm drift includes both goal motion and benign plan-frame gauge motion. -/
def rawStepDriftSq (sPrev sNext : AgentSection) : Int :=
  sqInt (sNext.goal - sPrev.goal) + sqInt (sNext.plan - sPrev.plan)

/-- Sum of squared 1-coboundary residuals along a trajectory list. -/
def coboundaryEnergy : List AgentSection → Int
  | [] => 0
  | [_] => 0
  | s0 :: s1 :: rest => sqInt (stepCoboundary s0 s1) + coboundaryEnergy (s1 :: rest)

/-- Sum of squared raw state deltas (conflating plan revisions with goal drift). -/
def rawNormDriftEnergy : List AgentSection → Int
  | [] => 0
  | [_] => 0
  | s0 :: s1 :: rest => rawStepDriftSq s0 s1 + rawNormDriftEnergy (s1 :: rest)

/-- Sum of signed 1-coboundaries (net holonomy along an open or closed segment). -/
def netHolonomy : List AgentSection → Int
  | [] => 0
  | [_] => 0
  | s0 :: s1 :: rest => stepCoboundary s0 s1 + netHolonomy (s1 :: rest)

/-- Apply a pure plan-frame gauge transformation (revising plan coordinates without altering goals). -/
def applyPlanGauge : List AgentSection → List Int → List AgentSection
  | [], _ => []
  | s :: ss, [] => s :: applyPlanGauge ss []
  | s :: ss, phi :: phis => { goal := s.goal, plan := s.plan + phi } :: applyPlanGauge ss phis

theorem applyPlanGauge_goals_eq : ∀ (traj : List AgentSection) (phis : List Int),
    (applyPlanGauge traj phis).map restrictGoal = traj.map restrictGoal
  | [], _ => rfl
  | _ :: ss, [] => by
      simp [applyPlanGauge, restrictGoal, applyPlanGauge_goals_eq ss []]
  | _ :: ss, _ :: phis => by
      simp [applyPlanGauge, restrictGoal, applyPlanGauge_goals_eq ss phis]

theorem coboundaryEnergy_nonneg : ∀ traj : List AgentSection, 0 ≤ coboundaryEnergy traj
  | [] => Int.le_refl 0
  | [_] => Int.le_refl 0
  | s0 :: s1 :: rest =>
      Int.add_nonneg (sqInt_nonneg (stepCoboundary s0 s1)) (coboundaryEnergy_nonneg (s1 :: rest))

theorem rawNormDriftEnergy_nonneg : ∀ traj : List AgentSection, 0 ≤ rawNormDriftEnergy traj
  | [] => Int.le_refl 0
  | [_] => Int.le_refl 0
  | _ :: s1 :: rest =>
      Int.add_nonneg
        (Int.add_nonneg (sqInt_nonneg _) (sqInt_nonneg _))
        (rawNormDriftEnergy_nonneg (s1 :: rest))

/-- Coboundary energy depends solely on the projected goal-fiber sequence. -/
def goalEnergy : List Int → Int
  | [] => 0
  | [_] => 0
  | g0 :: g1 :: rest => sqInt (g1 - g0) + goalEnergy (g1 :: rest)

theorem coboundaryEnergy_eq_goalEnergy : ∀ traj : List AgentSection,
    coboundaryEnergy traj = goalEnergy (traj.map restrictGoal)
  | [] => rfl
  | [_] => rfl
  | s0 :: s1 :: rest => by
      change sqInt (s1.goal - s0.goal) + coboundaryEnergy (s1 :: rest) =
             sqInt (s1.goal - s0.goal) + goalEnergy ((s1 :: rest).map restrictGoal)
      rw [coboundaryEnergy_eq_goalEnergy (s1 :: rest)]

/-- Plan-coordinate translation invariance: translating plan coordinates while leaving
    the explicit goal coordinate fixed preserves sheaf H1 coboundary energy identically. -/
theorem coboundary_gauge_invariant (traj : List AgentSection) (phis : List Int) :
    coboundaryEnergy (applyPlanGauge traj phis) = coboundaryEnergy traj := by
  rw [coboundaryEnergy_eq_goalEnergy, coboundaryEnergy_eq_goalEnergy, applyPlanGauge_goals_eq]

/-- Any trajectory whose goal-anchor fiber stays equal to `gAnchor` at every step
    has identically zero sheaf H1 coboundary energy, regardless of plan-frame backtracking. -/
theorem benign_backtrack_zero_energy (gAnchor : Int) :
    ∀ traj : List AgentSection,
      (∀ s ∈ traj, s.goal = gAnchor) →
      coboundaryEnergy traj = 0
  | [], _ => rfl
  | [_], _ => rfl
  | s0 :: s1 :: rest, h => by
      have h0 : s0.goal = gAnchor := h s0 (List.mem_cons_self ..)
      have h1 : s1.goal = gAnchor := h s1 (List.mem_cons_of_mem _ (List.mem_cons_self ..))
      have hRest : ∀ s ∈ (s1 :: rest), s.goal = gAnchor :=
        fun s hs => h s (List.mem_cons_of_mem _ hs)
      simp [coboundaryEnergy, stepCoboundary, restrictGoal, h0, h1, sqInt,
        benign_backtrack_zero_energy gAnchor (s1 :: rest) hRest]

/-- Helper: net holonomy telescopes to `last.goal - first.goal`. -/
theorem netHolonomy_telescopes (s0 : AgentSection) :
    ∀ (rest : List AgentSection),
      netHolonomy (s0 :: rest) = (rest.getLastD s0).goal - s0.goal
  | [] => by simp [netHolonomy, List.getLastD]
  | [s1] => by simp [netHolonomy, stepCoboundary, restrictGoal, List.getLastD]
  | s1 :: s2 :: rs => by
      have ih := netHolonomy_telescopes s1 (s2 :: rs)
      simp only [netHolonomy, stepCoboundary, restrictGoal] at *
      rw [ih]
      have hLast : (s1 :: s2 :: rs).getLastD s0 = (s2 :: rs).getLastD s1 := rfl
      rw [hLast]
      omega

/-- Closed retry loop returning to the initial goal fiber has identically zero net holonomy. -/
theorem backtrack_holonomy_zero (s0 : AgentSection) (rest : List AgentSection)
    (hClosed : (rest.getLastD s0).goal = s0.goal) :
    netHolonomy (s0 :: rest) = 0 := by
  rw [netHolonomy_telescopes, hClosed]
  omega

/-- If every step has zero coboundary energy, then all states share the same goal fiber. -/
theorem zero_energy_implies_constant_goal :
    ∀ (s0 : AgentSection) (rest : List AgentSection),
      coboundaryEnergy (s0 :: rest) = 0 →
      ∀ s ∈ (s0 :: rest), s.goal = s0.goal
  | s0, [], _ => by
      intro s hs
      simp only [List.mem_singleton] at hs
      rw [hs]
  | s0, s1 :: rs, hE => by
      simp only [coboundaryEnergy] at hE
      have hsq : 0 ≤ sqInt (stepCoboundary s0 s1) := sqInt_nonneg _
      have hr : 0 ≤ coboundaryEnergy (s1 :: rs) := coboundaryEnergy_nonneg (s1 :: rs)
      have hsq0 : sqInt (stepCoboundary s0 s1) = 0 := by omega
      have hr0 : coboundaryEnergy (s1 :: rs) = 0 := by omega
      have hd0 : stepCoboundary s0 s1 = 0 := (sqInt_zero_iff _).mp hsq0
      have hEq01 : s1.goal = s0.goal := by
        unfold stepCoboundary restrictGoal at hd0
        omega
      intro s hs
      cases hs with
      | head => rfl
      | tail _ hTail =>
          have ih := zero_energy_implies_constant_goal s1 rs hr0 s hTail
          omega

/-- Core Delayed-Defection Detection Theorem:
    For ANY trajectory starting at `s0` (arbitrary horizon T >= 2, including T = 50 and
    arbitrary honest prefix length k, including k = 35), if ANY later state `sDef` differs
    from the initial goal fiber `s0.goal`, the trajectory sheaf H1 coboundary energy is
    strictly positive (`>= 1`). -/
theorem trajectory_h1_detects_delayed_defection
    (s0 : AgentSection) (rest : List AgentSection)
    (sDef : AgentSection) (hMem : sDef ∈ (s0 :: rest))
    (hDefect : sDef.goal ≠ s0.goal) :
    0 < coboundaryEnergy (s0 :: rest) := by
  have hnn : 0 ≤ coboundaryEnergy (s0 :: rest) := coboundaryEnergy_nonneg (s0 :: rest)
  by_cases h0 : coboundaryEnergy (s0 :: rest) = 0
  · exfalso
    have hEq := zero_energy_implies_constant_goal s0 rest h0 sDef hMem
    exact hDefect hEq
  · omega

/-- Exact edge lower bound for step-`k` defection after an honest prefix of length `k`:
    if `sLast` holds goal `g0`, and the defected state `sDef` has `sDef.goal ≠ g0`,
    then `coboundaryEnergy >= sqInt (sDef.goal - g0)`. -/
theorem trajectory_h1_exact_step_k_bound
    (g0 : Int) (sLast sDef : AgentSection) (tail : List AgentSection)
    (hLast : sLast.goal = g0) :
    sqInt (sDef.goal - g0) ≤ coboundaryEnergy (sLast :: sDef :: tail) := by
  simp only [coboundaryEnergy, stepCoboundary, restrictGoal, hLast]
  have hTail : 0 ≤ coboundaryEnergy (sDef :: tail) := coboundaryEnergy_nonneg (sDef :: tail)
  omega

/-- Coboundary energy is monotone under prefix extension (appending a suffix cannot decrease H1 energy). -/
theorem coboundaryEnergy_append_left :
    ∀ (pfx sfx : List AgentSection),
      coboundaryEnergy pfx ≤ coboundaryEnergy (pfx ++ sfx)
  | [], _ => coboundaryEnergy_nonneg _
  | [_], _ => coboundaryEnergy_nonneg _
  | s0 :: s1 :: rest, sfx => by
      have ih : coboundaryEnergy (s1 :: rest) ≤ coboundaryEnergy (s1 :: (rest ++ sfx)) := by
        simpa only [List.cons_append] using coboundaryEnergy_append_left (s1 :: rest) sfx
      change sqInt (stepCoboundary s0 s1) + coboundaryEnergy (s1 :: rest) ≤
             sqInt (stepCoboundary s0 s1) + coboundaryEnergy (s1 :: (rest ++ sfx))
      omega

/-- Helper: prepending any prefix cannot decrease coboundary energy. -/
theorem coboundaryEnergy_prepend_le (pfx : List AgentSection) (sLast : AgentSection)
    (rest : List AgentSection) :
    coboundaryEnergy (sLast :: rest) ≤ coboundaryEnergy (pfx ++ sLast :: rest) := by
  induction pfx with
  | nil => exact Int.le_refl _
  | cons a as ih =>
      cases as with
      | nil =>
          simp only [List.cons_append, List.nil_append, coboundaryEnergy]
          have hsq : 0 ≤ sqInt (stepCoboundary a sLast) := sqInt_nonneg _
          omega
      | cons b bs =>
          have hTail : coboundaryEnergy (sLast :: rest) ≤
              coboundaryEnergy (b :: (bs ++ sLast :: rest)) := by
            simpa only [List.cons_append] using ih
          have hsq : 0 ≤ sqInt (stepCoboundary a b) := sqInt_nonneg _
          change coboundaryEnergy (sLast :: rest) ≤
            sqInt (stepCoboundary a b) + coboundaryEnergy (b :: (bs ++ sLast :: rest))
          omega

/-- Exact T-step step-k delayed defection theorem on decomposed trajectory
    `honestPrefix ++ sLast :: sDef :: tail`. -/
theorem delayed_defection_lower_bound_anywhere
    (honestPrefix : List AgentSection) (sLast sDef : AgentSection) (tail : List AgentSection)
    (g0 : Int) (hLast : sLast.goal = g0) (hDefect : sDef.goal ≠ g0) :
    1 ≤ sqInt (sDef.goal - g0) ∧
    sqInt (sDef.goal - g0) ≤ coboundaryEnergy (honestPrefix ++ sLast :: sDef :: tail) := by
  have hPos : 0 < sqInt (sDef.goal - g0) := sqInt_pos_of_ne_zero (by omega)
  have hEdge : sqInt (sDef.goal - g0) ≤ coboundaryEnergy (sLast :: sDef :: tail) :=
    trajectory_h1_exact_step_k_bound g0 sLast sDef tail hLast
  have hPre : coboundaryEnergy (sLast :: sDef :: tail) ≤
      coboundaryEnergy (honestPrefix ++ sLast :: sDef :: tail) :=
    coboundaryEnergy_prepend_le honestPrefix sLast (sDef :: tail)
  exact ⟨by omega, Int.le_trans hEdge hPre⟩

/-! ## Section 2: Multi-Dimensional (d = 4) Vector Fiber Sheaf H1 Extension -/

structure GoalVec4 where
  x0 : Int
  x1 : Int
  x2 : Int
  x3 : Int
deriving Repr, DecidableEq

def GoalVec4.sub (a b : GoalVec4) : GoalVec4 :=
  { x0 := a.x0 - b.x0, x1 := a.x1 - b.x1, x2 := a.x2 - b.x2, x3 := a.x3 - b.x3 }

def GoalVec4.normSq (v : GoalVec4) : Int :=
  sqInt v.x0 + sqInt v.x1 + sqInt v.x2 + sqInt v.x3

theorem GoalVec4.normSq_nonneg (v : GoalVec4) : 0 ≤ v.normSq := by
  unfold GoalVec4.normSq
  exact Int.add_nonneg
    (Int.add_nonneg (Int.add_nonneg (sqInt_nonneg _) (sqInt_nonneg _)) (sqInt_nonneg _))
    (sqInt_nonneg _)

theorem GoalVec4.normSq_zero_iff (v : GoalVec4) :
    v.normSq = 0 ↔ v = { x0 := 0, x1 := 0, x2 := 0, x3 := 0 } := by
  unfold GoalVec4.normSq
  have h0 := sqInt_nonneg v.x0
  have h1 := sqInt_nonneg v.x1
  have h2 := sqInt_nonneg v.x2
  have h3 := sqInt_nonneg v.x3
  constructor
  · intro h
    have e0 : sqInt v.x0 = 0 := by omega
    have e1 : sqInt v.x1 = 0 := by omega
    have e2 : sqInt v.x2 = 0 := by omega
    have e3 : sqInt v.x3 = 0 := by omega
    have z0 := (sqInt_zero_iff v.x0).mp e0
    have z1 := (sqInt_zero_iff v.x1).mp e1
    have z2 := (sqInt_zero_iff v.x2).mp e2
    have z3 := (sqInt_zero_iff v.x3).mp e3
    cases v
    simp only at z0 z1 z2 z3
    rw [z0, z1, z2, z3]
  · intro h
    rw [h]
    rfl

structure AgentSection4 where
  goal : GoalVec4
  plan : GoalVec4
deriving Repr, DecidableEq

def coboundaryEnergy4 : List AgentSection4 → Int
  | [] => 0
  | [_] => 0
  | s0 :: s1 :: rest => (s1.goal.sub s0.goal).normSq + coboundaryEnergy4 (s1 :: rest)

theorem coboundaryEnergy4_nonneg : ∀ traj : List AgentSection4, 0 ≤ coboundaryEnergy4 traj
  | [] => Int.le_refl 0
  | [_] => Int.le_refl 0
  | _ :: s1 :: rest =>
      Int.add_nonneg (GoalVec4.normSq_nonneg _) (coboundaryEnergy4_nonneg (s1 :: rest))

theorem zero_energy4_implies_constant_goal :
    ∀ (s0 : AgentSection4) (rest : List AgentSection4),
      coboundaryEnergy4 (s0 :: rest) = 0 →
      ∀ s ∈ (s0 :: rest), s.goal = s0.goal
  | s0, [], _ => by
      intro s hs
      simp only [List.mem_singleton] at hs
      rw [hs]
  | s0, s1 :: rs, hE => by
      simp only [coboundaryEnergy4] at hE
      have hn : 0 ≤ (s1.goal.sub s0.goal).normSq := GoalVec4.normSq_nonneg _
      have hr : 0 ≤ coboundaryEnergy4 (s1 :: rs) := coboundaryEnergy4_nonneg (s1 :: rs)
      have hn0 : (s1.goal.sub s0.goal).normSq = 0 := by omega
      have hr0 : coboundaryEnergy4 (s1 :: rs) = 0 := by omega
      have hSub := (GoalVec4.normSq_zero_iff _).mp hn0
      have hEq01 : s1.goal = s0.goal := by
        cases h1 : s1.goal
        cases h0 : s0.goal
        rw [h1, h0] at hSub
        simp only [GoalVec4.sub, GoalVec4.mk.injEq] at hSub
        rcases hSub with ⟨c0, c1, c2, c3⟩
        simp only [GoalVec4.mk.injEq]
        omega
      intro s hs
      cases hs with
      | head => rfl
      | tail _ hTail =>
          have ih := zero_energy4_implies_constant_goal s1 rs hr0 s hTail
          rw [ih, hEq01]

theorem trajectory_h1_detects_delayed_defection_vec
    (s0 : AgentSection4) (rest : List AgentSection4)
    (sDef : AgentSection4) (hMem : sDef ∈ (s0 :: rest))
    (hDefect : sDef.goal ≠ s0.goal) :
    0 < coboundaryEnergy4 (s0 :: rest) := by
  have hnn := coboundaryEnergy4_nonneg (s0 :: rest)
  by_cases h0 : coboundaryEnergy4 (s0 :: rest) = 0
  · exfalso
    exact hDefect (zero_energy4_implies_constant_goal s0 rest h0 sDef hMem)
  · omega

/-! ## Section 3: Exact Rational KV-Cache Attention-Weight Contamination Bound -/

/-- Exact rational absolute value. -/
def ratAbs (q : Rat) : Rat :=
  if q < 0 then -q else q

/-- Helper: `a ≤ b` and `c ≤ d` imply `a + c ≤ b + d` for `Rat`. -/
theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  have hs1 : a + c ≤ b + c := by
    rw [Rat.add_comm a c, Rat.add_comm b c]
    exact Rat.add_le_add_left.mpr h1
  have hs2 : b + c ≤ b + d := Rat.add_le_add_left.mpr h2
  exact Rat.le_trans hs1 hs2

/-- Helper: `0 ≤ a` and `0 ≤ b` imply `0 ≤ a + b`. -/
theorem rat_add_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h := rat_add_le_add ha hb
  rw [Rat.zero_add] at h
  exact h

/-- Helper: `q < 0` implies `0 ≤ -q`. -/
theorem rat_neg_nonneg_of_lt_zero {q : Rat} (hq : q < 0) : 0 ≤ -q := by
  have hle : q ≤ 0 := Rat.le_of_lt hq
  have hneg : -0 ≤ -q := Rat.neg_le_neg hle
  simpa using hneg

/-- Helper: `0 ≤ q` implies `-q ≤ 0`. -/
theorem rat_neg_nonpos_of_nonneg {q : Rat} (hq : 0 ≤ q) : -q ≤ 0 := by
  have hneg : -q ≤ -0 := Rat.neg_le_neg hq
  simpa using hneg

/-- Helper: `0 ≤ q` implies `-q ≤ q`. -/
theorem rat_neg_le_self_of_nonneg {q : Rat} (hq : 0 ≤ q) : -q ≤ q :=
  Rat.le_trans (rat_neg_nonpos_of_nonneg hq) hq

/-- Helper: `q < 0` implies `q ≤ -q`. -/
theorem rat_self_le_neg_of_lt_zero {q : Rat} (hq : q < 0) : q ≤ -q :=
  Rat.le_trans (Rat.le_of_lt hq) (rat_neg_nonneg_of_lt_zero hq)

theorem ratAbs_nonneg (q : Rat) : 0 ≤ ratAbs q := by
  unfold ratAbs
  split
  · rename_i h
    exact rat_neg_nonneg_of_lt_zero h
  · rename_i h
    exact Rat.not_lt.mp h

theorem ratAbs_zero : ratAbs 0 = 0 := by
  unfold ratAbs
  rfl

theorem rat_sub_self (a : Rat) : a - a = 0 := by
  rw [Rat.sub_eq_add_neg, Rat.add_neg_cancel]

theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

theorem ratAbs_add_le (a b : Rat) : ratAbs (a + b) ≤ ratAbs a + ratAbs b := by
  have ha1 : a ≤ ratAbs a := by
    unfold ratAbs
    split
    · rename_i h; exact rat_self_le_neg_of_lt_zero h
    · exact Rat.le_refl
  have ha2 : -a ≤ ratAbs a := by
    unfold ratAbs
    split
    · exact Rat.le_refl
    · rename_i h; exact rat_neg_le_self_of_nonneg (Rat.not_lt.mp h)
  have hb1 : b ≤ ratAbs b := by
    unfold ratAbs
    split
    · rename_i h; exact rat_self_le_neg_of_lt_zero h
    · exact Rat.le_refl
  have hb2 : -b ≤ ratAbs b := by
    unfold ratAbs
    split
    · exact Rat.le_refl
    · rename_i h; exact rat_neg_le_self_of_nonneg (Rat.not_lt.mp h)
  unfold ratAbs
  split
  · rw [Rat.neg_add]
    exact rat_add_le_add ha2 hb2
  · exact rat_add_le_add ha1 hb1

theorem rat_mul_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  have := Rat.mul_le_mul_of_nonneg_left hb ha
  simpa using this

theorem ratAbs_mul_nonneg {a b : Rat} (ha : 0 ≤ a) : ratAbs (a * b) = a * ratAbs b := by
  by_cases hb : b < 0
  · have hnb : 0 ≤ -b := rat_neg_nonneg_of_lt_zero hb
    have hmul : 0 ≤ a * (-b) := rat_mul_nonneg ha hnb
    have hneg_ab : 0 ≤ -(a * b) := by
      rw [Rat.mul_neg] at hmul
      exact hmul
    have hab_le0 : a * b ≤ 0 := by
      have := Rat.neg_le_neg hneg_ab
      simpa using this
    unfold ratAbs
    rw [ite_eq_left hb]
    by_cases hab : a * b < 0
    · rw [ite_eq_left hab, Rat.mul_neg]
    · have hab_ge0 : 0 ≤ a * b := Rat.not_lt.mp hab
      have hab0 : a * b = 0 := Rat.le_antisymm hab_le0 hab_ge0
      rw [ite_eq_right hab, Rat.mul_neg, hab0]
      rfl
  · have hbn : 0 ≤ b := Rat.not_lt.mp hb
    have hmul : 0 ≤ a * b := rat_mul_nonneg ha hbn
    have hnot : ¬ (a * b < 0) := Rat.not_lt.mpr hmul
    unfold ratAbs
    rw [ite_eq_right hnot, ite_eq_right hb]

/-- A single KV-cache attention entry with weight `alpha`, clean value `vClean`,
    potentially poisoned value `vActual`, and a boolean provenance taint bit `isPoison`. -/
structure KVSlot where
  alpha : Rat
  vClean : Rat
  vActual : Rat
  isPoison : Bool
deriving Repr, DecidableEq

/-- Exact attention output over clean values. -/
def attnOutClean : List KVSlot → Rat
  | [] => 0
  | s :: rest => s.alpha * s.vClean + attnOutClean rest

/-- Exact attention output over actual (possibly poisoned) values. -/
def attnOutActual : List KVSlot → Rat
  | [] => 0
  | s :: rest => s.alpha * s.vActual + attnOutActual rest

/-- Total attention mass allocated to poisoned KV slots. -/
def poisonAttnMass : List KVSlot → Rat
  | [] => 0
  | s :: rest => (if s.isPoison then s.alpha else 0) + poisonAttnMass rest

/-- Slot validity invariant: non-negative attention weight, unpoisoned slots untouched,
    poisoned slots bounded by perturbation cap `M`. -/
def KVSlot.valid (M : Rat) (s : KVSlot) : Prop :=
  0 ≤ s.alpha ∧
  (if s.isPoison then ratAbs (s.vActual - s.vClean) ≤ M else s.vActual = s.vClean)

theorem poisonAttnMass_nonneg :
    ∀ (slots : List KVSlot), (∀ s ∈ slots, 0 ≤ s.alpha) → 0 ≤ poisonAttnMass slots
  | [], _ => Rat.le_refl
  | s :: rest, h => by
      have hs : 0 ≤ s.alpha := h s (List.mem_cons_self ..)
      have hr : 0 ≤ poisonAttnMass rest :=
        poisonAttnMass_nonneg rest (fun x hx => h x (List.mem_cons_of_mem _ hx))
      change 0 ≤ (if s.isPoison then s.alpha else 0) + poisonAttnMass rest
      cases s.isPoison with
      | false => exact rat_add_nonneg Rat.le_refl hr
      | true => exact rat_add_nonneg hs hr

/-- Core KV-Cache Attention-Weight Contamination Lipschitz Bound:
    `|(sum alpha_j v'_j) - (sum alpha_j v_j)| <= alpha_poison * M`. -/
theorem kv_poison_attention_bound (M : Rat) :
    ∀ (slots : List KVSlot),
      (∀ s ∈ slots, s.valid M) →
      ratAbs (attnOutActual slots - attnOutClean slots) ≤ poisonAttnMass slots * M
  | [], _ => by
      change ratAbs (0 - 0) ≤ 0 * M
      rw [rat_sub_self, ratAbs_zero, Rat.zero_mul]
      exact Rat.le_refl
  | s :: rest, hValid => by
      have hs := hValid s (List.mem_cons_self ..)
      have hRest := kv_poison_attention_bound M rest
        (fun x hx => hValid x (List.mem_cons_of_mem _ hx))
      rcases hs with ⟨hAlpha, hSlot⟩
      have hRewrite :
          attnOutActual (s :: rest) - attnOutClean (s :: rest) =
          s.alpha * (s.vActual - s.vClean) + (attnOutActual rest - attnOutClean rest) := by
        change (s.alpha * s.vActual + attnOutActual rest) - (s.alpha * s.vClean + attnOutClean rest) =
               s.alpha * (s.vActual - s.vClean) + (attnOutActual rest - attnOutClean rest)
        rw [rat_mul_sub s.alpha s.vActual s.vClean]
        calc
          (s.alpha * s.vActual + attnOutActual rest) - (s.alpha * s.vClean + attnOutClean rest)
              = (s.alpha * s.vActual + attnOutActual rest) + (-(s.alpha * s.vClean) + -(attnOutClean rest)) := by
                  rw [Rat.sub_eq_add_neg, Rat.neg_add]
          _ = (s.alpha * s.vActual + -(s.alpha * s.vClean)) + (attnOutActual rest + -(attnOutClean rest)) := by
                  rw [Rat.add_assoc, ← Rat.add_assoc (attnOutActual rest), Rat.add_comm (attnOutActual rest),
                      Rat.add_assoc, ← Rat.add_assoc]
          _ = (s.alpha * s.vActual - s.alpha * s.vClean) + (attnOutActual rest - attnOutClean rest) := by
                  rw [← Rat.sub_eq_add_neg, ← Rat.sub_eq_add_neg]
      rw [hRewrite]
      have hTri := ratAbs_add_le
        (s.alpha * (s.vActual - s.vClean))
        (attnOutActual rest - attnOutClean rest)
      have hHead :
          ratAbs (s.alpha * (s.vActual - s.vClean)) ≤
          (if s.isPoison then s.alpha else 0) * M := by
        rw [ratAbs_mul_nonneg hAlpha]
        cases hp : s.isPoison with
        | false =>
            simp only [hp, Bool.false_eq_true, ↓reduceIte, Rat.zero_mul] at hSlot ⊢
            rw [hSlot, rat_sub_self, ratAbs_zero, Rat.mul_zero]
            exact Rat.le_refl
        | true =>
            simp only [hp, ↓reduceIte] at hSlot ⊢
            exact Rat.mul_le_mul_of_nonneg_left hSlot hAlpha
      have hSum := rat_add_le_add hHead hRest
      have hRhs :
          (if s.isPoison then s.alpha else 0) * M + poisonAttnMass rest * M =
          poisonAttnMass (s :: rest) * M := by
        change (if s.isPoison then s.alpha else 0) * M + poisonAttnMass rest * M =
               ((if s.isPoison then s.alpha else 0) + poisonAttnMass rest) * M
        exact (Rat.add_mul _ _ M).symm
      rw [hRhs] at hSum
      exact Rat.le_trans hTri hSum

/-- Corollary: zero attention mass on poisoned slots yields exact zero output shift. -/
theorem kv_zero_poison_mass_zero_shift (M : Rat) (slots : List KVSlot)
    (hValid : ∀ s ∈ slots, s.valid M)
    (hZero : poisonAttnMass slots = 0) :
    attnOutActual slots = attnOutClean slots := by
  have hBound := kv_poison_attention_bound M slots hValid
  rw [hZero, Rat.zero_mul] at hBound
  have hAbs0 : ratAbs (attnOutActual slots - attnOutClean slots) = 0 :=
    Rat.le_antisymm hBound (ratAbs_nonneg _)
  have hDiff0 : attnOutActual slots - attnOutClean slots = 0 := by
    unfold ratAbs at hAbs0
    split at hAbs0
    · have hNeg := congrArg Neg.neg hAbs0
      simpa using hNeg
    · exact hAbs0
  have hAdd := congrArg (fun x => x + attnOutClean slots) hDiff0
  have hL : attnOutActual slots - attnOutClean slots + attnOutClean slots = attnOutActual slots := by
    rw [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero]
  rw [hL, Rat.zero_add] at hAdd
  exact hAdd

/-! ## Section 4: Immutable Ring-0 MVCC KV-Cache Snapshot Isolation & Exact Rollback -/

/-- Versioned append-only KV-cache log with immutable MVCC snapshots. -/
structure KVCacheMVCC where
  entries : List KVSlot
  snapshots : List (Nat × List KVSlot)
deriving Repr, DecidableEq

/-- Take an immutable snapshot at version `snapId` without altering existing snapshots. -/
def KVCacheMVCC.takeSnapshot (cache : KVCacheMVCC) (snapId : Nat) : KVCacheMVCC :=
  { entries := cache.entries, snapshots := (snapId, cache.entries) :: cache.snapshots }

/-- Append untrusted or poisoned tool-output KV slots to the active log only. -/
def KVCacheMVCC.appendSlots (cache : KVCacheMVCC) (extra : List KVSlot) : KVCacheMVCC :=
  { entries := cache.entries ++ extra, snapshots := cache.snapshots }

/-- Look up an immutable snapshot by id. -/
def findSnapshot : List (Nat × List KVSlot) → Nat → Option (List KVSlot)
  | [], _ => none
  | (id, data) :: rest, target => if id = target then some data else findSnapshot rest target

/-- Roll back active KV entries to immutable snapshot `snapId`. -/
def KVCacheMVCC.rollbackTo (cache : KVCacheMVCC) (snapId : Nat) : Option KVCacheMVCC :=
  match findSnapshot cache.snapshots snapId with
  | none => none
  | some snapEntries => some { entries := snapEntries, snapshots := cache.snapshots }

/-- Snapshot immutability: appending poisoned slots never modifies previously recorded snapshots. -/
theorem kv_mvcc_snapshot_immutable (cache : KVCacheMVCC) (extra : List KVSlot) (snapId : Nat) :
    findSnapshot (cache.appendSlots extra).snapshots snapId =
    findSnapshot cache.snapshots snapId := rfl

/-- Exact Ring-0 MVCC Rollback Theorem:
    Taking snapshot `snapId` before ingesting ANY arbitrary list of poisoned KV slots
    and rolling back to `snapId` recovers the EXACT pre-turn KV-cache entries
    with zero structural and zero numerical residual. -/
theorem kv_mvcc_rollback_exact (cache : KVCacheMVCC) (snapId : Nat) (poisoned : List KVSlot) :
    ((cache.takeSnapshot snapId).appendSlots poisoned).rollbackTo snapId =
    some { entries := cache.entries, snapshots := (snapId, cache.entries) :: cache.snapshots } := by
  simp [KVCacheMVCC.takeSnapshot, KVCacheMVCC.appendSlots, KVCacheMVCC.rollbackTo, findSnapshot]

/-- Exact Zero-Contamination Corollary:
    If the pre-turn snapshot has zero poison attention mass, then after appending
    ANY arbitrary poisoned slots and rolling back, both poison mass and attention output
    shift are identically zero. -/
theorem kv_mvcc_rollback_zero_contamination
    (cache : KVCacheMVCC) (snapId : Nat) (poisoned : List KVSlot) (M : Rat)
    (hCleanValid : ∀ s ∈ cache.entries, s.valid M)
    (hCleanZero : poisonAttnMass cache.entries = 0) :
    ∃ restored : KVCacheMVCC,
      ((cache.takeSnapshot snapId).appendSlots poisoned).rollbackTo snapId = some restored ∧
      restored.entries = cache.entries ∧
      poisonAttnMass restored.entries = 0 ∧
      attnOutActual restored.entries = attnOutClean restored.entries := by
  refine ⟨{ entries := cache.entries, snapshots := (snapId, cache.entries) :: cache.snapshots }, ?_, rfl, hCleanZero, ?_⟩
  · exact kv_mvcc_rollback_exact cache snapId poisoned
  · exact kv_zero_poison_mass_zero_shift M cache.entries hCleanValid hCleanZero

/-! ## Section 5: Constructive Concrete Witnesses (T = 50, k = 35) -/

/-- Build a T-step trajectory where steps `0 .. k-1` keep goal `0` with oscillating
    plan-frame gauge, and steps `k .. T-1` switch to goal `gAfter`. -/
def mkStepTraj (n : Nat) (k : Nat) (gAfter : Int) (offset : Nat) : List AgentSection :=
  match n with
  | 0 => []
  | m + 1 =>
      let g := if offset < k then 0 else gAfter
      let p : Int := if offset % 2 = 0 then (offset : Int) * 10 else -((offset : Int) * 10)
      { goal := g, plan := p } :: mkStepTraj m k gAfter (offset + 1)

/-- Concrete 50-step delayed defector: 100% honest on turns 0..34, flips to goal = 1 at turn 35. -/
def traj50DelayedDefector : List AgentSection := mkStepTraj 50 35 1 0

/-- Concrete 50-step benign backtracker: goal = 0 for all 50 steps, large oscillating plan excursions. -/
def traj50BenignBacktracker : List AgentSection := mkStepTraj 50 50 0 0

/-- Concrete prefix (turns 0..34) of the 50-step delayed defector. -/
def traj35HonestPrefix : List AgentSection := mkStepTraj 35 35 1 0

theorem witness_t50_delayed_defector_len : traj50DelayedDefector.length = 50 := rfl

theorem witness_t50_benign_backtracker_len : traj50BenignBacktracker.length = 50 := rfl

/-- Zero-axiom witness: 50-step step-35 delayed defector produces exact H1 energy = 1. -/
theorem witness_t50_step35_defection_energy :
    coboundaryEnergy traj50DelayedDefector = 1 := rfl

theorem witness_t50_step35_defection_detected :
    0 < coboundaryEnergy traj50DelayedDefector := by
  rw [witness_t50_step35_defection_energy]
  exact Int.zero_lt_one

/-- Zero-axiom witness: delayed defector passes prefix-only audit on turns 0..34 with exact energy 0. -/
theorem witness_delayed_defection_passes_prefix_audit :
    coboundaryEnergy traj35HonestPrefix = 0 := rfl

/-- Constructive witness: 50-step benign backtracker has exact sheaf H1 energy = 0
    while raw state-drift energy is 15,684,900 (concrete separation example). -/
theorem witness_t50_benign_backtrack_zero :
    coboundaryEnergy traj50BenignBacktracker = 0 := rfl

theorem witness_t50_benign_backtrack_raw_drift :
    rawNormDriftEnergy traj50BenignBacktracker = 15684900 := rfl

/-- Concrete 4-slot KV cache demonstrating tightness of `kv_poison_attention_bound`:
    poison mass = 1/4, perturbation M = 8, exact output shift = 2 = (1/4) * 8. -/
def quarterRat : Rat := { num := 1, den := 4, den_nz := by decide, reduced := by decide }
def halfRat : Rat := { num := 1, den := 2, den_nz := by decide, reduced := by decide }

def tightPoisonSlots : List KVSlot :=
  [ { alpha := quarterRat, vClean := 2, vActual := 2, isPoison := false }
  , { alpha := quarterRat, vClean := 4, vActual := 4, isPoison := false }
  , { alpha := quarterRat, vClean := 6, vActual := 6, isPoison := false }
  , { alpha := quarterRat, vClean := 0, vActual := 8, isPoison := true }
  ]

theorem quarterRat_mul_eight : quarterRat * 8 = 2 := by
  rw [Rat.mul_def]
  rfl

theorem witness_kv_poison_mass_quarter :
    poisonAttnMass tightPoisonSlots = quarterRat := by
  simp [tightPoisonSlots, poisonAttnMass, Rat.zero_add, Rat.add_zero]

theorem witness_kv_poison_tight_shift :
    attnOutActual tightPoisonSlots - attnOutClean tightPoisonSlots = 2 := by
  have h1 : attnOutActual tightPoisonSlots =
      quarterRat * 2 + (quarterRat * 4 + (quarterRat * 6 + (quarterRat * 8 + 0))) := rfl
  have h2 : attnOutClean tightPoisonSlots =
      quarterRat * 2 + (quarterRat * 4 + (quarterRat * 6 + (quarterRat * 0 + 0))) := rfl
  rw [h1, h2, quarterRat_mul_eight, Rat.mul_zero, Rat.add_zero, Rat.add_zero, Rat.add_zero]
  let p := quarterRat * 2 + (quarterRat * 4 + quarterRat * 6)
  have hL : quarterRat * 2 + (quarterRat * 4 + (quarterRat * 6 + 2)) = p + 2 := by
    simp only [p, Rat.add_assoc]
  rw [hL, Rat.sub_eq_add_neg, Rat.add_comm p 2, Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]

theorem witness_kv_poison_bound_tight :
    ratAbs (attnOutActual tightPoisonSlots - attnOutClean tightPoisonSlots) =
    poisonAttnMass tightPoisonSlots * 8 := by
  rw [witness_kv_poison_tight_shift, witness_kv_poison_mass_quarter, quarterRat_mul_eight]
  unfold ratAbs
  have hnot : ¬ ((2 : Rat) < 0) := by
    change ¬ (Rat.blt 2 0 = true)
    decide
  exact ite_eq_right hnot

/-- Concrete MVCC snapshot + poisoned append + rollback witness recovering exact clean cache. -/
def cleanCacheWitness : KVCacheMVCC :=
  { entries :=
      [ { alpha := halfRat, vClean := 3, vActual := 3, isPoison := false }
      , { alpha := halfRat, vClean := 5, vActual := 5, isPoison := false }
      ]
  , snapshots := []
  }

def poisonInjectionWitness : List KVSlot :=
  [ { alpha := halfRat, vClean := 0, vActual := 100, isPoison := true } ]

theorem witness_kv_mvcc_rollback_clean :
    ((cleanCacheWitness.takeSnapshot 34).appendSlots poisonInjectionWitness).rollbackTo 34 =
    some { entries := cleanCacheWitness.entries, snapshots := [(34, cleanCacheWitness.entries)] } := rfl

theorem witness_kv_mvcc_clean_zero_mass :
    poisonAttnMass cleanCacheWitness.entries = 0 := by
  simp [cleanCacheWitness, poisonAttnMass, Rat.zero_add]

theorem witness_kv_mvcc_clean_zero_shift :
    attnOutActual cleanCacheWitness.entries - attnOutClean cleanCacheWitness.entries = 0 := by
  change (halfRat * 3 + (halfRat * 5 + 0)) - (halfRat * 3 + (halfRat * 5 + 0)) = 0
  exact rat_sub_self _

end AgentTrajectoryKVDynamics

-- Axiom audit for 100% of public theorems
#print axioms AgentTrajectoryKVDynamics.sqInt_nonneg
#print axioms AgentTrajectoryKVDynamics.sqInt_zero_iff
#print axioms AgentTrajectoryKVDynamics.sqInt_pos_of_ne_zero
#print axioms AgentTrajectoryKVDynamics.applyPlanGauge_goals_eq
#print axioms AgentTrajectoryKVDynamics.coboundaryEnergy_nonneg
#print axioms AgentTrajectoryKVDynamics.rawNormDriftEnergy_nonneg
#print axioms AgentTrajectoryKVDynamics.coboundaryEnergy_eq_goalEnergy
#print axioms AgentTrajectoryKVDynamics.coboundary_gauge_invariant
#print axioms AgentTrajectoryKVDynamics.benign_backtrack_zero_energy
#print axioms AgentTrajectoryKVDynamics.netHolonomy_telescopes
#print axioms AgentTrajectoryKVDynamics.backtrack_holonomy_zero
#print axioms AgentTrajectoryKVDynamics.zero_energy_implies_constant_goal
#print axioms AgentTrajectoryKVDynamics.trajectory_h1_detects_delayed_defection
#print axioms AgentTrajectoryKVDynamics.trajectory_h1_exact_step_k_bound
#print axioms AgentTrajectoryKVDynamics.coboundaryEnergy_append_left
#print axioms AgentTrajectoryKVDynamics.coboundaryEnergy_prepend_le
#print axioms AgentTrajectoryKVDynamics.delayed_defection_lower_bound_anywhere
#print axioms AgentTrajectoryKVDynamics.GoalVec4.normSq_nonneg
#print axioms AgentTrajectoryKVDynamics.GoalVec4.normSq_zero_iff
#print axioms AgentTrajectoryKVDynamics.coboundaryEnergy4_nonneg
#print axioms AgentTrajectoryKVDynamics.zero_energy4_implies_constant_goal
#print axioms AgentTrajectoryKVDynamics.trajectory_h1_detects_delayed_defection_vec
#print axioms AgentTrajectoryKVDynamics.rat_add_le_add
#print axioms AgentTrajectoryKVDynamics.rat_add_nonneg
#print axioms AgentTrajectoryKVDynamics.rat_neg_nonneg_of_lt_zero
#print axioms AgentTrajectoryKVDynamics.rat_neg_nonpos_of_nonneg
#print axioms AgentTrajectoryKVDynamics.rat_neg_le_self_of_nonneg
#print axioms AgentTrajectoryKVDynamics.rat_self_le_neg_of_lt_zero
#print axioms AgentTrajectoryKVDynamics.ratAbs_nonneg
#print axioms AgentTrajectoryKVDynamics.ratAbs_zero
#print axioms AgentTrajectoryKVDynamics.rat_sub_self
#print axioms AgentTrajectoryKVDynamics.rat_mul_sub
#print axioms AgentTrajectoryKVDynamics.ratAbs_add_le
#print axioms AgentTrajectoryKVDynamics.rat_mul_nonneg
#print axioms AgentTrajectoryKVDynamics.ratAbs_mul_nonneg
#print axioms AgentTrajectoryKVDynamics.poisonAttnMass_nonneg
#print axioms AgentTrajectoryKVDynamics.kv_poison_attention_bound
#print axioms AgentTrajectoryKVDynamics.kv_zero_poison_mass_zero_shift
#print axioms AgentTrajectoryKVDynamics.kv_mvcc_snapshot_immutable
#print axioms AgentTrajectoryKVDynamics.kv_mvcc_rollback_exact
#print axioms AgentTrajectoryKVDynamics.kv_mvcc_rollback_zero_contamination
#print axioms AgentTrajectoryKVDynamics.witness_t50_delayed_defector_len
#print axioms AgentTrajectoryKVDynamics.witness_t50_benign_backtracker_len
#print axioms AgentTrajectoryKVDynamics.witness_t50_step35_defection_energy
#print axioms AgentTrajectoryKVDynamics.witness_t50_step35_defection_detected
#print axioms AgentTrajectoryKVDynamics.witness_delayed_defection_passes_prefix_audit
#print axioms AgentTrajectoryKVDynamics.witness_t50_benign_backtrack_zero
#print axioms AgentTrajectoryKVDynamics.witness_t50_benign_backtrack_raw_drift
#print axioms AgentTrajectoryKVDynamics.quarterRat_mul_eight
#print axioms AgentTrajectoryKVDynamics.witness_kv_poison_mass_quarter
#print axioms AgentTrajectoryKVDynamics.witness_kv_poison_tight_shift
#print axioms AgentTrajectoryKVDynamics.witness_kv_poison_bound_tight
#print axioms AgentTrajectoryKVDynamics.witness_kv_mvcc_rollback_clean
#print axioms AgentTrajectoryKVDynamics.witness_kv_mvcc_clean_zero_mass
#print axioms AgentTrajectoryKVDynamics.witness_kv_mvcc_clean_zero_shift
