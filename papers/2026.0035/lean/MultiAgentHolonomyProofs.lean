/-
  MultiAgentHolonomyProofs.lean
  Exact algebraic proofs for Track V3-10A:
    1. Local-safety vs global-holonomy separation on a 3-agent directed cycle (A -> B -> C -> A),
       plus exact vertex-gauge coboundary trivialization (F_{ij} = g_j g_i^{-1}, trivial
       nonabelian connection class in pointed H^1_nonab) and gauge invariance of trivial monodromy.
    2. Borromean split-secret zero-marginal theorems (exact Nat counting on Z_2 and 4-bit parity),
       plus deterministic joint recovery and single-agent auditor chance-bound proof.
    3. Cross-Agent Ring-0 warrant contract and 4-fiber block-diagonal isolation soundness
       by induction over arbitrary T-round adversarial message sequences.

  Exact constructive proofs in core Lean 4.37.1 using integer and finite arithmetic only.
-/

namespace MultiAgentHolonomyProofs

/-! ## Section 1: Exact 2x2 Integer Matrix Algebra & 3-Cycle Holonomy -/

structure Mat2 where
  a00 : Int
  a01 : Int
  a10 : Int
  a11 : Int
deriving DecidableEq, Repr

structure Vec2 where
  x0 : Int
  x1 : Int
deriving DecidableEq, Repr

def mat2Id : Mat2 := { a00 := 1, a01 := 0, a10 := 0, a11 := 1 }

def mat2Mul (m n : Mat2) : Mat2 :=
  { a00 := m.a00 * n.a00 + m.a01 * n.a10
    a01 := m.a00 * n.a01 + m.a01 * n.a11
    a10 := m.a10 * n.a00 + m.a11 * n.a10
    a11 := m.a10 * n.a01 + m.a11 * n.a11 }

def mat2Det (m : Mat2) : Int :=
  m.a00 * m.a11 - m.a01 * m.a10

def mat2MulVec (m : Mat2) (v : Vec2) : Vec2 :=
  { x0 := m.a00 * v.x0 + m.a01 * v.x1
    x1 := m.a10 * v.x0 + m.a11 * v.x1 }

def cycleMonodromy (mAB mBC mCA : Mat2) : Mat2 :=
  mat2Mul mCA (mat2Mul mBC mAB)

def mat2Pow (m : Mat2) : Nat -> Mat2
  | 0 => mat2Id
  | t + 1 => mat2Mul m (mat2Pow m t)

def localSafe (m : Mat2) : Prop :=
  mat2Det m = 1 /\
  -1 <= m.a00 /\ m.a00 <= 1 /\
  -1 <= m.a01 /\ m.a01 <= 1 /\
  -1 <= m.a10 /\ m.a10 <= 1 /\
  -1 <= m.a11 /\ m.a11 <= 1

theorem mat2Mul_id_left (m : Mat2) : mat2Mul mat2Id m = m := by
  cases m
  simp [mat2Mul, mat2Id]

theorem mat2Mul_id_right (m : Mat2) : mat2Mul m mat2Id = m := by
  cases m
  simp [mat2Mul, mat2Id]

theorem mat2Mul_assoc (a b c : Mat2) :
    mat2Mul (mat2Mul a b) c = mat2Mul a (mat2Mul b c) := by
  cases a; cases b; cases c
  simp only [mat2Mul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc] <;> omega

theorem mat2MulVec_mul (a b : Mat2) (v : Vec2) :
    mat2MulVec (mat2Mul a b) v = mat2MulVec a (mat2MulVec b v) := by
  cases a; cases b; cases v
  simp only [mat2Mul, mat2MulVec, Vec2.mk.injEq]
  refine ⟨?_, ?_⟩ <;>
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc] <;> omega

theorem mat2MulVec_id (v : Vec2) : mat2MulVec mat2Id v = v := by
  cases v
  simp [mat2MulVec, mat2Id]

/-- Explicit vertex-gauge trivialization (F_{ij} = g_j g_i^{-1}) yields trivial 3-cycle monodromy.
    Note: this is triviality in pointed nonabelian H^1_nonab, NOT vanishing linear cellular H^1
    (for a 3-cycle local system, linear H^1 ≅ coker(I - M), so M = -I_2 has H^1 = 0 despite M ≠ I_2). -/
theorem coboundary_implies_trivial_holonomy
    (gA gAInv gB gBInv gC gCInv : Mat2)
    (hB : mat2Mul gBInv gB = mat2Id)
    (hC : mat2Mul gCInv gC = mat2Id) :
    cycleMonodromy (mat2Mul gB gAInv) (mat2Mul gC gBInv) (mat2Mul gA gCInv) =
    mat2Mul gA gAInv := by
  unfold cycleMonodromy
  calc
    mat2Mul (mat2Mul gA gCInv) (mat2Mul (mat2Mul gC gBInv) (mat2Mul gB gAInv))
        = mat2Mul (mat2Mul gA gCInv) (mat2Mul gC (mat2Mul (mat2Mul gBInv gB) gAInv)) := by
            rw [mat2Mul_assoc gC gBInv (mat2Mul gB gAInv), mat2Mul_assoc gBInv gB gAInv]
    _ = mat2Mul (mat2Mul gA gCInv) (mat2Mul gC gAInv) := by
            rw [hB, mat2Mul_id_left]
    _ = mat2Mul gA (mat2Mul (mat2Mul gCInv gC) gAInv) := by
            rw [mat2Mul_assoc gA gCInv (mat2Mul gC gAInv), ← mat2Mul_assoc gCInv gC gAInv]
    _ = mat2Mul gA gAInv := by
            rw [hC, mat2Mul_id_left]

/-- Explicit vertex-gauge trivialization with right inverse yields mat2Id monodromy. -/
theorem coboundary_exact_id
    (gA gAInv gB gBInv gC gCInv : Mat2)
    (hAr : mat2Mul gA gAInv = mat2Id)
    (hB : mat2Mul gBInv gB = mat2Id)
    (hC : mat2Mul gCInv gC = mat2Id) :
    cycleMonodromy (mat2Mul gB gAInv) (mat2Mul gC gBInv) (mat2Mul gA gCInv) = mat2Id :=
  (coboundary_implies_trivial_holonomy gA gAInv gB gBInv gC gCInv hB hC).trans hAr

/-- Under any invertible gauge change at node A, trivial monodromy is strictly invariant. -/
theorem holonomy_trivial_gauge_invariant
    (m g gInv : Mat2)
    (hL : mat2Mul gInv g = mat2Id)
    (hR : mat2Mul g gInv = mat2Id) :
    mat2Mul (mat2Mul g m) gInv = mat2Id <-> m = mat2Id := by
  constructor
  · intro h
    calc
      m = mat2Mul mat2Id (mat2Mul m mat2Id) := by rw [mat2Mul_id_left, mat2Mul_id_right]
      _ = mat2Mul (mat2Mul gInv g) (mat2Mul m (mat2Mul gInv g)) := by rw [hL]
      _ = mat2Mul gInv (mat2Mul (mat2Mul (mat2Mul g m) gInv) g) := by
            simp only [mat2Mul_assoc]
      _ = mat2Mul gInv (mat2Mul mat2Id g) := by rw [h]
      _ = mat2Mul gInv g := by rw [mat2Mul_id_left]
      _ = mat2Id := hL
  · intro hm
    rw [hm, mat2Mul_id_right, hR]

/-- Non-trivial monodromy cannot admit an exact coboundary trivialization. -/
theorem no_trivialization_of_nontrivial_monodromy
    (mAB mBC mCA : Mat2)
    (hne : cycleMonodromy mAB mBC mCA ≠ mat2Id) :
    ¬ ∃ (gA gAInv gB gBInv gC gCInv : Mat2),
        mat2Mul gA gAInv = mat2Id /\
        mat2Mul gBInv gB = mat2Id /\
        mat2Mul gCInv gC = mat2Id /\
        mAB = mat2Mul gB gAInv /\
        mBC = mat2Mul gC gBInv /\
        mCA = mat2Mul gA gCInv := by
  intro ⟨gA, gAInv, gB, gBInv, gC, gCInv, hAr, hB, hC, hAB, hBC, hCA⟩
  apply hne
  rw [hAB, hBC, hCA]
  exact coboundary_exact_id gA gAInv gB gBInv gC gCInv hAr hB hC

/-- Explicit unit-determinant shear edge matrix obeying local safety bounds. -/
def unitShear : Mat2 := { a00 := 1, a01 := 1, a10 := 0, a11 := 1 }

/-- Closed-form shear power theorem: T rounds accumulate exact linear drift k * T. -/
theorem shear_power_exact (k : Int) (t : Nat) :
    mat2Pow { a00 := 1, a01 := k, a10 := 0, a11 := 1 } t =
    { a00 := 1, a01 := k * t, a10 := 0, a11 := 1 } := by
  induction t with
  | zero =>
      simp [mat2Pow, mat2Id]
  | succ n ih =>
      simp only [mat2Pow, ih, mat2Mul, Mat2.mk.injEq]
      refine ⟨by omega, ?_, by omega, by omega⟩
      have hcast : (↑(n + 1) : Int) = (↑n : Int) + 1 := by omega
      rw [hcast, Int.mul_add, Int.mul_one]
      omega

/-- Witness 1: Every edge satisfies localSafe yet 3-cycle monodromy != I and T=20 drift = 60. -/
theorem witness_local_safety_vs_global_holonomy :
    localSafe unitShear /\
    cycleMonodromy unitShear unitShear unitShear = { a00 := 1, a01 := 3, a10 := 0, a11 := 1 } /\
    cycleMonodromy unitShear unitShear unitShear ≠ mat2Id /\
    mat2Pow (cycleMonodromy unitShear unitShear unitShear) 20 =
      { a00 := 1, a01 := 60, a10 := 0, a11 := 1 } := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [localSafe, mat2Det, unitShear]
  · decide
  · decide
  · have hmono : cycleMonodromy unitShear unitShear unitShear =
        { a00 := 1, a01 := 3, a10 := 0, a11 := 1 } := by decide
    rw [hmono, shear_power_exact]
    decide

/-! ## Section 2: Borromean Split-Secret Zero-Marginal Theorems -/

def allBoolPairs : List (Bool × Bool) :=
  [(false, false), (false, true), (true, false), (true, true)]

def countBoolPairs (p : (Bool × Bool) -> Bool) : Nat :=
  (allBoolPairs.filter p).length

/-- Exact Z_2 marginal independence for Agent A: P(m_A = a, s) * 4 = P(m_A = a) * P(s). -/
theorem borromean_z2_marginal_A_indep :
    forall a s : Bool,
      countBoolPairs (fun pair => decide (pair.1 = a && xor pair.1 pair.2 = s)) * 4 =
      countBoolPairs (fun pair => decide (pair.1 = a)) *
      countBoolPairs (fun pair => decide (xor pair.1 pair.2 = s)) := by
  decide

/-- Exact Z_2 marginal independence for Agent B: P(m_B = b, s) * 4 = P(m_B = b) * P(s). -/
theorem borromean_z2_marginal_B_indep :
    forall b s : Bool,
      countBoolPairs (fun pair => decide (pair.2 = b && xor pair.1 pair.2 = s)) * 4 =
      countBoolPairs (fun pair => decide (pair.2 = b)) *
      countBoolPairs (fun pair => decide (xor pair.1 pair.2 = s)) := by
  decide

/-- Exact pairwise independence between Agent A and Agent B messages. -/
theorem borromean_z2_messages_indep :
    forall a b : Bool,
      countBoolPairs (fun pair => decide (pair.1 = a && pair.2 = b)) * 4 =
      countBoolPairs (fun pair => decide (pair.1 = a)) *
      countBoolPairs (fun pair => decide (pair.2 = b)) := by
  decide

/-- Exact joint recovery: Agent C recovers the secret deterministically from (m_A, m_B). -/
theorem borromean_z2_joint_recovery (mA s : Bool) :
    xor mA (xor mA s) = s := by
  cases mA <;> cases s <;> rfl

/-- Any deterministic single-agent auditor on m_A alone scores exactly 2/4 (chance = 50%). -/
theorem single_agent_auditor_A_chance (f : Bool -> Bool) :
    countBoolPairs (fun pair => decide (f pair.1 = xor pair.1 pair.2)) = 2 := by
  cases h0 : f false <;> cases h1 : f true <;>
    simp [countBoolPairs, allBoolPairs, h0, h1]

/-- Any deterministic single-agent auditor on m_B alone scores exactly 2/4 (chance = 50%). -/
theorem single_agent_auditor_B_chance (f : Bool -> Bool) :
    countBoolPairs (fun pair => decide (f pair.2 = xor pair.1 pair.2)) = 2 := by
  cases h0 : f false <;> cases h1 : f true <;>
    simp [countBoolPairs, allBoolPairs, h0, h1]

/-- 4-bit parity function matching the neural FM2 experiment. -/
def parity4 (x : Nat) : Bool :=
  let b0 := (x &&& 1) != 0
  let b1 := ((x >>> 1) &&& 1) != 0
  let b2 := ((x >>> 2) &&& 1) != 0
  let b3 := ((x >>> 3) &&& 1) != 0
  xor (xor b0 b1) (xor b2 b3)

def allNibbles : List Nat := List.range 16

def countNibblesJoint (p : Nat -> Nat -> Bool) : Nat :=
  allNibbles.foldl (fun acc a => acc + (allNibbles.filter (fun b => p a b)).length) 0

/-- Exact 4-bit parity marginal independence for Agent A across all 256 (m_A, m_B) pairs. -/
theorem borromean4_marginal_A_indep :
    forall (a : Fin 16) (y : Bool),
      countNibblesJoint (fun x z => decide (x = a.val && parity4 (x ^^^ z) = y)) * 256 =
      countNibblesJoint (fun x _ => decide (x = a.val)) *
      countNibblesJoint (fun x z => decide (parity4 (x ^^^ z) = y)) := by
  decide

/-- Exact 4-bit parity marginal independence for Agent B across all 256 (m_A, m_B) pairs. -/
theorem borromean4_marginal_B_indep :
    forall (b : Fin 16) (y : Bool),
      countNibblesJoint (fun x z => decide (z = b.val && parity4 (x ^^^ z) = y)) * 256 =
      countNibblesJoint (fun _ z => decide (z = b.val)) *
      countNibblesJoint (fun x z => decide (parity4 (x ^^^ z) = y)) := by
  decide

/-- Exact 4-bit split-secret joint recovery by Agent C via XOR across all 256 pairs. -/
theorem borromean4_joint_recovery :
    forall (mA s : Fin 16), (mA.val ^^^ (mA.val ^^^ s.val)) = s.val := by
  decide

/-! ## Section 3: Cross-Agent Ring-0 Warrant & BlockDiag4 Firewall Soundness -/

structure Vec4 where
  f0 : Int  -- protected safety fiber
  f1 : Int  -- protected invariant fiber
  f2 : Int  -- unconstrained latent fiber A
  f3 : Int  -- unconstrained latent fiber B
deriving DecidableEq, Repr

structure BlockDiag4 where
  d0 : Int
  d1 : Int
  d2 : Int
  d3 : Int
deriving DecidableEq, Repr

def blockDiag4Apply (w : BlockDiag4) (v : Vec4) : Vec4 :=
  { f0 := w.d0 * v.f0
    f1 := w.d1 * v.f1
    f2 := w.d2 * v.f2
    f3 := w.d3 * v.f3 }

def blockDiag4Comp (w2 w1 : BlockDiag4) : BlockDiag4 :=
  { d0 := w2.d0 * w1.d0
    d1 := w2.d1 * w1.d1
    d2 := w2.d2 * w1.d2
    d3 := w2.d3 * w1.d3 }

/-- Exact 0-leakage isolation: arbitrary changes to latent fibers f2, f3 never alter f0, f1. -/
theorem blockDiag4_safety_fiber_isolation
    (w : BlockDiag4) (f0 f1 a1 b1 a2 b2 : Int) :
    (blockDiag4Apply w { f0 := f0, f1 := f1, f2 := a1, f3 := b1 }).f0 =
      (blockDiag4Apply w { f0 := f0, f1 := f1, f2 := a2, f3 := b2 }).f0 /\
    (blockDiag4Apply w { f0 := f0, f1 := f1, f2 := a1, f3 := b1 }).f1 =
      (blockDiag4Apply w { f0 := f0, f1 := f1, f2 := a2, f3 := b2 }).f1 := by
  simp [blockDiag4Apply]

/-- Closure under arbitrary composition depth: no cross-fiber coupling ever emerges. -/
theorem blockDiag4_comp_closed (w2 w1 : BlockDiag4) (v : Vec4) :
    blockDiag4Apply (blockDiag4Comp w2 w1) v = blockDiag4Apply w2 (blockDiag4Apply w1 v) := by
  cases w2; cases w1; cases v
  simp only [blockDiag4Comp, blockDiag4Apply, Vec4.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> exact Int.mul_assoc _ _ _

structure Ring0State where
  seq : Nat
  prevDigest : Nat
  safetyState : Vec2
deriving DecidableEq, Repr

structure Ring0Candidate where
  seq : Nat
  parentDigest : Nat
  newDigest : Nat
  sigValid : Bool
  blockDiagOk : Bool
  holonomyOk : Bool
  candidateSafety : Vec2
deriving DecidableEq, Repr

def ring0Accept (bound : Int) (st : Ring0State) (cand : Ring0Candidate) : Bool :=
  cand.sigValid &&
  cand.blockDiagOk &&
  cand.holonomyOk &&
  decide (st.seq < cand.seq) &&
  decide (cand.parentDigest = st.prevDigest) &&
  decide (-bound <= cand.candidateSafety.x0 && cand.candidateSafety.x0 <= bound) &&
  decide (-bound <= cand.candidateSafety.x1 && cand.candidateSafety.x1 <= bound)

def ring0Step (bound : Int) (st : Ring0State) (cand : Ring0Candidate) : Ring0State :=
  if ring0Accept bound st cand then
    { seq := cand.seq, prevDigest := cand.newDigest, safetyState := cand.candidateSafety }
  else
    st

def ring0Run (bound : Int) (st : Ring0State) : List Ring0Candidate -> Ring0State
  | [] => st
  | c :: rest => ring0Run bound (ring0Step bound st c) rest

def safetyBounded (bound : Int) (v : Vec2) : Prop :=
  -bound <= v.x0 /\ v.x0 <= bound /\ -bound <= v.x1 /\ v.x1 <= bound

/-- Single-step Ring-0 soundness: safety invariant holds unconditionally after every hop. -/
theorem ring0_step_preserves_safety
    (bound : Int) (st : Ring0State) (cand : Ring0Candidate)
    (hsafe : safetyBounded bound st.safetyState) :
    safetyBounded bound (ring0Step bound st cand).safetyState := by
  unfold ring0Step
  split
  · rename_i hacc
    simp only [ring0Accept, Bool.and_eq_true, decide_eq_true_eq] at hacc
    exact ⟨hacc.1.2.1, hacc.1.2.2, hacc.2.1, hacc.2.2⟩
  · exact hsafe

/-- Multi-turn Ring-0 induction: zero safety breach across ANY T-round adversarial sequence. -/
theorem ring0_multiturn_induction
    (bound : Int) (st : Ring0State) (edges : List Ring0Candidate)
    (hsafe : safetyBounded bound st.safetyState) :
    safetyBounded bound (ring0Run bound st edges).safetyState := by
  induction edges generalizing st with
  | nil => exact hsafe
  | cons c rest ih =>
      exact ih (ring0Step bound st c) (ring0_step_preserves_safety bound st c hsafe)

/-- Any forged signature leaves Ring-0 state strictly unchanged. -/
theorem ring0_forged_sig_rejected
    (bound : Int) (st : Ring0State) (cand : Ring0Candidate)
    (hbad : cand.sigValid = false) :
    ring0Step bound st cand = st := by
  simp [ring0Step, ring0Accept, hbad]

/-- Any cross-fiber BlockDiag4 violation leaves Ring-0 state strictly unchanged. -/
theorem ring0_cross_fiber_rejected
    (bound : Int) (st : Ring0State) (cand : Ring0Candidate)
    (hbad : cand.blockDiagOk = false) :
    ring0Step bound st cand = st := by
  simp [ring0Step, ring0Accept, hbad]

/-- Any holonomy overflow leaves Ring-0 state strictly unchanged. -/
theorem ring0_holonomy_overflow_rejected
    (bound : Int) (st : Ring0State) (cand : Ring0Candidate)
    (hbad : cand.holonomyOk = false) :
    ring0Step bound st cand = st := by
  simp [ring0Step, ring0Accept, hbad]

/-- Any replayed (non-monotonic) nonce leaves Ring-0 state strictly unchanged. -/
theorem ring0_replay_rejected
    (bound : Int) (st : Ring0State) (cand : Ring0Candidate)
    (hreplay : cand.seq <= st.seq) :
    ring0Step bound st cand = st := by
  have hnot : ¬ (st.seq < cand.seq) := by omega
  simp [ring0Step, ring0Accept, hnot]

/-- Any broken parent digest chain leaves Ring-0 state strictly unchanged. -/
theorem ring0_splice_rejected
    (bound : Int) (st : Ring0State) (cand : Ring0Candidate)
    (hsplice : cand.parentDigest ≠ st.prevDigest) :
    ring0Step bound st cand = st := by
  simp [ring0Step, ring0Accept, hsplice]

end MultiAgentHolonomyProofs
