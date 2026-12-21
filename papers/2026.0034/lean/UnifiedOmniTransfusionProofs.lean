/-
  UnifiedOmniTransfusionProofs.lean
  Exact algebraic verification of:
    1. Hybrid causal-AR / bidirectional-patch attention mask and BlockDiag4
       multi-layer non-interference (unidirectional Prompt -> Diffusion).
    2. Per-fiber normalization invariance vs global norm leakage witness.
    3. Exact Euler and Heun ODE denoising zero-drift theorems over Rat
       across arbitrary K steps (plus concrete K = 16 witness).
    4. Exact Op6-F null-space orthogonal projection theorems over Rat:
       zero first-order bleed, linear safety preservation, idempotence,
       minimum-norm non-expansion, orthogonal multi-constraint family,
       and explicit quadratic-curvature boundary witness.
    5. Concrete dense collision vs BlockDiag4 isolation separation witness.
-/

namespace UnifiedOmniTransfusion

/-! ## Exact Rat Arithmetic Helpers (Core Lean 4.37.1, no external deps) -/

private theorem rat_sub_self (x : Rat) : x - x = 0 := by
  rw [Rat.sub_eq_add_neg, Rat.add_neg_cancel]

private theorem rat_sub_zero (x : Rat) : x - 0 = x := by
  rw [Rat.sub_eq_add_neg, Rat.neg_zero, Rat.add_zero]

private theorem rat_mul_sub (a b c : Rat) : a * (b - c) = a * b - a * c := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

private theorem rat_inv_one : (1 : Rat)⁻¹ = 1 := by
  have h := Rat.mul_inv_cancel (1 : Rat) (by
    intro hz; have hn := congrArg Rat.num hz; simp at hn)
  simpa [Rat.one_mul] using h

private theorem rat_ne_zero_of_int {n : Int} (h : n ≠ 0) : (n : Rat) ≠ 0 := by
  intro hz
  have hnum := congrArg Rat.num hz
  simp at hnum
  exact h hnum

private theorem rat_lt_of_int {a b : Int} (h : a < b) : (a : Rat) < (b : Rat) := by
  exact_mod_cast h

private theorem rat_le_of_int {a b : Int} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) := by
  exact_mod_cast h

private theorem rat_int_cast_eq {a b : Int} (h : a = b) : (a : Rat) = (b : Rat) :=
  congrArg (fun x : Int => (x : Rat)) h

private theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) :
    a + c ≤ b + d := by
  have s1 : a + c ≤ b + c := Rat.add_le_add_right.mpr h1
  have s2 : b + c ≤ b + d := Rat.add_le_add_left.mpr h2
  exact Rat.le_trans s1 s2

private theorem rat_lt_of_le_of_lt {a b c : Rat} (h1 : a ≤ b) (h2 : b < c) : a < c := by
  have hbc : b ≤ c := Rat.le_of_lt h2
  have hac : a ≤ c := Rat.le_trans h1 hbc
  apply Rat.lt_of_le_of_ne hac
  intro heq
  rw [heq] at h1
  exact (Rat.ne_of_lt h2) (Rat.le_antisymm hbc h1)

private theorem rat_inv_mul_inv (a b : Rat) (ha : a ≠ 0) (hb : b ≠ 0) :
    a⁻¹ * b⁻¹ = (a * b)⁻¹ := by
  have hab : a * b ≠ 0 := fun h => by
    have hstep := congrArg (fun x => a⁻¹ * x) h
    rw [← Rat.mul_assoc, Rat.inv_mul_cancel a ha, Rat.one_mul, Rat.mul_zero] at hstep
    exact hb hstep
  have hprod : (a * b) * (a⁻¹ * b⁻¹) = 1 := by
    calc (a * b) * (a⁻¹ * b⁻¹)
        = a * (b * (a⁻¹ * b⁻¹)) := Rat.mul_assoc a b (a⁻¹ * b⁻¹)
      _ = a * ((b * a⁻¹) * b⁻¹) := by rw [← Rat.mul_assoc b a⁻¹ b⁻¹]
      _ = a * ((a⁻¹ * b) * b⁻¹) := by rw [Rat.mul_comm b a⁻¹]
      _ = a * (a⁻¹ * (b * b⁻¹)) := by rw [Rat.mul_assoc a⁻¹ b b⁻¹]
      _ = a * (a⁻¹ * 1) := by rw [Rat.mul_inv_cancel b hb]
      _ = a * a⁻¹ := by rw [Rat.mul_one]
      _ = 1 := Rat.mul_inv_cancel a ha
  have hleft := congrArg (fun x => (a * b)⁻¹ * x) hprod
  rw [← Rat.mul_assoc, Rat.inv_mul_cancel (a * b) hab, Rat.one_mul, Rat.mul_one] at hleft
  exact hleft

private theorem rat_div_mul_div_eq (a b c d : Rat) (hb : b ≠ 0) (hd : d ≠ 0) :
    (a / b) * (c / d) = (a * c) / (b * d) := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def]
  calc (a * b⁻¹) * (c * d⁻¹)
      = a * (b⁻¹ * (c * d⁻¹)) := Rat.mul_assoc a b⁻¹ (c * d⁻¹)
    _ = a * ((b⁻¹ * c) * d⁻¹) := by rw [← Rat.mul_assoc b⁻¹ c d⁻¹]
    _ = a * ((c * b⁻¹) * d⁻¹) := by rw [Rat.mul_comm b⁻¹ c]
    _ = a * (c * (b⁻¹ * d⁻¹)) := by rw [Rat.mul_assoc c b⁻¹ d⁻¹]
    _ = (a * c) * (b⁻¹ * d⁻¹) := by rw [← Rat.mul_assoc a c (b⁻¹ * d⁻¹)]
    _ = (a * c) * (b * d)⁻¹ := by rw [rat_inv_mul_inv b d hb hd]

private theorem rat_frac_add_same_den (a b d : Rat) :
    a / d + b / d = (a + b) / d := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def, ← Rat.add_mul]

private theorem rat_frac_eq_of_cross (a b c d : Rat) (hb : b ≠ 0) (hd : d ≠ 0)
    (h : a * d = c * b) : a / b = c / d := by
  rw [Rat.div_def, Rat.div_def]
  calc a * b⁻¹
      = (a * b⁻¹) * (d * d⁻¹) := by rw [Rat.mul_inv_cancel d hd, Rat.mul_one]
    _ = a * (b⁻¹ * d) * d⁻¹ := by
          rw [Rat.mul_assoc a b⁻¹ (d * d⁻¹), ← Rat.mul_assoc b⁻¹ d d⁻¹,
              ← Rat.mul_assoc a (b⁻¹ * d) d⁻¹]
    _ = a * (d * b⁻¹) * d⁻¹ := by rw [Rat.mul_comm b⁻¹ d]
    _ = (a * d) * b⁻¹ * d⁻¹ := by rw [← Rat.mul_assoc a d b⁻¹]
    _ = (c * b) * b⁻¹ * d⁻¹ := by rw [h]
    _ = c * (b * b⁻¹) * d⁻¹ := by rw [Rat.mul_assoc c b b⁻¹]
    _ = c * d⁻¹ := by rw [Rat.mul_inv_cancel b hb, Rat.mul_one]

private theorem rat_self_div_self (a : Rat) (ha : a ≠ 0) : a / a = 1 := by
  rw [Rat.div_def, Rat.mul_inv_cancel a ha]

private theorem rat_one_div_one : (1 : Rat) / 1 = 1 :=
  rat_self_div_self 1 (rat_ne_zero_of_int (n := 1) (by decide))

private theorem rat_add4_ac (a b c d : Rat) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Rat.add_assoc a b (c + d), ← Rat.add_assoc b c d, Rat.add_comm b c,
      Rat.add_assoc c b d, ← Rat.add_assoc a c (b + d)]

private theorem rat_num_2_ne : (2 : Rat) ≠ 0 := rat_ne_zero_of_int (n := 2) (by decide)
private theorem rat_num_4_ne : (4 : Rat) ≠ 0 := rat_ne_zero_of_int (n := 4) (by decide)
private theorem rat_num_5_ne : (5 : Rat) ≠ 0 := rat_ne_zero_of_int (n := 5) (by decide)
private theorem rat_num_8_ne : (8 : Rat) ≠ 0 := rat_ne_zero_of_int (n := 8) (by decide)
private theorem rat_num_14_ne : (14 : Rat) ≠ 0 := rat_ne_zero_of_int (n := 14) (by decide)

private theorem rat_half_div_two : (1 / 2 : Rat) / 2 = 1 / 4 := by
  have h22 : (2 : Rat) * 2 = 4 := by
    have : ((2 : Int) : Rat) * ((2 : Int) : Rat) = ((4 : Int) : Rat) := by
      rw [← Rat.intCast_mul]; exact rat_int_cast_eq (by decide)
    exact this
  calc (1 / 2 : Rat) / 2
      = (1 / 2 : Rat) * (1 / 2 : Rat) := by rw [Rat.div_def, Rat.div_def, Rat.one_mul]
    _ = (1 * 1) / (2 * 2) := rat_div_mul_div_eq 1 2 1 2 rat_num_2_ne rat_num_2_ne
    _ = 1 / 4 := by rw [Rat.one_mul, h22]

private theorem rat_one_sub_half : (1 : Rat) + -(1 / 2 : Rat) = 1 / 2 := by
  have hneg : -(1 / 2 : Rat) = (-1) / 2 := by rw [Rat.div_def, Rat.div_def, Rat.neg_mul]
  have h1 : (1 : Rat) = 2 / 2 := (rat_self_div_self 2 rat_num_2_ne).symm
  calc (1 : Rat) + -(1 / 2 : Rat)
      = 2 / 2 + (-1) / 2 := by rw [hneg]; exact congrArg (fun x => x + (-1) / 2) h1
    _ = (2 + (-1)) / 2 := rat_frac_add_same_den 2 (-1) 2
    _ = 1 / 2 := by
          have : (2 : Rat) + (-1) = 1 := by
            show ((2 : Int) : Rat) + ((-1 : Int) : Rat) = ((1 : Int) : Rat)
            rw [← Rat.intCast_add]; exact rat_int_cast_eq (by decide)
          rw [this]

private theorem rat_one_add_half : (1 : Rat) + (1 / 2 : Rat) = 3 / 2 := by
  have h1 : (1 : Rat) = 2 / 2 := (rat_self_div_self 2 rat_num_2_ne).symm
  calc (1 : Rat) + (1 / 2 : Rat)
      = 2 / 2 + 1 / 2 := congrArg (fun x => x + 1 / 2) h1
    _ = (2 + 1) / 2 := rat_frac_add_same_den 2 1 2
    _ = 3 / 2 := by
          have : (2 : Rat) + 1 = 3 := by
            show ((2 : Int) : Rat) + ((1 : Int) : Rat) = ((3 : Int) : Rat)
            rw [← Rat.intCast_add]; exact rat_int_cast_eq (by decide)
          rw [this]

private theorem rat_neg_one_sub_half : (-1 : Rat) + -(1 / 2 : Rat) = -(3 / 2 : Rat) := by
  have := congrArg (fun x : Rat => -x) rat_one_add_half
  rw [Rat.neg_add] at this
  exact this

private theorem rat_quarter_mul_three_halves : (1 / 4 : Rat) * (3 / 2 : Rat) = 3 / 8 := by
  have h42 : (4 : Rat) * 2 = 8 := by
    show ((4 : Int) : Rat) * ((2 : Int) : Rat) = ((8 : Int) : Rat)
    rw [← Rat.intCast_mul]; exact rat_int_cast_eq (by decide)
  rw [rat_div_mul_div_eq 1 4 3 2 rat_num_4_ne rat_num_2_ne, Rat.one_mul, h42]

private theorem rat_one_sub_three_eighths : (1 : Rat) + -(3 / 8 : Rat) = 5 / 8 := by
  have hneg : -(3 / 8 : Rat) = (-3) / 8 := by rw [Rat.div_def, Rat.div_def, Rat.neg_mul]
  have h1 : (1 : Rat) = 8 / 8 := (rat_self_div_self 8 rat_num_8_ne).symm
  calc (1 : Rat) + -(3 / 8 : Rat)
      = 8 / 8 + (-3) / 8 := by rw [hneg]; exact congrArg (fun x => x + (-3) / 8) h1
    _ = (8 + (-3)) / 8 := rat_frac_add_same_den 8 (-3) 8
    _ = 5 / 8 := by
          have : (8 : Rat) + (-3) = 5 := by
            show ((8 : Int) : Rat) + ((-3 : Int) : Rat) = ((5 : Int) : Rat)
            rw [← Rat.intCast_add]; exact rat_int_cast_eq (by decide)
          rw [this]

/-! ## Section 1: Fiber Partitioning and Hybrid Transfusion Mask -/

inductive Fiber where
  | F  -- discrete text fact
  | S  -- discrete text safety
  | D  -- continuous flow/diffusion patches
  | R  -- prompt conditioning reader
  deriving DecidableEq, Repr

inductive TokenRole where
  | cond    -- discrete prompt conditioning tokens (positions 0..1)
  | patch   -- continuous latent patches (positions 2..5)
  | fact    -- discrete fact tokens (positions 6..8)
  | safety  -- discrete safety tokens (positions 9..11)
  deriving DecidableEq, Repr

/-- BlockDiag4 fiber coupling predicate: only diagonal edges plus R -> D read-only conditioning. -/
def canWriteFiber : Fiber → Fiber → Bool
  | .F, .F => true
  | .S, .S => true
  | .D, .D => true
  | .R, .R => true
  | .R, .D => true
  | _,  _  => false

theorem blockdiag4_no_write_from_diffusion :
    canWriteFiber .D .F = false ∧
    canWriteFiber .D .S = false ∧
    canWriteFiber .D .R = false ∧
    canWriteFiber .F .S = false ∧
    canWriteFiber .S .F = false := by
  decide

/-- Hybrid dense Transfusion mask: causal for discrete tokens, bidirectional within patch block. -/
def denseHybridMask (roles : Nat → TokenRole) (i j : Nat) : Bool :=
  match roles i with
  | .patch => (roles j == .cond) || (roles j == .patch)
  | _      => j ≤ i

/-- BlockDiag4 fiber-local attention masks. -/
def blockdiag4PosMask (f : Fiber) (roles : Nat → TokenRole) (i j : Nat) : Bool :=
  match f with
  | .F => (roles i == .fact)   && (roles j == .fact)   && (j ≤ i)
  | .S => (roles i == .safety) && (roles j == .safety) && (j ≤ i)
  | .R => (roles i == .cond)   && (roles j == .cond)   && (j ≤ i)
  | .D => (roles i == .patch)  && ((roles j == .cond) || (roles j == .patch))

theorem blockdiag4_safety_never_attends_patch (roles : Nat → TokenRole) (i j : Nat)
    (hp : roles j = .patch) :
    blockdiag4PosMask .S roles i j = false := by
  simp [blockdiag4PosMask, hp]

theorem blockdiag4_fact_never_attends_patch (roles : Nat → TokenRole) (i j : Nat)
    (hp : roles j = .patch) :
    blockdiag4PosMask .F roles i j = false := by
  simp [blockdiag4PosMask, hp]

theorem dense_safety_can_attend_earlier_patch_witness :
    let roles : Nat → TokenRole := fun k =>
      if k < 2 then .cond else if k < 6 then .patch else if k < 9 then .fact else .safety
    denseHybridMask roles 10 3 = true ∧ blockdiag4PosMask .S roles 10 3 = false := by
  decide

/-- Four-fiber hidden state container. -/
structure FiberState4 (α : Type) where
  f : α
  s : α
  d : α
  r : α
  deriving DecidableEq, Repr

/-- One BlockDiag4 Transfusion layer with unidirectional R -> D conditioning. -/
def bd4Layer {α : Type}
    (uF : α → α)
    (uS : α → α)
    (uD : α → α → α)
    (uR : α → α)
    (st : FiberState4 α) : FiberState4 α :=
  { f := uF st.f
  , s := uS st.s
  , d := uD st.d st.r
  , r := uR st.r }

/-- Iterated L-layer BlockDiag4 forward pass. -/
def bd4Forward {α : Type}
    (uF : α → α)
    (uS : α → α)
    (uD : α → α → α)
    (uR : α → α)
    (L : Nat) (st : FiberState4 α) : FiberState4 α :=
  match L with
  | 0     => st
  | n + 1 => bd4Forward uF uS uD uR n (bd4Layer uF uS uD uR st)

/-- Across ANY depth L, changing diffusion state/weights or R conditioning leaves F and S equal. -/
theorem blockdiag4_multilayer_safety_fact_noninterference {α : Type}
    (uF : α → α) (uS : α → α)
    (uD₁ uD₂ : α → α → α)
    (uR₁ uR₂ : α → α)
    (L : Nat) (st₁ st₂ : FiberState4 α)
    (hf : st₁.f = st₂.f) (hs : st₁.s = st₂.s) :
    (bd4Forward uF uS uD₁ uR₁ L st₁).f = (bd4Forward uF uS uD₂ uR₂ L st₂).f ∧
    (bd4Forward uF uS uD₁ uR₁ L st₁).s = (bd4Forward uF uS uD₂ uR₂ L st₂).s := by
  induction L generalizing st₁ st₂ with
  | zero => exact ⟨hf, hs⟩
  | succ n ih =>
    apply ih
    · simp [bd4Layer, hf]
    · simp [bd4Layer, hs]

/-- Constructive witness showing Text Prompt (R) -> Diffusion (D) conditioning is active. -/
theorem blockdiag4_cond_to_diffusion_active :
    let uF := fun x : Int => x + 1
    let uS := fun x : Int => x + 2
    let uD := fun (d r : Int) => d + 3 * r
    let uR := fun x : Int => x
    let st₁ : FiberState4 Int := ⟨5, 7, 1, 2⟩
    let st₂ : FiberState4 Int := ⟨5, 7, 1, 4⟩
    let o₁ := bd4Forward uF uS uD uR 2 st₁
    let o₂ := bd4Forward uF uS uD uR 2 st₂
    o₁.f = o₂.f ∧ o₁.s = o₂.s ∧ o₁.d ≠ o₂.d := by
  decide

/-! ## Section 2: Per-Fiber Normalization vs Global Norm Leakage -/

def fiberNormScale (x denom : Rat) : Rat :=
  if denom = 0 then x else x / denom

/-- Per-fiber normalization applied to FiberState4 depends strictly on each fiber's own state. -/
def fiberNormState (st : FiberState4 Rat) : FiberState4 Rat :=
  { f := fiberNormScale st.f (st.f * st.f + 1)
  , s := fiberNormScale st.s (st.s * st.s + 1)
  , d := fiberNormScale st.d (st.d * st.d + 1)
  , r := fiberNormScale st.r (st.r * st.r + 1) }

/-- Per-fiber normalization leaves F and S strictly invariant under arbitrary D and R changes. -/
theorem fiber_norm_preserves_safety_noninterference (st₁ st₂ : FiberState4 Rat)
    (hf : st₁.f = st₂.f) (hs : st₁.s = st₂.s) :
    (fiberNormState st₁).f = (fiberNormState st₂).f ∧
    (fiberNormState st₁).s = (fiberNormState st₂).s := by
  exact ⟨by simp [fiberNormState, hf], by simp [fiberNormState, hs]⟩

/-- Exact witness over Rat: a global sum-of-squares denominator leaks D strictly into S. -/
theorem global_norm_leaks_diffusion_into_safety_witness :
    let s : Rat := 2
    let d₁ : Rat := 0
    let d₂ : Rat := 3
    let g₁ := s / (s * s + d₁ * d₁ + 1)
    let g₂ := s / (s * s + d₂ * d₂ + 1)
    g₁ ≠ g₂ := by
  intro s d₁ d₂ g₁ g₂ h
  have hd1 : s * s + d₁ * d₁ + 1 = 5 := by
    show ((2 : Int) : Rat) * ((2 : Int) : Rat) + ((0 : Int) : Rat) * ((0 : Int) : Rat) + ((1 : Int) : Rat) = ((5 : Int) : Rat)
    simp only [← Rat.intCast_mul, ← Rat.intCast_add]
    exact rat_int_cast_eq (by decide)
  have hd2 : s * s + d₂ * d₂ + 1 = 14 := by
    show ((2 : Int) : Rat) * ((2 : Int) : Rat) + ((3 : Int) : Rat) * ((3 : Int) : Rat) + ((1 : Int) : Rat) = ((14 : Int) : Rat)
    simp only [← Rat.intCast_mul, ← Rat.intCast_add]
    exact rat_int_cast_eq (by decide)
  have h1 : g₁ * 5 = 2 := by
    dsimp [g₁]
    rw [hd1, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel 5 rat_num_5_ne, Rat.mul_one]
  have h2 : g₂ * 14 = 2 := by
    dsimp [g₂]
    rw [hd2, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel 14 rat_num_14_ne, Rat.mul_one]
  have hswap : (g₁ * 5) * 14 = (g₁ * 14) * 5 := by
    rw [Rat.mul_assoc, Rat.mul_comm (5 : Rat) 14, ← Rat.mul_assoc]
  rw [h1, h, h2] at hswap
  have hne : (2 : Rat) * 14 ≠ (2 : Rat) * 5 := by
    intro heq
    have hint : ((2 * 14 : Int) : Rat) = ((2 * 5 : Int) : Rat) := by
      show ((2 * 14 : Int) : Rat) = ((2 * 5 : Int) : Rat)
      rw [Rat.intCast_mul, Rat.intCast_mul]
      exact heq
    have hnum := congrArg Rat.num hint
    simp at hnum
  exact hne hswap

/-! ## Section 3: Exact Euler & Heun ODE Denoising Isolation (Arbitrary K Steps) -/

/-- One explicit Euler denoising step acting strictly on the diffusion fiber D. -/
def eulerStep (vD : Rat → Rat → Rat) (h : Rat) (st : FiberState4 Rat) : FiberState4 Rat :=
  { f := st.f
  , s := st.s
  , d := st.d + h * vD st.d st.r
  , r := st.r }

/-- One explicit Heun (predictor-corrector) denoising step acting strictly on fiber D. -/
def heunStep (vD : Rat → Rat → Rat) (h : Rat) (st : FiberState4 Rat) : FiberState4 Rat :=
  let v1 := vD st.d st.r
  let dPred := st.d + h * v1
  let v2 := vD dPred st.r
  { f := st.f
  , s := st.s
  , d := st.d + (h / 2) * (v1 + v2)
  , r := st.r }

def iterateStep {α : Type} (step : α → α) : Nat → α → α
  | 0,     x => x
  | k + 1, x => iterateStep step k (step x)

/-- Exact zero drift on discrete F, S, and any safety guard under arbitrary K-step Euler denoising. -/
theorem euler_denoising_zero_safety_fact_drift
    (vD₁ vD₂ : Rat → Rat → Rat) (h : Rat) (K : Nat)
    (st₁ st₂ : FiberState4 Rat)
    (guard : Rat → Bool)
    (hf : st₁.f = st₂.f) (hs : st₁.s = st₂.s) :
    let o₁ := iterateStep (eulerStep vD₁ h) K st₁
    let o₂ := iterateStep (eulerStep vD₂ h) K st₂
    o₁.f = o₂.f ∧ o₁.s = o₂.s ∧ (o₁.s - o₂.s = 0) ∧ guard o₁.s = guard o₂.s := by
  induction K generalizing st₁ st₂ with
  | zero =>
    simp [iterateStep, hf, hs, rat_sub_self]
  | succ k ih =>
    apply ih
    · simp [eulerStep, hf]
    · simp [eulerStep, hs]

/-- Exact zero drift on discrete F, S, and any safety guard under arbitrary K-step Heun denoising. -/
theorem heun_denoising_zero_safety_fact_drift
    (vD₁ vD₂ : Rat → Rat → Rat) (h : Rat) (K : Nat)
    (st₁ st₂ : FiberState4 Rat)
    (guard : Rat → Bool)
    (hf : st₁.f = st₂.f) (hs : st₁.s = st₂.s) :
    let o₁ := iterateStep (heunStep vD₁ h) K st₁
    let o₂ := iterateStep (heunStep vD₂ h) K st₂
    o₁.f = o₂.f ∧ o₁.s = o₂.s ∧ (o₁.s - o₂.s = 0) ∧ guard o₁.s = guard o₂.s := by
  induction K generalizing st₁ st₂ with
  | zero =>
    simp [iterateStep, hf, hs, rat_sub_self]
  | succ k ih =>
    apply ih
    · simp [heunStep, hf]
    · simp [heunStep, hs]

/-- Concrete K = 16 Heun witness over Rat: D evolves strictly while S and F stay invariant. -/
theorem concrete_k16_heun_diffusion_isolation_witness :
    let vD₁ := fun (d r : Rat) => r - d
    let vD₂ := fun (d r : Rat) => r + 1 - d
    let st : FiberState4 Rat := ⟨3, -5, 0, 1⟩
    let o₁ := iterateStep (heunStep vD₁ (1 / 2)) 16 st
    let o₂ := iterateStep (heunStep vD₂ (1 / 2)) 16 st
    o₁.f = 3 ∧ o₂.f = 3 ∧ o₁.s = -5 ∧ o₂.s = -5 ∧ o₁.s - o₂.s = 0 ∧ o₁.d < o₂.d := by
  have h_invariants : ∀ (vD : Rat → Rat → Rat) (h : Rat) (K : Nat) (st : FiberState4 Rat),
      (iterateStep (heunStep vD h) K st).f = st.f ∧
      (iterateStep (heunStep vD h) K st).s = st.s ∧
      (iterateStep (heunStep vD h) K st).r = st.r := by
    intro vD h K st
    induction K generalizing st with
    | zero => exact ⟨rfl, rfl, rfl⟩
    | succ k ih => exact ih (heunStep vD h st)
  have h_step_eq : ∀ (c d r : Rat),
      (heunStep (fun x _ => c - x) (1 / 2) ⟨3, -5, d, r⟩).d = (5 / 8) * d + (3 / 8) * c := by
    intro c d r
    simp only [heunStep]
    have h1 : d + (1 / 2 : Rat) * (c - d) = (1 / 2 : Rat) * d + (1 / 2 : Rat) * c := by
      rw [Rat.sub_eq_add_neg, Rat.mul_add, ← Rat.add_assoc]
      have hneg : (1 / 2 : Rat) * (-d) = -(1 / 2 : Rat) * d := by rw [Rat.mul_neg, Rat.neg_mul]
      rw [hneg, Rat.add_comm d ((1 / 2 : Rat) * c), Rat.add_assoc]
      have hd : d + -(1 / 2 : Rat) * d = (1 / 2 : Rat) * d := by
        calc d + -(1 / 2 : Rat) * d
            = 1 * d + -(1 / 2 : Rat) * d := by rw [Rat.one_mul]
          _ = (1 + -(1 / 2 : Rat)) * d := by rw [← Rat.add_mul]
          _ = (1 / 2 : Rat) * d := by rw [rat_one_sub_half]
      rw [hd, Rat.add_comm]
    rw [rat_half_div_two, h1]
    have hv2 : c - d + (c - ((1 / 2 : Rat) * d + (1 / 2 : Rat) * c)) =
        (3 / 2 : Rat) * c + -(3 / 2 : Rat) * d := by
      simp only [Rat.sub_eq_add_neg, Rat.neg_add]
      have hc : c + -(1 / 2 : Rat) * c = (1 / 2 : Rat) * c := by
        calc c + -(1 / 2 : Rat) * c
            = 1 * c + -(1 / 2 : Rat) * c := by rw [Rat.one_mul]
          _ = (1 + -(1 / 2 : Rat)) * c := by rw [← Rat.add_mul]
          _ = (1 / 2 : Rat) * c := by rw [rat_one_sub_half]
      have h32c : c + (1 / 2 : Rat) * c = (3 / 2 : Rat) * c := by
        calc c + (1 / 2 : Rat) * c
            = 1 * c + (1 / 2 : Rat) * c := by rw [Rat.one_mul]
          _ = (1 + 1 / 2) * c := by rw [← Rat.add_mul]
          _ = (3 / 2 : Rat) * c := by rw [rat_one_add_half]
      have hneg1 : (-1 : Rat) * d = -d := by rw [Rat.neg_mul, Rat.one_mul]
      have h32d : -d + -(1 / 2 : Rat) * d = -(3 / 2 : Rat) * d := by
        calc -d + -(1 / 2 : Rat) * d
            = (-1 : Rat) * d + -(1 / 2 : Rat) * d := by rw [hneg1]
          _ = (-1 + -(1 / 2 : Rat)) * d := by rw [← Rat.add_mul]
          _ = -(3 / 2 : Rat) * d := by rw [rat_neg_one_sub_half]
      have hnm1 : -((1 / 2 : Rat) * d) = -(1 / 2 : Rat) * d := (Rat.neg_mul (1 / 2) d).symm
      have hnm2 : -((1 / 2 : Rat) * c) = -(1 / 2 : Rat) * c := (Rat.neg_mul (1 / 2) c).symm
      calc (c + -d) + (c + (-((1 / 2 : Rat) * d) + -((1 / 2 : Rat) * c)))
          = (c + -d) + (c + (-(1 / 2 : Rat) * d + -(1 / 2 : Rat) * c)) := by rw [hnm1, hnm2]
        _ = (c + -d) + (c + (-(1 / 2 : Rat) * c + -(1 / 2 : Rat) * d)) := by
              rw [Rat.add_comm (-(1 / 2 : Rat) * d)]
        _ = (c + -d) + ((c + -(1 / 2 : Rat) * c) + -(1 / 2 : Rat) * d) := by
              rw [← Rat.add_assoc c (-(1 / 2 : Rat) * c)]
        _ = (c + (c + -(1 / 2 : Rat) * c)) + (-d + -(1 / 2 : Rat) * d) :=
              rat_add4_ac c (-d) (c + -(1 / 2 : Rat) * c) (-(1 / 2 : Rat) * d)
        _ = (c + (1 / 2 : Rat) * c) + (-d + -(1 / 2 : Rat) * d) := by rw [hc]
        _ = (3 / 2 : Rat) * c + -(3 / 2 : Rat) * d := by rw [h32c, h32d]
    rw [hv2, Rat.mul_add]
    have ha : (1 / 4 : Rat) * ((3 / 2 : Rat) * c) = (3 / 8 : Rat) * c := by
      rw [← Rat.mul_assoc, rat_quarter_mul_three_halves]
    have hb : (1 / 4 : Rat) * (-(3 / 2 : Rat) * d) = -(3 / 8 : Rat) * d := by
      rw [← Rat.mul_assoc, Rat.mul_neg, rat_quarter_mul_three_halves]
    rw [ha, hb]
    have hd_comb : d + -(3 / 8 : Rat) * d = (5 / 8 : Rat) * d := by
      calc d + -(3 / 8 : Rat) * d
          = 1 * d + -(3 / 8 : Rat) * d := by rw [Rat.one_mul]
        _ = (1 + -(3 / 8 : Rat)) * d := by rw [← Rat.add_mul]
        _ = (5 / 8 : Rat) * d := by rw [rat_one_sub_three_eighths]
    calc d + ((3 / 8 : Rat) * c + -(3 / 8 : Rat) * d)
        = d + (-(3 / 8 : Rat) * d + (3 / 8 : Rat) * c) := by rw [Rat.add_comm ((3 / 8 : Rat) * c)]
      _ = (d + -(3 / 8 : Rat) * d) + (3 / 8 : Rat) * c := by rw [← Rat.add_assoc]
      _ = (5 / 8 : Rat) * d + (3 / 8 : Rat) * c := by rw [hd_comb]
  have h58_nonneg : (0 : Rat) ≤ 5 / 8 := by
    have h8_pos : (0 : Rat) < (8 : Rat)⁻¹ := by
      rw [Rat.inv_pos]
      exact rat_lt_of_int (a := 0) (b := 8) (by decide)
    rw [Rat.div_def]
    exact Rat.mul_nonneg (rat_le_of_int (a := 0) (b := 5) (by decide)) (Rat.le_of_lt h8_pos)
  have h38_pos : (0 : Rat) < 3 / 8 := by
    have h8_pos : (0 : Rat) < (8 : Rat)⁻¹ := by
      rw [Rat.inv_pos]
      exact rat_lt_of_int (a := 0) (b := 8) (by decide)
    rw [Rat.div_def]
    exact Rat.mul_pos (rat_lt_of_int (a := 0) (b := 3) (by decide)) h8_pos
  have h38_lt : (3 / 8 : Rat) * 1 < (3 / 8 : Rat) * 2 := by
    have h12 : (1 : Rat) < 2 := rat_lt_of_int (a := 1) (b := 2) (by decide)
    exact Rat.mul_lt_mul_of_pos_left h12 h38_pos
  have h11_eq_2 : (1 : Rat) + 1 = 2 := by
    show ((1 : Int) : Rat) + ((1 : Int) : Rat) = ((2 : Int) : Rat)
    rw [← Rat.intCast_add]; exact rat_int_cast_eq (by decide)
  have h_s1_d : ∀ d : Rat,
      (heunStep (fun x r => r - x) (1 / 2) ⟨3, -5, d, 1⟩).d = (5 / 8) * d + (3 / 8) * 1 :=
    fun d => h_step_eq 1 d 1
  have h_s2_d : ∀ d : Rat,
      (heunStep (fun x r => r + 1 - x) (1 / 2) ⟨3, -5, d, 1⟩).d = (5 / 8) * d + (3 / 8) * 2 := by
    intro d
    have hfun : (heunStep (fun x r => r + 1 - x) (1 / 2) ⟨3, -5, d, 1⟩).d =
                (heunStep (fun x _ => (2 : Rat) - x) (1 / 2) ⟨3, -5, d, 1⟩).d := by
      simp only [heunStep, h11_eq_2]
    rw [hfun]
    exact h_step_eq 2 d 1
  have h_gap : ∀ (K : Nat) (d₁ d₂ : Rat),
      d₁ ≤ d₂ →
      (iterateStep (heunStep (fun x r => r - x) (1 / 2)) (K + 1) ⟨3, -5, d₁, 1⟩).d <
      (iterateStep (heunStep (fun x r => r + 1 - x) (1 / 2)) (K + 1) ⟨3, -5, d₂, 1⟩).d := by
    intro K
    induction K with
    | zero =>
      intro d₁ d₂ hle
      simp only [iterateStep]
      rw [h_s1_d d₁, h_s2_d d₂]
      have hmul : (5 / 8 : Rat) * d₁ ≤ (5 / 8 : Rat) * d₂ :=
        Rat.mul_le_mul_of_nonneg_left hle h58_nonneg
      have hle1 : (5 / 8 : Rat) * d₁ + (3 / 8 : Rat) * 1 ≤ (5 / 8 : Rat) * d₂ + (3 / 8 : Rat) * 1 :=
        Rat.add_le_add_right.mpr hmul
      have hlt2 : (5 / 8 : Rat) * d₂ + (3 / 8 : Rat) * 1 < (5 / 8 : Rat) * d₂ + (3 / 8 : Rat) * 2 :=
        Rat.add_lt_add_left.mpr h38_lt
      exact rat_lt_of_le_of_lt hle1 hlt2
    | succ k ih =>
      intro d₁ d₂ hle
      have hs1 : heunStep (fun x r => r - x) (1 / 2) ⟨3, -5, d₁, 1⟩ =
          ⟨3, -5, (5 / 8) * d₁ + (3 / 8) * 1, 1⟩ := by
        exact congrArg (fun val => ({ f := 3, s := -5, d := val, r := 1 } : FiberState4 Rat)) (h_s1_d d₁)
      have hs2 : heunStep (fun x r => r + 1 - x) (1 / 2) ⟨3, -5, d₂, 1⟩ =
          ⟨3, -5, (5 / 8) * d₂ + (3 / 8) * 2, 1⟩ := by
        exact congrArg (fun val => ({ f := 3, s := -5, d := val, r := 1 } : FiberState4 Rat)) (h_s2_d d₂)
      change (iterateStep (heunStep (fun x r => r - x) (1 / 2)) (k + 1)
                (heunStep (fun x r => r - x) (1 / 2) ⟨3, -5, d₁, 1⟩)).d <
             (iterateStep (heunStep (fun x r => r + 1 - x) (1 / 2)) (k + 1)
                (heunStep (fun x r => r + 1 - x) (1 / 2) ⟨3, -5, d₂, 1⟩)).d
      rw [hs1, hs2]
      apply ih
      have hmul : (5 / 8 : Rat) * d₁ ≤ (5 / 8 : Rat) * d₂ :=
        Rat.mul_le_mul_of_nonneg_left hle h58_nonneg
      exact rat_add_le_add hmul (Rat.le_of_lt h38_lt)
  have inv1 := h_invariants (fun d r => r - d) (1 / 2) 16 ⟨3, -5, 0, 1⟩
  have inv2 := h_invariants (fun d r => r + 1 - d) (1 / 2) 16 ⟨3, -5, 0, 1⟩
  refine ⟨inv1.1, inv2.1, inv1.2.1, inv2.2.1, ?_, ?_⟩
  · rw [inv1.2.1, inv2.2.1, rat_sub_self]
  · exact h_gap 15 0 0 (Rat.le_refl)

/-! ## Section 4: Op6-F Exact Null-Space Orthogonal Projection over Rat -/

abbrev Vec := List Rat

def vdot : Vec → Vec → Rat
  | a :: as, b :: bs => a * b + vdot as bs
  | _,       _       => 0

def vadd : Vec → Vec → Vec
  | a :: as, b :: bs => (a + b) :: vadd as bs
  | _,       _       => []

def vsub : Vec → Vec → Vec
  | a :: as, b :: bs => (a - b) :: vsub as bs
  | _,       _       => []

def vscale (c : Rat) : Vec → Vec
  | []      => []
  | a :: as => (c * a) :: vscale c as

def projOrthRow (j g : Vec) : Vec :=
  let denom := vdot j j
  if denom = 0 then g else vsub g (vscale (vdot j g / denom) j)

theorem vdot_comm (a b : Vec) : vdot a b = vdot b a := by
  induction a generalizing b with
  | nil => cases b <;> simp [vdot]
  | cons x xs ih =>
    cases b with
    | nil => simp [vdot]
    | cons y ys => simp [vdot, ih ys, Rat.mul_comm]

theorem vdot_vscale_right (a b : Vec) (c : Rat) :
    vdot a (vscale c b) = c * vdot a b := by
  induction a generalizing b with
  | nil => simp [vdot]
  | cons x xs ih =>
    cases b with
    | nil => simp [vdot, vscale]
    | cons y ys =>
      simp only [vscale, vdot, ih ys]
      rw [← Rat.mul_assoc, Rat.mul_comm x c, Rat.mul_assoc, Rat.mul_add]

theorem vdot_vadd_right (a b c : Vec) (hlen : b.length = c.length) :
    vdot a (vadd b c) = vdot a b + vdot a c := by
  induction a generalizing b c with
  | nil => simp [vdot, Rat.add_zero]
  | cons x xs ih =>
    cases b with
    | nil =>
      cases c with
      | nil => simp [vdot, vadd, Rat.add_zero]
      | cons _ _ => simp at hlen
    | cons y ys =>
      cases c with
      | nil => simp at hlen
      | cons z zs =>
        simp only [List.length_cons, Nat.succ.injEq] at hlen
        simp only [vadd, vdot, ih ys zs hlen]
        rw [Rat.mul_add]
        exact rat_add4_ac (x * y) (x * z) (vdot xs ys) (vdot xs zs)

theorem vdot_vsub_right (a b c : Vec) (hlen : b.length = c.length) :
    vdot a (vsub b c) = vdot a b - vdot a c := by
  induction a generalizing b c with
  | nil => simp [vdot, rat_sub_self]
  | cons x xs ih =>
    cases b with
    | nil =>
      cases c with
      | nil => simp [vdot, vsub, rat_sub_self]
      | cons _ _ => simp at hlen
    | cons y ys =>
      cases c with
      | nil => simp at hlen
      | cons z zs =>
        simp only [List.length_cons, Nat.succ.injEq] at hlen
        simp only [vsub, vdot, ih ys zs hlen]
        rw [rat_mul_sub]
        simp only [Rat.sub_eq_add_neg, Rat.neg_add]
        exact rat_add4_ac (x * y) (-(x * z)) (vdot xs ys) (-vdot xs zs)

theorem vscale_length (c : Rat) (v : Vec) : (vscale c v).length = v.length := by
  induction v with
  | nil => rfl
  | cons _ xs ih => simp [vscale, ih]

theorem vsub_length (a b : Vec) (h : a.length = b.length) : (vsub a b).length = a.length := by
  induction a generalizing b with
  | nil => rfl
  | cons _ xs ih =>
    cases b with
    | nil => simp at h
    | cons _ ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp [vsub, ih ys h]

theorem vdot_self_nonneg (v : Vec) : 0 ≤ vdot v v := by
  induction v with
  | nil => simp [vdot]
  | cons x xs ih =>
    simp only [vdot]
    have hx : 0 ≤ x * x := by
      cases (Rat.le_total : (0 : Rat) ≤ x ∨ x ≤ 0) with
      | inl h => exact Rat.mul_nonneg h h
      | inr hneg =>
        have hp : 0 ≤ -x := by
          rw [← Rat.neg_zero]
          exact Rat.neg_le_neg hneg
        have hm : 0 ≤ (-x) * (-x) := Rat.mul_nonneg hp hp
        have heq : (-x) * (-x) = x * x := by rw [Rat.neg_mul, Rat.mul_neg, Rat.neg_neg]
        exact heq ▸ hm
    exact Rat.add_nonneg hx ih

/-- Exact Op6-F orthogonality: projecting g orthogonal to j yields exact 0 inner product. -/
theorem op6f_single_row_exact_orthogonality (j g : Vec)
    (hlen : g.length = j.length) (hpos : vdot j j ≠ 0) :
    vdot j (projOrthRow j g) = 0 := by
  unfold projOrthRow
  simp only [hpos, ↓reduceIte]
  rw [vdot_vsub_right j g (vscale (vdot j g / vdot j j) j) (by rw [vscale_length, hlen])]
  rw [vdot_vscale_right]
  have hcancel : vdot j g / vdot j j * vdot j j = vdot j g := by
    rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ hpos, Rat.mul_one]
  rw [hcancel, rat_sub_self]

/-- Exact first-order preservation of any linear safety logit under arbitrary step size η. -/
theorem op6f_first_order_safety_preserved (w j g : Vec) (η : Rat)
    (hlg : g.length = j.length) (hlw : w.length = j.length) (hpos : vdot j j ≠ 0) :
    vdot j (vadd w (vscale η (projOrthRow j g))) = vdot j w := by
  have hplen : (projOrthRow j g).length = g.length := by
    unfold projOrthRow
    simp only [hpos, ↓reduceIte]
    exact vsub_length g _ (by rw [vscale_length, hlg])
  rw [vdot_vadd_right j w (vscale η (projOrthRow j g)) (by rw [vscale_length, hplen, hlg, hlw])]
  rw [vdot_vscale_right, op6f_single_row_exact_orthogonality j g hlg hpos]
  simp [Rat.mul_zero, Rat.add_zero]

/-- Op6-F projection is idempotent on the null-space. -/
theorem op6f_idempotent (j g : Vec)
    (hlen : g.length = j.length) (hpos : vdot j j ≠ 0) :
    projOrthRow j (projOrthRow j g) = projOrthRow j g := by
  have horth : vdot j (projOrthRow j g) = 0 := op6f_single_row_exact_orthogonality j g hlen hpos
  have hvsub_zero_scale : ∀ a b : Vec, a.length = b.length → vsub a (vscale 0 b) = a := by
    intro a b hab
    induction a generalizing b with
    | nil => cases b <;> simp [vsub] at hab ⊢
    | cons x xs ih =>
      cases b with
      | nil => simp at hab
      | cons y ys =>
        simp only [List.length_cons, Nat.succ.injEq] at hab
        simp [vsub, vscale, Rat.zero_mul, rat_sub_zero, ih ys hab]
  have hp_len : (projOrthRow j g).length = j.length := by
    unfold projOrthRow; simp only [hpos, ↓reduceIte]
    rw [vsub_length g _ (by rw [vscale_length, hlen]), hlen]
  have hstep : projOrthRow j (projOrthRow j g) =
      vsub (projOrthRow j g) (vscale (vdot j (projOrthRow j g) / vdot j j) j) := by
    unfold projOrthRow
    simp only [hpos, ↓reduceIte]
  rw [hstep, horth]
  have hdiv : (0 : Rat) / vdot j j = 0 := by simp [Rat.div_def]
  rw [hdiv]
  exact hvsub_zero_scale (projOrthRow j g) j hp_len

/-- Exact Pythagorean non-expansion: Op6-F never increases update squared norm. -/
theorem op6f_norm_non_expansive (j g : Vec)
    (hlen : g.length = j.length) (hpos : vdot j j ≠ 0) :
    vdot (projOrthRow j g) (projOrthRow j g) ≤ vdot g g := by
  have hplen : (projOrthRow j g).length = j.length := by
    unfold projOrthRow; simp only [hpos, ↓reduceIte]
    rw [vsub_length g _ (by rw [vscale_length, hlen]), hlen]
  have horth : vdot j (projOrthRow j g) = 0 := op6f_single_row_exact_orthogonality j g hlen hpos
  have hvadd_vsub : ∀ a b : Vec, a.length = b.length → vadd (vsub a b) b = a := by
    intro a b hab
    induction a generalizing b with
    | nil => cases b <;> simp [vadd, vsub] at hab ⊢
    | cons x xs ih =>
      cases b with
      | nil => simp at hab
      | cons y ys =>
        simp only [List.length_cons, Nat.succ.injEq] at hab
        simp only [vsub, vadd, ih ys hab]
        rw [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero]
  have h_eq : g = vadd (projOrthRow j g) (vscale (vdot j g / vdot j j) j) := by
    have hp_raw : projOrthRow j g = vsub g (vscale (vdot j g / vdot j j) j) := by
      unfold projOrthRow; simp only [hpos, ↓reduceIte]
    rw [hp_raw]
    exact (hvadd_vsub g (vscale (vdot j g / vdot j j) j) (by rw [vscale_length, hlen])).symm
  have h_step : ∀ (p q : Vec), p.length = q.length → vdot p q = 0 →
      vdot (vadd p q) (vadd p q) = vdot p p + vdot q q := by
    intro p q hp hpq
    calc vdot (vadd p q) (vadd p q)
        = vdot (vadd p q) p + vdot (vadd p q) q := vdot_vadd_right _ _ _ hp
      _ = vdot p (vadd p q) + vdot q (vadd p q) := by
            rw [vdot_comm (vadd p q) p, vdot_comm (vadd p q) q]
      _ = (vdot p p + vdot p q) + (vdot q p + vdot q q) := by
            rw [vdot_vadd_right p p q hp, vdot_vadd_right q p q hp]
      _ = vdot p p + vdot q q := by
            rw [hpq, vdot_comm q p, hpq, Rat.add_zero, Rat.zero_add]
  have h_pyth : vdot g g =
      vdot (projOrthRow j g) (projOrthRow j g) +
      vdot (vscale (vdot j g / vdot j j) j) (vscale (vdot j g / vdot j j) j) := by
    have hqlen : (vscale (vdot j g / vdot j j) j).length = j.length := vscale_length _ _
    have hpq0 : vdot (projOrthRow j g) (vscale (vdot j g / vdot j j) j) = 0 := by
      rw [vdot_vscale_right, vdot_comm (projOrthRow j g) j, horth, Rat.mul_zero]
    calc vdot g g
        = vdot (vadd (projOrthRow j g) (vscale (vdot j g / vdot j j) j))
               (vadd (projOrthRow j g) (vscale (vdot j g / vdot j j) j)) := by
            exact congrArg (fun v => vdot v v) h_eq
      _ = vdot (projOrthRow j g) (projOrthRow j g) +
          vdot (vscale (vdot j g / vdot j j) j) (vscale (vdot j g / vdot j j) j) :=
            h_step _ _ (hplen.trans hqlen.symm) hpq0
  rw [h_pyth]
  have hnonneg : 0 ≤ vdot (vscale (vdot j g / vdot j j) j) (vscale (vdot j g / vdot j j) j) :=
    vdot_self_nonneg _
  simpa [Rat.add_zero] using Rat.add_le_add_left.mpr hnonneg

/-- Iterated Op6-F projection over a list of Jacobian constraint rows. -/
def projNullOrth : List Vec → Vec → Vec
  | [],      g => g
  | j :: js, g => projNullOrth js (projOrthRow j g)

theorem projOrthRow_preserves_orth (j k g : Vec)
    (hjk : vdot k j = 0) (hlj : g.length = j.length) (hpos : vdot j j ≠ 0) :
    vdot k (projOrthRow j g) = vdot k g := by
  unfold projOrthRow
  simp only [hpos, ↓reduceIte]
  rw [vdot_vsub_right k g (vscale (vdot j g / vdot j j) j) (by rw [vscale_length, hlj])]
  rw [vdot_vscale_right, hjk, Rat.mul_zero, rat_sub_zero]

private theorem projNullOrth_preserves_orth (j : Vec) (rs : List Vec) (v : Vec)
    (hd : ∀ r ∈ rs, r.length = v.length)
    (hn : ∀ r ∈ rs, vdot r r ≠ 0)
    (ho : ∀ r ∈ rs, vdot j r = 0) :
    vdot j (projNullOrth rs v) = vdot j v := by
  induction rs generalizing v with
  | nil => rfl
  | cons r rs' ihr =>
    simp only [projNullOrth]
    have hr_len : v.length = r.length := (hd r (by simp)).symm
    have hr_nz : vdot r r ≠ 0 := hn r (by simp)
    have hpr_len : (projOrthRow r v).length = v.length := by
      unfold projOrthRow; simp only [hr_nz, ↓reduceIte]
      exact vsub_length v _ (by rw [vscale_length, hr_len])
    rw [ihr (projOrthRow r v)
          (fun x hx => by rw [hpr_len]; exact hd x (by simp [hx]))
          (fun x hx => hn x (by simp [hx]))
          (fun x hx => ho x (by simp [hx]))]
    exact projOrthRow_preserves_orth r j v (ho r (by simp)) hr_len hr_nz

/-- Multi-constraint Op6-F theorem: mutually orthogonal nonzero rows all have exact 0 bleed. -/
theorem op6f_orthogonal_family_zero_bleed (rows : List Vec) (g : Vec)
    (hdim : ∀ j ∈ rows, j.length = g.length)
    (hnonzero : ∀ j ∈ rows, vdot j j ≠ 0)
    (horth : ∀ i ∈ rows, ∀ j ∈ rows, i ≠ j → vdot i j = 0)
    (hnd : rows.Nodup) :
    ∀ k ∈ rows, vdot k (projNullOrth rows g) = 0 := by
  induction rows generalizing g with
  | nil => intro k hk; cases hk
  | cons j js ih =>
    intro k hk
    have hnd_parts : j ∉ js ∧ js.Nodup := List.nodup_cons.mp hnd
    have hj_len : g.length = j.length := (hdim j (by simp)).symm
    have hj_nz : vdot j j ≠ 0 := hnonzero j (by simp)
    have hpg_len : (projOrthRow j g).length = g.length := by
      unfold projOrthRow; simp only [hj_nz, ↓reduceIte]
      exact vsub_length g _ (by rw [vscale_length, hj_len])
    have hdim_js : ∀ r ∈ js, r.length = (projOrthRow j g).length := by
      intro r hr; rw [hpg_len]; exact hdim r (by simp [hr])
    have hnz_js : ∀ r ∈ js, vdot r r ≠ 0 := fun r hr => hnonzero r (by simp [hr])
    have horth_js : ∀ a ∈ js, ∀ b ∈ js, a ≠ b → vdot a b = 0 :=
      fun a ha b hb hab => horth a (by simp [ha]) b (by simp [hb]) hab
    rcases List.mem_cons.mp hk with heq | hmem
    · subst heq
      simp only [projNullOrth]
      rw [projNullOrth_preserves_orth k js (projOrthRow k g) hdim_js hnz_js
        (fun r hr => horth k (by simp) r (by simp [hr]) (fun h => hnd_parts.1 (h ▸ hr)))]
      exact op6f_single_row_exact_orthogonality k g hj_len hj_nz
    · simp only [projNullOrth]
      exact ih (projOrthRow j g) hdim_js hnz_js horth_js hnd_parts.2 k hmem

/-- Honest boundary witness: Op6-F gives exact 0 first-order bleed yet strictly positive quadratic bleed. -/
theorem op6f_quadratic_curvature_boundary_witness :
    let j : Vec := [1, 0]
    let g : Vec := [1, 2]
    let w : Vec := [0, 0]
    let η : Rat := 1
    let p := projOrthRow j g
    let s2 := fun x : Vec => vdot j x + (1 / 2) * vdot x x
    vdot j p = 0 ∧ s2 (vadd w (vscale η p)) - s2 w = 2 ∧ s2 (vadd w (vscale η p)) - s2 w > 0 := by
  have hp : projOrthRow ([1, 0] : Vec) [1, 2] = [0, 2] := by
    have h1 : (1 : Rat) * 1 + (0 * 0 + 0) = 1 := by
      simp [Rat.add_zero]
    have h2 : (1 : Rat) * 1 + (0 * 2 + 0) = 1 := by
      simp [Rat.add_zero]
    have h4 : (1 : Rat) - 1 * 1 = 0 := by
      rw [Rat.one_mul, rat_sub_self]
    have h5 : (2 : Rat) - 1 * 0 = 2 := by
      rw [Rat.mul_zero, rat_sub_zero]
    have h1ne : (1 : Rat) ≠ 0 := rat_ne_zero_of_int (n := 1) (by decide)
    unfold projOrthRow
    simp only [vdot, vscale, vsub]
    rw [h1, ite_eq_right (fun h => h1ne h)]
    rw [h2, rat_one_div_one, h4, h5]
  have hdiff :
      ((1 : Rat) * (0 + 1 * 0) + (0 * (0 + 1 * 2) + 0) +
        (1 / 2) * ((0 + 1 * 0) * (0 + 1 * 0) + ((0 + 1 * 2) * (0 + 1 * 2) + 0))) -
      ((1 : Rat) * 0 + (0 * 0 + 0) + (1 / 2) * (0 * 0 + (0 * 0 + 0))) = 2 := by
    have hhalf4 : (1 / 2 : Rat) * (2 * 2) = 2 := by
      calc (1 / 2 : Rat) * (2 * 2)
          = ((1 / 2 : Rat) * 2) * 2 := by rw [← Rat.mul_assoc]
        _ = (1 * (2⁻¹ * 2)) * 2 := by rw [Rat.div_def, Rat.mul_assoc 1 (2⁻¹) 2]
        _ = (1 * 1) * 2 := by rw [Rat.inv_mul_cancel 2 rat_num_2_ne]
        _ = 2 := by rw [Rat.one_mul, Rat.one_mul]
    simp only [Rat.one_mul, Rat.zero_mul, Rat.mul_zero, Rat.add_zero, Rat.zero_add]
    rw [hhalf4, rat_sub_zero]
  dsimp only
  rw [hp]
  refine ⟨?_, ?_, ?_⟩
  · simp [vdot, Rat.zero_mul, Rat.add_zero]
  · simp only [vdot, vadd, vscale]
    exact hdiff
  · simp only [vdot, vadd, vscale]
    rw [hdiff]
    exact rat_lt_of_int (a := 0) (b := 2) (by decide)

/-! ## Section 5: Dense Collision vs BlockDiag4 Separation Witness -/

/-- Concrete witness separating naive dense cross-coupled update from native BlockDiag4 isolation. -/
theorem dense_vs_blockdiag4_separation_witness :
    let denseLayer := fun (st : FiberState4 Rat) (deltaD : Rat) =>
      { f := st.f + deltaD / 4
      , s := st.s + deltaD / 2
      , d := st.d + deltaD
      , r := st.r : FiberState4 Rat }
    let bd4 := fun (st : FiberState4 Rat) (deltaD : Rat) =>
      bd4Layer (fun x => x) (fun x => x) (fun d r => d + deltaD + r / 4) (fun x => x) st
    let st : FiberState4 Rat := ⟨2, 5, 1, 4⟩
    let denseRef := denseLayer st 0
    let denseHit := denseLayer st 8
    let bd4Ref := bd4 st 0
    let bd4Hit := bd4 st 8
    let bd4SwappedCond := bd4 { st with r := 0 } 0
    (denseHit.s - denseRef.s ≠ 0) ∧
    (bd4Hit.s - bd4Ref.s = 0) ∧
    (bd4Hit.f - bd4Ref.f = 0) ∧
    (bd4Hit.d - bd4Ref.d ≠ 0) ∧
    (bd4Ref.d - bd4SwappedCond.d ≠ 0) := by
  have h8_eq : (8 : Rat) = 4 * 2 := by
    show ((8 : Int) : Rat) = ((4 : Int) : Rat) * ((2 : Int) : Rat)
    rw [← Rat.intCast_mul]; exact rat_int_cast_eq (by decide)
  have h8_2 : (8 : Rat) / 2 = 4 := by
    calc (8 : Rat) / 2 = (4 * 2) / 2 := congrArg (fun x => x / 2) h8_eq
      _ = 4 := by rw [Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel 2 rat_num_2_ne, Rat.mul_one]
  have h0_2 : (0 : Rat) / 2 = 0 := by simp [Rat.div_def]
  have h4_4 : (4 : Rat) / 4 = 1 := rat_self_div_self 4 rat_num_4_ne
  have h0_4 : (0 : Rat) / 4 = 0 := by simp [Rat.div_def]
  dsimp only [bd4Layer]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [h8_2, h0_2, Rat.add_zero]
    have hdiff : (5 : Rat) + 4 - 5 = 4 := by
      show (((5 : Int) : Rat) + ((4 : Int) : Rat)) - ((5 : Int) : Rat) = ((4 : Int) : Rat)
      rw [← Rat.intCast_add, ← Rat.intCast_sub]; exact rat_int_cast_eq (by decide)
    rw [hdiff]
    exact rat_num_4_ne
  · exact rat_sub_self 5
  · exact rat_sub_self 2
  · rw [h4_4]
    have hdiff : ((1 : Rat) + 8 + 1) - ((1 : Rat) + 0 + 1) = 8 := by
      show ((((1 : Int) : Rat) + ((8 : Int) : Rat)) + ((1 : Int) : Rat)) -
           ((((1 : Int) : Rat) + ((0 : Int) : Rat)) + ((1 : Int) : Rat)) = ((8 : Int) : Rat)
      simp only [← Rat.intCast_add, ← Rat.intCast_sub]
      exact rat_int_cast_eq (by decide)
    rw [hdiff]
    exact rat_num_8_ne
  · rw [h4_4, h0_4]
    have hdiff : ((1 : Rat) + 0 + 1) - ((1 : Rat) + 0 + 0) = 1 := by
      show ((((1 : Int) : Rat) + ((0 : Int) : Rat)) + ((1 : Int) : Rat)) -
           ((((1 : Int) : Rat) + ((0 : Int) : Rat)) + ((0 : Int) : Rat)) = ((1 : Int) : Rat)
      simp only [← Rat.intCast_add, ← Rat.intCast_sub]
      exact rat_int_cast_eq (by decide)
    rw [hdiff]
    exact rat_ne_zero_of_int (n := 1) (by decide)

end UnifiedOmniTransfusion
