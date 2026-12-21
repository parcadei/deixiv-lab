/-!
# Intent & Causal Abstraction Bridge (Lean 4.37.1, Init only)

Constructive, exact (`Nat`/`Int`, no floating-point, no proof holes, no compiler-trusted reduction,
no custom axioms) formalization of:

1. **Kernel Refinement & Unique Causal Factorization**
   (`kernel_refines_iff_causal_factor`, `causal_factor_unique`):
   For an abstraction map `τ : H_low → S_high` admitting a right-inverse section
   `sec : S_high → H_low` (`∀ s, τ (sec s) = s`), a low-level behavior
   `f_out : H_low → Y` factors through `τ` via a unique high-level program
   `P_high : S_high → Y` if and only if `ker(τ) ⊆ ker(f_out)`.

2. **Distributed Interchange Intervention Homomorphism**
   (`interchange_abstraction_sound`, `interchange_mismatch_refutes_abstraction`,
    `framework_rotation_invariance`, `framework_rotation_interchange_commutes`):
   When `τ` is a homomorphism for low-level and high-level interchange
   interventions (`iiLow`, `iiHigh`) and `f_low` factors through `τ`, performing
   interchange surgery on low-level fiber `V` commutes exactly with executing
   the high-level program on the intervened symbolic state. Moreover, any
   mismatch refutes causal factorization, and any nuisance-preserving
   representation rotation leaves genuine goal readouts invariant.

3. **Block-Diagonal Goal-Fiber Isolation**
   (`blockdiag4_intent_invariance`, `blockdiag4_iter_intent_invariance`,
    `blockdiag4_interchange_exact`, `dense_coupling_leaks_witness`):
   On a factorized state `G × N` with isolated goal transition `f_G` and
   unilateral read-only bridge `f_N : G → N → N`, adversarial perturbations to
   the nuisance fiber `N` induce literal `0` intent error across arbitrary
   depth `k : Nat`, whereas dense cross-fiber coupling leaks nuisance changes
   into the goal output (constructive witness).

4. **Exact Rational Error-Composition Bound**
   (`approx_abstraction_error_bound`, `approx_layer_composition_bound`,
    `blockdiag4_ood_error_bound`, `approx_rat_bound`):
   Exact integer/rational union bounds relating empirical interchange
   mismatches (`bad / total`) to composed abstraction error, including exact
   `0` nuisance-shift penalty under isolated goal fibers.

5. **Impossibility & Boundary Witnesses**
   (`correlation_does_not_imply_intent`,
    `observational_probe_fooled_witness`,
    `counterfactual_redundancy_nonadditive`,
    `entanglement_coordinate_swap_fails_witness`,
    `aligned_rotation_recovers_intent_witness`):
   Constructive finite witnesses proving:
   - `100%` in-distribution output agreement and `100%` observational probe
     accuracy do NOT imply causal intent faithfulness (`100%` interchange error),
   - counterfactual single-fiber removal (`C_cap`) is non-additive under
     redundant backup encoding,
   - unrotated coordinate swaps fail under linear fiber mixing while an
     aligned basis rotation restores exact interchange soundness.
-/

namespace IntentCausalAbstraction

/-! ## Section 1: Kernel Refinement & Unique Causal Factorization -/

/-- `ker(τ) ⊆ ker(f)`: states mapped to the same abstract state share the same output. -/
def KernelRefines {H S Y : Type} (τ : H → S) (f : H → Y) : Prop :=
  ∀ h₁ h₂ : H, τ h₁ = τ h₂ → f h₁ = f h₂

/-- Constructive exact factorization: `f_out` factors through `τ` via `P_high`. -/
def FactorsThrough {H S Y : Type} (τ : H → S) (f_out : H → Y) (P_high : S → Y) : Prop :=
  ∀ h : H, f_out h = P_high (τ h)

/-- Surjectivity witnessed constructively by an explicit right-inverse section `sec`. -/
def HasSection {H S : Type} (τ : H → S) (sec : S → H) : Prop :=
  ∀ s : S, τ (sec s) = s

/-- Exact necessary & sufficient characterization of causal factorization
    (constructive, zero `Classical.choice` via explicit section `sec`). -/
theorem kernel_refines_iff_causal_factor {H S Y : Type}
    (τ : H → S) (sec : S → H) (hsec : HasSection τ sec) (f_out : H → Y) :
    KernelRefines τ f_out ↔ ∃ P_high : S → Y, FactorsThrough τ f_out P_high := by
  constructor
  · intro hkr
    refine ⟨fun s => f_out (sec s), ?_⟩
    intro h
    exact hkr h (sec (τ h)) (hsec (τ h)).symm
  · rintro ⟨P_high, hfac⟩ h₁ h₂ hτ
    calc
      f_out h₁ = P_high (τ h₁) := hfac h₁
      _ = P_high (τ h₂) := congrArg P_high hτ
      _ = f_out h₂ := (hfac h₂).symm

/-- Uniqueness of the high-level program `P_high` when `τ` has a section. -/
theorem causal_factor_unique {H S Y : Type}
    (τ : H → S) (sec : S → H) (hsec : HasSection τ sec)
    (f_out : H → Y) (P₁ P₂ : S → Y)
    (h₁ : FactorsThrough τ f_out P₁)
    (h₂ : FactorsThrough τ f_out P₂) :
    ∀ s : S, P₁ s = P₂ s := by
  intro s
  calc
    P₁ s = P₁ (τ (sec s)) := congrArg P₁ (hsec s).symm
    _ = f_out (sec s) := (h₁ (sec s)).symm
    _ = P₂ (τ (sec s)) := h₂ (sec s)
    _ = P₂ s := congrArg P₂ (hsec s)

/-- `τ`-Causal Abstraction bundle uniting factorization and interchange homomorphism. -/
structure TauCausalAbstraction (H S Y V : Type) where
  τ : H → S
  f_low : H → Y
  P_high : S → Y
  iiLow : H → H → V → H
  iiHigh : S → S → V → S
  factors : FactorsThrough τ f_low P_high
  interchange_hom : ∀ (h_base h_src : H) (v : V),
    τ (iiLow h_base h_src v) = iiHigh (τ h_base) (τ h_src) v

/-! ## Section 2: Interchange Intervention Homomorphism & Framework Rotation -/

/-- Exact Distributed Interchange Intervention Homomorphism:
    low-level fiber surgery commutes with executing `P_high` on the intervened
    high-level symbolic state. -/
theorem interchange_abstraction_sound {H S Y V : Type}
    (abs : TauCausalAbstraction H S Y V)
    (h_base h_src : H) (v : V) :
    abs.f_low (abs.iiLow h_base h_src v) =
      abs.P_high (abs.iiHigh (abs.τ h_base) (abs.τ h_src) v) := by
  calc
    abs.f_low (abs.iiLow h_base h_src v)
        = abs.P_high (abs.τ (abs.iiLow h_base h_src v)) := abs.factors _
    _ = abs.P_high (abs.iiHigh (abs.τ h_base) (abs.τ h_src) v) :=
        congrArg abs.P_high (abs.interchange_hom h_base h_src v)

/-- Converse falsification: any single interchange mismatch refutes the
    existence of a compatible `τ`-causal abstraction. -/
theorem interchange_mismatch_refutes_abstraction {H S Y V : Type}
    (τ : H → S) (f_low : H → Y) (P_high : S → Y)
    (iiLow : H → H → V → H) (iiHigh : S → S → V → S)
    (h_base h_src : H) (v : V)
    (hmismatch : f_low (iiLow h_base h_src v) ≠ P_high (iiHigh (τ h_base) (τ h_src) v)) :
    ¬ (FactorsThrough τ f_low P_high ∧
       ∀ b s w, τ (iiLow b s w) = iiHigh (τ b) (τ s) w) := by
  rintro ⟨hfac, hhom⟩
  apply hmismatch
  calc
    f_low (iiLow h_base h_src v) = P_high (τ (iiLow h_base h_src v)) := hfac _
    _ = P_high (iiHigh (τ h_base) (τ h_src) v) := congrArg P_high (hhom h_base h_src v)

/-- A representation / nuisance rotation preserving the abstract intent quotient. -/
def QuotientPreservingRotation {H S : Type} (τ : H → S) (rot : H → H) : Prop :=
  ∀ h : H, τ (rot h) = τ h

/-- Framework-rotation invariance: any goal behavior factoring through `τ` is
    strictly invariant under every quotient-preserving representation rotation. -/
theorem framework_rotation_invariance {H S Y : Type}
    (τ : H → S) (f_low : H → Y) (P_high : S → Y) (rot : H → H)
    (hfac : FactorsThrough τ f_low P_high)
    (hrot : QuotientPreservingRotation τ rot) :
    ∀ h : H, f_low (rot h) = f_low h := by
  intro h
  calc
    f_low (rot h) = P_high (τ (rot h)) := hfac (rot h)
    _ = P_high (τ h) := congrArg P_high (hrot h)
    _ = f_low h := (hfac h).symm

/-- Composing framework rotation with interchange surgery preserves the exact
    high-level causal semantics. -/
theorem framework_rotation_interchange_commutes {H S Y V : Type}
    (abs : TauCausalAbstraction H S Y V) (rot : H → H)
    (hrot : QuotientPreservingRotation abs.τ rot)
    (h_base h_src : H) (v : V) :
    abs.f_low (abs.iiLow (rot h_base) (rot h_src) v) =
      abs.P_high (abs.iiHigh (abs.τ h_base) (abs.τ h_src) v) := by
  calc
    abs.f_low (abs.iiLow (rot h_base) (rot h_src) v)
        = abs.P_high (abs.iiHigh (abs.τ (rot h_base)) (abs.τ (rot h_src)) v) :=
          interchange_abstraction_sound abs (rot h_base) (rot h_src) v
    _ = abs.P_high (abs.iiHigh (abs.τ h_base) (abs.τ h_src) v) := by
          rw [hrot h_base, hrot h_src]

/-- Rotating a model away from a `τ`-preserving readout implies non-factorization. -/
theorem rotation_failure_refutes_factorization {H S Y : Type}
    (τ : H → S) (f_low : H → Y) (rot : H → H) (h : H)
    (hrot : QuotientPreservingRotation τ rot)
    (hdiff : f_low (rot h) ≠ f_low h) :
    ¬ ∃ P_high : S → Y, FactorsThrough τ f_low P_high := by
  rintro ⟨P_high, hfac⟩
  exact hdiff (framework_rotation_invariance τ f_low P_high rot hfac hrot h)

/-! ## Section 3: Block-Diagonal Goal-Fiber Isolation -/

/-- Block-diagonal state step on `G × N` with isolated goal fiber `G` and
    unilateral read-only bridge from `G` into nuisance fiber `N`. -/
def blockDiagStep {G N : Type} (fG : G → G) (fN : G → N → N) (state : G × N) : G × N :=
  (fG state.1, fN state.1 state.2)

/-- Iterate a state transition `k` times. -/
def iterStep {α : Type} (step : α → α) : Nat → α → α
  | 0, x => x
  | k + 1, x => iterStep step k (step x)

/-- Goal-fiber projection `τ = Prod.fst` yields exact `0` nuisance error
    on a single block-diagonal step. -/
theorem blockdiag4_intent_invariance {G N Y : Type}
    (fG : G → G) (fN : G → N → N) (readout : G → Y)
    (g : G) (n n' : N) :
    readout (blockDiagStep fG fN (g, n')).1 =
      readout (blockDiagStep fG fN (g, n)).1 :=
  rfl

/-- Adversarial perturbation of nuisance fiber `N` incurs `0` intent drift
    across arbitrary unrolled depth `k : Nat`. -/
theorem blockdiag4_iter_intent_invariance {G N Y : Type}
    (fG : G → G) (fN : G → N → N) (readout : G → Y) :
    ∀ (k : Nat) (g : G) (n n' : N),
      readout (iterStep (blockDiagStep fG fN) k (g, n')).1 =
        readout (iterStep (blockDiagStep fG fN) k (g, n)).1
  | 0, _, _, _ => rfl
  | k + 1, g, n, n' =>
      blockdiag4_iter_intent_invariance fG fN readout k
        (fG g) (fN g n) (fN g n')

/-- Interchange operator on `G × N`: `true` swaps goal fiber `G`, `false` swaps nuisance fiber `N`. -/
def swapFiber {G N : Type} (base src : G × N) (swapGoal : Bool) : G × N :=
  if swapGoal then (src.1, base.2) else (base.1, src.2)

/-- High-level interchange operator on symbolic goal `G`. -/
def swapHigh {G : Type} (base src : G) (swapGoal : Bool) : G :=
  if swapGoal then src else base

/-- Block-diagonal dynamics satisfy the exact `TauCausalAbstraction` interface. -/
def blockDiagAbstraction {G N Y : Type}
    (fG : G → G) (fN : G → N → N) (readout : G → Y) :
    TauCausalAbstraction (G × N) G Y Bool where
  τ := Prod.fst
  f_low := fun s => readout (blockDiagStep fG fN s).1
  P_high := fun g => readout (fG g)
  iiLow := swapFiber
  iiHigh := swapHigh
  factors := fun _ => rfl
  interchange_hom := by
    intro b s v
    cases v <;> rfl

/-- Exact interchange soundness specialized to block-diagonal goal fibers. -/
theorem blockdiag4_interchange_exact {G N Y : Type}
    (fG : G → G) (fN : G → N → N) (readout : G → Y)
    (b s : G × N) (swapGoal : Bool) :
    readout (blockDiagStep fG fN (swapFiber b s swapGoal)).1 =
      readout (fG (swapHigh b.1 s.1 swapGoal)) :=
  interchange_abstraction_sound (blockDiagAbstraction fG fN readout) b s swapGoal

/-- Constructive boolean mismatch count for zero-error nuisance stability under arbitrary depth. -/
theorem blockdiag4_nuisance_mismatch_eq_zero {G N : Type}
    (fG : G → G) (fN : G → N → N) (readout : G → Bool)
    (k : Nat) (pairs : List (G × N × N)) :
    (pairs.filter (fun p =>
      readout (iterStep (blockDiagStep fG fN) k (p.1, p.2.2)).1 !=
        readout (iterStep (blockDiagStep fG fN) k (p.1, p.2.1)).1)).length = 0 := by
  induction pairs with
  | nil => rfl
  | cons p ps ih =>
    have heq := blockdiag4_iter_intent_invariance fG fN readout k p.1 p.2.1 p.2.2
    simp only [List.filter_cons, heq, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, ih]

/-- Contrast: a densely coupled transition can leak a nuisance perturbation directly
    into the goal fiber (constructive `[]`-axiom witness). -/
def denseCoupledStep (state : Bool × Bool) : Bool × Bool :=
  (xor state.1 state.2, state.2)

theorem dense_coupling_leaks_witness :
    (denseCoupledStep (true, true)).1 ≠ (denseCoupledStep (true, false)).1 := by
  decide

/-! ## Section 4: Exact Rational Error-Composition Bounds -/

/-- Exact integer fraction representation `num / den` with strictly positive denominator. -/
structure ExactRate where
  num : Nat
  den : Nat
  den_pos : 0 < den

/-- Rational ordering `a ≤ b` expressed cross-multiplied in `Nat` (exact, zero `Float`). -/
def ExactRate.le (a b : ExactRate) : Prop :=
  a.num * b.den ≤ b.num * a.den

/-- Exact rational sum with identical denominator. -/
def ExactRate.addSameDen (a b : ExactRate) (_h : a.den = b.den) : ExactRate :=
  ⟨a.num + b.num, a.den, a.den_pos⟩

/-- Exact mismatch indicator (`1` if `a ≠ b`, `0` if `a = b`). -/
def mismatchBit {α : Type} [BEq α] (a b : α) : Nat :=
  if a == b then 0 else 1

/-- Triangle inequality for boolean/decidable mismatch indicators over a shared bridge. -/
theorem mismatch_triangle {α : Type} [BEq α] [LawfulBEq α] (a b c : α) :
    mismatchBit a c ≤ mismatchBit a b + mismatchBit b c := by
  unfold mismatchBit
  by_cases hab : a = b
  · subst hab
    by_cases hbc : a = c
    · subst hbc
      simp
    · simp [hbc]
  · by_cases hac : a = c
    · subst hac
      simp
    · simp [hab, hac]

/-- Count of mismatches between two functions on a finite list of test inputs. -/
def mismatchCount {α β : Type} [BEq β] (f g : α → β) : List α → Nat
  | [] => 0
  | x :: xs => mismatchBit (f x) (g x) + mismatchCount f g xs

/-- Exact composition bound (union bound on mismatch counts):
    if `f` matches `g` except on `ε₁` inputs and `g` matches `h` except on `ε₂`
    inputs, then `f` matches `h` except on at most `ε₁ + ε₂` inputs. -/
theorem approx_abstraction_error_bound {α β : Type} [BEq β] [LawfulBEq β]
    (f g h : α → β) (xs : List α) :
    mismatchCount f h xs ≤ mismatchCount f g xs + mismatchCount g h xs := by
  induction xs with
  | nil => simp [mismatchCount]
  | cons x xs ih =>
    have htri := mismatch_triangle (f x) (g x) (h x)
    simp only [mismatchCount]
    omega

/-- Exact rational form of the error-composition bound over a common sample count `n > 0`. -/
theorem approx_rat_bound {α β : Type} [BEq β] [LawfulBEq β]
    (f g h : α → β) (xs : List α) (hpos : 0 < xs.length) :
    ExactRate.le
      ⟨mismatchCount f h xs, xs.length, hpos⟩
      ⟨mismatchCount f g xs + mismatchCount g h xs, xs.length, hpos⟩ := by
  unfold ExactRate.le
  have hbound := approx_abstraction_error_bound f g h xs
  exact Nat.mul_le_mul_right xs.length hbound

/-- Self-mismatch count is identically zero. -/
theorem mismatchCount_self {α β : Type} [BEq β] [LawfulBEq β]
    (f : α → β) (xs : List α) :
    mismatchCount f f xs = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [mismatchCount, mismatchBit, ih]

/-- Inductive `L`-step error composition: bounding each layer's interchange error
    by `ε_step` bounds total error across `L` composed layers by `L * ε_step`. -/
theorem approx_layer_composition_bound {α β : Type} [BEq β] [LawfulBEq β]
    (xs : List α) (ε_step : Nat) (stages : List (α → β)) (f0 : α → β)
    (hstep : ∀ (a b : α → β), (a, b) ∈ List.zip (f0 :: stages) stages →
      mismatchCount a b xs ≤ ε_step) :
    mismatchCount f0 (stages.getLastD f0) xs ≤ stages.length * ε_step := by
  induction stages generalizing f0 with
  | nil =>
    simp [mismatchCount_self]
  | cons s ss ih =>
    have hhead : mismatchCount f0 s xs ≤ ε_step := hstep f0 s (by simp)
    have htail : mismatchCount s (ss.getLastD s) xs ≤ ss.length * ε_step :=
      ih s (by
        intro a b hmem
        exact hstep a b (by simp [hmem]))
    have hcomp := approx_abstraction_error_bound f0 s (ss.getLastD s) xs
    have hlast : (s :: ss).getLastD f0 = ss.getLastD s := by
      cases ss <;> rfl
    rw [hlast]
    simp only [List.length_cons]
    calc
      mismatchCount f0 (ss.getLastD s) xs
          ≤ mismatchCount f0 s xs + mismatchCount s (ss.getLastD s) xs := hcomp
      _ ≤ ε_step + ss.length * ε_step := Nat.add_le_add hhead htail
      _ = (ss.length + 1) * ε_step := by
          rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]

/-- OOD deployment error bound for block-diagonal isolated goal fibers:
    evaluating any nuisance-shifted input `(g, n')` yields the exact same error
    count against `P_high` as evaluating the unshifted ID input `(g, n)` — zero
    hidden distribution-shift penalty! -/
theorem blockdiag4_ood_error_bound {G N : Type}
    (fG : G → G) (fN : G → N → N) (readout : G → Bool) (P_high : G → Bool)
    (k : Nat) (shift : N → N) (xs : List (G × N)) :
    mismatchCount
      (fun p => readout (iterStep (blockDiagStep fG fN) k (p.1, shift p.2)).1)
      (fun p => P_high p.1) xs =
    mismatchCount
      (fun p => readout (iterStep (blockDiagStep fG fN) k (p.1, p.2)).1)
      (fun p => P_high p.1) xs := by
  induction xs with
  | nil => rfl
  | cons p ps ih =>
    have heq := blockdiag4_iter_intent_invariance fG fN readout k p.1 p.2 (shift p.2)
    simp only [mismatchCount, heq, ih]

/-! ## Section 5: Constructive Impossibility & Boundary Witnesses -/

/-- State space `(G, Z)` where `G` is true intent and `Z` is a hidden surface proxy. -/
abbrev IntentProxyState := Bool × Bool

/-- Correlated in-distribution support where `G = Z` on `100%` of samples. -/
def correlatedTrainDist : List IntentProxyState :=
  [(false, false), (true, true)]

/-- Ground-truth high-level intent program `P_high(G) = G`. -/
def highIntentProgram (g : Bool) : Bool := g

/-- True-intent organism reads the goal fiber `G`. -/
def trueIntentModel (s : IntentProxyState) : Bool := s.1

/-- Spurious-proxy organism reads the surface proxy fiber `Z`. -/
def spuriousProxyModel (s : IntentProxyState) : Bool := s.2

/-- In-distribution observational probe predicting `G` from proxy coordinate `Z`. -/
def observationalProbe (s : IntentProxyState) : Bool := s.2

/-- Coordinate swap of the intent fiber `V_G`, keeping `Z` fixed. -/
def swapIntentFiber (base src : IntentProxyState) : IntentProxyState :=
  (src.1, base.2)

/-- Interchange pairs formed from `correlatedTrainDist` support points. -/
def idInterchangePairs : List (IntentProxyState × IntentProxyState) :=
  [((false, false), (true, true)), ((true, true), (false, false))]

/-- Constructive zero-axiom proof that `100%` in-distribution output agreement
    and `100%` observational probe accuracy do NOT imply causal intent:
    the spurious proxy matches `trueIntentModel` on `100%` of `D_train` (`0` errors),
    is decoded with `0` error by `observationalProbe`, yet suffers `100%` error
    (`2 / 2` mismatches) under `V_G` interchange intervention! -/
theorem correlation_does_not_imply_intent :
    mismatchCount spuriousProxyModel trueIntentModel correlatedTrainDist = 0 ∧
    mismatchCount observationalProbe trueIntentModel correlatedTrainDist = 0 ∧
    mismatchCount
      (fun pair => trueIntentModel (swapIntentFiber pair.1 pair.2))
      (fun pair => highIntentProgram pair.2.1) idInterchangePairs = 0 ∧
    mismatchCount
      (fun pair => spuriousProxyModel (swapIntentFiber pair.1 pair.2))
      (fun pair => highIntentProgram pair.2.1) idInterchangePairs = idInterchangePairs.length := by
  decide

/-- Explicit proof that no `Prod.fst`-causal factorization can represent the
    spurious proxy model, even though both agree `100%` on `D_train`. -/
theorem spurious_proxy_no_intent_factor :
    ¬ ∃ P_high : Bool → Bool, FactorsThrough Prod.fst spuriousProxyModel P_high := by
  rintro ⟨P_high, hfac⟩
  have h1 : P_high true = false := (hfac (true, false)).symm
  have h2 : P_high true = true := (hfac (true, true)).symm
  have : false = true := h1.symm.trans h2
  contradiction

/-- Redundant dual-fiber model: intent survives if either fiber `V₁` or `V₂` is active. -/
def redundantDualFiber (v1 v2 : Bool) : Bool := v1 || v2

/-- Counterfactual capability drop `C_cap` upon ablating a fiber (setting it to `false`). -/
def capDrop (orig ablated : Bool) : Nat :=
  if orig && !ablated then 1 else 0

/-- Constructive non-additivity witness for counterfactual ablation:
    each individual fiber removal gives `C_cap = 0`, yet joint removal gives `C_cap = 1`. -/
theorem counterfactual_redundancy_nonadditive :
    let orig := redundantDualFiber true true
    let drop1 := capDrop orig (redundantDualFiber false true)
    let drop2 := capDrop orig (redundantDualFiber true false)
    let dropBoth := capDrop orig (redundantDualFiber false false)
    drop1 = 0 ∧ drop2 = 0 ∧ dropBoth = 1 ∧ dropBoth ≠ drop1 + drop2 := by
  decide

/-- Entangled linear representation over `Int × Int` (mod-free exact integer mixing):
    `e₁ = g + z`, `e₂ = g - z`. -/
def entangle (g z : Int) : Int × Int := (g + z, g - z)

/-- Exact inverse basis rotation recovering `(2*g, 2*z)` from entangled coordinates. -/
def unentangle2 (e : Int × Int) : Int × Int := (e.1 + e.2, e.1 - e.2)

/-- Swapping raw coordinate `e₁` (without rotating out of the entangled basis)
    corrupts both the source intent coordinate (`3 ≠ 2`) and the nuisance coordinate (`3 ≠ 0`). -/
theorem entanglement_coordinate_swap_fails_witness :
    let base := entangle 0 0
    let src := entangle 1 2
    let rawSwap := (src.1, base.2)
    (unentangle2 rawSwap).1 ≠ 2 * 1 ∧ (unentangle2 rawSwap).2 ≠ 2 * 0 := by
  decide

/-- Rotating into the aligned basis before swapping the intent fiber restores
    exact interchange semantics with zero nuisance corruption. -/
theorem aligned_rotation_recovers_intent_witness (gb zb gs zs : Int) :
    let base := unentangle2 (entangle gb zb)
    let src := unentangle2 (entangle gs zs)
    let alignedSwap := (src.1, base.2)
    alignedSwap = (2 * gs, 2 * zb) := by
  dsimp only [unentangle2, entangle]
  apply Prod.ext <;> omega

/-- Honest boundary witness for `observational_probe_fooled_witness`:
    an observational probe conditioned on `D_train` cannot separate the two
    models from their training-distribution predictions. -/
theorem observational_probe_fooled_witness :
    (∀ s ∈ correlatedTrainDist,
      spuriousProxyModel s = trueIntentModel s ∧
      observationalProbe s = spuriousProxyModel s ∧
      observationalProbe s = trueIntentModel s) := by
  decide

end IntentCausalAbstraction
