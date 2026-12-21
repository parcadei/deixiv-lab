/-
  IsolationCostNecessityProofs.lean
  SEAL-5 (deixiv:2026.0034): Exact Necessity & Sufficiency Law for Zero-Drift Fiber Isolation.

  Pure Init (Lean 4.37.1), zero sorry/admit/axiom/native_decide/Float/unsafe/partial.

  Core law proved:
    Let piA : α × β → α be projection onto fiber A, and define
      isIsolatedA h  :=  ∀ a b₁ b₂, h (a, b₁) = h (a, b₂)
      kerSub piA f   :=  ∀ p₁ p₂, piA p₁ = piA p₂ → f p₁ = f p₂

    1. Characterization: isIsolatedA h ↔ kerSub piA h ↔ ∃ hA, ∀ p, h p = hA p.1.
    2. Zero-Cost Sufficiency (Separable Targets):
       Whenever kerSub piA fStar, there exists a zero-drift isolated predictor h
       with pointwise squared error 0 and finite-sample risk 0 ≤ risk(dense) for
       every unrestricted coupled predictor dense.
    3. Irreducible Cost Necessity (Non-Factoring Targets):
       Whenever ¬ kerSub piA fStar (i.e., ∃ a b₁ b₂, fStar (a, b₁) ≠ fStar (a, b₂)),
       EVERY zero-drift isolated predictor h strictly incurs positive squared error,
       bounded below by the exact algebraic variance identity:
         (fStar (a, b₁) - fStar (a, b₂))^2 ≤ 2 * (sqErr (fStar (a, b₁)) (h (a, b₁))
                                                + sqErr (fStar (a, b₂)) (h (a, b₂))).
    4. Exact Dichotomy (Iff):
       Zero excess risk under zero-drift isolation holds IF AND ONLY IF kerSub piA fStar.
    5. Exact Factorial Benchmarks:
       - Cross-channel XOR parity (Bool × Bool → Bool): every isolated predictor incurs
         ≥ 2 / 4 (50%) 0-1 error; separable projection incurs 0 / 4.
       - Cross-channel bilinear sign product (Int × Int → Int): every isolated predictor
         incurs total squared error ≥ 4 over {±1}² (mean ≥ 1.0); coupled predictor incurs 0.
       - Separable bilinear product ((Int × Int) × (Int × Int) → Int): isolated predictor
         incurs exact error 0 pointwise.
    6. Shared Normalization Leakage Counterexample:
       For ANY fiber-A map wA and ANY non-constant fiber-B map wB, wrapping block-diagonal
       outputs in a shared mean-centering operator strictly destroys isIsolatedA, whereas
       fiber-local centering preserves it.
-/

namespace IsolationCostNecessityProofs

/-! ## 1. Fiber Projections, Kernel Inclusion, and Zero-Drift Isolation -/

def piA {α β : Type} (p : α × β) : α := p.1
def piB {α β : Type} (p : α × β) : β := p.2

def kerSub {X Y₁ Y₂ : Type} (f : X → Y₁) (g : X → Y₂) : Prop :=
  ∀ x₁ x₂ : X, f x₁ = f x₂ → g x₁ = g x₂

def isIsolatedA {α β γ : Type} (h : α × β → γ) : Prop :=
  ∀ (a : α) (b₁ b₂ : β), h (a, b₁) = h (a, b₂)

def isIsolatedB {α β γ : Type} (h : α × β → γ) : Prop :=
  ∀ (a₁ a₂ : α) (b : β), h (a₁, b) = h (a₂, b)

def isBlockDiagIsolated {α β γ δ : Type} (h : α × β → γ × δ) : Prop :=
  isIsolatedA (fun p => (h p).1) ∧ isIsolatedB (fun p => (h p).2)

/-- Fiber-A isolation is definitionally equivalent to kernel inclusion ker(piA) ⊆ ker(h). -/
theorem isIsolatedA_iff_kerSub_piA {α β γ : Type} (h : α × β → γ) :
    isIsolatedA h ↔ kerSub piA h := by
  constructor
  · intro hiso p₁ p₂ hp
    rcases p₁ with ⟨a₁, b₁⟩
    rcases p₂ with ⟨a₂, b₂⟩
    dsimp [piA] at hp
    subst hp
    exact hiso a₁ b₁ b₂
  · intro hker a b₁ b₂
    exact hker (a, b₁) (a, b₂) rfl

/-- Fiber-B isolation is equivalent to kernel inclusion ker(piB) ⊆ ker(h). -/
theorem isIsolatedB_iff_kerSub_piB {α β γ : Type} (h : α × β → γ) :
    isIsolatedB h ↔ kerSub piB h := by
  constructor
  · intro hiso p₁ p₂ hp
    rcases p₁ with ⟨a₁, b₁⟩
    rcases p₂ with ⟨a₂, b₂⟩
    dsimp [piB] at hp
    subst hp
    exact hiso a₁ a₂ b₁
  · intro hker a₁ a₂ b
    exact hker (a₁, b) (a₂, b) rfl

/-- Kernel inclusion ker(piA) ⊆ ker(f) holds iff f factors through projection piA. -/
theorem factors_through_piA_iff_kerSub {α β γ : Type} [Nonempty β] (f : α × β → γ) :
    (∃ fA : α → γ, ∀ p : α × β, f p = fA p.1) ↔ kerSub piA f := by
  constructor
  · rintro ⟨fA, hfact⟩ p₁ p₂ hp
    rw [hfact p₁, hfact p₂]
    dsimp [piA] at hp
    rw [hp]
  · intro hker
    let b0 : β := Classical.choice inferInstance
    refine ⟨fun a => f (a, b0), ?_⟩
    intro p
    rcases p with ⟨a, b⟩
    exact hker (a, b) (a, b0) rfl

/-- A predictor is fiber-A isolated iff it factors as a pure function of fiber A. -/
theorem isIsolatedA_iff_factors {α β γ : Type} [Nonempty β] (h : α × β → γ) :
    isIsolatedA h ↔ ∃ hA : α → γ, ∀ p : α × β, h p = hA p.1 := by
  rw [isIsolatedA_iff_kerSub_piA, ← factors_through_piA_iff_kerSub]

/-- Block-diagonal isolation holds iff each output factors through its own fiber. -/
theorem isBlockDiagIsolated_iff_factors {α β γ δ : Type} [Nonempty α] [Nonempty β]
    (h : α × β → γ × δ) :
    isBlockDiagIsolated h ↔
      (∃ hA : α → γ, ∀ p : α × β, (h p).1 = hA p.1) ∧
      (∃ hB : β → δ, ∀ p : α × β, (h p).2 = hB p.2) := by
  constructor
  · rintro ⟨hA, hB⟩
    constructor
    · exact (isIsolatedA_iff_factors (fun p => (h p).1)).mp hA
    · let a0 : α := Classical.choice inferInstance
      refine ⟨fun b => (h (a0, b)).2, ?_⟩
      intro p
      rcases p with ⟨a, b⟩
      exact hB a a0 b
  · rintro ⟨⟨hA, hfa⟩, ⟨hB, hfb⟩⟩
    constructor
    · intro a b₁ b₂
      dsimp only
      rw [hfa (a, b₁), hfa (a, b₂)]
    · intro a₁ a₂ b
      dsimp only
      rw [hfb (a₁, b), hfb (a₂, b)]

/-! ## 2. Exact Integer Squared-Error Risk Model -/

private theorem int_mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat n =>
    exact Int.mul_nonneg (Int.natCast_nonneg n) (Int.natCast_nonneg n)
  | negSucc n =>
    have heq : Int.negSucc n * Int.negSucc n = Int.ofNat ((n + 1) * (n + 1)) := by
      rw [Int.negSucc_eq, Int.neg_mul_neg]
      rfl
    rw [heq]
    exact Int.natCast_nonneg _

def sqErr (y yhat : Int) : Int :=
  (y - yhat) * (y - yhat)

theorem sqErr_nonneg (y yhat : Int) : 0 ≤ sqErr y yhat := by
  unfold sqErr
  exact int_mul_self_nonneg (y - yhat)

theorem sqErr_eq_zero_iff (y yhat : Int) : sqErr y yhat = 0 ↔ y = yhat := by
  unfold sqErr
  constructor
  · intro h
    have hsub : y - yhat = 0 := by
      rcases Int.mul_eq_zero.mp h with h0 | h0 <;> exact h0
    omega
  · intro h
    rw [h]
    simp

theorem sqErr_pos_iff (y yhat : Int) : 0 < sqErr y yhat ↔ y ≠ yhat := by
  constructor
  · intro hpos heq
    have hz : sqErr y yhat = 0 := (sqErr_eq_zero_iff y yhat).mpr heq
    omega
  · intro hne
    have hnn : 0 ≤ sqErr y yhat := sqErr_nonneg y yhat
    have hnz : sqErr y yhat ≠ 0 := by
      intro hz
      exact hne ((sqErr_eq_zero_iff y yhat).mp hz)
    omega

def sumSqRisk {X : Type} (xs : List X) (fStar h : X → Int) : Int :=
  match xs with
  | [] => 0
  | x :: rest => sqErr (fStar x) (h x) + sumSqRisk rest fStar h

theorem sumSqRisk_nonneg {X : Type} (xs : List X) (fStar h : X → Int) :
    0 ≤ sumSqRisk xs fStar h := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons x rest ih =>
    have hx : 0 ≤ sqErr (fStar x) (h x) := sqErr_nonneg (fStar x) (h x)
    dsimp [sumSqRisk]
    omega

theorem sumSqRisk_eq_zero_iff {X : Type} (xs : List X) (fStar h : X → Int) :
    sumSqRisk xs fStar h = 0 ↔ ∀ x, x ∈ xs → h x = fStar x := by
  induction xs with
  | nil => simp [sumSqRisk]
  | cons x rest ih =>
    dsimp [sumSqRisk]
    have hx : 0 ≤ sqErr (fStar x) (h x) := sqErr_nonneg (fStar x) (h x)
    have hr : 0 ≤ sumSqRisk rest fStar h := sumSqRisk_nonneg rest fStar h
    constructor
    · intro hsum y hy
      have hhead : sqErr (fStar x) (h x) = 0 := by omega
      have htail : sumSqRisk rest fStar h = 0 := by omega
      rcases List.mem_cons.mp hy with rfl | hmem
      · exact ((sqErr_eq_zero_iff (fStar y) (h y)).mp hhead).symm
      · exact ih.mp htail y hmem
    · intro hall
      have hhead : sqErr (fStar x) (h x) = 0 :=
        (sqErr_eq_zero_iff (fStar x) (h x)).mpr (hall x (List.mem_cons_self ..)).symm
      have htail : sumSqRisk rest fStar h = 0 :=
        ih.mpr (fun y hy => hall y (List.mem_cons_of_mem x hy))
      omega

theorem sumSqRisk_pos_of_mem_err {X : Type} (xs : List X) (fStar h : X → Int)
    (x : X) (hmem : x ∈ xs) (hne : fStar x ≠ h x) :
    0 < sumSqRisk xs fStar h := by
  induction xs with
  | nil => cases hmem
  | cons y rest ih =>
    dsimp [sumSqRisk]
    have hy : 0 ≤ sqErr (fStar y) (h y) := sqErr_nonneg (fStar y) (h y)
    have hr : 0 ≤ sumSqRisk rest fStar h := sumSqRisk_nonneg rest fStar h
    rcases List.mem_cons.mp hmem with rfl | hrest
    · have hp : 0 < sqErr (fStar x) (h x) := (sqErr_pos_iff (fStar x) (h x)).mpr hne
      omega
    · have hp : 0 < sumSqRisk rest fStar h := ih hrest
      omega

/-! ## 3. Part I — Zero-Cost Sufficiency on Separable Targets -/

/-- Whenever ker(piA) ⊆ ker(fStar), there exists a zero-drift isolated predictor
    achieving exact zero squared error at every input point. -/
theorem zero_excess_risk_pointwise_of_kerSub {α β : Type} [Nonempty β]
    (fStar : α × β → Int) (hker : kerSub piA fStar) :
    ∃ h : α × β → Int, isIsolatedA h ∧ ∀ p : α × β, sqErr (fStar p) (h p) = 0 := by
  rcases (factors_through_piA_iff_kerSub fStar).mpr hker with ⟨fA, hfact⟩
  refine ⟨fun p => fA p.1, ?_, ?_⟩
  · intro a b₁ b₂; rfl
  · intro p
    rw [hfact p]
    exact (sqErr_eq_zero_iff (fA p.1) (fA p.1)).mpr rfl

/-- On any separable target fStar(a, b) = fA(a), a zero-drift isolated predictor
    achieves exact zero finite-sample squared risk. -/
theorem zero_bayes_risk_sum_of_separable {α β : Type}
    (fA : α → Int) (xs : List (α × β)) :
    ∃ h : α × β → Int, isIsolatedA h ∧ sumSqRisk xs (fun p => fA p.1) h = 0 := by
  refine ⟨fun p => fA p.1, ?_, ?_⟩
  · intro a b₁ b₂; rfl
  · exact (sumSqRisk_eq_zero_iff xs (fun p => fA p.1) (fun p => fA p.1)).mpr (fun _ _ => rfl)

/-- On any separable target, a zero-drift isolated predictor achieves risk no worse
    than ANY unrestricted coupled predictor. -/
theorem isolated_le_any_coupled_on_separable {α β : Type}
    (fA : α → Int) (xs : List (α × β)) (dense : α × β → Int) :
    ∃ h : α × β → Int,
      isIsolatedA h ∧ sumSqRisk xs (fun p => fA p.1) h ≤ sumSqRisk xs (fun p => fA p.1) dense := by
  rcases zero_bayes_risk_sum_of_separable fA xs with ⟨h, hiso, hz⟩
  refine ⟨h, hiso, ?_⟩
  rw [hz]
  exact sumSqRisk_nonneg xs (fun p => fA p.1) dense

/-- Joint block-diagonal zero-cost sufficiency on fully separable (fA, gB) targets. -/
theorem zero_risk_blockdiag_of_separable {α β : Type}
    (fA : α → Int) (gB : β → Int) :
    ∃ h : α × β → Int × Int,
      isBlockDiagIsolated h ∧
      (∀ p : α × β, sqErr (fA p.1) (h p).1 = 0) ∧
      (∀ p : α × β, sqErr (gB p.2) (h p).2 = 0) := by
  refine ⟨fun p => (fA p.1, gB p.2), ?_, ?_, ?_⟩
  · constructor
    · intro a b₁ b₂; rfl
    · intro a₁ a₂ b; rfl
  · intro p; exact (sqErr_eq_zero_iff _ _).mpr rfl
  · intro p; exact (sqErr_eq_zero_iff _ _).mpr rfl

/-! ## 4. Part II — Irreducible Cost Necessity on Non-Factoring Targets -/

/-- Exact algebraic decomposition for any pair of targets predicted by one value yh:
    2 * ((y₁ - yh)^2 + (y₂ - yh)^2) = (y₁ - y₂)^2 + (y₁ + y₂ - 2 * yh)^2. -/
theorem exact_pair_sqErr_decomp (y₁ y₂ yh : Int) :
    2 * (sqErr y₁ yh + sqErr y₂ yh) =
      (y₁ - y₂) * (y₁ - y₂) + (y₁ + y₂ - 2 * yh) * (y₁ + y₂ - 2 * yh) := by
  unfold sqErr
  have h1 : 2 * yh * y₁ = 2 * (y₁ * yh) := by
    rw [Int.mul_assoc, Int.mul_comm yh y₁]
  have h2 : 2 * yh * y₂ = 2 * (y₂ * yh) := by
    rw [Int.mul_assoc, Int.mul_comm yh y₂]
  have h3 : y₁ * (2 * yh) = 2 * (y₁ * yh) := by
    rw [← Int.mul_assoc, Int.mul_comm y₁ 2, Int.mul_assoc]
  have h4 : y₂ * (2 * yh) = 2 * (y₂ * yh) := by
    rw [← Int.mul_assoc, Int.mul_comm y₂ 2, Int.mul_assoc]
  have h5 : 2 * yh * (2 * yh) = 4 * (yh * yh) := by
    calc 2 * yh * (2 * yh)
        = (2 * 2) * (yh * yh) := by
            rw [Int.mul_assoc, ← Int.mul_assoc yh 2 yh, Int.mul_comm yh 2, Int.mul_assoc 2 yh yh,
                ← Int.mul_assoc]
      _ = 4 * (yh * yh) := rfl
  have c1 : yh * y₁ = y₁ * yh := Int.mul_comm yh y₁
  have c2 : yh * y₂ = y₂ * yh := Int.mul_comm yh y₂
  have c3 : y₂ * y₁ = y₁ * y₂ := Int.mul_comm y₂ y₁
  simp only [Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul]
  rw [h1, h2, h3, h4, h5, c1, c2, c3]
  omega

/-- Exact lower bound on the irreducible error of ANY zero-drift isolated predictor
    whenever two sibling inputs b₁, b₂ yield distinct target values. -/
theorem irreducible_pair_sqErr_lower_bound {α β : Type}
    (fStar h : α × β → Int) (hiso : isIsolatedA h)
    (a : α) (b₁ b₂ : β) :
    (fStar (a, b₁) - fStar (a, b₂)) * (fStar (a, b₁) - fStar (a, b₂)) ≤
      2 * (sqErr (fStar (a, b₁)) (h (a, b₁)) + sqErr (fStar (a, b₂)) (h (a, b₂))) := by
  rw [← hiso a b₁ b₂]
  have hdec := exact_pair_sqErr_decomp (fStar (a, b₁)) (fStar (a, b₂)) (h (a, b₁))
  have hnn :
      0 ≤ (fStar (a, b₁) + fStar (a, b₂) - 2 * h (a, b₁)) *
          (fStar (a, b₁) + fStar (a, b₂) - 2 * h (a, b₁)) :=
    int_mul_self_nonneg _
  omega

/-- Whenever a witness pair has distinct targets, every isolated predictor incurs
    combined squared error at least 1. -/
theorem positive_pair_sqErr_of_witness {α β : Type}
    (fStar h : α × β → Int) (hiso : isIsolatedA h)
    (a : α) (b₁ b₂ : β) (hne : fStar (a, b₁) ≠ fStar (a, b₂)) :
    1 ≤ sqErr (fStar (a, b₁)) (h (a, b₁)) + sqErr (fStar (a, b₂)) (h (a, b₂)) := by
  have hlb := irreducible_pair_sqErr_lower_bound fStar h hiso a b₁ b₂
  have hdiff_ne : fStar (a, b₁) - fStar (a, b₂) ≠ 0 := by omega
  have hpos :
      0 < (fStar (a, b₁) - fStar (a, b₂)) * (fStar (a, b₁) - fStar (a, b₂)) := by
    have hnn := int_mul_self_nonneg (fStar (a, b₁) - fStar (a, b₂))
    have hnz : (fStar (a, b₁) - fStar (a, b₂)) * (fStar (a, b₁) - fStar (a, b₂)) ≠ 0 := by
      intro hz
      rcases Int.mul_eq_zero.mp hz with h0 | h0 <;> exact hdiff_ne h0
    omega
  omega

/-- Witness extraction from failure of kernel inclusion ker(piA) ⊆ ker(f). -/
theorem not_kerSub_exists_witness {α β γ : Type}
    (f : α × β → γ) (hnot : ¬ kerSub piA f) :
    ∃ (a : α) (b₁ b₂ : β), f (a, b₁) ≠ f (a, b₂) := by
  apply Classical.byContradiction
  intro hno
  apply hnot
  intro p₁ p₂ hp
  rcases p₁ with ⟨a₁, b₁⟩
  rcases p₂ with ⟨a₂, b₂⟩
  dsimp [piA] at hp
  subst hp
  apply Classical.byContradiction
  intro hne
  exact hno ⟨a₁, b₁, b₂, hne⟩

/-- Irreducible pointwise error necessity: if ker(piA) ⊄ ker(fStar), then EVERY
    zero-drift isolated predictor strictly incurs positive error at some input. -/
theorem irreducible_positive_error_of_not_kerSub {α β : Type}
    (fStar h : α × β → Int) (hiso : isIsolatedA h) (hnot : ¬ kerSub piA fStar) :
    ∃ p : α × β, 0 < sqErr (fStar p) (h p) := by
  rcases not_kerSub_exists_witness fStar hnot with ⟨a, b₁, b₂, hne⟩
  have hsum := positive_pair_sqErr_of_witness fStar h hiso a b₁ b₂ hne
  have h1 := sqErr_nonneg (fStar (a, b₁)) (h (a, b₁))
  have h2 := sqErr_nonneg (fStar (a, b₂)) (h (a, b₂))
  by_cases hp1 : 0 < sqErr (fStar (a, b₁)) (h (a, b₁))
  · exact ⟨(a, b₁), hp1⟩
  · exact ⟨(a, b₂), by omega⟩

/-- Finite-support necessity: if a disagreeing sibling pair lies in the support xs,
    every zero-drift isolated predictor incurs strictly positive total risk. -/
theorem irreducible_positive_risk_of_witness_in_support {α β : Type}
    (fStar h : α × β → Int) (hiso : isIsolatedA h)
    (xs : List (α × β)) (a : α) (b₁ b₂ : β)
    (h1 : (a, b₁) ∈ xs) (h2 : (a, b₂) ∈ xs) (hne : fStar (a, b₁) ≠ fStar (a, b₂)) :
    0 < sumSqRisk xs fStar h := by
  have heq : h (a, b₁) = h (a, b₂) := hiso a b₁ b₂
  by_cases e1 : fStar (a, b₁) ≠ h (a, b₁)
  · exact sumSqRisk_pos_of_mem_err xs fStar h (a, b₁) h1 e1
  · have e1' : fStar (a, b₁) = h (a, b₁) := Classical.byContradiction (fun hn => e1 hn)
    have e2 : fStar (a, b₂) ≠ h (a, b₂) := by
      intro he2
      apply hne
      rw [e1', heq, he2]
    exact sumSqRisk_pos_of_mem_err xs fStar h (a, b₂) h2 e2

/-! ## 5. Part III — Exact Necessity & Sufficiency Dichotomy -/

/-- The Exact Law for Fiber-A Isolation:
    Zero pointwise excess risk under zero-drift fiber-A isolation is achievable
    IF AND ONLY IF ker(piA) ⊆ ker(fStar). -/
theorem zero_excess_risk_iff_kerSub {α β : Type} [Nonempty β]
    (fStar : α × β → Int) :
    (∃ h : α × β → Int, isIsolatedA h ∧ ∀ p : α × β, sqErr (fStar p) (h p) = 0) ↔
      kerSub piA fStar := by
  constructor
  · rintro ⟨h, hiso, hzero⟩ p₁ p₂ hp
    have hker_h : kerSub piA h := (isIsolatedA_iff_kerSub_piA h).mp hiso
    have he1 : fStar p₁ = h p₁ := (sqErr_eq_zero_iff _ _).mp (hzero p₁)
    have he2 : fStar p₂ = h p₂ := (sqErr_eq_zero_iff _ _).mp (hzero p₂)
    rw [he1, he2, hker_h p₁ p₂ hp]
  · exact zero_excess_risk_pointwise_of_kerSub fStar

/-- Joint block-diagonal necessity & sufficiency dichotomy. -/
theorem zero_cost_iff_kerSub_blockdiag {α β : Type} [Nonempty α] [Nonempty β]
    (fA : α × β → Int) (fB : α × β → Int) :
    (∃ h : α × β → Int × Int, isBlockDiagIsolated h ∧ ∀ p : α × β, (h p).1 = fA p ∧ (h p).2 = fB p) ↔
      kerSub piA fA ∧ kerSub piB fB := by
  constructor
  · rintro ⟨h, ⟨hisoA, hisoB⟩, hmatch⟩
    constructor
    · intro p₁ p₂ hp
      have hk := (isIsolatedA_iff_kerSub_piA (fun p => (h p).1)).mp hisoA
      have heq : (h p₁).1 = (h p₂).1 := hk p₁ p₂ hp
      rw [← (hmatch p₁).1, ← (hmatch p₂).1, heq]
    · intro p₁ p₂ hp
      have hk := (isIsolatedB_iff_kerSub_piB (fun p => (h p).2)).mp hisoB
      have heq : (h p₁).2 = (h p₂).2 := hk p₁ p₂ hp
      rw [← (hmatch p₁).2, ← (hmatch p₂).2, heq]
  · rintro ⟨hkA, hkB⟩
    let b0 : β := Classical.choice inferInstance
    let a0 : α := Classical.choice inferInstance
    refine ⟨fun p => (fA (p.1, b0), fB (a0, p.2)), ?_, ?_⟩
    · constructor
      · intro a b₁ b₂; rfl
      · intro a₁ a₂ b; rfl
    · intro p
      rcases p with ⟨a, b⟩
      constructor
      · exact hkA (a, b0) (a, b) rfl
      · exact hkB (a0, b) (a, b) rfl

/-- Finite-sample exact dichotomy on any support list xs. -/
theorem finite_zero_risk_iff_kerSub_on_support {α β : Type}
    (xs : List (α × β)) (fStar : α × β → Int) :
    (∃ h : α × β → Int, isIsolatedA h ∧ sumSqRisk xs fStar h = 0) ↔
      ∀ p₁, p₁ ∈ xs → ∀ p₂, p₂ ∈ xs → p₁.1 = p₂.1 → fStar p₁ = fStar p₂ := by
  constructor
  · rintro ⟨h, hiso, hz⟩ p₁ hp₁ p₂ hp₂ hfst
    have hall := (sumSqRisk_eq_zero_iff xs fStar h).mp hz
    have h1 : h p₁ = fStar p₁ := hall p₁ hp₁
    have h2 : h p₂ = fStar p₂ := hall p₂ hp₂
    rcases p₁ with ⟨a₁, b₁⟩
    rcases p₂ with ⟨a₂, b₂⟩
    dsimp at hfst
    subst hfst
    rw [← h1, ← h2, hiso a₁ b₁ b₂]
  · intro hker
    classical
    let pred (a : α) (p : α × β) : Bool := decide (p.1 = a)
    let pick (a : α) : Int :=
      match xs.find? (pred a) with
      | some p => fStar p
      | none => 0
    refine ⟨fun p => pick p.1, ?_, ?_⟩
    · intro a b₁ b₂; rfl
    · apply (sumSqRisk_eq_zero_iff xs fStar (fun p => pick p.1)).mpr
      intro x hx
      dsimp [pick]
      have hsome : ∃ q, xs.find? (pred x.1) = some q := by
        cases hf : xs.find? (pred x.1) with
        | some q => exact ⟨q, rfl⟩
        | none =>
          have hnot := (List.find?_eq_none.mp hf) x hx
          have htrue : pred x.1 x = true := by
            simp [pred]
          exact False.elim (hnot htrue)
      rcases hsome with ⟨q, hfq⟩
      rw [hfq]
      have hq_mem : q ∈ xs := List.mem_of_find?_eq_some hfq
      have hq_true : pred x.1 q = true := List.find?_some (p := pred x.1) hfq
      have hq_eq : q.1 = x.1 := of_decide_eq_true hq_true
      exact hker q hq_mem x hx hq_eq

/-! ## 6. Exact Factorial Benchmarks (XOR Parity & Bilinear Product) -/

def zeroOneErr (y yhat : Bool) : Nat :=
  if y == yhat then 0 else 1

def allBoolPairs : List (Bool × Bool) :=
  [(false, false), (false, true), (true, false), (true, true)]

/-- On cross-channel XOR parity, EVERY zero-drift isolated predictor incurs ≥ 2 / 4 (50%) error. -/
theorem coupled_xor_isolated_bayes_floor (h : Bool × Bool → Bool) (hiso : isIsolatedA h) :
    2 ≤ (allBoolPairs.map (fun p => zeroOneErr (xor p.1 p.2) (h p))).sum := by
  have hF : h (false, false) = h (false, true) := hiso false false true
  have hT : h (true, false) = h (true, true) := hiso true false true
  dsimp [allBoolPairs, List.map, List.sum]
  rw [← hF, ← hT]
  cases h (false, false) <;> cases h (true, false) <;> decide

/-- On separable fiber-A label, a zero-drift isolated predictor achieves exact 0 / 4 error. -/
theorem separable_bool_isolated_zero_error :
    ∃ h : Bool × Bool → Bool,
      isIsolatedA h ∧ (allBoolPairs.map (fun p => zeroOneErr p.1 (h p))).sum = 0 := by
  refine ⟨fun p => p.1, ?_, ?_⟩
  · intro a b₁ b₂; rfl
  · decide

def signPairs : List (Int × Int) :=
  [(-1, -1), (-1, 1), (1, -1), (1, 1)]

/-- On cross-channel bilinear product y = a * b over {±1}², EVERY zero-drift isolated
    predictor incurs total squared error ≥ 4 (mean MSE ≥ 1.0, exact Bayes floor). -/
theorem coupled_bilinear_int_isolated_floor (h : Int × Int → Int) (hiso : isIsolatedA h) :
    4 ≤ sumSqRisk signPairs (fun p => p.1 * p.2) h := by
  have h1 := irreducible_pair_sqErr_lower_bound (fun p : Int × Int => p.1 * p.2) h hiso (-1) (-1) 1
  have h2 := irreducible_pair_sqErr_lower_bound (fun p : Int × Int => p.1 * p.2) h hiso 1 (-1) 1
  dsimp at h1 h2
  dsimp [signPairs, sumSqRisk]
  omega

/-- A coupled predictor solves cross-channel bilinear product with exact 0 squared error. -/
theorem coupled_bilinear_dense_zero_error :
    sumSqRisk signPairs (fun p => p.1 * p.2) (fun p => p.1 * p.2) = 0 := by
  exact (sumSqRisk_eq_zero_iff signPairs (fun p => p.1 * p.2) (fun p => p.1 * p.2)).mpr
    (fun _ _ => rfl)

/-- On separable bilinear product y_A = a₁ * a₂, a zero-drift isolated predictor achieves
    exact 0 squared error everywhere. -/
theorem separable_bilinear_isolated_zero_error :
    ∃ h : (Int × Int) × (Int × Int) → Int,
      isIsolatedA h ∧ ∀ p : (Int × Int) × (Int × Int), sqErr (p.1.1 * p.1.2) (h p) = 0 := by
  refine ⟨fun p => p.1.1 * p.1.2, ?_, ?_⟩
  · intro a b₁ b₂; rfl
  · intro p; exact (sqErr_eq_zero_iff _ _).mpr rfl

/-! ## 7. Shared Normalization Leakage Counterexample & Closure Properties -/

/-- Integer-scaled centering of fiber A against the shared mean (a + b) / 2:
    2 * (a - (a + b) / 2) = 2 * a - (a + b). -/
def sharedMeanCenter (a b : Int) : Int :=
  2 * a - (a + b)

/-- Fiber-local centering of fiber A depends strictly on fiber A alone. -/
def fiberLocalCenter (a : Int) : Int :=
  2 * a - (a + a)

/-- General SharedNorm Leakage Theorem:
    Even when wA and wB are strictly independent block-diagonal fiber maps,
    wrapping them in a shared mean-centering normalization destroys zero-drift isolation
    whenever fiber B is non-constant. -/
theorem blockdiag_plus_shared_norm_breaks_isolation
    (wA wB : Int → Int) (hwB : ∃ b₁ b₂ : Int, wB b₁ ≠ wB b₂) :
    ¬ isIsolatedA (fun p : Int × Int => sharedMeanCenter (wA p.1) (wB p.2)) := by
  intro hiso
  rcases hwB with ⟨b₁, b₂, hne⟩
  have heq : sharedMeanCenter (wA 0) (wB b₁) = sharedMeanCenter (wA 0) (wB b₂) :=
    hiso 0 b₁ b₂
  unfold sharedMeanCenter at heq
  apply hne
  omega

/-- Concrete nonzero drift witness for sharedMeanCenter. -/
theorem sharedMean_nonzero_drift_witness :
    ∃ a b₁ b₂ : Int, sharedMeanCenter a b₁ ≠ sharedMeanCenter a b₂ := by
  refine ⟨0, 0, 1, ?_⟩
  decide

/-- Fiber-local centering strictly preserves zero-drift isolation. -/
theorem fiberLocal_preserves_isolation :
    isIsolatedA (fun p : Int × Int => fiberLocalCenter p.1) := by
  intro a b₁ b₂
  rfl

/-- Composition with any unary map preserves fiber-A isolation. -/
theorem composition_preserves_isolation {α β γ δ : Type}
    (h : α × β → γ) (g : γ → δ) (hiso : isIsolatedA h) :
    isIsolatedA (fun p => g (h p)) := by
  intro a b₁ b₂
  exact congrArg g (hiso a b₁ b₂)

/-- Addition preserves fiber-A isolation. -/
theorem add_preserves_isolation {α β : Type}
    (h₁ h₂ : α × β → Int) (hi₁ : isIsolatedA h₁) (hi₂ : isIsolatedA h₂) :
    isIsolatedA (fun p => h₁ p + h₂ p) := by
  intro a b₁ b₂
  dsimp only
  rw [hi₁ a b₁ b₂, hi₂ a b₁ b₂]

/-- Multiplication preserves fiber-A isolation. -/
theorem mul_preserves_isolation {α β : Type}
    (h₁ h₂ : α × β → Int) (hi₁ : isIsolatedA h₁) (hi₂ : isIsolatedA h₂) :
    isIsolatedA (fun p => h₁ p * h₂ p) := by
  intro a b₁ b₂
  dsimp only
  rw [hi₁ a b₁ b₂, hi₂ a b₁ b₂]

/-- Composing two block-diagonal layers preserves block-diagonal isolation. -/
theorem blockdiag_compose_preserves_isolation {α β : Type}
    (f₁ f₂ : α → α) (g₁ g₂ : β → β) :
    isBlockDiagIsolated (fun p : α × β => (f₂ (f₁ p.1), g₂ (g₁ p.2))) := by
  constructor
  · intro a b₁ b₂; rfl
  · intro a₁ a₂ b; rfl

end IsolationCostNecessityProofs
