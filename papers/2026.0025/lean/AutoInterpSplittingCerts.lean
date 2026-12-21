/-!
# Formal Certificates for Causal Auto-Interp Faithfulness & Geometric Feature Splitting

Standalone Lean 4.37.1 formalization (zero external dependencies, complete
machine-checked proofs over exact integer arithmetic, zero floating-point types,
zero custom axioms).

## Proved Theorem Families
1. **Observational Auto-Interp Non-Identifiability & Causal Bottleneck Separation**:
   - `observational_precision_blind_to_confound`: any observational score restricted
     to a confounded support assigns identical scores to the true causal concept and
     a co-occurring spurious label.
   - `observational_non_identifiability_constructive`: explicit witness where a
     spurious confounded label achieves 100% observational precision on a non-trivial
     feature while having strictly zero interventional causal sufficiency and zero
     causal necessity under do-calculus, whereas the true concept has full bidirectional
     causal effect.
   - `quotient_causal_descent_factorization`: downstream output factors through an
     internal feature quotient if and only if equivalent fibers preserve output.
   - `cfc_rejects_zero_sufficiency`, `cfc_rejects_zero_necessity`,
     `cfc_monotone`, `cfc_strict_separation_from_hallucination`: exact properties of
     the Causal Faithfulness Certificate `min(N, S) * Cal`.
2. **Strictly Proper Brier Regret**:
   - `brier_expected_decomposition`: exact algebraic regret identity
     `BS_scaled(D, p, q) = BS_scaled(D, p, p) + D * (p - q)^2`.
   - `brier_strictly_proper_regret`: misreporting `q ≠ p` incurs strictly positive
     regret `D * (p - q)^2 > 0`.
   - `brier_unique_minimizer`: `q = p` is the unique minimizer of expected Brier loss.
   - `brier_overconfident_hallucination_penalty`: reporting confidence `q > 0` on a
     hallucinated feature (`p = 0`) incurs strictly positive, quadratically growing
     regret `D * q^2`.
3. **Positive-Cone Feature-Splitting Invariance vs. Orthogonal Sub-Hierarchy Additivity**:
   - `positive_cone_vjp_collinear_sq`: positive-cone child directions preserve exact
     downstream VJP direction (`(⟨v_i, v_j⟩)^2 = ‖v_i‖^2 ‖v_j‖^2` and `⟨v_i, v_j⟩ ≥ 0`).
   - `positive_cone_nullspace_jitter_vjp_invariance` and
     `nullspace_jitter_lowers_decoder_cos_preserves_vjp`: perturbations in `ker(J_out)`
     strictly degrade naive decoder cosine while leaving downstream VJP alignment
     identically equal to `+1`.
   - `positive_cone_k_split_joint_deletion_exact` and
     `positive_cone_split_reduces_single_necessity`: splitting `z_p • d_p` into `k`
     active positive-cone fragments preserves exact joint-deletion VJP effect
     (`∑ Δ_i = Δ_parent`) while strictly reducing every single child's necessity.
   - `positive_cone_cofiring_superadditive`: co-firing positive-cone fragments satisfy
     strict squared-shift super-additivity `‖v_1 + v_2‖^2 > ‖v_1‖^2 + ‖v_2‖^2`.
   - `orthogonal_hierarchy_pythagorean_additivity` and
     `orthogonal_k_hierarchy_pythagorean`: orthogonal semantic sub-hierarchy components
     satisfy exact Pythagorean causal variance additivity
     `‖v_1 + v_2‖^2 = ‖v_1‖^2 + ‖v_2‖^2` (and `‖∑ v_i‖^2 = ∑ ‖v_i‖^2`).
   - `splitting_vs_hierarchy_strict_gap`: on equal-energy components (`E > 0`),
     positive-cone joint squared shift (`4 E`) strictly exceeds orthogonal hierarchy
     joint squared shift (`2 E`).
-/

namespace AutoInterpSplittingCerts

-- ============================================================================
-- Section 1: Observational Auto-Interp Non-Identifiability & Causal Faithfulness
-- ============================================================================

/-- Any observational scoring rule that evaluates a candidate label `L` solely via
    its agreement with feature `Z` on the observational support `Obs` must assign
    identical scores to any two labels `C` and `S` that coincide on `Obs`, even when
    `C` and `S` diverge outside `Obs`. -/
theorem observational_precision_blind_to_confound
    {α β : Type} (Obs : α → Prop) (Z C S : α → Bool)
    (obsScore : ((x : α) → Obs x → Bool × Bool) → β)
    (hconf : ∀ x : α, Obs x → C x = S x) :
    obsScore (fun x _ => (Z x, C x)) = obsScore (fun x _ => (Z x, S x)) := by
  have hfun :
      (fun (x : α) (_ : Obs x) => (Z x, C x)) =
      (fun (x : α) (_ : Obs x) => (Z x, S x)) := by
    funext x hx
    rw [hconf x hx]
  rw [hfun]

/-- Interventional causal model separating observational support from do-calculus
    downstream effects on a true concept `C` and a confounded spurious label `S`. -/
structure ConfoundedFeatureModel (State : Type) where
  obsSupport : State → Prop
  featureZ : State → Bool
  trueConcept : State → Bool
  spuriousLabel : State → Bool
  doEffectTrue : Bool → Bool
  doEffectSpurious : Bool → Bool

/-- Constructive Observational Auto-Interp Non-Identifiability Theorem:
    There exists a finite causal system whose observational support is non-degenerate
    (both `Z = true` and `Z = false` occur), where the spurious confounded label `S`
    achieves 100% observational precision on `Z` (identical to the true concept `C`),
    yet `Z` has full bidirectional interventional sufficiency & necessity for `C`
    (`doEffectTrue true = true`, `doEffectTrue false = false`) and strictly zero
    interventional sufficiency & necessity for `S` (`doEffectSpurious true = doEffectSpurious false`). -/
theorem observational_non_identifiability_constructive :
    ∃ (M : ConfoundedFeatureModel (Bool × Bool)),
      (∃ s₁, M.obsSupport s₁ ∧ M.featureZ s₁ = true) ∧
      (∃ s₀, M.obsSupport s₀ ∧ M.featureZ s₀ = false) ∧
      (∀ s, M.obsSupport s → M.featureZ s = M.trueConcept s) ∧
      (∀ s, M.obsSupport s → M.featureZ s = M.spuriousLabel s) ∧
      (∃ s_cf, M.trueConcept s_cf ≠ M.spuriousLabel s_cf) ∧
      (M.doEffectTrue true = true ∧ M.doEffectTrue false = false) ∧
      (M.doEffectSpurious true = M.doEffectSpurious false) := by
  let M : ConfoundedFeatureModel (Bool × Bool) := {
    obsSupport := fun s => s.1 = s.2
    featureZ := fun s => s.1
    trueConcept := fun s => s.1
    spuriousLabel := fun s => s.2
    doEffectTrue := fun z => z
    doEffectSpurious := fun _ => false
  }
  refine ⟨M, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact ⟨(true, true), rfl, rfl⟩
  · exact ⟨(false, false), rfl, rfl⟩
  · intro s _; rfl
  · intro s hobs; exact hobs
  · refine ⟨(true, false), ?_⟩
    decide
  · exact ⟨rfl, rfl⟩
  · rfl

/-- Quotient Causal Descent Factorization:
    A downstream map `F : A → Y` factors causally through a surjective feature
    quotient `q : A → B` if and only if `F` is constant on `q`-fibers. -/
theorem quotient_causal_descent_factorization {A B Y : Type}
    (q : A → B) (hq : Function.Surjective q) (F : A → Y) :
    (∃ G : B → Y, ∀ a : A, G (q a) = F a) ↔
      (∀ a₁ a₂ : A, q a₁ = q a₂ → F a₁ = F a₂) := by
  constructor
  · rintro ⟨G, hG⟩ a₁ a₂ heq
    rw [← hG a₁, ← hG a₂, heq]
  · intro hfiber
    let G : B → Y := fun b => F (Classical.choose (hq b))
    refine ⟨G, ?_⟩
    intro a
    apply hfiber
    exact Classical.choose_spec (hq (q a))

/-- Exact non-negative integer Causal Faithfulness Certificate:
    `cfc(nec, suf, cal) = min(nec, suf) * cal`. -/
def cfcScore (nec suf cal : Nat) : Nat :=
  Nat.min nec suf * cal

/-- Zero causal sufficiency forces the Causal Faithfulness Certificate to zero,
    regardless of arbitrarily high necessity or calibration. -/
theorem cfc_rejects_zero_sufficiency (nec cal : Nat) :
    cfcScore nec 0 cal = 0 := by
  unfold cfcScore
  simp

/-- Zero causal necessity forces the Causal Faithfulness Certificate to zero,
    regardless of arbitrarily high sufficiency or calibration. -/
theorem cfc_rejects_zero_necessity (suf cal : Nat) :
    cfcScore 0 suf cal = 0 := by
  unfold cfcScore
  simp

/-- Monotonicity of the Causal Faithfulness Certificate in necessity, sufficiency,
    and calibration skill. -/
theorem cfc_monotone {n₁ n₂ s₁ s₂ c₁ c₂ : Nat}
    (hn : n₁ ≤ n₂) (hs : s₁ ≤ s₂) (hc : c₁ ≤ c₂) :
    cfcScore n₁ s₁ c₁ ≤ cfcScore n₂ s₂ c₂ := by
  unfold cfcScore
  have hmin : Nat.min n₁ s₁ ≤ Nat.min n₂ s₂ := by
    simp only [Nat.min_def]
    split <;> split <;> omega
  exact Nat.mul_le_mul hmin hc

/-- Strict separation: every genuinely faithful feature (`nec > 0`, `suf > 0`, `cal > 0`)
    achieves a strictly higher certificate than any zero-sufficiency hallucination. -/
theorem cfc_strict_separation_from_hallucination
    {nec suf cal necHall calHall : Nat}
    (hn : 0 < nec) (hs : 0 < suf) (hc : 0 < cal) :
    cfcScore necHall 0 calHall < cfcScore nec suf cal := by
  rw [cfc_rejects_zero_sufficiency]
  unfold cfcScore
  have hmin : 0 < Nat.min nec suf := by
    simp only [Nat.min_def]
    split <;> omega
  exact Nat.mul_pos hmin hc

-- ============================================================================
-- Section 2: Strictly Proper Brier Regret Theorem (Exact Integer Scaling)
-- ============================================================================

/-- Exact denominator-scaled expected Brier loss for true probability `p / D`
    and reported probability `q / D`:
    `D^3 * E[Brier(Y, q/D)] = p * (D - q)^2 + (D - p) * q^2`. -/
def brierScaled (D p q : Int) : Int :=
  p * (D - q) * (D - q) + (D - p) * q * q

/-- Exact Brier Regret Decomposition Identity:
    `brierScaled D p q = brierScaled D p p + D * (p - q)^2`. -/
theorem brier_expected_decomposition (D p q : Int) :
    brierScaled D p q = brierScaled D p p + D * (p - q) * (p - q) := by
  unfold brierScaled
  grind

/-- Helper: the square of any nonzero integer is strictly positive. -/
theorem sq_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 0 < x * x := by
  rcases Int.lt_trichotomy x 0 with hlt | heq | hgt
  · have hneg : 0 < -x := by omega
    have hmul : 0 < (-x) * (-x) := Int.mul_pos hneg hneg
    have hsq : (-x) * (-x) = x * x := by rw [Int.neg_mul_neg]
    omega
  · exact absurd heq hx
  · exact Int.mul_pos hgt hgt

/-- Strictly Proper Brier Regret Theorem:
    For any positive scaling denominator `D > 0` and any misreported probability
    `q ≠ p`, the expected Brier loss strictly exceeds the truthful score by
    `D * (p - q)^2 > 0`. -/
theorem brier_strictly_proper_regret {D p q : Int} (hD : 0 < D) (hne : p ≠ q) :
    brierScaled D p p < brierScaled D p q := by
  rw [brier_expected_decomposition D p q]
  have hdiff : p - q ≠ 0 := by omega
  have hsq : 0 < (p - q) * (p - q) := sq_pos_of_ne_zero hdiff
  have hreg : 0 < D * (p - q) * (p - q) := by
    rw [Int.mul_assoc]
    exact Int.mul_pos hD hsq
  omega

/-- Unique Minimizer Theorem for Brier Scoring:
    With `D > 0`, reporting `q` achieves minimum expected Brier loss iff `q = p`. -/
theorem brier_unique_minimizer {D p q : Int} (hD : 0 < D) :
    brierScaled D p q = brierScaled D p p ↔ q = p := by
  constructor
  · intro heq
    by_cases hqp : q = p
    · exact hqp
    · have hne : p ≠ q := fun h => hqp h.symm
      have hlt := brier_strictly_proper_regret hD hne
      omega
  · intro heq
    rw [heq]

/-- Overconfident Hallucination Penalty:
    When true causal faithfulness is `p = 0` and an uncalibrated pipeline reports
    confidence `q > 0`, expected Brier loss equals `D * q^2 > 0` and is strictly
    increasing in `q`. -/
theorem brier_overconfident_hallucination_penalty {D q₁ q₂ : Int}
    (hD : 0 < D) (hq₁ : 0 < q₁) (hlt : q₁ < q₂) :
    0 < brierScaled D 0 q₁ ∧ brierScaled D 0 q₁ < brierScaled D 0 q₂ := by
  have hval : ∀ q : Int, brierScaled D 0 q = D * (q * q) := by
    intro q
    unfold brierScaled
    rw [Int.zero_mul, Int.zero_mul, Int.zero_add, Int.sub_zero, Int.mul_assoc]
  rw [hval q₁, hval q₂]
  have hsq₁ : 0 < q₁ * q₁ := Int.mul_pos hq₁ hq₁
  have hdiff : q₂ * q₂ - q₁ * q₁ = (q₂ - q₁) * (q₂ + q₁) := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm q₁ q₂]
    omega
  have hpos1 : 0 < q₂ - q₁ := by omega
  have hpos2 : 0 < q₂ + q₁ := by omega
  have hsq_lt : q₁ * q₁ < q₂ * q₂ := by
    have hprod : 0 < (q₂ - q₁) * (q₂ + q₁) := Int.mul_pos hpos1 hpos2
    omega
  constructor
  · exact Int.mul_pos hD hsq₁
  · have hmul : 0 < D * (q₂ * q₂ - q₁ * q₁) := Int.mul_pos hD (by omega)
    rw [Int.mul_sub] at hmul
    omega

-- ============================================================================
-- Section 3: Exact Finite-Dimensional Integer Vector Algebra for Splitting vs Hierarchy
-- ============================================================================

/-- Exact integer vector of dimension `n`. -/
abbrev IVec (n : Nat) := Fin n → Int

/-- Zero integer vector. -/
def vecZero {n : Nat} : IVec n := fun _ => 0

/-- Componentwise vector addition. -/
def vecAdd {n : Nat} (u v : IVec n) : IVec n := fun i => u i + v i

/-- Scalar multiplication of an integer vector. -/
def vecSmul {n : Nat} (c : Int) (u : IVec n) : IVec n := fun i => c * u i

/-- Exact finite sum of `k` terms `f 0 + ... + f (k - 1)`. -/
def finSum : (k : Nat) → (Fin k → Int) → Int
  | 0, _ => 0
  | k + 1, f => finSum k (fun i => f i.castSucc) + f (Fin.last k)

/-- Exact finite sum of `k` vectors in `IVec n`. -/
def vecFinSum {n : Nat} : (k : Nat) → (Fin k → IVec n) → IVec n
  | 0, _ => vecZero
  | k + 1, vs => vecAdd (vecFinSum k (fun i => vs i.castSucc)) (vs (Fin.last k))

/-- Exact Euclidean inner product on `IVec n`. -/
def dotProd {n : Nat} (u v : IVec n) : Int :=
  finSum n (fun i => u i * v i)

/-- Exact squared Euclidean norm on `IVec n`. -/
def normSq {n : Nat} (u : IVec n) : Int :=
  dotProd u u

/-- Exact linear downstream VJP pushforward `J • u : IVec m`. -/
def matVec {m d : Nat} (J : Fin m → IVec d) (u : IVec d) : IVec m :=
  fun r => dotProd (J r) u

theorem finSum_zero (k : Nat) : finSum k (fun _ => 0) = 0 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp [finSum, ih]

theorem finSum_add (k : Nat) (f g : Fin k → Int) :
    finSum k (fun i => f i + g i) = finSum k f + finSum k g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_smul (k : Nat) (c : Int) (f : Fin k → Int) :
    finSum k (fun i => c * f i) = c * finSum k f := by
  induction k with
  | zero => simp [finSum]
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc), Int.mul_add]

theorem finSum_congr {k : Nat} (f g : Fin k → Int) (h : ∀ i, f i = g i) :
    finSum k f = finSum k g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc),
        h (Fin.last k)]

theorem finSum_nonneg (k : Nat) (f : Fin k → Int) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ finSum k f := by
  induction k with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [finSum]
    have h1 := ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 := hf (Fin.last k)
    omega

theorem finSum_strict_part_lt_total {k : Nat} (f : Fin k → Int)
    (hpos : ∀ i, 0 < f i) (hk : 2 ≤ k) :
    ∀ i : Fin k, f i < finSum k f := by
  induction k with
  | zero => omega
  | succ k ih =>
    intro i
    cases i using Fin.lastCases with
    | last =>
      simp only [finSum]
      have hk1 : 1 ≤ k := by omega
      cases k with
      | zero => omega
      | succ k' =>
        have hprev_pos : 0 < finSum (k' + 1) (fun j => f j.castSucc) := by
          simp only [finSum]
          have hnn : 0 ≤ finSum k' (fun j => f j.castSucc.castSucc) :=
            finSum_nonneg k' _ (fun j => Int.le_of_lt (hpos j.castSucc.castSucc))
          have hlast := hpos (Fin.last k').castSucc
          omega
        omega
    | cast j =>
      simp only [finSum]
      have hlast_pos := hpos (Fin.last k)
      by_cases hk2 : 2 ≤ k
      · have hlt := ih (fun r => f r.castSucc) (fun r => hpos r.castSucc) hk2 j
        omega
      · have hk1 : k = 1 := by omega
        subst hk1
        have hj0 : j = Fin.last 0 := by
          apply Fin.ext
          have := j.isLt
          simp only [Fin.val_last]
          omega
        subst hj0
        simp only [finSum]
        have hlast_pos' := hpos (Fin.last 1)
        omega

theorem dotProd_comm {n : Nat} (u v : IVec n) : dotProd u v = dotProd v u := by
  unfold dotProd
  apply finSum_congr
  intro i
  exact Int.mul_comm (u i) (v i)

theorem dotProd_zero_right {n : Nat} (u : IVec n) : dotProd u vecZero = 0 := by
  unfold dotProd vecZero
  have h : (fun i => u i * (0 : Int)) = (fun _ => 0) := by
    funext i; exact Int.mul_zero (u i)
  rw [h]
  exact finSum_zero n

theorem dotProd_add_right {n : Nat} (u v w : IVec n) :
    dotProd u (vecAdd v w) = dotProd u v + dotProd u w := by
  unfold dotProd vecAdd
  have h : (fun i => u i * (v i + w i)) = (fun i => u i * v i + u i * w i) := by
    funext i; exact Int.mul_add (u i) (v i) (w i)
  rw [h]
  exact finSum_add n (fun i => u i * v i) (fun i => u i * w i)

theorem dotProd_add_left {n : Nat} (u v w : IVec n) :
    dotProd (vecAdd u v) w = dotProd u w + dotProd v w := by
  rw [dotProd_comm, dotProd_add_right, dotProd_comm w u, dotProd_comm w v]

theorem dotProd_smul_right {n : Nat} (u : IVec n) (c : Int) (v : IVec n) :
    dotProd u (vecSmul c v) = c * dotProd u v := by
  unfold dotProd vecSmul
  have h : (fun i => u i * (c * v i)) = (fun i => c * (u i * v i)) := by
    funext i
    rw [← Int.mul_assoc, Int.mul_comm (u i) c, Int.mul_assoc]
  rw [h]
  exact finSum_smul n c (fun i => u i * v i)

theorem dotProd_smul_left {n : Nat} (c : Int) (u v : IVec n) :
    dotProd (vecSmul c u) v = c * dotProd u v := by
  rw [dotProd_comm, dotProd_smul_right, dotProd_comm]

theorem normSq_nonneg {n : Nat} (u : IVec n) : 0 ≤ normSq u := by
  unfold normSq dotProd
  apply finSum_nonneg
  intro i
  rcases Int.lt_trichotomy (u i) 0 with hlt | heq | hgt
  · have hpos := Int.mul_pos (show 0 < -u i by omega) (show 0 < -u i by omega)
    rw [Int.neg_mul_neg] at hpos
    exact Int.le_of_lt hpos
  · rw [heq]; exact Int.le_refl 0
  · exact Int.le_of_lt (Int.mul_pos hgt hgt)

theorem normSq_smul {n : Nat} (c : Int) (u : IVec n) :
    normSq (vecSmul c u) = (c * c) * normSq u := by
  unfold normSq
  rw [dotProd_smul_left, dotProd_smul_right, ← Int.mul_assoc]

theorem normSq_add {n : Nat} (u v : IVec n) :
    normSq (vecAdd u v) = normSq u + normSq v + 2 * dotProd u v := by
  unfold normSq
  rw [dotProd_add_left, dotProd_add_right, dotProd_add_right, dotProd_comm v u]
  omega

theorem matVec_zero {m d : Nat} (J : Fin m → IVec d) :
    matVec J vecZero = vecZero := by
  funext r
  exact dotProd_zero_right (J r)

theorem matVec_add {m d : Nat} (J : Fin m → IVec d) (u v : IVec d) :
    matVec J (vecAdd u v) = vecAdd (matVec J u) (matVec J v) := by
  funext r
  exact dotProd_add_right (J r) u v

theorem matVec_smul {m d : Nat} (J : Fin m → IVec d) (c : Int) (u : IVec d) :
    matVec J (vecSmul c u) = vecSmul c (matVec J u) := by
  funext r
  exact dotProd_smul_right (J r) c u

theorem matVec_finSum {m d : Nat} (J : Fin m → IVec d) (k : Nat) (vs : Fin k → IVec d) :
    matVec J (vecFinSum k vs) = vecFinSum k (fun i => matVec J (vs i)) := by
  induction k with
  | zero => exact matVec_zero J
  | succ k ih =>
    simp only [vecFinSum]
    rw [matVec_add, ih (fun i => vs i.castSucc)]

theorem vecFinSum_smul_same {n : Nat} (k : Nat) (w : Fin k → Int) (u : IVec n) :
    vecFinSum k (fun i => vecSmul (w i) u) = vecSmul (finSum k w) u := by
  induction k with
  | zero =>
    funext r
    simp [vecFinSum, vecZero, vecSmul, finSum]
  | succ k ih =>
    simp only [vecFinSum, finSum]
    rw [ih (fun i => w i.castSucc)]
    funext r
    simp only [vecAdd, vecSmul]
    rw [Int.add_mul]

-- ============================================================================
-- Section 4: Positive-Cone Feature-Splitting Invariance & Pythagorean Hierarchy
-- ============================================================================

/-- Exact Positive-Cone VJP Collinearity Theorem (`cos_vjp = +1`):
    Splitting a parent direction `d_p` into positive-cone children `d_i = c_i • d_p`
    and `d_j = c_j • d_p` (`c_i > 0, c_j > 0`) preserves exact downstream VJP
    direction: `(⟨J d_i, J d_j⟩)^2 = ‖J d_i‖^2 · ‖J d_j‖^2` with `⟨J d_i, J d_j⟩ ≥ 0`. -/
theorem positive_cone_vjp_collinear_sq {m d : Nat} (J : Fin m → IVec d)
    (dp : IVec d) {ci cj : Int} (hci : 0 < ci) (hcj : 0 < cj) :
    let vi := matVec J (vecSmul ci dp)
    let vj := matVec J (vecSmul cj dp)
    0 ≤ dotProd vi vj ∧
    dotProd vi vj * dotProd vi vj = normSq vi * normSq vj := by
  intro vi vj
  have hvi : vi = vecSmul ci (matVec J dp) := matVec_smul J ci dp
  have hvj : vj = vecSmul cj (matVec J dp) := matVec_smul J cj dp
  have hdot : dotProd vi vj = (ci * cj) * normSq (matVec J dp) := by
    rw [hvi, hvj, dotProd_smul_left, dotProd_smul_right, ← Int.mul_assoc]
    rfl
  have hni : normSq vi = (ci * ci) * normSq (matVec J dp) := by
    rw [hvi, normSq_smul]
  have hnj : normSq vj = (cj * cj) * normSq (matVec J dp) := by
    rw [hvj, normSq_smul]
  constructor
  · rw [hdot]
    exact Int.mul_nonneg (Int.le_of_lt (Int.mul_pos hci hcj)) (normSq_nonneg (matVec J dp))
  · rw [hdot, hni, hnj]
    grind

/-- Nullspace-Jitter VJP Invariance Theorem:
    Adding arbitrary perturbations `ui, uj ∈ ker(J)` (`J ui = 0, J uj = 0`) to
    positive-cone split children leaves downstream VJP collinearity identically
    equal to `+1` (`⟨v_i, v_j⟩ ≥ 0` and `⟨v_i, v_j⟩^2 = ‖v_i‖^2 · ‖v_j‖^2`). -/
theorem positive_cone_nullspace_jitter_vjp_invariance {m d : Nat} (J : Fin m → IVec d)
    (dp ui uj : IVec d) {ci cj : Int} (hci : 0 < ci) (hcj : 0 < cj)
    (hui : matVec J ui = vecZero) (huj : matVec J uj = vecZero) :
    let vi := matVec J (vecAdd (vecSmul ci dp) ui)
    let vj := matVec J (vecAdd (vecSmul cj dp) uj)
    0 ≤ dotProd vi vj ∧
    dotProd vi vj * dotProd vi vj = normSq vi * normSq vj := by
  intro vi vj
  have hvi : vi = matVec J (vecSmul ci dp) := by
    show matVec J (vecAdd (vecSmul ci dp) ui) = matVec J (vecSmul ci dp)
    rw [matVec_add, hui]
    funext r
    simp [vecAdd, vecZero]
  have hvj : vj = matVec J (vecSmul cj dp) := by
    show matVec J (vecAdd (vecSmul cj dp) uj) = matVec J (vecSmul cj dp)
    rw [matVec_add, huj]
    funext r
    simp [vecAdd, vecZero]
  rw [hvi, hvj]
  exact positive_cone_vjp_collinear_sq J dp hci hcj

/-- Constructive Witness that Nullspace Jitter Strictly Lowers Decoder Cosine
    while Preserving Exact VJP Cosine = +1 (proving why VJP beats decoder-only). -/
theorem nullspace_jitter_lowers_decoder_cos_preserves_vjp :
    ∃ (J : Fin 1 → IVec 2) (d1 d2 : IVec 2),
      dotProd d1 d2 * dotProd d1 d2 < normSq d1 * normSq d2 ∧
      0 < dotProd (matVec J d1) (matVec J d2) ∧
      dotProd (matVec J d1) (matVec J d2) * dotProd (matVec J d1) (matVec J d2) =
        normSq (matVec J d1) * normSq (matVec J d2) := by
  let J : Fin 1 → IVec 2 := fun _ => fun i => if i.val = 0 then 1 else 0
  let d1 : IVec 2 := fun i => if i.val = 0 then 1 else 1
  let d2 : IVec 2 := fun i => if i.val = 0 then 1 else -1
  refine ⟨J, d1, d2, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide

/-- Exact `k`-Fragment Joint-Deletion Conservation Theorem:
    If parent activation `z_p • d_p` splits into `k` positive-cone fragments
    `z_i • (c_i • d_p)` whose weighted activations sum to `z_p` (`∑ z_i * c_i = z_p`),
    then the joint downstream VJP deletion effect equals the parent's exact effect:
    `∑_i J(z_i • d_i) = J(z_p • d_p)`. -/
theorem positive_cone_k_split_joint_deletion_exact {m d k : Nat}
    (J : Fin m → IVec d) (dp : IVec d) (zp : Int) (z c : Fin k → Int)
    (hsum : finSum k (fun i => z i * c i) = zp) :
    vecFinSum k (fun i => matVec J (vecSmul (z i) (vecSmul (c i) dp))) =
      matVec J (vecSmul zp dp) := by
  have hrew :
      (fun i => matVec J (vecSmul (z i) (vecSmul (c i) dp))) =
      (fun i => matVec J (vecSmul (z i * c i) dp)) := by
    funext i
    congr 1
    funext r
    simp only [vecSmul]
    exact (Int.mul_assoc (z i) (c i) (dp r)).symm
  rw [hrew, ← matVec_finSum, vecFinSum_smul_same, hsum]

/-- Strict Single-Latent Necessity Reduction Theorem:
    In any nontrivial (`k ≥ 2`) active positive-cone split (`z_i * c_i > 0` for all `i`,
    `∑ z_i * c_i = z_p`) of a causally active parent (`normSq (J d_p) > 0`),
    every single child's deletion squared VJP norm is strictly smaller than the
    parent's deletion squared VJP norm (`‖Δ_i‖^2 < ‖Δ_parent‖^2`). -/
theorem positive_cone_split_reduces_single_necessity {m d k : Nat}
    (J : Fin m → IVec d) (dp : IVec d) (zp : Int) (z c : Fin k → Int)
    (hk : 2 ≤ k)
    (hpos : ∀ i : Fin k, 0 < z i * c i)
    (hsum : finSum k (fun i => z i * c i) = zp)
    (hE : 0 < normSq (matVec J dp)) :
    ∀ i : Fin k,
      normSq (matVec J (vecSmul (z i) (vecSmul (c i) dp))) <
        normSq (matVec J (vecSmul zp dp)) := by
  intro i
  have hlt : z i * c i < zp := by
    rw [← hsum]
    exact finSum_strict_part_lt_total (fun r => z r * c r) hpos hk i
  have hpi : 0 < z i * c i := hpos i
  have hcombine : vecSmul (z i) (vecSmul (c i) dp) = vecSmul (z i * c i) dp := by
    funext r
    simp only [vecSmul]
    exact (Int.mul_assoc (z i) (c i) (dp r)).symm
  rw [hcombine, matVec_smul, matVec_smul, normSq_smul, normSq_smul]
  have hsq_diff : zp * zp - (z i * c i) * (z i * c i) =
      (zp - z i * c i) * (zp + z i * c i) := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm (z i * c i) zp]
    omega
  have hsq_pos : 0 < zp * zp - (z i * c i) * (z i * c i) := by
    rw [hsq_diff]
    exact Int.mul_pos (by omega) (by omega)
  have hmul : 0 < (zp * zp - (z i * c i) * (z i * c i)) * normSq (matVec J dp) :=
    Int.mul_pos hsq_pos hE
  rw [Int.sub_mul] at hmul
  omega

/-- Strict Co-Firing Super-Additivity of Positive-Cone Fragments:
    When two positive-cone fragments `v_1 = a_1 • v` and `v_2 = a_2 • v`
    (`a_1 > 0, a_2 > 0, ‖v‖^2 > 0`) co-fire, joint squared logit shift strictly
    exceeds the sum of individual squared shifts: `‖v_1 + v_2‖^2 > ‖v_1‖^2 + ‖v_2‖^2`. -/
theorem positive_cone_cofiring_superadditive {m : Nat} (v : IVec m)
    {a1 a2 : Int} (ha1 : 0 < a1) (ha2 : 0 < a2) (hv : 0 < normSq v) :
    normSq (vecSmul a1 v) + normSq (vecSmul a2 v) <
      normSq (vecAdd (vecSmul a1 v) (vecSmul a2 v)) := by
  rw [normSq_add, dotProd_smul_left, dotProd_smul_right]
  have hcross : 0 < a1 * (a2 * normSq v) :=
    Int.mul_pos ha1 (Int.mul_pos ha2 hv)
  unfold normSq at hcross ⊢
  omega

/-- Exact Pythagorean Causal Variance Additivity for Orthogonal Sub-Hierarchies:
    Two semantic sub-hierarchy components with orthogonal downstream VJP vectors
    (`⟨v_1, v_2⟩ = 0`) satisfy `‖v_1 + v_2‖^2 = ‖v_1‖^2 + ‖v_2‖^2`. -/
theorem orthogonal_hierarchy_pythagorean_additivity {m : Nat} (v1 v2 : IVec m)
    (horth : dotProd v1 v2 = 0) :
    normSq (vecAdd v1 v2) = normSq v1 + normSq v2 := by
  rw [normSq_add, horth]
  omega

/-- Helper: a vector orthogonal to every term in `vs` is orthogonal to `vecFinSum`. -/
theorem dotProd_vecFinSum_left {m : Nat} (k : Nat) (vs : Fin k → IVec m) (w : IVec m) :
    dotProd (vecFinSum k vs) w = finSum k (fun i => dotProd (vs i) w) := by
  induction k with
  | zero =>
    unfold vecFinSum finSum
    rw [dotProd_comm, dotProd_zero_right]
  | succ k ih =>
    simp only [vecFinSum, finSum]
    rw [dotProd_add_left, ih (fun i => vs i.castSucc)]

/-- General `k`-Component Pairwise-Orthogonal Pythagorean Additivity:
    If `k` sub-hierarchy downstream VJP vectors are pairwise orthogonal
    (`i ≠ j → ⟨v_i, v_j⟩ = 0`), then `‖∑ v_i‖^2 = ∑ ‖v_i‖^2`. -/
theorem orthogonal_k_hierarchy_pythagorean {m : Nat} (k : Nat) (vs : Fin k → IVec m)
    (horth : ∀ i j : Fin k, i ≠ j → dotProd (vs i) (vs j) = 0) :
    normSq (vecFinSum k vs) = finSum k (fun i => normSq (vs i)) := by
  induction k with
  | zero =>
    unfold vecFinSum finSum normSq
    exact dotProd_zero_right vecZero
  | succ k ih =>
    simp only [vecFinSum, finSum]
    have hcross : dotProd (vecFinSum k (fun i => vs i.castSucc)) (vs (Fin.last k)) = 0 := by
      rw [dotProd_vecFinSum_left]
      have hzero :
          (fun i : Fin k => dotProd (vs i.castSucc) (vs (Fin.last k))) =
          (fun _ => 0) := by
        funext i
        apply horth i.castSucc (Fin.last k)
        intro heq
        have hval := congrArg Fin.val heq
        simp only [Fin.val_castSucc, Fin.val_last] at hval
        omega
      rw [hzero]
      exact finSum_zero k
    rw [orthogonal_hierarchy_pythagorean_additivity _ _ hcross]
    have ih_sub := ih (fun i => vs i.castSucc) (fun i j hij => by
      apply horth i.castSucc j.castSucc
      intro heq
      apply hij
      apply Fin.ext
      have hval := congrArg Fin.val heq
      simp only [Fin.val_castSucc] at hval
      exact hval)
    rw [ih_sub]

/-- Strict Quantitative Gap Between Positive-Cone Splitting and Orthogonal Hierarchy:
    For equal-energy components (`‖v_1‖^2 = ‖v_2‖^2 = E > 0`), an identical
    positive-cone split doubles joint squared logit shift (`4 E`) compared to an
    orthogonal sub-hierarchy (`2 E`). -/
theorem splitting_vs_hierarchy_strict_gap {m : Nat} (v u1 u2 : IVec m)
    (hE1 : normSq u1 = normSq v) (hE2 : normSq u2 = normSq v)
    (horth : dotProd u1 u2 = 0) (hpos : 0 < normSq v) :
    normSq (vecAdd u1 u2) = 2 * normSq v ∧
    normSq (vecAdd v v) = 4 * normSq v ∧
    normSq (vecAdd u1 u2) < normSq (vecAdd v v) := by
  have h_orth : normSq (vecAdd u1 u2) = 2 * normSq v := by
    rw [orthogonal_hierarchy_pythagorean_additivity u1 u2 horth, hE1, hE2]
    omega
  have h_split : normSq (vecAdd v v) = 4 * normSq v := by
    rw [normSq_add]
    unfold normSq at *
    omega
  refine ⟨h_orth, h_split, ?_⟩
  omega

/-- Exact integer-scaled softmax-gauge centering operator on `IVec m`:
    `gaugeCenter v r = m * v r - ∑_{i} v i` (exact integer multiple `m` of
    `v - mean(v) • 1`, avoiding floating-point division). -/
def gaugeCenter {m : Nat} (v : IVec m) : IVec m :=
  fun r => (Int.ofNat m) * v r - finSum m v

/-- Helper: finite sum of a constant integer `c` over `m` indices equals `m * c`. -/
theorem finSum_const (m : Nat) (c : Int) :
    finSum m (fun _ => c) = (Int.ofNat m) * c := by
  induction m with
  | zero =>
    simp [finSum]
  | succ m ih =>
    simp only [finSum]
    rw [ih]
    have hcast : Int.ofNat (m + 1) = Int.ofNat m + 1 := by
      change ((m + 1 : Nat) : Int) = (m : Int) + 1
      omega
    rw [hcast, Int.add_mul, Int.one_mul]

/-- Softmax-Gauge Centering Invariance Theorem:
    Adding any constant logit offset `c • 1` (which leaves softmax probabilities
    identically unchanged) is annihilated identically by `gaugeCenter`, while
    preserving all pairwise logit margins `v a - v b` up to exact factor `m`. -/
theorem gauge_center_annihilates_constant_shift {m : Nat} (v : IVec m) (c : Int) :
    gaugeCenter (vecAdd v (fun _ => c)) = gaugeCenter v := by
  funext r
  unfold gaugeCenter vecAdd
  rw [finSum_add, finSum_const, Int.mul_add]
  dsimp only
  omega

/-- Softmax-Gauge Margin Preservation Theorem:
    `gaugeCenter` preserves exact pairwise logit differences scaled by `m`. -/
theorem gauge_center_preserves_margins {m : Nat} (v : IVec m) (a b : Fin m) :
    gaugeCenter v a - gaugeCenter v b = (Int.ofNat m) * (v a - v b) := by
  unfold gaugeCenter
  rw [Int.mul_sub]
  omega

end AutoInterpSplittingCerts
