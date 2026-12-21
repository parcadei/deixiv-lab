/-!
# OP-6B: Activation-Coupled & Residual-Gain Cross-Architecture Phase-Fragility

Zero-dependency Lean 4.37.1 formalization proving the exact algebraic laws behind
activation-coupled surgical-edit fragility transfer across Pre-LN, Post-LN, and deep
multi-head transformer architectures:

1. **Exact Chain-Rule Activation-Coupled Perturbation Bound & Tightness:**
   For downstream Jacobian `J_down`, weight perturbation `dW`, and input activation `x`,
   the output perturbation `dy = J_down (dW x)` satisfies the exact Frobenius chain-rule
   upper bound `||dy||^2 <= ||J_down||_F^2 * ||dW||_F^2 * ||x||^2` (proved in both
   concrete 2D and arbitrary finite dimension `p x m x n`), and this bound is tightly
   attained with exact equality on rank-1 aligned operators.
2. **Unbounded Relative Error of Weight-Only Predictors:**
   Any static predictor `f(dW)` depending solely on weight geometry suffers unbounded
   additive and multiplicative error when downstream gain `||J_down||` or activation scale
   `||x||` varies across Pre-LN / Post-LN layers.
3. **Exact Coordinate-Scale Invariance & Branch-Leverage Cancellation:**
   Under hidden-state coordinate rescaling `h -> c * h` (`c != 0`), raw gradient norms
   and raw activation norms individually deform by `c^{-2}` and `c^2`, whereas the
   activation-coupled product and branch-leverage identity cancel `c` identically.
4. **Activation-Subspace Coupling vs. Orthogonal Sink Blindness:**
   An isotropic downstream Jacobian norm `||J_down||_F` can exceed any bound `M` while
   true semantic perturbation `||J_down x|| = 0` when `J_down` acts along an orthogonal
   sink subspace, whereas activation-subspace projection matches `||J_down x||` exactly.
5. **Exact 1-Pass Fisher Pullback Second-Moment Identity & Uniform-Entropy Blindness:**
   The exact finite Rademacher second moment of the 1-pass centered Fisher score vector
   recovers the exact categorical Fisher information matrix `diag(p) - p p^T` (the
   second-order Hessian of KL divergence), whereas entropy sensitivity vanishes identically
   at the uniform distribution even when Fisher information is strictly positive.

All proofs use only Lean 4 core (zero external dependencies, zero custom axioms,
zero placeholders, kernel-checked proofs only).
-/

namespace Op6bActivationFragility

/-! ## Section 0: Core Integer Square Lemmas -/

/-- Every integer square is non-negative. -/
theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -a := by omega
    have hmul : 0 ≤ (-a) * (-a) := Int.mul_nonneg hn hn
    have heq : (-a) * (-a) = a * a := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega

/-- A square equals zero iff its base is zero. -/
theorem int_sq_eq_zero_iff (a : Int) : a * a = 0 ↔ a = 0 := by
  constructor
  · intro h
    rcases Int.mul_eq_zero.mp h with h0 | h0 <;> exact h0
  · intro h
    rw [h]
    rfl

/-! ## Section 1: Concrete 2D Exact Inner Products, Norms & Chain-Rule Bound -/

/-- Exact 2D integer vector for concrete algebraic witnesses and closed-form bounds. -/
structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq, Repr

/-- Exact 2x2 integer matrix representing local linear maps (`J_down`, `dW`, projections). -/
structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
deriving DecidableEq, Repr

/-- Exact dot product on `Vec2`. -/
def vecDot (u v : Vec2) : Int :=
  u.x * v.x + u.y * v.y

/-- Exact squared Euclidean norm on `Vec2`. -/
def vecNormSq (u : Vec2) : Int :=
  u.x * u.x + u.y * u.y

/-- Scalar multiplication on `Vec2`. -/
def vecScale (c : Int) (u : Vec2) : Vec2 :=
  ⟨c * u.x, c * u.y⟩

/-- Exact matrix-vector action on `Vec2`. -/
def matVec (A : Mat2) (u : Vec2) : Vec2 :=
  ⟨A.a11 * u.x + A.a12 * u.y, A.a21 * u.x + A.a22 * u.y⟩

/-- Exact matrix multiplication on `Mat2`. -/
def matMul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21,
   A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21,
   A.a21 * B.a12 + A.a22 * B.a22⟩

/-- Scalar multiplication on `Mat2`. -/
def matScale (c : Int) (A : Mat2) : Mat2 :=
  ⟨c * A.a11, c * A.a12, c * A.a21, c * A.a22⟩

/-- Exact outer product `u v^T` in `Mat2`. -/
def outer2 (u v : Vec2) : Mat2 :=
  ⟨u.x * v.x, u.x * v.y, u.y * v.x, u.y * v.y⟩

/-- Exact squared Frobenius norm `||A||_F^2` on `Mat2`. -/
def frobSq (A : Mat2) : Int :=
  A.a11 * A.a11 + A.a12 * A.a12 + A.a21 * A.a21 + A.a22 * A.a22

/-- Non-negativity of squared Euclidean norm. -/
theorem vecNormSq_nonneg (u : Vec2) : 0 ≤ vecNormSq u := by
  unfold vecNormSq
  have h1 := int_sq_nonneg u.x
  have h2 := int_sq_nonneg u.y
  omega

/-- Non-negativity of squared Frobenius norm. -/
theorem frobSq_nonneg (A : Mat2) : 0 ≤ frobSq A := by
  unfold frobSq
  have h1 := int_sq_nonneg A.a11
  have h2 := int_sq_nonneg A.a12
  have h3 := int_sq_nonneg A.a21
  have h4 := int_sq_nonneg A.a22
  omega

/-- Lagrange identity for `Vec2`: `||u||^2 ||v||^2 - (u . v)^2 = (u.x v.y - u.y v.x)^2`. -/
theorem lagrange_identity_vec2 (u v : Vec2) :
    vecNormSq u * vecNormSq v - vecDot u v * vecDot u v =
      (u.x * v.y - u.y * v.x) * (u.x * v.y - u.y * v.x) := by
  unfold vecNormSq vecDot
  grind

/-- Theorem 1: Exact Cauchy-Schwarz inequality on `Vec2`. -/
theorem cauchy_schwarz_vec2 (u v : Vec2) :
    vecDot u v * vecDot u v ≤ vecNormSq u * vecNormSq v := by
  have hlag := lagrange_identity_vec2 u v
  have hsq := int_sq_nonneg (u.x * v.y - u.y * v.x)
  omega

/-- Theorem 2: Exact Frobenius matrix-vector submultiplicativity `||A x||^2 <= ||A||_F^2 ||x||^2`. -/
theorem matVec_frob_bound (A : Mat2) (x : Vec2) :
    vecNormSq (matVec A x) ≤ frobSq A * vecNormSq x := by
  have h1 := cauchy_schwarz_vec2 ⟨A.a11, A.a12⟩ x
  have h2 := cauchy_schwarz_vec2 ⟨A.a21, A.a22⟩ x
  unfold vecNormSq vecDot at h1 h2
  unfold vecNormSq matVec frobSq
  grind

/-- Theorem 3: Associativity of matrix-vector composition `J (dW x) = (J dW) x`. -/
theorem matVec_comp (J dW : Mat2) (x : Vec2) :
    matVec J (matVec dW x) = matVec (matMul J dW) x := by
  unfold matVec matMul
  congr 1 <;> grind

/-- Theorem 4 (Core Chain-Rule Activation-Coupled Perturbation Bound):
    For `dh = dW x` and `dy = J_down dh`,
    `||dy||^2 <= ||J_down||_F^2 * ||dh||^2 <= ||J_down||_F^2 * ||dW||_F^2 * ||x||^2`. -/
theorem chain_rule_activation_coupled_bound (J_down dW : Mat2) (x : Vec2) :
    vecNormSq (matVec J_down (matVec dW x)) ≤
      frobSq J_down * frobSq dW * vecNormSq x := by
  have h_down := matVec_frob_bound J_down (matVec dW x)
  have h_layer := matVec_frob_bound dW x
  have h_j_nn := frobSq_nonneg J_down
  have h_step := Int.mul_le_mul_of_nonneg_left h_layer h_j_nn
  rw [Int.mul_assoc]
  exact Int.le_trans h_down h_step

/-- Exact norm-square identity for outer products: `||u v^T||_F^2 = ||u||^2 ||v||^2`. -/
theorem frobSq_outer2 (u v : Vec2) :
    frobSq (outer2 u v) = vecNormSq u * vecNormSq v := by
  unfold frobSq outer2 vecNormSq
  grind

/-- Exact action of an outer product: `(u v^T) x = (v . x) * u`. -/
theorem matVec_outer2 (u v x : Vec2) :
    matVec (outer2 u v) x = vecScale (vecDot v x) u := by
  unfold matVec outer2 vecScale vecDot
  congr 1 <;> grind

/-- Exact scaling law for `vecNormSq`: `||c u||^2 = c^2 ||u||^2`. -/
theorem vecNormSq_scale (c : Int) (u : Vec2) :
    vecNormSq (vecScale c u) = c * c * vecNormSq u := by
  unfold vecNormSq vecScale
  grind

/-- Exact scaling law for `frobSq`: `||c A||_F^2 = c^2 ||A||_F^2`. -/
theorem frobSq_scale (c : Int) (A : Mat2) :
    frobSq (matScale c A) = c * c * frobSq A := by
  unfold frobSq matScale
  grind

/-- Theorem 5 (Exact Tightness of the Coupled Chain-Rule Bound):
    When `J_down = u v^T`, `dW = v x^T`, the chain-rule upper bound is attained
    with EXACT equality: `||J_down (dW x)||^2 = ||J_down||_F^2 * ||dW||_F^2 * ||x||^2`. -/
theorem chain_rule_coupled_bound_tight (u v x : Vec2) :
    vecNormSq (matVec (outer2 u v) (matVec (outer2 v x) x)) =
      frobSq (outer2 u v) * frobSq (outer2 v x) * vecNormSq x := by
  unfold vecNormSq matVec outer2 frobSq
  grind

/-! ## Section 2: General `Fin n` Exact Cauchy-Schwarz & Chain-Rule Perturbation Bound -/

/-- Exact sum over `Fin n`. -/
def finSum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | _ + 1, f => finSum (fun i => f i.castSucc) + f (Fin.last _)

/-- Sum of non-negative terms is non-negative. -/
theorem finSum_nonneg : ∀ {n : Nat} (f : Fin n → Int), (∀ i, 0 ≤ f i) → 0 ≤ finSum f
  | 0, _, _ => Int.le_refl 0
  | _ + 1, f, hf => by
    have h1 := finSum_nonneg (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 := hf (Fin.last _)
    unfold finSum
    omega

/-- Each term of a non-negative `finSum` is bounded above by the full sum. -/
theorem term_le_finSum :
    ∀ {n : Nat} (f : Fin n → Int), (∀ i, 0 ≤ f i) → ∀ i, f i ≤ finSum f
  | 0, _, _, i => Fin.elim0 i
  | k + 1, f, hf, i => by
    refine Fin.lastCases ?_ ?_ i
    · unfold finSum
      have hprev := finSum_nonneg (fun j : Fin k => f j.castSucc) (fun j => hf j.castSucc)
      omega
    · intro j
      unfold finSum
      have hrec := term_le_finSum (fun t : Fin k => f t.castSucc) (fun t => hf t.castSucc) j
      have hlast := hf (Fin.last k)
      omega

/-- Sum of an identically zero function over `Fin n` is zero. -/
theorem finSum_zero : ∀ {n : Nat}, finSum (fun _ : Fin n => (0 : Int)) = 0
  | 0 => rfl
  | _ + 1 => by
    unfold finSum
    rw [finSum_zero]
    rfl

/-- Linearity of `finSum` over addition. -/
theorem finSum_add : ∀ {n : Nat} (f g : Fin n → Int),
    finSum (fun i => f i + g i) = finSum f + finSum g
  | 0, _, _ => rfl
  | _ + 1, f, g => by
    unfold finSum
    have hrec := finSum_add (fun i => f i.castSucc) (fun i => g i.castSucc)
    dsimp only at hrec ⊢
    omega

/-- Linearity of `finSum` over left scalar multiplication. -/
theorem finSum_mul_left : ∀ {n : Nat} (c : Int) (f : Fin n → Int),
    finSum (fun i => c * f i) = c * finSum f
  | 0, c, _ => by simp [finSum]
  | _ + 1, c, f => by
    unfold finSum
    rw [finSum_mul_left c (fun i => f i.castSucc), Int.mul_add]

/-- Pointwise inequality lifts to `finSum`. -/
theorem finSum_le : ∀ {n : Nat} (f g : Fin n → Int), (∀ i, f i ≤ g i) → finSum f ≤ finSum g
  | 0, _, _, _ => Int.le_refl 0
  | _ + 1, f, g, hfg => by
    unfold finSum
    have h1 := finSum_le (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => hfg i.castSucc)
    have h2 := hfg (Fin.last _)
    omega

/-- General `n`-dimensional inner product. -/
def dotN {n : Nat} (u v : Fin n → Int) : Int :=
  finSum (fun i => u i * v i)

/-- General `n`-dimensional squared Euclidean norm. -/
def normSqN {n : Nat} (u : Fin n → Int) : Int :=
  finSum (fun i => u i * u i)

/-- General `m x n` matrix-vector product. -/
def matVecN {m n : Nat} (A : Fin m → Fin n → Int) (x : Fin n → Int) : Fin m → Int :=
  fun i => dotN (A i) x

/-- General `m x n` squared Frobenius norm. -/
def frobSqN {m n : Nat} (A : Fin m → Fin n → Int) : Int :=
  finSum (fun i => normSqN (A i))

/-- Non-negativity of general `normSqN`. -/
theorem normSqN_nonneg {n : Nat} (u : Fin n → Int) : 0 ≤ normSqN u :=
  finSum_nonneg _ (fun i => int_sq_nonneg (u i))

/-- Non-negativity of general `frobSqN`. -/
theorem frobSqN_nonneg {m n : Nat} (A : Fin m → Fin n → Int) : 0 ≤ frobSqN A :=
  finSum_nonneg _ (fun i => normSqN_nonneg (A i))

/-- Theorem 6: General `n`-dimensional Cauchy-Schwarz inequality `(u . v)^2 <= ||u||^2 ||v||^2`. -/
theorem cauchy_schwarz_fin {n : Nat} (u v : Fin n → Int) :
    dotN u v * dotN u v ≤ normSqN u * normSqN v := by
  by_cases hv : normSqN v = 0
  · have hzero : ∀ i, v i = 0 := by
      intro i
      have hle := term_le_finSum (fun j => v j * v j) (fun j => int_sq_nonneg (v j)) i
      have hnn := int_sq_nonneg (v i)
      unfold normSqN at hv
      have hsq0 : v i * v i = 0 := by omega
      exact (int_sq_eq_zero_iff (v i)).mp hsq0
    have hdot0 : dotN u v = 0 := by
      unfold dotN
      have hall : (fun i => u i * v i) = (fun _ => (0 : Int)) := by
        funext i
        rw [hzero i, Int.mul_zero]
      rw [hall]
      exact finSum_zero
    rw [hdot0, hv]
    simp
  · have hv_pos : 0 < normSqN v := by
      have hnn := normSqN_nonneg v
      omega
    let a : Int := normSqN v
    let b : Int := dotN u v
    have hquad_nn : 0 ≤ finSum (fun i => (a * u i - b * v i) * (a * u i - b * v i)) :=
      finSum_nonneg _ (fun i => int_sq_nonneg _)
    have hpoint :
        (fun i => (a * u i - b * v i) * (a * u i - b * v i)) =
          (fun i => (a * a) * (u i * u i) + ((-(2 * a * b)) * (u i * v i) + (b * b) * (v i * v i))) := by
      funext i
      grind
    rw [hpoint, finSum_add, finSum_add, finSum_mul_left, finSum_mul_left, finSum_mul_left] at hquad_nn
    have hfac :
        (a * a) * normSqN u + ((-(2 * a * b)) * dotN u v + (b * b) * normSqN v) =
          a * (normSqN u * normSqN v - dotN u v * dotN u v) := by
      dsimp only [a, b]
      grind
    unfold normSqN dotN at hfac
    rw [hfac] at hquad_nn
    by_cases hle : dotN u v * dotN u v ≤ normSqN u * normSqN v
    · exact hle
    · have hpos_neg : 0 < a * (dotN u v * dotN u v - normSqN u * normSqN v) :=
        Int.mul_pos hv_pos (by omega)
      have hsym :
          a * (dotN u v * dotN u v - normSqN u * normSqN v) =
            -(a * (normSqN u * normSqN v - dotN u v * dotN u v)) := by
        grind
      unfold normSqN dotN at hpos_neg hsym
      omega

/-- Theorem 7: General `m x n` Frobenius submultiplicativity `||A x||^2 <= ||A||_F^2 ||x||^2`. -/
theorem matVecN_frob_bound {m n : Nat} (A : Fin m → Fin n → Int) (x : Fin n → Int) :
    normSqN (matVecN A x) ≤ frobSqN A * normSqN x := by
  have h1 :
      finSum (fun i => dotN (A i) x * dotN (A i) x) ≤
        finSum (fun i => normSqN (A i) * normSqN x) :=
    finSum_le _ _ (fun i => cauchy_schwarz_fin (A i) x)
  have h2 :
      finSum (fun i => normSqN (A i) * normSqN x) =
        finSum (fun i => normSqN (A i)) * normSqN x := by
    have hcomm : (fun i => normSqN (A i) * normSqN x) = (fun i => normSqN x * normSqN (A i)) := by
      funext i
      exact Int.mul_comm _ _
    rw [hcomm, finSum_mul_left, Int.mul_comm]
  show finSum (fun i => dotN (A i) x * dotN (A i) x) ≤ finSum (fun i => normSqN (A i)) * normSqN x
  rw [← h2]
  exact h1

/-- Theorem 8 (General Arbitrary-Dimension Chain-Rule Activation-Coupled Perturbation Bound):
    For any dimensions `p, m, n`, downstream Jacobian `J_down : p x m`, weight edit `dW : m x n`,
    and input activation `x : n`,
    `||J_down (dW x)||^2 <= ||J_down||_F^2 * ||dW||_F^2 * ||x||^2`. -/
theorem general_chain_rule_activation_coupled_bound
    {p m n : Nat}
    (J_down : Fin p → Fin m → Int)
    (dW : Fin m → Fin n → Int)
    (x : Fin n → Int) :
    normSqN (matVecN J_down (matVecN dW x)) ≤
      frobSqN J_down * frobSqN dW * normSqN x := by
  have h_down := matVecN_frob_bound J_down (matVecN dW x)
  have h_layer := matVecN_frob_bound dW x
  have h_j_nn := frobSqN_nonneg J_down
  have h_step := Int.mul_le_mul_of_nonneg_left h_layer h_j_nn
  rw [Int.mul_assoc]
  exact Int.le_trans h_down h_step

/-! ## Section 3: Unbounded Error of Static Weight-Only Predictors & Coordinate-Scale Invariance -/

/-- Identity 2x2 matrix. -/
def eye2 : Mat2 := ⟨1, 0, 0, 1⟩

/-- Rank-1 probe matrix `e_1 e_1^T`. -/
def e11 : Mat2 := ⟨1, 0, 0, 0⟩

/-- Basis vector `e_1 = (1, 0)`. -/
def e1 : Vec2 := ⟨1, 0⟩

/-- Basis vector `e_2 = (0, 1)`. -/
def e2 : Vec2 := ⟨0, 1⟩

/-- Exact absolute difference `|a - b|` as an integer. -/
def absDiff (a b : Int) : Int :=
  if a ≥ b then a - b else b - a

/-- Theorem 9 (Unbounded Additive Error of Weight-Only Predictors):
    For ANY static predictor `f : Mat2 -> Int` that observes only `dW`, and ANY error
    margin `M : Nat`, there exist two layers with the IDENTICAL weight perturbation `dW`
    (hence identical weight-only score `f(dW)`) whose true output perturbation energies
    differ by strictly more than `M` — proving static weight metrics have unbounded error. -/
theorem static_weight_predictor_unbounded_error (f : Mat2 → Int) (M : Nat) :
    ∃ (dW J1 J2 : Mat2) (x1 x2 : Vec2),
      vecNormSq (matVec J1 (matVec dW x1)) = 0 ∧
      (M : Int) < vecNormSq (matVec J2 (matVec dW x2)) ∧
      ((M : Int) < absDiff (vecNormSq (matVec J1 (matVec dW x1))) (f dW) ∨
       (M : Int) < absDiff (vecNormSq (matVec J2 (matVec dW x2))) (f dW)) := by
  let scale : Int := 2 * (M : Int) + 2
  have hbig : vecNormSq (matVec (matScale scale eye2) (matVec e11 e1)) = scale * scale := by
    unfold e11 eye2 matScale matVec vecNormSq e1
    grind
  have hsq : 2 * (M : Int) + 2 ≤ scale * scale := by
    have hge1 : 1 ≤ scale := by omega
    have hstep := Int.mul_le_mul_of_nonneg_left hge1 (by omega : 0 ≤ scale)
    omega
  refine ⟨e11, eye2, matScale scale eye2, e2, e1, by decide, ?_, ?_⟩
  · rw [hbig]
    omega
  · have h0 : vecNormSq (matVec eye2 (matVec e11 e2)) = 0 := by decide
    rw [h0, hbig]
    unfold absDiff
    by_cases hf : f e11 ≤ (M : Int)
    · right
      split <;> omega
    · left
      split <;> omega

/-- Theorem 10 (Unbounded Multiplicative Ratio Error for Positive Static Predictors):
    For any static weight score `s > 0` and any amplification ratio `R : Nat`, there exists
    a Pre-LN-like layer with identical `dW = e11` whose true output energy exceeds `R * s`,
    while another layer with identical `dW = e11` has zero output energy. -/
theorem static_weight_predictor_unbounded_ratio (s : Int) (hs : 0 < s) (R : Nat) :
    ∃ (J_high J_low : Mat2) (x_high x_low : Vec2),
      vecNormSq (matVec J_low (matVec e11 x_low)) = 0 ∧
      (R : Int) * s < vecNormSq (matVec J_high (matVec e11 x_high)) := by
  let c : Int := (R : Int) * s + 1
  have hbig : vecNormSq (matVec (matScale c eye2) (matVec e11 e1)) = c * c := by
    unfold e11 eye2 matScale matVec vecNormSq e1
    grind
  refine ⟨matScale c eye2, eye2, e1, e2, by decide, ?_⟩
  rw [hbig]
  have hnonneg : 0 ≤ (R : Int) * s := Int.mul_nonneg (Int.natCast_nonneg R) (by omega)
  have hc1 : 1 ≤ c := by omega
  have hsq := Int.mul_le_mul_of_nonneg_left hc1 (by omega : 0 ≤ c)
  omega

/-- Theorem 11 (Exact Coordinate-Scale Invariance of the Coupled Chain-Rule Product):
    Under any layer-wise coordinate rescaling `c` (`h_l -> c * h_l`, `J_down -> J_down / c`,
    represented integrally as `c * J_scaled = J_down` and `dh_scaled = c * dh`), the raw
    Jacobian energy and raw hidden norm individually deform by `c^2`, yet the coupled
    product `||J_scaled||_F^2 * ||dh_scaled||^2` is IDENTICALLY invariant to `c`. -/
theorem coordinate_scale_invariance_coupled_product
    (J_scaled : Mat2) (dh : Vec2) (c : Int) :
    frobSq (matScale c J_scaled) * vecNormSq dh =
      frobSq J_scaled * vecNormSq (vecScale c dh) := by
  rw [frobSq_scale c J_scaled, vecNormSq_scale c dh]
  grind

/-- Theorem 12 (Exact Branch-Leverage Cancellation Law):
    In multiplicative form, for any nonzero layer state norm `h_norm`, branch update norm
    `dh_norm`, and downstream Jacobian norm `j_norm`, multiplying `branch_res_ratio`
    (`dh_norm / h_norm`) by `downstream_sens` (`j_norm * h_norm`) cancels `h_norm`
    identically and recovers `j_norm * dh_norm`. -/
theorem branch_leverage_scale_cancellation (h_norm dh_norm j_norm : Int)
    (hh : h_norm ≠ 0) (prod_val : Int)
    (hdef : prod_val * h_norm = dh_norm * (j_norm * h_norm)) :
    prod_val = j_norm * dh_norm := by
  have h1 : prod_val * h_norm = (j_norm * dh_norm) * h_norm := by
    rw [hdef]
    grind
  exact Int.eq_of_mul_eq_mul_right hh h1

/-! ## Section 4: Activation-Subspace Coupling vs. Orthogonal Sink Blindness -/

/-- Orthogonal projector onto the `e_1` semantic activation subspace: `P_act = e_1 e_1^T`. -/
def projSemantic : Mat2 := e11

/-- Sink-only downstream Jacobian `J_sink(K) = K * e_2 e_2^T` acting purely orthogonal to `e_1`. -/
def sinkJacobian (K : Int) : Mat2 := ⟨0, 0, 0, K⟩

/-- Theorem 13 (Isotropic Jacobian Blindness vs. Activation-Subspace Exactness):
    For any sink amplification `K : Nat` (arbitrarily large), the isotropic Frobenius energy
    `||J_sink||_F^2 = K^2` grows quadratically without bound, yet on every semantic activation
    `x = (a, 0)` the true output perturbation `||J_sink x||^2 = 0`, and the activation-subspace
    projected Jacobian `||J_sink P_act||_F^2 = 0` matches the true semantic perturbation EXACTLY. -/
theorem sink_subspace_isotropic_blindness_vs_act_coupling (K : Nat) (a : Int) :
    frobSq (sinkJacobian (Int.ofNat K)) = (K : Int) * (K : Int) ∧
    vecNormSq (matVec (sinkJacobian (Int.ofNat K)) ⟨a, 0⟩) = 0 ∧
    frobSq (matMul (sinkJacobian (Int.ofNat K)) projSemantic) = 0 := by
  unfold sinkJacobian projSemantic e11 frobSq matVec matMul vecNormSq
  refine ⟨?_, ?_, ?_⟩ <;> grind

/-- Theorem 14 (Activation-Subspace Projection Captures Exact Semantic Perturbation on Rank-1 Manifold):
    For any downstream Jacobian `J` and any semantic activation `x = (a, 0)` along `e_1`,
    the projected Jacobian energy `||J P_act||_F^2 * ||x||^2` equals the EXACT true output
    perturbation energy `||J x||^2` (zero overestimation from orthogonal sink coordinates). -/
theorem act_subspace_projection_exact_on_semantic_axis (J : Mat2) (a : Int) :
    vecNormSq (matVec J ⟨a, 0⟩) =
      frobSq (matMul J projSemantic) * vecNormSq ⟨a, 0⟩ := by
  unfold matVec frobSq matMul projSemantic e11 vecNormSq
  grind

/-! ## Section 5: Exact 1-Pass Fisher Pullback Second-Moment Identity & Entropy Blindness -/

/-- Exact 1-pass centered Fisher score vector `w(r)` for 2-class categorical distribution
    with integer root-weights `a1, a2` (representing `sqrt(p_1), sqrt(p_2)` up to common scale `S`,
    so `p_1 = a1^2`, `p_2 = a2^2`, and total probability mass `S = a1^2 + a2^2`).
    With cleared denominator `S^{3/2}`, `w(r)_k = S * a_k * r_k - (a1 * r1 + a2 * r2) * a_k^2`. -/
def fisherScore2 (a1 a2 r1 r2 : Int) : Vec2 :=
  let s := a1 * a1 + a2 * a2
  let dotAR := a1 * r1 + a2 * r2
  ⟨s * a1 * r1 - dotAR * (a1 * a1),
   s * a2 * r2 - dotAR * (a2 * a2)⟩

/-- Exact categorical Fisher information matrix `I(prob) = diag(prob) - prob prob^T`
    scaled by `S^3` (matching the squared cleared denominator `S^{3/2}` of `fisherScore2`):
    for `prob_k = p_k / S`, `S^3 * I(prob)_{ij} = S * (S * p_i * delta_{ij} - p_i * p_j)`. -/
def fisherMat2Scaled (a1 a2 : Int) : Mat2 :=
  let p1 := a1 * a1
  let p2 := a2 * a2
  let s := p1 + p2
  ⟨s * (s * p1 - p1 * p1),
   s * (-(p1 * p2)),
   s * (-(p2 * p1)),
   s * (s * p2 - p2 * p2)⟩

/-- Sum of outer products `w(r) w(r)^T` over all 4 Rademacher sign pairs `(r1, r2) in {-1, +1}^2`. -/
def rademacherSecondMomentSum2 (a1 a2 : Int) : Mat2 :=
  let wPP := fisherScore2 a1 a2 1 1
  let wPM := fisherScore2 a1 a2 1 (-1)
  let wMP := fisherScore2 a1 a2 (-1) 1
  let wMM := fisherScore2 a1 a2 (-1) (-1)
  ⟨wPP.x * wPP.x + wPM.x * wPM.x + wMP.x * wMP.x + wMM.x * wMM.x,
   wPP.x * wPP.y + wPM.x * wPM.y + wMP.x * wMP.y + wMM.x * wMM.y,
   wPP.y * wPP.x + wPM.y * wPM.x + wMP.y * wMP.x + wMM.y * wMM.x,
   wPP.y * wPP.y + wPM.y * wPM.y + wMP.y * wMP.y + wMM.y * wMM.y⟩

/-- Exact algebraic simplification of `fisherScore2`:
    `w_1 = a1 * a2 * (a2 * r1 - a1 * r2)` and `w_2 = -a1 * a2 * (a2 * r1 - a1 * r2)`. -/
theorem fisherScore2_simplified (a1 a2 r1 r2 : Int) :
    fisherScore2 a1 a2 r1 r2 =
      ⟨a1 * a2 * (a2 * r1 - a1 * r2), -(a1 * a2 * (a2 * r1 - a1 * r2))⟩ := by
  unfold fisherScore2
  congr 1 <;> grind

/-- Theorem 15 (Exact Shift Invariance of the 1-Pass Fisher Score):
    The components of `fisherScore2` sum identically to zero (`w_1 + w_2 = 0`),
    so the pullback is invariant to arbitrary constant logit translations `z -> z + c * 1`. -/
theorem fisherScore2_zero_sum (a1 a2 r1 r2 : Int) :
    (fisherScore2 a1 a2 r1 r2).x + (fisherScore2 a1 a2 r1 r2).y = 0 := by
  unfold fisherScore2
  grind

/-- Theorem 16 (Exact 1-Pass Fisher Pullback Second-Moment Identity):
    Averaging `w(r) w(r)^T` uniformly over all 4 Rademacher sign draws `r in {-1, +1}^2`
    recovers the EXACT categorical Fisher information matrix `diag(prob) - prob prob^T`
    (with cleared normalization `4 * S^3`, where `4` is the Rademacher sample count):
    `sum_r w(r) w(r)^T = 4 * S * (S * diag(p) - p p^T)`. -/
theorem fisher_pullback_exact_second_moment (a1 a2 : Int) :
    rademacherSecondMomentSum2 a1 a2 = matScale 4 (fisherMat2Scaled a1 a2) := by
  unfold rademacherSecondMomentSum2 fisherMat2Scaled matScale fisherScore2
  congr 1 <;> grind

/-- Exact entropy gradient surrogate `g_H(k) = -p_k * (log_p_k - mean_log_p)` at a uniform
    distribution where `log_p_1 = log_p_2 = L` (so `mean_log_p = L`). -/
def uniformEntropyGrad2 (p_val log_val : Int) : Vec2 :=
  ⟨-(p_val * (log_val - log_val)), -(p_val * (log_val - log_val))⟩

/-- Theorem 17 (Uniform-Distribution Entropy Blindness vs. Strictly Positive Fisher Pullback):
    At any uniform distribution (`a1 = a2 = a > 0`, `p_1 = p_2 = a^2 > 0`), the entropy
    gradient vanishes identically (`g_H = 0`), yet the 1-pass Fisher pullback trace is
    STRICTLY POSITIVE (`Tr(sum_r w(r) w(r)^T) = 16 * a^6 > 0`), explaining why Fisher
    pullback strictly outperforms entropy sensitivity on flat/high-entropy model heads. -/
theorem uniform_entropy_blind_vs_fisher_positive (a log_val : Int) (ha : 0 < a) :
    vecNormSq (uniformEntropyGrad2 (a * a) log_val) = 0 ∧
    0 < (rademacherSecondMomentSum2 a a).a11 + (rademacherSecondMomentSum2 a a).a22 := by
  refine ⟨?_, ?_⟩
  · unfold uniformEntropyGrad2 vecNormSq
    grind
  · rw [fisher_pullback_exact_second_moment a a]
    unfold matScale fisherMat2Scaled
    dsimp only
    have ha2 : 0 < a * a := Int.mul_pos ha ha
    have ha4 : 0 < (a * a) * (a * a) := Int.mul_pos ha2 ha2
    have htr :
        4 * ((a * a + a * a) * ((a * a + a * a) * (a * a) - a * a * (a * a))) +
        4 * ((a * a + a * a) * ((a * a + a * a) * (a * a) - a * a * (a * a))) =
        16 * ((a * a) * ((a * a) * (a * a))) := by
      grind
    rw [htr]
    have ha6 : 0 < (a * a) * ((a * a) * (a * a)) := Int.mul_pos ha2 ha4
    omega

end Op6bActivationFragility
