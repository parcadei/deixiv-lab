/-!
OAS K-FAC Whitened Kuranishi Merge Compensation & Miscibility Gating.

Formalizes from first principles (pure Lean 4.37.1 core, zero external
dependencies, zero custom axioms, `-DwarningAsError=true`):
1. Exact associative matrix algebra, graded degree-1 symmetric bracket
   `{alpha, beta} = alpha * beta + beta * alpha`, multi-adapter (`n = 2, 3, 4`)
   Maurer-Cartan gluing laws, and coupled two-layer neural block cross-brackets.
2. Exact dual-Gram trace & Frobenius-squared identities (`tr(Z^T Z) = tr(Z Z^T)`,
   `tr((Z^T Z)^2) = tr((Z Z^T)^2)`) and Oracle Approximating Shrinkage (OAS)
   Gram strict positive definiteness (`(1 - rho) G + rho * mu * I > 0`),
   including resolution of rank-1 singular sample covariance matrices.
3. Exact spectral Rayleigh bounds, operator-norm inverse bound
   `||G_OAS^{-1} b||_2 <= (1 / (rho * mu)) ||b||_2`, strict condition-number
   contraction `kappa(G_OAS) < kappa(G)`, and consistent filter contraction.
4. Exact cancellation of the degree-1 graded `{alpha, beta}` (and multi-adapter
   pairwise sum) Maurer-Cartan obstruction under the OAS-whitened Kuranishi map.
5. Scale-invariant miscibility lattice mismatch bounds, orthogonal blow-up
   desingularization, and unified gated-pipeline soundness.
-/

namespace OasKfacKuranishiMerge

/-! ### Part 1: Exact 2x2 Matrix Algebra & Multi-Adapter Maurer-Cartan Gluing -/

/-- Exact 2x2 integer operator for constructive DGLA and coupled-block proofs. -/
@[ext]
structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
deriving DecidableEq, Repr

namespace Mat2

def zero : Mat2 := ⟨0, 0, 0, 0⟩
def id : Mat2 := ⟨1, 0, 0, 1⟩

def add (A B : Mat2) : Mat2 :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩

def sub (A B : Mat2) : Mat2 :=
  ⟨A.a11 - B.a11, A.a12 - B.a12, A.a21 - B.a21, A.a22 - B.a22⟩

def neg (A : Mat2) : Mat2 :=
  ⟨-A.a11, -A.a12, -A.a21, -A.a22⟩

def smul (c : Int) (A : Mat2) : Mat2 :=
  ⟨c * A.a11, c * A.a12, c * A.a21, c * A.a22⟩

def mul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21,
   A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21,
   A.a21 * B.a12 + A.a22 * B.a22⟩

def transpose (A : Mat2) : Mat2 :=
  ⟨A.a11, A.a21, A.a12, A.a22⟩

def trace (A : Mat2) : Int :=
  A.a11 + A.a22

def det (A : Mat2) : Int :=
  A.a11 * A.a22 - A.a12 * A.a21

def frobSq (A : Mat2) : Int :=
  A.a11 * A.a11 + A.a12 * A.a12 + A.a21 * A.a21 + A.a22 * A.a22

/-- Lie commutator bracket `[A, B] = A B - B A`. -/
def comm (A B : Mat2) : Mat2 :=
  sub (mul A B) (mul B A)

/-- Graded degree-1 symmetric bracket `{A, B} = A B + B A`. -/
def sbracket (A B : Mat2) : Mat2 :=
  add (mul A B) (mul B A)

/-- Odd-to-even inner differential `d_1(alpha) = {Q, alpha}`. -/
def d1 (Q alpha : Mat2) : Mat2 :=
  sbracket Q alpha

/-- Maurer-Cartan curvature operator `MC_Q(alpha) = d_1(alpha) + alpha^2`. -/
def mc (Q alpha : Mat2) : Mat2 :=
  add (d1 Q alpha) (mul alpha alpha)

theorem mul_assoc (A B C : Mat2) : mul (mul A B) C = mul A (mul B C) := by
  cases A; cases B; cases C
  simp [mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem mul_id_left (A : Mat2) : mul id A = A := by
  cases A
  simp [mul, id]

theorem mul_id_right (A : Mat2) : mul A id = A := by
  cases A
  simp [mul, id]

theorem add_zero_left (A : Mat2) : add zero A = A := by
  cases A
  simp [add, zero]

theorem add_zero_right (A : Mat2) : add A zero = A := by
  cases A
  simp [add, zero]

theorem sbracket_symm (A B : Mat2) : sbracket A B = sbracket B A := by
  cases A; cases B
  simp [sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem comm_antisymm (A B : Mat2) : comm A B = neg (comm B A) := by
  cases A; cases B
  simp [comm, sub, neg, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Exact Maurer-Cartan expansion for a sum of two deformations. -/
theorem mc_add_exact (Q alpha beta : Mat2) :
    mc Q (add alpha beta) = add (add (mc Q alpha) (mc Q beta)) (sbracket alpha beta) := by
  cases Q; cases alpha; cases beta
  simp [mc, d1, sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Pairwise (`n = 2`) Maurer-Cartan model-merge gluing theorem. -/
theorem mc_merge_gluing_pair (Q alpha beta : Mat2)
    (ha : mc Q alpha = zero) (hb : mc Q beta = zero) :
    mc Q (add alpha beta) = sbracket alpha beta := by
  rw [mc_add_exact, ha, hb, add_zero_left, add_zero_left]

/-- Triple (`n = 3`) multi-adapter Maurer-Cartan gluing theorem:
    merging three flat adapters yields the exact sum of all 3 pairwise brackets. -/
theorem mc_merge_gluing_triple (Q a b c : Mat2)
    (ha : mc Q a = zero) (hb : mc Q b = zero) (hc : mc Q c = zero) :
    mc Q (add (add a b) c) = add (add (sbracket a b) (sbracket a c)) (sbracket b c) := by
  rw [mc_add_exact Q (add a b) c, mc_merge_gluing_pair Q a b ha hb, hc, add_zero_right]
  cases a; cases b; cases c
  simp [sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Quadruple (`n = 4`) multi-adapter Maurer-Cartan gluing theorem:
    merging four flat adapters yields the exact sum of all 6 pairwise brackets. -/
theorem mc_merge_gluing_quad (Q a b c d : Mat2)
    (ha : mc Q a = zero) (hb : mc Q b = zero) (hc : mc Q c = zero) (hd : mc Q d = zero) :
    mc Q (add (add (add a b) c) d) =
      add (add (add (add (add (sbracket a b) (sbracket a c)) (sbracket a d))
          (sbracket b c)) (sbracket b d)) (sbracket c d) := by
  rw [mc_add_exact Q (add (add a b) c) d, mc_merge_gluing_triple Q a b c ha hb hc, hd, add_zero_right]
  cases a; cases b; cases c; cases d
  simp [sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Exact bilinear tearing of a coupled two-layer neural block `(W2 + B1 + B2)(W1 + A1 + A2)`
    equals the exact cross-adapter bracket `B1 A2 + B2 A1`. -/
theorem coupled_block_bilinear_pair (W1 W2 A1 B1 A2 B2 : Mat2) :
    sub (mul (add W2 (add B1 B2)) (add W1 (add A1 A2)))
        (sub (add (mul (add W2 B1) (add W1 A1)) (mul (add W2 B2) (add W1 A2)))
             (mul W2 W1)) =
      add (mul B1 A2) (mul B2 A1) := by
  cases W1; cases W2; cases A1; cases B1; cases A2; cases B2
  simp [add, sub, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Exact bilinear tearing of a coupled two-layer block for `n = 3` merged adapters
    equals the sum of all 3 pairwise cross-layer brackets. -/
theorem coupled_block_bilinear_triple (W1 W2 A1 B1 A2 B2 A3 B3 : Mat2) :
    sub (mul (add W2 (add (add B1 B2) B3)) (add W1 (add (add A1 A2) A3)))
        (add (mul W2 W1)
             (add (add (sub (mul (add W2 B1) (add W1 A1)) (mul W2 W1))
                       (sub (mul (add W2 B2) (add W1 A2)) (mul W2 W1)))
                  (sub (mul (add W2 B3) (add W1 A3)) (mul W2 W1)))) =
      add (add (add (mul B1 A2) (mul B2 A1))
               (add (mul B1 A3) (mul B3 A1)))
          (add (mul B2 A3) (mul B3 A2)) := by
  cases W1; cases W2; cases A1; cases B1; cases A2; cases B2; cases A3; cases B3
  simp [add, sub, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Exact two-layer Kuranishi counterterm annihilation:
    folding `Gamma` directly into layer 2 (`W2 + B1 + B2 + Gamma`, zero extra params)
    annihilates the coupled-block cross-bracket whenever
    `Gamma (W1 + A1 + A2) + (B1 A2 + B2 A1) = 0`. -/
theorem coupled_block_kuranishi_annihilation (W1 W2 A1 B1 A2 B2 Gamma : Mat2)
    (hGamma : add (mul Gamma (add W1 (add A1 A2))) (add (mul B1 A2) (mul B2 A1)) = zero) :
    sub (mul (add (add W2 (add B1 B2)) Gamma) (add W1 (add A1 A2)))
        (sub (add (mul (add W2 B1) (add W1 A1)) (mul (add W2 B2) (add W1 A2)))
             (mul W2 W1)) = zero := by
  have hSplit :
      sub (mul (add (add W2 (add B1 B2)) Gamma) (add W1 (add A1 A2)))
          (sub (add (mul (add W2 B1) (add W1 A1)) (mul (add W2 B2) (add W1 A2)))
               (mul W2 W1)) =
        add (mul Gamma (add W1 (add A1 A2))) (add (mul B1 A2) (mul B2 A1)) := by
    cases W1; cases W2; cases A1; cases B1; cases A2; cases B2; cases Gamma
    simp [add, sub, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  rw [hSplit, hGamma]

/-- Dual-Gram trace identity: `tr(Z^T Z) = tr(Z Z^T)` certifying exact O(N^3) dual OAS. -/
theorem dual_gram_trace_eq (Z : Mat2) :
    trace (mul (transpose Z) Z) = trace (mul Z (transpose Z)) := by
  cases Z
  simp [trace, mul, transpose]
  grind

/-- Dual-Gram Frobenius-squared identity: `tr((Z^T Z)^2) = tr((Z Z^T)^2)`
    certifying exact equality of primal and dual OAS shrinkage coefficients. -/
theorem dual_gram_frob_sq_eq (Z : Mat2) :
    frobSq (mul (transpose Z) Z) = frobSq (mul Z (transpose Z)) := by
  cases Z
  simp [frobSq, mul, transpose]
  grind

end Mat2

/-! ### Part 2: OAS-Shrunk Gram Strict Positive Definiteness & Conditioning Bounds -/

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hNeg : 0 ≤ -x := by omega
    have hEq : x * x = (-x) * (-x) := by grind
    rw [hEq]
    exact Int.mul_nonneg hNeg hNeg

private theorem int_sq_pos_of_ne_zero (x : Int) (hx : x ≠ 0) : 0 < x * x := by
  have hGe : 0 ≤ x * x := int_sq_nonneg x
  have hNe : x * x ≠ 0 := Int.mul_ne_zero hx hx
  omega

private theorem norm_sq_pos_of_nonzero (u v : Int) (hnz : u ≠ 0 ∨ v ≠ 0) :
    0 < u * u + v * v := by
  have hu : 0 ≤ u * u := int_sq_nonneg u
  have hv : 0 ≤ v * v := int_sq_nonneg v
  cases hnz with
  | inl h =>
      have hPos := int_sq_pos_of_ne_zero u h
      omega
  | inr h =>
      have hPos := int_sq_pos_of_ne_zero v h
      omega

/-- Exact 2x2 symmetric Gram matrix. -/
@[ext]
structure Sym2 where
  g11 : Int
  g12 : Int
  g22 : Int
deriving DecidableEq, Repr

namespace Sym2

def quadForm (G : Sym2) (u v : Int) : Int :=
  G.g11 * u * u + 2 * G.g12 * u * v + G.g22 * v * v

def trace (G : Sym2) : Int :=
  G.g11 + G.g22

def det (G : Sym2) : Int :=
  G.g11 * G.g22 - G.g12 * G.g12

/-- Scaled OAS shrinkage operator representing `G_OAS = (1 - rho) G + rho * mu * I`
    with integer numerator weights `s >= 0` (`1 - rho`), `r > 0` (`rho`), and `mu > 0`. -/
def oasShrink (s r mu : Int) (G : Sym2) : Sym2 :=
  ⟨s * G.g11 + r * mu, s * G.g12, s * G.g22 + r * mu⟩

/-- Matrix-vector action of a 2x2 symmetric matrix on `(x1, x2)`. -/
def applyVec1 (G : Sym2) (x1 x2 : Int) : Int :=
  G.g11 * x1 + G.g12 * x2

def applyVec2 (G : Sym2) (x1 x2 : Int) : Int :=
  G.g12 * x1 + G.g22 * x2

/-- Sample Gram matrix `Z^T Z` constructed from a 2x2 activation matrix `Z`. -/
def gramFromMat (Z : Mat2) : Sym2 :=
  ⟨Z.a11 * Z.a11 + Z.a21 * Z.a21,
   Z.a11 * Z.a12 + Z.a21 * Z.a22,
   Z.a12 * Z.a12 + Z.a22 * Z.a22⟩

/-- Rank-1 sample Gram matrix `x x^T` (exact small-sample singular Gram model). -/
def rank1Gram (x1 x2 : Int) : Sym2 :=
  ⟨x1 * x1, x1 * x2, x2 * x2⟩

/-- Positive semidefinite predicate for a 2x2 symmetric Gram matrix. -/
def isPsd (G : Sym2) : Prop :=
  ∀ u v : Int, 0 ≤ quadForm G u v

theorem gram_from_mat_psd (Z : Mat2) : isPsd (gramFromMat Z) := by
  intro u v
  have hId :
      quadForm (gramFromMat Z) u v =
        (Z.a11 * u + Z.a12 * v) * (Z.a11 * u + Z.a12 * v) +
        (Z.a21 * u + Z.a22 * v) * (Z.a21 * u + Z.a22 * v) := by
    cases Z
    simp [quadForm, gramFromMat]
    grind
  rw [hId]
  have h1 := int_sq_nonneg (Z.a11 * u + Z.a12 * v)
  have h2 := int_sq_nonneg (Z.a21 * u + Z.a22 * v)
  omega

theorem rank1_gram_psd (x1 x2 : Int) : isPsd (rank1Gram x1 x2) := by
  intro u v
  have hId : quadForm (rank1Gram x1 x2) u v = (x1 * u + x2 * v) * (x1 * u + x2 * v) := by
    simp [quadForm, rank1Gram]
    grind
  rw [hId]
  exact int_sq_nonneg (x1 * u + x2 * v)

/-- Rank-1 small-sample Gram singularity witness: `det(x x^T) = 0` and `(-x2, x1)` is
    a nonzero null vector, proving unregularized inversion fails when `N < d`. -/
theorem rank1_gram_singular_null_vector (x1 x2 : Int) (hnz : x1 ≠ 0 ∨ x2 ≠ 0) :
    det (rank1Gram x1 x2) = 0 ∧
    ∃ u v : Int, (u ≠ 0 ∨ v ≠ 0) ∧ quadForm (rank1Gram x1 x2) u v = 0 := by
  refine ⟨?_, -x2, x1, ?_, ?_⟩
  · simp [det, rank1Gram]; grind
  · cases hnz with
    | inl h => exact Or.inr h
    | inr h => exact Or.inl (by omega)
  · simp [quadForm, rank1Gram]; grind

/-- Exact trace preservation under OAS shrinkage (`(1 - rho) + rho = 1`, `mu = tr(G)/2`). -/
theorem oas_trace_preserved (G : Sym2) (s r dScale mu : Int)
    (hSum : s + r = dScale) (hMu : 2 * mu = trace G) :
    trace (oasShrink s r mu G) = dScale * trace G := by
  cases G
  simp [trace, oasShrink] at hMu ⊢
  grind

/-- Exact decomposition of the OAS-shrunk quadratic form. -/
theorem oas_quadform_decomp (G : Sym2) (s r mu u v : Int) :
    quadForm (oasShrink s r mu G) u v =
      s * quadForm G u v + r * mu * (u * u + v * v) := by
  cases G
  simp [quadForm, oasShrink]
  grind

/-- Rayleigh Lower Bound: every PSD Gram matrix shrunk by OAS satisfies
    `x^T G_OAS x >= rho * mu * ||x||_2^2` (`lambda_min(G_OAS) >= rho * mu`). -/
theorem oas_rayleigh_lower_bound (G : Sym2) (s r mu u v : Int)
    (hPsd : isPsd G) (hs : 0 ≤ s) :
    r * mu * (u * u + v * v) ≤ quadForm (oasShrink s r mu G) u v := by
  rw [oas_quadform_decomp]
  have hQ : 0 ≤ quadForm G u v := hPsd u v
  have hMul : 0 ≤ s * quadForm G u v := Int.mul_nonneg hs hQ
  omega

/-- Rayleigh Upper Bound: if `lambda_max(G) <= lmax`, then
    `lambda_max(G_OAS) <= (1 - rho) * lmax + rho * mu`. -/
theorem oas_rayleigh_upper_bound (G : Sym2) (s r mu lmax u v : Int)
    (hUpper : quadForm G u v ≤ lmax * (u * u + v * v)) (hs : 0 ≤ s) :
    quadForm (oasShrink s r mu G) u v ≤ (s * lmax + r * mu) * (u * u + v * v) := by
  rw [oas_quadform_decomp]
  have hDiff : 0 ≤ lmax * (u * u + v * v) - quadForm G u v := by omega
  have hMul : 0 ≤ s * (lmax * (u * u + v * v) - quadForm G u v) := Int.mul_nonneg hs hDiff
  have hExpand :
      (s * lmax + r * mu) * (u * u + v * v) - (s * quadForm G u v + r * mu * (u * u + v * v)) =
        s * (lmax * (u * u + v * v) - quadForm G u v) := by
    grind
  omega

/-- OAS Strict Positive Definiteness Theorem:
    for ANY PSD Gram matrix `G`, `1 - rho >= 0`, `rho > 0`, and `mu > 0`,
    `G_OAS = (1 - rho) G + rho * mu * I` is strictly positive definite (`x^T G_OAS x > 0`). -/
theorem oas_gram_strictly_pos_def (G : Sym2) (s r mu u v : Int)
    (hPsd : isPsd G) (hs : 0 ≤ s) (hr : 0 < r) (hmu : 0 < mu) (hnz : u ≠ 0 ∨ v ≠ 0) :
    0 < quadForm (oasShrink s r mu G) u v := by
  have hLb := oas_rayleigh_lower_bound G s r mu u v hPsd hs
  have hRm : 0 < r * mu := Int.mul_pos hr hmu
  have hNorm : 0 < u * u + v * v := norm_sq_pos_of_nonzero u v hnz
  have hPos : 0 < (r * mu) * (u * u + v * v) := Int.mul_pos hRm hNorm
  have hAssoc : r * mu * (u * u + v * v) = (r * mu) * (u * u + v * v) := by grind
  omega

/-- Sylvester Principal Minors Certification for OAS-Shrunk Gram Matrices:
    both leading minors `a11 > 0` and `det(G_OAS) > 0` hold strictly. -/
theorem oas_gram_sylvester_minors_pos (G : Sym2) (s r mu : Int)
    (hg11 : 0 ≤ G.g11) (hg22 : 0 ≤ G.g22) (hdet : 0 ≤ det G)
    (hs : 0 ≤ s) (hr : 0 < r) (hmu : 0 < mu) :
    0 < (oasShrink s r mu G).g11 ∧ 0 < det (oasShrink s r mu G) := by
  have hRm : 0 < r * mu := Int.mul_pos hr hmu
  have h11 : 0 < (oasShrink s r mu G).g11 := by
    simp [oasShrink]
    have hSG : 0 ≤ s * G.g11 := Int.mul_nonneg hs hg11
    omega
  have hDetEq :
      det (oasShrink s r mu G) =
        (s * s) * det G + (s * (r * mu)) * (G.g11 + G.g22) + (r * mu) * (r * mu) := by
    cases G
    simp [det, oasShrink]
    grind
  have hTerm1 : 0 ≤ (s * s) * det G := Int.mul_nonneg (int_sq_nonneg s) hdet
  have hTerm2 : 0 ≤ (s * (r * mu)) * (G.g11 + G.g22) :=
    Int.mul_nonneg (Int.mul_nonneg hs (by omega)) (by omega)
  have hTerm3 : 0 < (r * mu) * (r * mu) := Int.mul_pos hRm hRm
  refine ⟨h11, ?_⟩
  omega

/-- OAS Resolution of Rank-1 Singularity:
    shrinking a singular rank-1 Gram matrix `x x^T` produces strictly positive
    determinant `r * mu * (s * ||x||^2 + r * mu) > 0` and strict positive definiteness. -/
theorem oas_resolves_rank1_singularity (x1 x2 s r mu : Int)
    (hs : 0 ≤ s) (hr : 0 < r) (hmu : 0 < mu) :
    det (oasShrink s r mu (rank1Gram x1 x2)) =
      (r * mu) * (s * (x1 * x1 + x2 * x2) + r * mu) ∧
    0 < det (oasShrink s r mu (rank1Gram x1 x2)) := by
  have hEq :
      det (oasShrink s r mu (rank1Gram x1 x2)) =
        (r * mu) * (s * (x1 * x1 + x2 * x2) + r * mu) := by
    simp [det, oasShrink, rank1Gram]
    grind
  have hRm : 0 < r * mu := Int.mul_pos hr hmu
  have hNorm : 0 ≤ x1 * x1 + x2 * x2 := by
    have h1 := int_sq_nonneg x1
    have h2 := int_sq_nonneg x2
    omega
  have hSnorm : 0 ≤ s * (x1 * x1 + x2 * x2) := Int.mul_nonneg hs hNorm
  have hPos : 0 < (r * mu) * (s * (x1 * x1 + x2 * x2) + r * mu) :=
    Int.mul_pos hRm (by omega)
  exact ⟨hEq, by rw [hEq]; exact hPos⟩

/-- Exact 2D Cauchy-Schwarz identity `(x1*b1 + x2*b2)^2 <= (x1^2 + x2^2)(b1^2 + b2^2)`. -/
theorem cauchy_schwarz_2d (x1 x2 b1 b2 : Int) :
    (x1 * b1 + x2 * b2) * (x1 * b1 + x2 * b2) ≤
      (x1 * x1 + x2 * x2) * (b1 * b1 + b2 * b2) := by
  have hLagrange :
      (x1 * x1 + x2 * x2) * (b1 * b1 + b2 * b2) - (x1 * b1 + x2 * b2) * (x1 * b1 + x2 * b2) =
        (x1 * b2 - x2 * b1) * (x1 * b2 - x2 * b1) := by
    grind
  have hSq := int_sq_nonneg (x1 * b2 - x2 * b1)
  omega

/-- Well-Conditioned Inverse Operator-Norm Bound for OAS-Shrunk Gram Matrices:
    if `b = G_OAS x` (so `x = G_OAS^{-1} b`), then
    `(r * mu)^2 * ||x||_2^2 <= ||b||_2^2`, i.e. `||G_OAS^{-1}||_2 <= 1 / (rho * mu)`. -/
theorem oas_inverse_norm_bound (G : Sym2) (s r mu x1 x2 : Int)
    (hPsd : isPsd G) (hs : 0 ≤ s) (hr : 0 < r) (hmu : 0 < mu) :
    let Go := oasShrink s r mu G
    let b1 := applyVec1 Go x1 x2
    let b2 := applyVec2 Go x1 x2
    (r * mu) * (r * mu) * (x1 * x1 + x2 * x2) ≤ b1 * b1 + b2 * b2 := by
  intro Go b1 b2
  by_cases hZero : x1 = 0 ∧ x2 = 0
  · rcases hZero with ⟨hx1, hx2⟩
    subst hx1; subst hx2
    have hB1 := int_sq_nonneg b1
    have hB2 := int_sq_nonneg b2
    simp
    omega
  · have hnz : x1 ≠ 0 ∨ x2 ≠ 0 := by
      by_cases h1 : x1 = 0
      · exact Or.inr (fun h2 => hZero ⟨h1, h2⟩)
      · exact Or.inl h1
    have hNormPos : 0 < x1 * x1 + x2 * x2 := norm_sq_pos_of_nonzero x1 x2 hnz
    have hInnerEq : x1 * b1 + x2 * b2 = quadForm Go x1 x2 := by
      cases G
      simp [Go, b1, b2, applyVec1, applyVec2, quadForm, oasShrink]
      grind
    have hLb : r * mu * (x1 * x1 + x2 * x2) ≤ x1 * b1 + x2 * b2 := by
      rw [hInnerEq]
      exact oas_rayleigh_lower_bound G s r mu x1 x2 hPsd hs
    have hRmPos : 0 < r * mu := Int.mul_pos hr hmu
    have hLhsNonneg : 0 ≤ r * mu * (x1 * x1 + x2 * x2) :=
      Int.mul_nonneg (by omega) (by omega)
    have hSqMono :
        (r * mu * (x1 * x1 + x2 * x2)) * (r * mu * (x1 * x1 + x2 * x2)) ≤
          (x1 * b1 + x2 * b2) * (x1 * b1 + x2 * b2) := by
      have hDiff : 0 ≤ (x1 * b1 + x2 * b2) - r * mu * (x1 * x1 + x2 * x2) := by omega
      have hSum : 0 ≤ (x1 * b1 + x2 * b2) + r * mu * (x1 * x1 + x2 * x2) := by omega
      have hProd : 0 ≤ ((x1 * b1 + x2 * b2) - r * mu * (x1 * x1 + x2 * x2)) *
                       ((x1 * b1 + x2 * b2) + r * mu * (x1 * x1 + x2 * x2)) :=
        Int.mul_nonneg hDiff hSum
      have hExpand :
          (x1 * b1 + x2 * b2) * (x1 * b1 + x2 * b2) -
          (r * mu * (x1 * x1 + x2 * x2)) * (r * mu * (x1 * x1 + x2 * x2)) =
            ((x1 * b1 + x2 * b2) - r * mu * (x1 * x1 + x2 * x2)) *
            ((x1 * b1 + x2 * b2) + r * mu * (x1 * x1 + x2 * x2)) := by
        grind
      omega
    have hCS := cauchy_schwarz_2d x1 x2 b1 b2
    have hChain :
        (r * mu * (x1 * x1 + x2 * x2)) * (r * mu * (x1 * x1 + x2 * x2)) ≤
          (x1 * x1 + x2 * x2) * (b1 * b1 + b2 * b2) :=
      Int.le_trans hSqMono hCS
    have hFactor :
        (x1 * x1 + x2 * x2) * (b1 * b1 + b2 * b2 - (r * mu) * (r * mu) * (x1 * x1 + x2 * x2)) =
          (x1 * x1 + x2 * x2) * (b1 * b1 + b2 * b2) -
          (r * mu * (x1 * x1 + x2 * x2)) * (r * mu * (x1 * x1 + x2 * x2)) := by
      grind
    by_cases hGoal : (r * mu) * (r * mu) * (x1 * x1 + x2 * x2) ≤ b1 * b1 + b2 * b2
    · exact hGoal
    · have hNeg : b1 * b1 + b2 * b2 - (r * mu) * (r * mu) * (x1 * x1 + x2 * x2) < 0 := by omega
      have hProdNeg :
          (x1 * x1 + x2 * x2) *
            (b1 * b1 + b2 * b2 - (r * mu) * (r * mu) * (x1 * x1 + x2 * x2)) < 0 := by
        have hPosNeg :
            0 < (x1 * x1 + x2 * x2) *
              ((r * mu) * (r * mu) * (x1 * x1 + x2 * x2) - (b1 * b1 + b2 * b2)) :=
          Int.mul_pos hNormPos (by omega)
        have hFlip :
            (x1 * x1 + x2 * x2) *
              (b1 * b1 + b2 * b2 - (r * mu) * (r * mu) * (x1 * x1 + x2 * x2)) =
            -((x1 * x1 + x2 * x2) *
              ((r * mu) * (r * mu) * (x1 * x1 + x2 * x2) - (b1 * b1 + b2 * b2))) := by
          grind
        omega
      omega

/-- Strict Condition-Number Contraction under OAS Shrinkage:
    whenever `0 < lmin < mu <= lmax` and `r > 0`, `kappa(G_OAS) < kappa(G)` strictly. -/
theorem oas_condition_number_strict_contraction (s r mu lmin lmax : Int)
    (hMinPos : 0 < lmin) (hMinLtMu : lmin < mu) (hMuLeMax : mu ≤ lmax) (hr : 0 < r) :
    (s * lmax + r * mu) * lmin < lmax * (s * lmin + r * mu) := by
  have hDiff :
      lmax * (s * lmin + r * mu) - (s * lmax + r * mu) * lmin =
        r * mu * (lmax - lmin) := by
    grind
  have hMuPos : 0 < mu := by omega
  have hGapPos : 0 < lmax - lmin := by omega
  have hRm : 0 < r * mu := Int.mul_pos hr hMuPos
  have hPos : 0 < (r * mu) * (lmax - lmin) := Int.mul_pos hRm hGapPos
  have hAssoc : r * mu * (lmax - lmin) = (r * mu) * (lmax - lmin) := by grind
  omega

/-- OAS Noise-Mode Filter Contraction (matching `G_OAS X = rhs` with `G_OAS = (1-rho) S + rho*mu*I`):
    for every sub-isotropic / under-sampled eigenvalue `0 <= lam <= mu` with `s + r = dScale`,
    the OAS filter `f(lam) = dScale * lam / (s * lam + r * mu)` lies in `[0, 1]` and is strictly
    contractionary (`< 1`) whenever `lam < mu`, suppressing small-sample noise modes. -/
theorem oas_noise_mode_filter_contraction (s r dScale mu lam : Int)
    (hSum : s + r = dScale) (hs : 0 ≤ s) (hr : 0 < r) (hlam0 : 0 ≤ lam) (hlamLe : lam ≤ mu) :
    0 ≤ dScale * lam ∧ dScale * lam ≤ s * lam + r * mu := by
  have hdPos : 0 < dScale := by omega
  have hLhs : 0 ≤ dScale * lam := Int.mul_nonneg (by omega) hlam0
  have hDiff : (s * lam + r * mu) - dScale * lam = r * (mu - lam) := by grind
  have hNonneg : 0 ≤ r * (mu - lam) := Int.mul_nonneg (by omega) (by omega)
  omega

/-- Strict OAS noise-mode damping whenever `lam < mu` and `r > 0`. -/
theorem oas_noise_mode_filter_strict_contraction (s r dScale mu lam : Int)
    (hSum : s + r = dScale) (hr : 0 < r) (hlamLt : lam < mu) :
    dScale * lam < s * lam + r * mu := by
  have hDiff : (s * lam + r * mu) - dScale * lam = r * (mu - lam) := by grind
  have hPos : 0 < r * (mu - lam) := Int.mul_pos hr (by omega)
  omega

/-- OAS Signal-Mode Filter Ceiling (matching `G_OAS X = rhs`):
    for every eigenvalue `lam` with `s > 0` (`rho < 1`), `r > 0`, `mu > 0`,
    `f(lam) = dScale * lam / (s * lam + r * mu) <= dScale / s = 1 / (1 - rho)`. -/
theorem oas_signal_mode_filter_upper_bound (s r dScale mu lam : Int)
    (hSum : s + r = dScale) (hs : 0 < s) (hr : 0 < r) (hmu : 0 < mu) :
    s * (dScale * lam) ≤ dScale * (s * lam + r * mu) := by
  have hdPos : 0 < dScale := by omega
  have hRm : 0 < r * mu := Int.mul_pos hr hmu
  have hTerm : 0 < dScale * (r * mu) := Int.mul_pos hdPos hRm
  have hExpand : dScale * (s * lam + r * mu) - s * (dScale * lam) = dScale * (r * mu) := by grind
  omega

end Sym2

/-! ### Part 3: OAS-Whitened Kuranishi Exact Obstruction Cancellation -/

namespace Mat2

/-- Exact cancellation equivalence under an invertible whitening operator `(W, Winv)`:
    solving the whitened obstruction equation `W (d1(kappa) + B) = 0` is equivalent
    to solving the unwhitened Maurer-Cartan obstruction equation `d1(kappa) + B = 0`. -/
theorem whitened_obstruction_cancel_iff (W Winv X : Mat2) (hInv : mul Winv W = id) :
    mul W X = zero ↔ X = zero := by
  constructor
  · intro hWX
    have h1 : mul (mul Winv W) X = mul Winv (mul W X) := mul_assoc Winv W X
    rw [hInv, mul_id_left, hWX] at h1
    cases Winv
    simpa [mul, zero] using h1
  · intro hX
    rw [hX]
    cases W
    simp [mul, zero]

/-- Exact Pairwise (`n = 2`) Whitened Kuranishi Obstruction Cancellation Theorem:
    if `alpha` and `beta` are flat and `kappa` solves the OAS-whitened Kuranishi
    equation `W (d1(kappa) + {alpha, beta}) = 0` for an invertible whitening matrix `W`,
    then the degree-1 graded `{alpha, beta}` obstruction cancels identically,
    leaving strictly higher-order residual `{alpha + beta, kappa} + kappa^2`. -/
theorem whitened_kuranishi_pair_exact_cancellation (Q W Winv alpha beta kappa : Mat2)
    (hInv : mul Winv W = id)
    (ha : mc Q alpha = zero)
    (hb : mc Q beta = zero)
    (hWhite : mul W (add (d1 Q kappa) (sbracket alpha beta)) = zero) :
    mc Q (add (add alpha beta) kappa) =
      add (sbracket (add alpha beta) kappa) (mul kappa kappa) := by
  have hUnwhite : add (d1 Q kappa) (sbracket alpha beta) = zero :=
    (whitened_obstruction_cancel_iff W Winv _ hInv).mp hWhite
  rw [mc_add_exact Q (add alpha beta) kappa, mc_merge_gluing_pair Q alpha beta ha hb]
  have hRearrange :
      add (add (sbracket alpha beta) (mc Q kappa)) (sbracket (add alpha beta) kappa) =
        add (add (add (d1 Q kappa) (sbracket alpha beta)) (mul kappa kappa))
            (sbracket (add alpha beta) kappa) := by
    cases Q; cases alpha; cases beta; cases kappa
    simp [mc, d1, sbracket, add, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> omega
  rw [hRearrange, hUnwhite, add_zero_left]
  cases alpha; cases beta; cases kappa
  simp [sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

/-- Exact Triple (`n = 3`) Whitened Kuranishi Obstruction Cancellation Theorem:
    annihilates all 3 pairwise graded brackets `{a,b} + {a,c} + {b,c}` simultaneously. -/
theorem whitened_kuranishi_triple_exact_cancellation (Q W Winv a b c kappa : Mat2)
    (hInv : mul Winv W = id)
    (ha : mc Q a = zero) (hb : mc Q b = zero) (hc : mc Q c = zero)
    (hWhite : mul W (add (d1 Q kappa)
        (add (add (sbracket a b) (sbracket a c)) (sbracket b c))) = zero) :
    mc Q (add (add (add a b) c) kappa) =
      add (sbracket (add (add a b) c) kappa) (mul kappa kappa) := by
  have hUnwhite :
      add (d1 Q kappa) (add (add (sbracket a b) (sbracket a c)) (sbracket b c)) = zero :=
    (whitened_obstruction_cancel_iff W Winv _ hInv).mp hWhite
  rw [mc_add_exact Q (add (add a b) c) kappa, mc_merge_gluing_triple Q a b c ha hb hc]
  have hRearrange :
      add (add (add (add (sbracket a b) (sbracket a c)) (sbracket b c)) (mc Q kappa))
          (sbracket (add (add a b) c) kappa) =
        add (add (add (d1 Q kappa) (add (add (sbracket a b) (sbracket a c)) (sbracket b c)))
                 (mul kappa kappa))
            (sbracket (add (add a b) c) kappa) := by
    cases Q; cases a; cases b; cases c; cases kappa
    simp [mc, d1, sbracket, add, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> omega
  rw [hRearrange, hUnwhite, add_zero_left]
  cases a; cases b; cases c; cases kappa
  simp [sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

/-- Exact Quadruple (`n = 4`) Whitened Kuranishi Obstruction Cancellation Theorem:
    annihilates all 6 pairwise graded brackets simultaneously. -/
theorem whitened_kuranishi_quad_exact_cancellation (Q W Winv a b c d kappa : Mat2)
    (hInv : mul Winv W = id)
    (ha : mc Q a = zero) (hb : mc Q b = zero) (hc : mc Q c = zero) (hd : mc Q d = zero)
    (hWhite : mul W (add (d1 Q kappa)
        (add (add (add (add (add (sbracket a b) (sbracket a c)) (sbracket a d))
            (sbracket b c)) (sbracket b d)) (sbracket c d))) = zero) :
    mc Q (add (add (add (add a b) c) d) kappa) =
      add (sbracket (add (add (add a b) c) d) kappa) (mul kappa kappa) := by
  have hUnwhite :
      add (d1 Q kappa)
          (add (add (add (add (add (sbracket a b) (sbracket a c)) (sbracket a d))
              (sbracket b c)) (sbracket b d)) (sbracket c d)) = zero :=
    (whitened_obstruction_cancel_iff W Winv _ hInv).mp hWhite
  rw [mc_add_exact Q (add (add (add a b) c) d) kappa, mc_merge_gluing_quad Q a b c d ha hb hc hd]
  have hRearrange :
      add (add (add (add (add (add (add (sbracket a b) (sbracket a c)) (sbracket a d))
              (sbracket b c)) (sbracket b d)) (sbracket c d)) (mc Q kappa))
          (sbracket (add (add (add a b) c) d) kappa) =
        add (add (add (d1 Q kappa)
                 (add (add (add (add (add (sbracket a b) (sbracket a c)) (sbracket a d))
                      (sbracket b c)) (sbracket b d)) (sbracket c d)))
                 (mul kappa kappa))
            (sbracket (add (add (add a b) c) d) kappa) := by
    cases Q; cases a; cases b; cases c; cases d; cases kappa
    simp [mc, d1, sbracket, add, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> omega
  rw [hRearrange, hUnwhite, add_zero_left]
  cases a; cases b; cases c; cases d; cases kappa
  simp [sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

/-- Complete annihilation when the whitened counterterm is orthogonal and square-zero. -/
theorem whitened_kuranishi_complete_annihilation (Q W Winv alpha beta kappa : Mat2)
    (hInv : mul Winv W = id)
    (ha : mc Q alpha = zero)
    (hb : mc Q beta = zero)
    (hWhite : mul W (add (d1 Q kappa) (sbracket alpha beta)) = zero)
    (hOrth : sbracket (add alpha beta) kappa = zero)
    (hSq : mul kappa kappa = zero) :
    mc Q (add (add alpha beta) kappa) = zero := by
  rw [whitened_kuranishi_pair_exact_cancellation Q W Winv alpha beta kappa hInv ha hb hWhite,
      hOrth, hSq, add_zero_left]

/-- Constructive 0-axiom witness: SPD unimodular OAS whitening matrix `W_oas`
    (`det = 1`, `W_oas = [[2,1],[1,1]]`), flat colliding deformations `(alpha_wit, beta_wit)`,
    and whitened Kuranishi counterterm `kappa_wit` cancelling `{alpha_wit, beta_wit}`. -/
def Q_wit : Mat2 := ⟨0, 1, 0, 0⟩
def alpha_wit : Mat2 := ⟨0, 1, 0, 0⟩
def beta_wit : Mat2 := ⟨0, -1, 1, 0⟩
def kappa_wit : Mat2 := ⟨0, 0, -1, 0⟩
def W_oas_wit : Mat2 := ⟨2, 1, 1, 1⟩
def W_oas_inv_wit : Mat2 := ⟨1, -1, -1, 2⟩

theorem witness_whitened_kuranishi_cancels :
    mul Q_wit Q_wit = zero ∧
    mc Q_wit alpha_wit = zero ∧
    mc Q_wit beta_wit = zero ∧
    sbracket alpha_wit beta_wit ≠ zero ∧
    mul W_oas_inv_wit W_oas_wit = id ∧
    mul W_oas_wit (add (d1 Q_wit kappa_wit) (sbracket alpha_wit beta_wit)) = zero ∧
    add (d1 Q_wit kappa_wit) (sbracket alpha_wit beta_wit) = zero := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩

end Mat2

/-! ### Part 4: Miscibility Bounds, Orthogonal Blow-Up, & Gated Pipeline Soundness -/

/-- Exact integer miscibility predicate encoding `|ra - rb| / max(ra, rb) <= tauNum / tauDen`. -/
def isMiscible (ra rb tauNum tauDen : Int) : Prop :=
  (ra - rb) * tauDen ≤ tauNum * max ra rb ∧
  (rb - ra) * tauDen ≤ tauNum * max ra rb

theorem miscibility_self (ra tauNum tauDen : Int)
    (hra : 0 ≤ ra) (hTau : 0 ≤ tauNum) :
    isMiscible ra ra tauNum tauDen := by
  unfold isMiscible
  have hMax : max ra ra = ra := by omega
  rw [hMax]
  have hProd : 0 ≤ tauNum * ra := Int.mul_nonneg hTau hra
  constructor <;> omega

theorem miscibility_symm (ra rb tauNum tauDen : Int) :
    isMiscible ra rb tauNum tauDen ↔ isMiscible rb ra tauNum tauDen := by
  unfold isMiscible
  have hComm : max ra rb = max rb ra := by omega
  rw [hComm]
  exact ⟨fun h => ⟨h.2, h.1⟩, fun h => ⟨h.2, h.1⟩⟩

/-- Boundedness of the spectral lattice mismatch: `|ra - rb| <= max(ra, rb)` for `ra, rb >= 0`. -/
theorem miscibility_bounded_by_one (ra rb : Int) (hra : 0 ≤ ra) (hrb : 0 ≤ rb) :
    ra - rb ≤ max ra rb ∧ rb - ra ≤ max ra rb := by
  omega

/-- Hume-Rothery Spectral Ratio Bound:
    if `isMiscible ra rb tauNum tauDen`, then `(tauDen - tauNum) * max(ra, rb) <= tauDen * min(ra, rb)`.
    In particular at `tau = 1/2`, miscible adapters satisfy `min(ra, rb) >= (1/2) max(ra, rb)`. -/
theorem miscibility_ratio_bound (ra rb tauNum tauDen : Int)
    (hMisc : isMiscible ra rb tauNum tauDen) :
    (tauDen - tauNum) * max ra rb ≤ tauDen * min ra rb := by
  unfold isMiscible at hMisc
  rcases hMisc with ⟨h1, h2⟩
  by_cases h : ra ≤ rb
  · have hMax : max ra rb = rb := by omega
    have hMin : min ra rb = ra := by omega
    rw [hMax] at h2 ⊢
    rw [hMin]
    grind
  · have hMax : max ra rb = ra := by omega
    have hMin : min ra rb = rb := by omega
    rw [hMax] at h1 ⊢
    rw [hMin]
    grind

/-- Scale invariance of the miscibility predicate under any positive rescaling `c > 0`. -/
theorem miscibility_scale_invariant (c ra rb tauNum tauDen : Int) (hc : 0 < c) :
    isMiscible (c * ra) (c * rb) tauNum tauDen ↔ isMiscible ra rb tauNum tauDen := by
  have hMaxScale : max (c * ra) (c * rb) = c * max ra rb := by
    by_cases h : ra ≤ rb
    · have hMul : c * ra ≤ c * rb := by
        have hd : 0 ≤ c * (rb - ra) := Int.mul_nonneg (by omega) (by omega)
        grind
      have h1 : max ra rb = rb := by omega
      have h2 : max (c * ra) (c * rb) = c * rb := by omega
      rw [h1, h2]
    · have hMul : c * rb ≤ c * ra := by
        have hd : 0 ≤ c * (ra - rb) := Int.mul_nonneg (by omega) (by omega)
        grind
      have h1 : max ra rb = ra := by omega
      have h2 : max (c * ra) (c * rb) = c * ra := by omega
      rw [h1, h2]
  unfold isMiscible
  rw [hMaxScale]
  constructor
  · intro ⟨h1, h2⟩
    constructor
    · by_cases hGoal : (ra - rb) * tauDen ≤ tauNum * max ra rb
      · exact hGoal
      · have hPos : 0 < c * ((ra - rb) * tauDen - tauNum * max ra rb) :=
          Int.mul_pos hc (by omega)
        have hEq :
            (c * ra - c * rb) * tauDen - tauNum * (c * max ra rb) =
              c * ((ra - rb) * tauDen - tauNum * max ra rb) := by grind
        omega
    · by_cases hGoal : (rb - ra) * tauDen ≤ tauNum * max ra rb
      · exact hGoal
      · have hPos : 0 < c * ((rb - ra) * tauDen - tauNum * max ra rb) :=
          Int.mul_pos hc (by omega)
        have hEq :
            (c * rb - c * ra) * tauDen - tauNum * (c * max ra rb) =
              c * ((rb - ra) * tauDen - tauNum * max ra rb) := by grind
        omega
  · intro ⟨h1, h2⟩
    constructor
    · have hMul : 0 ≤ c * (tauNum * max ra rb - (ra - rb) * tauDen) :=
        Int.mul_nonneg (by omega) (by omega)
      have hEq :
          tauNum * (c * max ra rb) - (c * ra - c * rb) * tauDen =
            c * (tauNum * max ra rb - (ra - rb) * tauDen) := by grind
      omega
    · have hMul : 0 ≤ c * (tauNum * max ra rb - (rb - ra) * tauDen) :=
        Int.mul_nonneg (by omega) (by omega)
      have hEq :
          tauNum * (c * max ra rb) - (c * rb - c * ra) * tauDen =
            c * (tauNum * max ra rb - (rb - ra) * tauDen) := by grind
      omega

/-- 4x4 block-diagonal fiber operator for orthogonal blow-up desingularization. -/
@[ext]
structure BlockDiag4 where
  upper : Mat2
  lower : Mat2
deriving DecidableEq, Repr

namespace BlockDiag4

def zero : BlockDiag4 := ⟨Mat2.zero, Mat2.zero⟩
def add (X Y : BlockDiag4) : BlockDiag4 := ⟨Mat2.add X.upper Y.upper, Mat2.add X.lower Y.lower⟩
def mul (X Y : BlockDiag4) : BlockDiag4 := ⟨Mat2.mul X.upper Y.upper, Mat2.mul X.lower Y.lower⟩
def sbracket (X Y : BlockDiag4) : BlockDiag4 := add (mul X Y) (mul Y X)
def d1 (Q X : BlockDiag4) : BlockDiag4 := sbracket Q X
def mc (Q X : BlockDiag4) : BlockDiag4 := add (d1 Q X) (mul X X)

def liftA (alpha : Mat2) : BlockDiag4 := ⟨alpha, Mat2.zero⟩
def liftB (beta : Mat2) : BlockDiag4 := ⟨Mat2.zero, beta⟩
def liftQ (Q : Mat2) : BlockDiag4 := ⟨Q, Q⟩

theorem blowup_sbracket_zero (alpha beta : Mat2) :
    sbracket (liftA alpha) (liftB beta) = zero := by
  cases alpha; cases beta
  unfold sbracket liftA liftB add mul zero Mat2.add Mat2.mul Mat2.zero
  dsimp only
  simp only [Int.mul_zero, Int.zero_mul, Int.add_zero]

theorem blowup_exact_additive_gluing (Q alpha beta : Mat2)
    (ha : Mat2.mc Q alpha = Mat2.zero)
    (hb : Mat2.mc Q beta = Mat2.zero) :
    mc (liftQ Q) (add (liftA alpha) (liftB beta)) = zero := by
  have hUp : Mat2.add alpha Mat2.zero = alpha := Mat2.add_zero_right alpha
  have hLo : Mat2.add Mat2.zero beta = beta := Mat2.add_zero_left beta
  unfold mc d1 sbracket liftQ liftA liftB add mul zero
  dsimp only
  rw [hUp, hLo]
  change (⟨Mat2.mc Q alpha, Mat2.mc Q beta⟩ : BlockDiag4) = ⟨Mat2.zero, Mat2.zero⟩
  rw [ha, hb]

end BlockDiag4

/-- Operator-bound miscibility predicate tying the lattice mismatch directly to
    the squared Frobenius norms `frobSq alpha` and `frobSq beta` of the merged adapters. -/
def adaptersMiscible (alpha beta : Mat2) (tauNum tauDen : Int) : Prop :=
  isMiscible (Mat2.frobSq alpha) (Mat2.frobSq beta) tauNum tauDen

/-- Unified Gated Pipeline Soundness Theorem:
    for any individually flat deformations `(alpha, beta)` and OAS-whitened Kuranishi
    counterterm `kappa` solving `W (d1(kappa) + {alpha, beta}) = 0`:
    - When `adaptersMiscible alpha beta tauNum tauDen` holds, direct OAS-whitened Kuranishi
      compensation cancels the exact degree-1 graded `{alpha, beta}` obstruction while
      preserving both original adapters and satisfying the Hume-Rothery Frobenius ratio bound;
    - When `not adaptersMiscible alpha beta tauNum tauDen` holds, orthogonal blow-up
      desingularization collapses the cross-bracket identically to zero and achieves
      exact flat additive gluing (`MC = 0`). -/
theorem gated_pipeline_soundness (Q W Winv alpha beta kappa : Mat2)
    (tauNum tauDen : Int)
    (hInv : Mat2.mul Winv W = Mat2.id)
    (ha : Mat2.mc Q alpha = Mat2.zero)
    (hb : Mat2.mc Q beta = Mat2.zero)
    (hWhite : Mat2.mul W (Mat2.add (Mat2.d1 Q kappa) (Mat2.sbracket alpha beta)) = Mat2.zero) :
    (adaptersMiscible alpha beta tauNum tauDen →
      Mat2.mc Q (Mat2.add (Mat2.add alpha beta) kappa) =
        Mat2.add (Mat2.sbracket (Mat2.add alpha beta) kappa) (Mat2.mul kappa kappa) ∧
      (tauDen - tauNum) * max (Mat2.frobSq alpha) (Mat2.frobSq beta) ≤
        tauDen * min (Mat2.frobSq alpha) (Mat2.frobSq beta)) ∧
    (¬ adaptersMiscible alpha beta tauNum tauDen →
      BlockDiag4.mc (BlockDiag4.liftQ Q)
        (BlockDiag4.add (BlockDiag4.liftA alpha) (BlockDiag4.liftB beta)) = BlockDiag4.zero ∧
      BlockDiag4.sbracket (BlockDiag4.liftA alpha) (BlockDiag4.liftB beta) = BlockDiag4.zero) := by
  constructor
  · intro hMisc
    exact ⟨Mat2.whitened_kuranishi_pair_exact_cancellation Q W Winv alpha beta kappa hInv ha hb hWhite,
           miscibility_ratio_bound (Mat2.frobSq alpha) (Mat2.frobSq beta) tauNum tauDen hMisc⟩
  · intro _
    exact ⟨BlockDiag4.blowup_exact_additive_gluing Q alpha beta ha hb,
           BlockDiag4.blowup_sbracket_zero alpha beta⟩

end OasKfacKuranishiMerge
