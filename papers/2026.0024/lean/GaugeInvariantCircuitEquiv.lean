/-!
Canonical Gauge-Invariant Circuit Equivalence Fingerprints: Exact Invariant Theory
and Completeness Proofs in Pure Lean 4.37.1 (Zero External Dependencies).

Formalizes:
  1. Exact 2x2 matrix-vector algebra over `Int` (`Mat2`, `Vec2`) and exact rationals
     (`Q`, `QMat2`, `QVec2`, zero `Float`), with general invertible gauge group
     actions (`IsInv`), orthogonal basis group (`IsOrtho`, Pythagorean `SO(2, Q)`),
     hidden-neuron permutations (`S_2`), and positive diagonal rescalings (`R_{>0}^2`).
  2. Exact function preservation of linear compositions and nonlinear ReLU circuits
     under permutation, positive diagonal rescaling, and orthogonal residual/head
     gauge transformations.
  3. Exact gauge invariance of trace, determinant, characteristic polynomial,
     Frobenius norm, arbitrary-power Wilson-loop holonomy traces `Tr((G U G^{-1})^k)`,
     4-edge plaquette Wilson loops, orthogonal Read-Control Gram matrices, Hilbert-
     Schmidt/CKA inner products, and neuron path-covariance spectra.
  4. Constructive Raw Weight-Metric Failure theorems (exact gauge clones with zero
     or strictly negative raw weight inner product despite identical I/O and canonical
     fingerprints).
  5. Constructive Functional-vs-Mechanistic Separation theorem (two circuits with
     identical linear product and identical ReLU I/O on the shared domain yet strictly
     distinct internal path-covariance spectral invariants).
  6. Exact 2x2 Orthogonal Similarity Completeness theorems for both symmetric matrices
     (`trace`, `det`) and arbitrary non-symmetric 2x2 matrices (constructive Specht
     theorem via `trace`, `det`, and `frobSq`).

Every theorem is completely proved from first principles using only Lean 4 core
axioms with exact integer and rational arithmetic.
-/

namespace GaugeInvariantCircuitEquiv

/-- 2-vector over the integers. -/
@[ext]
structure Vec2 where
  v1 : Int
  v2 : Int
deriving DecidableEq, Repr

/-- 2x2 matrix over the integers. -/
@[ext]
structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
deriving DecidableEq, Repr

namespace Vec2

def add (x y : Vec2) : Vec2 := ⟨x.v1 + y.v1, x.v2 + y.v2⟩

def dot (x y : Vec2) : Int := x.v1 * y.v1 + x.v2 * y.v2

def normSq (x : Vec2) : Int := x.v1 * x.v1 + x.v2 * x.v2

def smul (c : Int) (x : Vec2) : Vec2 := ⟨c * x.v1, c * x.v2⟩

def reluInt (z : Int) : Int := if 0 ≤ z then z else 0

def relu (x : Vec2) : Vec2 := ⟨reluInt x.v1, reluInt x.v2⟩

theorem reluInt_pos_mul (s z : Int) (hs : 0 < s) :
    reluInt (s * z) = s * reluInt z := by
  unfold reluInt
  by_cases hz : 0 ≤ z
  · have hsz : 0 ≤ s * z := Int.mul_nonneg (Int.le_of_lt hs) hz
    simp [hz, hsz]
  · have hzlt : z < 0 := Int.lt_of_not_ge hz
    have hszlt : s * z < 0 := Int.mul_neg_of_pos_of_neg hs hzlt
    have hnsz : ¬ (0 ≤ s * z) := Int.not_le.mpr hszlt
    simp [hz, hnsz]

end Vec2

namespace Mat2

def zero : Mat2 := ⟨0, 0, 0, 0⟩
def id : Mat2 := ⟨1, 0, 0, 1⟩
def permSwap : Mat2 := ⟨0, 1, 1, 0⟩
def rot90 : Mat2 := ⟨0, -1, 1, 0⟩
def reflectX : Mat2 := ⟨1, 0, 0, -1⟩
def diag (d1 d2 : Int) : Mat2 := ⟨d1, 0, 0, d2⟩

def add (A B : Mat2) : Mat2 :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩

def sub (A B : Mat2) : Mat2 :=
  ⟨A.a11 - B.a11, A.a12 - B.a12, A.a21 - B.a21, A.a22 - B.a22⟩

def smul (c : Int) (A : Mat2) : Mat2 :=
  ⟨c * A.a11, c * A.a12, c * A.a21, c * A.a22⟩

def mul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21,
   A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21,
   A.a21 * B.a12 + A.a22 * B.a22⟩

def mulVec (A : Mat2) (x : Vec2) : Vec2 :=
  ⟨A.a11 * x.v1 + A.a12 * x.v2, A.a21 * x.v1 + A.a22 * x.v2⟩

def transpose (A : Mat2) : Mat2 :=
  ⟨A.a11, A.a21, A.a12, A.a22⟩

def trace (A : Mat2) : Int :=
  A.a11 + A.a22

def det (A : Mat2) : Int :=
  A.a11 * A.a22 - A.a12 * A.a21

def frobInner (A B : Mat2) : Int :=
  A.a11 * B.a11 + A.a12 * B.a12 + A.a21 * B.a21 + A.a22 * B.a22

def frobSq (A : Mat2) : Int :=
  frobInner A A

def charpoly (A : Mat2) (lam : Int) : Int :=
  lam * lam - trace A * lam + det A

def pow (A : Mat2) : Nat → Mat2
  | 0 => id
  | n + 1 => mul (pow A n) A

def IsInv (G Ginv : Mat2) : Prop :=
  mul G Ginv = id ∧ mul Ginv G = id

def IsOrtho (Q : Mat2) : Prop :=
  mul (transpose Q) Q = id ∧ mul Q (transpose Q) = id

def IsSym (A : Mat2) : Prop :=
  transpose A = A

def IsScaledOrtho (M : Mat2) (k : Int) : Prop :=
  mul (transpose M) M = smul k id ∧ mul M (transpose M) = smul k id

/-- Outer product `u v^T`. -/
def outer (u v : Vec2) : Mat2 :=
  ⟨u.v1 * v.v1, u.v1 * v.v2, u.v2 * v.v1, u.v2 * v.v2⟩

/-- Row 1 and Row 2 of `W1` (input neuron weight vectors). -/
def row1 (W : Mat2) : Vec2 := ⟨W.a11, W.a12⟩
def row2 (W : Mat2) : Vec2 := ⟨W.a21, W.a22⟩

/-- Column 1 and Column 2 of `W2` (output neuron weight vectors). -/
def col1 (W : Mat2) : Vec2 := ⟨W.a11, W.a21⟩
def col2 (W : Mat2) : Vec2 := ⟨W.a12, W.a22⟩

/-- Path-weighted input covariance `G_path(W1, W2) = sum_i ||w_{2,i}||^2 w_{1,i} w_{1,i}^T`. -/
def pathCov (W1 W2 : Mat2) : Mat2 :=
  add (smul (Vec2.normSq (col1 W2)) (outer (row1 W1) (row1 W1)))
      (smul (Vec2.normSq (col2 W2)) (outer (row2 W1) (row2 W1)))

/-- 2-layer ReLU circuit evaluation `W2 * ReLU(W1 * x)`. -/
def reluNet (W1 W2 : Mat2) (x : Vec2) : Vec2 :=
  mulVec W2 (Vec2.relu (mulVec W1 x))

/-- 4-edge Wilson-loop plaquette holonomy `T1 * T2 * T3 * T4`. -/
def plaquette (T1 T2 T3 T4 : Mat2) : Mat2 :=
  mul (mul (mul T1 T2) T3) T4

/-! ### Basic Matrix Identities -/

theorem id_mul (A : Mat2) : mul id A = A := by
  cases A; simp [mul, id]

theorem mul_id (A : Mat2) : mul A id = A := by
  cases A; simp [mul, id]

theorem mul_assoc (A B C : Mat2) : mul (mul A B) C = mul A (mul B C) := by
  cases A; cases B; cases C
  simp only [mul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem mulVec_mul (A B : Mat2) (x : Vec2) :
    mulVec (mul A B) x = mulVec A (mulVec B x) := by
  cases A; cases B; cases x
  simp only [mul, mulVec, Vec2.mk.injEq]
  refine ⟨?_, ?_⟩ <;> grind

theorem transpose_mul (A B : Mat2) :
    transpose (mul A B) = mul (transpose B) (transpose A) := by
  cases A; cases B
  simp only [mul, transpose, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem transpose_transpose (A : Mat2) : transpose (transpose A) = A := by
  cases A; simp [transpose]

theorem smul_mul (c : Int) (A B : Mat2) :
    mul (smul c A) B = smul c (mul A B) := by
  cases A; cases B
  simp only [mul, smul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem mul_smul (c : Int) (A B : Mat2) :
    mul A (smul c B) = smul c (mul A B) := by
  cases A; cases B
  simp only [mul, smul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem smul_smul (c d : Int) (A : Mat2) :
    smul c (smul d A) = smul (c * d) A := by
  cases A
  simp only [smul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem trace_smul (c : Int) (A : Mat2) :
    trace (smul c A) = c * trace A := by
  cases A; simp only [trace, smul]; grind

theorem det_smul (c : Int) (A : Mat2) :
    det (smul c A) = c * c * det A := by
  cases A; simp only [det, smul]; grind

theorem frobSq_smul (c : Int) (A : Mat2) :
    frobSq (smul c A) = c * c * frobSq A := by
  cases A; simp only [frobSq, frobInner, smul]; grind

theorem trace_transpose (A : Mat2) : trace (transpose A) = trace A := by
  cases A; simp [trace, transpose]

theorem det_transpose (A : Mat2) : det (transpose A) = det A := by
  cases A; simp only [det, transpose]; grind

/-! ### Family 1: Exact Gauge-Group Action and Function Preservation -/

/-- Exact linear composition invariance under any invertible internal gauge `G`. -/
theorem gauge_action_composition_invariant (W1 W2 G Ginv : Mat2)
    (hG : IsInv G Ginv) :
    mul (mul W2 Ginv) (mul G W1) = mul W2 W1 := by
  rw [mul_assoc W2 Ginv (mul G W1), ← mul_assoc Ginv G W1, hG.2, id_mul]

/-- The 2-neuron permutation `permSwap` is strictly orthogonal and self-inverse. -/
theorem permSwap_is_ortho : IsOrtho permSwap := by
  simp [IsOrtho, permSwap, transpose, mul, id]

theorem permSwap_is_inv : IsInv permSwap permSwap := by
  simp [IsInv, permSwap, mul, id]

/-- `rot90` is strictly orthogonal with determinant `+1`. -/
theorem rot90_is_ortho : IsOrtho rot90 := by
  simp [IsOrtho, rot90, transpose, mul, id]

theorem rot90_det : det rot90 = 1 := by
  simp [det, rot90]

/-- Permutation gauge preserves linear composition identically. -/
theorem perm_gauge_preserves_composition (W1 W2 : Mat2) :
    mul (mul W2 (transpose permSwap)) (mul permSwap W1) = mul W2 W1 := by
  exact gauge_action_composition_invariant W1 W2 permSwap (transpose permSwap)
    ⟨permSwap_is_ortho.2, permSwap_is_ortho.1⟩

/-- Elementwise ReLU is strictly equivariant under hidden-neuron permutation. -/
theorem relu_permSwap_equivariant (v : Vec2) :
    Vec2.relu (mulVec permSwap v) = mulVec permSwap (Vec2.relu v) := by
  cases v
  simp [Vec2.relu, mulVec, permSwap]

/-- Exact nonlinear ReLU network function preservation under hidden permutation `S_2`. -/
theorem relu_perm_network_function_invariant (W1 W2 : Mat2) (x : Vec2) :
    reluNet (mul permSwap W1) (mul W2 (transpose permSwap)) x = reluNet W1 W2 x := by
  unfold reluNet
  rw [mulVec_mul permSwap W1 x, relu_permSwap_equivariant (mulVec W1 x)]
  rw [← mulVec_mul (mul W2 (transpose permSwap)) permSwap (Vec2.relu (mulVec W1 x))]
  rw [mul_assoc W2 (transpose permSwap) permSwap, permSwap_is_ortho.1, mul_id]

/-- Elementwise ReLU is strictly equivariant under positive diagonal rescaling. -/
theorem pos_diag_relu_equivariant (d1 d2 : Int) (hd1 : 0 < d1) (hd2 : 0 < d2) (v : Vec2) :
    Vec2.relu (mulVec (diag d1 d2) v) = mulVec (diag d1 d2) (Vec2.relu v) := by
  cases v with
  | mk v1 v2 =>
    simp only [Vec2.relu, mulVec, diag, Int.zero_mul, Int.add_zero, Int.zero_add, Vec2.mk.injEq]
    exact ⟨Vec2.reluInt_pos_mul d1 v1 hd1, Vec2.reluInt_pos_mul d2 v2 hd2⟩

/-- Any orthogonal matrix preserves Euclidean inner products (attention QK scores). -/
theorem ortho_preserves_dot (Q : Mat2) (hQ : IsOrtho Q) (q k : Vec2) :
    Vec2.dot (mulVec Q q) (mulVec Q k) = Vec2.dot q k := by
  cases Q with
  | mk q11 q12 q21 q22 =>
    cases q with
    | mk x1 x2 =>
      cases k with
      | mk y1 y2 =>
        have h1 := hQ.1
        simp only [transpose, mul, id, Mat2.mk.injEq] at h1
        simp only [Vec2.dot, mulVec]
        grind

/-- Orthogonal residual gauge conjugates `W2 * W1` by exact similarity `Q (W2 W1) Q^T`. -/
theorem ortho_residual_gauge_conjugates_composition (W1 W2 Q : Mat2) :
    mul (mul Q W2) (mul W1 (transpose Q)) = mul (mul Q (mul W2 W1)) (transpose Q) := by
  rw [mul_assoc Q W2 (mul W1 (transpose Q)), ← mul_assoc W2 W1 (transpose Q),
      ← mul_assoc Q (mul W2 W1) (transpose Q)]

/-! ### Family 2: Exact Invariance of Trace, Determinant, Charpoly, Frobenius, Wilson Loops, and Gram Matrices -/

theorem trace_mul_comm (A B : Mat2) : trace (mul A B) = trace (mul B A) := by
  cases A; cases B; simp only [trace, mul]; grind

theorem det_mul (A B : Mat2) : det (mul A B) = det A * det B := by
  cases A; cases B; simp only [det, mul]; grind

theorem det_id : det id = 1 := by
  simp [det, id]

/-- Trace is strictly invariant under arbitrary invertible similarity `G U G^{-1}`. -/
theorem trace_conj_invariant (U G Ginv : Mat2) (hG : IsInv G Ginv) :
    trace (mul (mul G U) Ginv) = trace U := by
  rw [trace_mul_comm (mul G U) Ginv, ← mul_assoc Ginv G U, hG.2, id_mul]

/-- Determinant is strictly invariant under arbitrary invertible similarity `G U G^{-1}`. -/
theorem det_conj_invariant (U G Ginv : Mat2) (hG : IsInv G Ginv) :
    det (mul (mul G U) Ginv) = det U := by
  have hdet : det G * det Ginv = 1 := by
    rw [← det_mul, hG.1, det_id]
  rw [det_mul, det_mul]
  grind

/-- Characteristic polynomial is identically invariant under arbitrary invertible similarity. -/
theorem charpoly_conj_invariant (U G Ginv : Mat2) (hG : IsInv G Ginv) (lam : Int) :
    charpoly (mul (mul G U) Ginv) lam = charpoly U lam := by
  unfold charpoly
  rw [trace_conj_invariant U G Ginv hG, det_conj_invariant U G Ginv hG]

/-- Powers of a conjugate operator equal the conjugate of the power for every `k : Nat`. -/
theorem conj_pow (U G Ginv : Mat2) (hG : IsInv G Ginv) (k : Nat) :
    pow (mul (mul G U) Ginv) k = mul (mul G (pow U k)) Ginv := by
  induction k with
  | zero =>
    simp only [pow, mul_id, hG.1]
  | succ n ih =>
    simp only [pow]
    rw [ih]
    calc
      mul (mul (mul G (pow U n)) Ginv) (mul (mul G U) Ginv)
          = mul (mul G (pow U n)) (mul Ginv (mul (mul G U) Ginv)) := by rw [mul_assoc]
      _ = mul (mul G (pow U n)) (mul (mul Ginv (mul G U)) Ginv) := by rw [mul_assoc Ginv (mul G U) Ginv]
      _ = mul (mul G (pow U n)) (mul (mul (mul Ginv G) U) Ginv) := by rw [← mul_assoc Ginv G U]
      _ = mul (mul G (pow U n)) (mul U Ginv) := by rw [hG.2, id_mul]
      _ = mul (mul (mul G (pow U n)) U) Ginv := by rw [← mul_assoc]
      _ = mul (mul G (mul (pow U n) U)) Ginv := by rw [mul_assoc G (pow U n) U]

/-- Wilson-loop trace spectrum invariance: `Tr((G U G^{-1})^k) = Tr(U^k)` for all `k`. -/
theorem wilson_loop_trace_invariant (U G Ginv : Mat2) (hG : IsInv G Ginv) (k : Nat) :
    trace (pow (mul (mul G U) Ginv) k) = trace (pow U k) := by
  rw [conj_pow U G Ginv hG k, trace_conj_invariant (pow U k) G Ginv hG]

/-- 4-edge Wilson-loop plaquette transforms covariantly under gauge transport. -/
theorem wilson_plaquette_covariant (T1 T2 T3 T4 G Ginv : Mat2) (hG : IsInv G Ginv) :
    plaquette (mul (mul G T1) Ginv) (mul (mul G T2) Ginv)
              (mul (mul G T3) Ginv) (mul (mul G T4) Ginv)
      = mul (mul G (plaquette T1 T2 T3 T4)) Ginv := by
  unfold plaquette
  have step : ∀ X Y : Mat2,
      mul (mul (mul G X) Ginv) (mul (mul G Y) Ginv) = mul (mul G (mul X Y)) Ginv := by
    intro X Y
    calc
      mul (mul (mul G X) Ginv) (mul (mul G Y) Ginv)
          = mul (mul G X) (mul Ginv (mul (mul G Y) Ginv)) := by rw [mul_assoc]
      _ = mul (mul G X) (mul (mul Ginv (mul G Y)) Ginv) := by rw [mul_assoc Ginv (mul G Y) Ginv]
      _ = mul (mul G X) (mul (mul (mul Ginv G) Y) Ginv) := by rw [← mul_assoc Ginv G Y]
      _ = mul (mul G X) (mul Y Ginv) := by rw [hG.2, id_mul]
      _ = mul (mul (mul G X) Y) Ginv := by rw [← mul_assoc]
      _ = mul (mul G (mul X Y)) Ginv := by rw [mul_assoc G X Y]
  rw [step T1 T2, step (mul T1 T2) T3, step (mul (mul T1 T2) T3) T4]

/-- Exact Wilson-loop plaquette trace invariance for every power `k : Nat`. -/
theorem wilson_plaquette_trace_invariant (T1 T2 T3 T4 G Ginv : Mat2) (hG : IsInv G Ginv) (k : Nat) :
    trace (pow (plaquette (mul (mul G T1) Ginv) (mul (mul G T2) Ginv)
                          (mul (mul G T3) Ginv) (mul (mul G T4) Ginv)) k)
      = trace (pow (plaquette T1 T2 T3 T4) k) := by
  rw [wilson_plaquette_covariant T1 T2 T3 T4 G Ginv hG]
  exact wilson_loop_trace_invariant (plaquette T1 T2 T3 T4) G Ginv hG k

/-- Frobenius inner product equals `trace (A^T * B)`. -/
theorem frobInner_eq_trace_transpose_mul (A B : Mat2) :
    frobInner A B = trace (mul (transpose A) B) := by
  cases A; cases B; simp only [frobInner, trace, mul, transpose]; grind

/-- Orthogonal Gram / Read-Control cross-product invariance: `(Q U)^T (Q V) = U^T V`. -/
theorem gram_read_control_ortho_invariant (Q U V : Mat2) (hQ : IsOrtho Q) :
    mul (transpose (mul Q U)) (mul Q V) = mul (transpose U) V := by
  rw [transpose_mul Q U, mul_assoc (transpose U) (transpose Q) (mul Q V),
      ← mul_assoc (transpose Q) Q V, hQ.1, id_mul]

/-- Frobenius inner product (and hence Hilbert-Schmidt / CKA numerator) is `O(2)`-invariant. -/
theorem frobInner_ortho_left (Q A B : Mat2) (hQ : IsOrtho Q) :
    frobInner (mul Q A) (mul Q B) = frobInner A B := by
  rw [frobInner_eq_trace_transpose_mul, frobInner_eq_trace_transpose_mul]
  rw [gram_read_control_ortho_invariant Q A B hQ]

theorem frobInner_ortho_right (Q A B : Mat2) (hQ : IsOrtho Q) :
    frobInner (mul A Q) (mul B Q) = frobInner A B := by
  rw [frobInner_eq_trace_transpose_mul, frobInner_eq_trace_transpose_mul]
  rw [transpose_mul A Q, mul_assoc (transpose Q) (transpose A) (mul B Q)]
  rw [trace_mul_comm (transpose Q) (mul (transpose A) (mul B Q))]
  rw [mul_assoc (transpose A) (mul B Q) (transpose Q)]
  rw [mul_assoc B Q (transpose Q), hQ.2, mul_id]

theorem frobInner_ortho_conj (Q A B : Mat2) (hQ : IsOrtho Q) :
    frobInner (mul (mul Q A) (transpose Q)) (mul (mul Q B) (transpose Q)) = frobInner A B := by
  have hQt : IsOrtho (transpose Q) := by
    refine ⟨?_, ?_⟩
    · rw [transpose_transpose]; exact hQ.2
    · rw [transpose_transpose]; exact hQ.1
  rw [frobInner_ortho_right (transpose Q) (mul Q A) (mul Q B) hQt]
  exact frobInner_ortho_left Q A B hQ

theorem frobSq_ortho_left (Q A : Mat2) (hQ : IsOrtho Q) :
    frobSq (mul Q A) = frobSq A :=
  frobInner_ortho_left Q A A hQ

theorem frobSq_ortho_right (Q A : Mat2) (hQ : IsOrtho Q) :
    frobSq (mul A Q) = frobSq A :=
  frobInner_ortho_right Q A A hQ

theorem frobSq_ortho_conj (Q A : Mat2) (hQ : IsOrtho Q) :
    frobSq (mul (mul Q A) (transpose Q)) = frobSq A :=
  frobInner_ortho_conj Q A A hQ

/-- Path-weighted covariance `G_path(W1, W2)` is strictly invariant under hidden permutation `S_2`. -/
theorem pathCov_perm_invariant (W1 W2 : Mat2) :
    pathCov (mul permSwap W1) (mul W2 (transpose permSwap)) = pathCov W1 W2 := by
  cases W1; cases W2
  simp only [pathCov, permSwap, transpose, mul, add, smul, outer, row1, row2, col1, col2,
             Vec2.normSq, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Path-weighted covariance `G_path(W1, W2)` is strictly covariant under `O(2)` input/output gauges. -/
theorem pathCov_ortho_covariant (W1 W2 Q R : Mat2) (hR : IsOrtho R) :
    pathCov (mul W1 (transpose Q)) (mul R W2) = mul (mul Q (pathCov W1 W2)) (transpose Q) := by
  cases W1; cases W2; cases Q; cases R
  have hR1 := hR.1
  simp only [transpose, mul, id, Mat2.mk.injEq] at hR1
  simp only [pathCov, mul, transpose, add, smul, outer, row1, row2, col1, col2,
             Vec2.normSq, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Consequently, `trace`, `det`, and `frobSq` of `G_path` are invariant under `S_2 x O(2) x O(2)`. -/
theorem pathCov_spectrum_ortho_invariant (W1 W2 Q R : Mat2) (hQ : IsOrtho Q) (hR : IsOrtho R) :
    trace (pathCov (mul W1 (transpose Q)) (mul R W2)) = trace (pathCov W1 W2) ∧
    det (pathCov (mul W1 (transpose Q)) (mul R W2)) = det (pathCov W1 W2) ∧
    frobSq (pathCov (mul W1 (transpose Q)) (mul R W2)) = frobSq (pathCov W1 W2) := by
  rw [pathCov_ortho_covariant W1 W2 Q R hR]
  have hQi : IsInv Q (transpose Q) := ⟨hQ.2, hQ.1⟩
  exact ⟨trace_conj_invariant _ Q (transpose Q) hQi,
         det_conj_invariant _ Q (transpose Q) hQi,
         frobSq_ortho_conj Q _ hQ⟩

/-! ### Exact Rational Algebra (`Q`, `QMat2`) for Positive Diagonal Rescaling `R_{>0}^2` and Pythagorean `SO(2, Q)` -/

/-- Exact rational number with proof of nonzero denominator (zero `Float`). -/
structure Q where
  num : Int
  den : Int
  hden : den ≠ 0

namespace Q

def zero : Q := ⟨0, 1, by omega⟩
def one : Q := ⟨1, 1, by omega⟩

def eq (a b : Q) : Prop := a.num * b.den = b.num * a.den

def isPos (a : Q) : Prop := 0 < a.num * a.den

def isNonneg (a : Q) : Prop := 0 ≤ a.num * a.den

def add (a b : Q) : Q :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_ne_zero a.hden b.hden⟩

def mul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_ne_zero a.hden b.hden⟩

def inv (a : Q) (ha : a.num ≠ 0) : Q :=
  ⟨a.den, a.num, ha⟩

def relu (a : Q) : Q :=
  if 0 ≤ a.num * a.den then a else zero

theorem pos_num_ne_zero (a : Q) (ha : isPos a) : a.num ≠ 0 := by
  intro h0
  unfold isPos at ha
  rw [h0, Int.zero_mul] at ha
  omega

theorem eq_trans {a b c : Q} (hab : eq a b) (hbc : eq b c) : eq a c := by
  unfold eq at hab hbc ⊢
  have hmul : (a.num * c.den - c.num * a.den) * b.den = 0 := by grind
  rcases Int.mul_eq_zero.mp hmul with h0 | hd0
  · omega
  · exact False.elim (b.hden hd0)

theorem relu_congr {u v : Q} (huv : eq u v) : eq (relu u) (relu v) := by
  unfold eq at huv
  unfold relu eq zero
  have hsign : (u.num * u.den) * (v.den * v.den) = (v.num * v.den) * (u.den * u.den) := by grind
  have hsq_pos : ∀ z : Int, z ≠ 0 → 0 < z * z := fun z hz => by
    have : z < 0 ∨ 0 < z := by omega
    rcases this with h | h
    · exact Int.mul_pos_of_neg_of_neg h h
    · exact Int.mul_pos h h
  have hud2 : 0 < u.den * u.den := hsq_pos u.den u.hden
  have hvd2 : 0 < v.den * v.den := hsq_pos v.den v.hden
  by_cases hu : 0 ≤ u.num * u.den
  · have hv : 0 ≤ v.num * v.den := by
      by_cases hvc : 0 ≤ v.num * v.den
      · exact hvc
      · have hvlt : v.num * v.den < 0 := Int.lt_of_not_ge hvc
        have hrhs : (v.num * v.den) * (u.den * u.den) < 0 := Int.mul_neg_of_neg_of_pos hvlt hud2
        have hlhs : 0 ≤ (u.num * u.den) * (v.den * v.den) := Int.mul_nonneg hu (Int.le_of_lt hvd2)
        omega
    simp only [hu, hv, ↓reduceIte]
    exact huv
  · have hnv : ¬ (0 ≤ v.num * v.den) := by
      intro hv
      have hult : u.num * u.den < 0 := Int.lt_of_not_ge hu
      have hlhs : (u.num * u.den) * (v.den * v.den) < 0 := Int.mul_neg_of_neg_of_pos hult hvd2
      have hrhs : 0 ≤ (v.num * v.den) * (u.den * u.den) := Int.mul_nonneg hv (Int.le_of_lt hud2)
      omega
    simp only [hu, hnv, ↓reduceIte]

theorem mul_inv_right (a : Q) (ha : a.num ≠ 0) : eq (mul a (inv a ha)) one := by
  unfold eq mul inv one
  grind

theorem mul_inv_left (a : Q) (ha : a.num ≠ 0) : eq (mul (inv a ha) a) one := by
  unfold eq mul inv one
  grind

/-- Exact positive homogeneity of ReLU over `Q`: `relu(s * x) = s * relu(x)` for `s > 0`. -/
theorem relu_pos_mul (s x : Q) (hs : isPos s) :
    eq (relu (mul s x)) (mul s (relu x)) := by
  unfold isPos at hs
  unfold relu mul eq zero
  have hprod : (s.num * x.num) * (s.den * x.den) = (s.num * s.den) * (x.num * x.den) := by grind
  by_cases hx : 0 ≤ x.num * x.den
  · have hsx : 0 ≤ (s.num * x.num) * (s.den * x.den) := by
      rw [hprod]
      exact Int.mul_nonneg (Int.le_of_lt hs) hx
    simp [hx, hsx]
  · have hxlt : x.num * x.den < 0 := Int.lt_of_not_ge hx
    have hsxlt : (s.num * x.num) * (s.den * x.den) < 0 := by
      rw [hprod]
      exact Int.mul_neg_of_pos_of_neg hs hxlt
    have hnsx : ¬ (0 ≤ (s.num * x.num) * (s.den * x.den)) := Int.not_le.mpr hsxlt
    simp [hx, hnsx]

end Q

/-- Exact 2-vector over `Q`. -/
structure QVec2 where
  v1 : Q
  v2 : Q

/-- Exact 2x2 matrix over `Q`. -/
structure QMat2 where
  a11 : Q
  a12 : Q
  a21 : Q
  a22 : Q

namespace QMat2

def eq (A B : QMat2) : Prop :=
  Q.eq A.a11 B.a11 ∧ Q.eq A.a12 B.a12 ∧ Q.eq A.a21 B.a21 ∧ Q.eq A.a22 B.a22

def vecEq (x y : QVec2) : Prop :=
  Q.eq x.v1 y.v1 ∧ Q.eq x.v2 y.v2

def id : QMat2 := ⟨Q.one, Q.zero, Q.zero, Q.one⟩

def diag (s1 s2 : Q) : QMat2 := ⟨s1, Q.zero, Q.zero, s2⟩

def mul (A B : QMat2) : QMat2 :=
  ⟨Q.add (Q.mul A.a11 B.a11) (Q.mul A.a12 B.a21),
   Q.add (Q.mul A.a11 B.a12) (Q.mul A.a12 B.a22),
   Q.add (Q.mul A.a21 B.a11) (Q.mul A.a22 B.a21),
   Q.add (Q.mul A.a21 B.a12) (Q.mul A.a22 B.a22)⟩

def transpose (A : QMat2) : QMat2 :=
  ⟨A.a11, A.a21, A.a12, A.a22⟩

def det (A : QMat2) : Q :=
  let p1 := Q.mul A.a11 A.a22
  let p2 := Q.mul A.a12 A.a21
  ⟨p1.num * p2.den - p2.num * p1.den, p1.den * p2.den, Int.mul_ne_zero p1.hden p2.hden⟩

def mulVec (A : QMat2) (x : QVec2) : QVec2 :=
  ⟨Q.add (Q.mul A.a11 x.v1) (Q.mul A.a12 x.v2),
   Q.add (Q.mul A.a21 x.v1) (Q.mul A.a22 x.v2)⟩

def reluVec (x : QVec2) : QVec2 :=
  ⟨Q.relu x.v1, Q.relu x.v2⟩

def reluNet (W1 W2 : QMat2) (x : QVec2) : QVec2 :=
  mulVec W2 (reluVec (mulVec W1 x))

/-- Dense infinite family of exact rational `SO(2, Q)` rotations parameterized by `(a, b)`. -/
def pythagoreanSO2 (a b : Int) (hab : a * a + b * b ≠ 0) : QMat2 :=
  let d := a * a + b * b
  ⟨⟨a * a - b * b, d, hab⟩,
   ⟨-(2 * a * b), d, hab⟩,
   ⟨2 * a * b, d, hab⟩,
   ⟨a * a - b * b, d, hab⟩⟩

/-- Every Pythagorean rotation is strictly orthogonal (`Q^T Q = I` and `Q Q^T = I`) over `Q`. -/
theorem pythagoreanSO2_is_ortho (a b : Int) (hab : a * a + b * b ≠ 0) :
    eq (mul (transpose (pythagoreanSO2 a b hab)) (pythagoreanSO2 a b hab)) id ∧
    eq (mul (pythagoreanSO2 a b hab) (transpose (pythagoreanSO2 a b hab))) id := by
  refine ⟨?_, ?_⟩
  · unfold eq mul transpose pythagoreanSO2 id Q.add Q.mul Q.eq Q.one Q.zero
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  · unfold eq mul transpose pythagoreanSO2 id Q.add Q.mul Q.eq Q.one Q.zero
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Every Pythagorean rotation has exact determinant `+1` over `Q`. -/
theorem pythagoreanSO2_det_one (a b : Int) (hab : a * a + b * b ≠ 0) :
    Q.eq (det (pythagoreanSO2 a b hab)) Q.one := by
  unfold det pythagoreanSO2 Q.mul Q.eq Q.one
  grind

/-- Exact positive diagonal rescaling `D = diag(s1, s2)` preserves the nonlinear ReLU
    network `W2 * ReLU(W1 * x)` pointwise over exact rationals `Q` for ANY `s1, s2 > 0`. -/
theorem pos_diag_gauge_preserves_relu_qnetwork (W1 W2 : QMat2) (s1 s2 : Q)
    (hs1 : Q.isPos s1) (hs2 : Q.isPos s2) (x : QVec2) :
    let D := diag s1 s2
    let Dinv := diag (Q.inv s1 (Q.pos_num_ne_zero s1 hs1))
                     (Q.inv s2 (Q.pos_num_ne_zero s2 hs2))
    vecEq (reluNet (mul D W1) (mul W2 Dinv) x) (reluNet W1 W2 x) := by
  intro D Dinv
  have h1ne : s1.num ≠ 0 := Q.pos_num_ne_zero s1 hs1
  have h2ne : s2.num ≠ 0 := Q.pos_num_ne_zero s2 hs2
  let z1 := Q.add (Q.mul W1.a11 x.v1) (Q.mul W1.a12 x.v2)
  let z2 := Q.add (Q.mul W1.a21 x.v1) (Q.mul W1.a22 x.v2)
  let r1 := Q.relu (Q.add (Q.mul (Q.add (Q.mul s1 W1.a11) (Q.mul Q.zero W1.a21)) x.v1)
                          (Q.mul (Q.add (Q.mul s1 W1.a12) (Q.mul Q.zero W1.a22)) x.v2))
  let r2 := Q.relu (Q.add (Q.mul (Q.add (Q.mul Q.zero W1.a11) (Q.mul s2 W1.a21)) x.v1)
                          (Q.mul (Q.add (Q.mul Q.zero W1.a12) (Q.mul s2 W1.a22)) x.v2))
  have hz1 : Q.eq (Q.add (Q.mul (Q.add (Q.mul s1 W1.a11) (Q.mul Q.zero W1.a21)) x.v1)
                         (Q.mul (Q.add (Q.mul s1 W1.a12) (Q.mul Q.zero W1.a22)) x.v2))
                  (Q.mul s1 z1) := by
    unfold z1 Q.eq Q.add Q.mul Q.zero; grind
  have hz2 : Q.eq (Q.add (Q.mul (Q.add (Q.mul Q.zero W1.a11) (Q.mul s2 W1.a21)) x.v1)
                         (Q.mul (Q.add (Q.mul Q.zero W1.a12) (Q.mul s2 W1.a22)) x.v2))
                  (Q.mul s2 z2) := by
    unfold z2 Q.eq Q.add Q.mul Q.zero; grind
  have hr1 : Q.eq r1 (Q.mul s1 (Q.relu z1)) :=
    Q.eq_trans (Q.relu_congr hz1) (Q.relu_pos_mul s1 z1 hs1)
  have hr2 : Q.eq r2 (Q.mul s2 (Q.relu z2)) :=
    Q.eq_trans (Q.relu_congr hz2) (Q.relu_pos_mul s2 z2 hs2)
  have row_cancel : ∀ (w1 w2 : Q),
      Q.eq (Q.add (Q.mul (Q.add (Q.mul w1 (Q.inv s1 h1ne)) (Q.mul w2 Q.zero)) r1)
                  (Q.mul (Q.add (Q.mul w1 Q.zero) (Q.mul w2 (Q.inv s2 h2ne))) r2))
           (Q.add (Q.mul w1 (Q.relu z1)) (Q.mul w2 (Q.relu z2))) := by
    intro w1 w2
    simp only [Q.eq, Q.add, Q.mul, Q.inv, Q.zero] at hr1 hr2 ⊢
    grind
  exact ⟨row_cancel W2.a11 W2.a12, row_cancel W2.a21 W2.a22⟩

end QMat2

/-! ### Family 3: Raw Weight-Metric Failure Theorems -/

/-- Constructive raw weight-metric failure under `S_2` hidden-neuron permutation:
    an exact gauge clone with identical ReLU I/O on all inputs and identical canonical
    invariants has STRICTLY NEGATIVE raw weight inner product (`< 0`). -/
theorem raw_weight_metric_failure_perm_negative :
    ∃ (W1 W2 : Mat2),
      let W1' := mul permSwap W1
      let W2' := mul W2 (transpose permSwap)
      (∀ x : Vec2, reluNet W1' W2' x = reluNet W1 W2 x) ∧
      (mul W2' W1' = mul W2 W1) ∧
      (pathCov W1' W2' = pathCov W1 W2) ∧
      (frobInner W1 W1' + frobInner W2 W2' < 0) := by
  refine ⟨⟨1, 0, -1, 0⟩, ⟨1, -1, 0, 0⟩, ?_⟩
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro x
    exact relu_perm_network_function_invariant ⟨1, 0, -1, 0⟩ ⟨1, -1, 0, 0⟩ x
  · exact perm_gauge_preserves_composition ⟨1, 0, -1, 0⟩ ⟨1, -1, 0, 0⟩
  · exact pathCov_perm_invariant ⟨1, 0, -1, 0⟩ ⟨1, -1, 0, 0⟩
  · simp [permSwap, transpose, mul, frobInner]

/-- Constructive raw weight-metric collapse (`cos = 0`) under exact `SO(2)` rotation:
    `rot90` preserves composition and all canonical spectral invariants while driving
    raw Frobenius inner product to exactly `0` and raw squared L2 distance strictly positive. -/
theorem raw_weight_metric_failure_ortho_zero :
    ∃ (W1 W2 : Mat2),
      let W1' := mul rot90 W1
      let W2' := mul W2 (transpose rot90)
      (mul W2' W1' = mul W2 W1) ∧
      (trace (mul W2' W1') = trace (mul W2 W1)) ∧
      (det (mul W2' W1') = det (mul W2 W1)) ∧
      (frobSq (mul W2' W1') = frobSq (mul W2 W1)) ∧
      (frobInner W1 W1' = 0) ∧
      (frobInner W2 W2' = 0) ∧
      (0 < frobSq (sub W1 W1')) := by
  refine ⟨⟨1, 0, 0, 1⟩, ⟨2, 0, 0, 2⟩, ?_⟩
  have hInv : IsInv rot90 (transpose rot90) := ⟨rot90_is_ortho.2, rot90_is_ortho.1⟩
  have hComp : mul (mul ⟨2, 0, 0, 2⟩ (transpose rot90)) (mul rot90 ⟨1, 0, 0, 1⟩)
      = mul ⟨2, 0, 0, 2⟩ ⟨1, 0, 0, 1⟩ :=
    gauge_action_composition_invariant ⟨1, 0, 0, 1⟩ ⟨2, 0, 0, 2⟩ rot90 (transpose rot90) hInv
  refine ⟨hComp, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hComp]
  · rw [hComp]
  · rw [hComp]
  · simp [rot90, mul, frobInner]
  · simp [rot90, transpose, mul, frobInner]
  · simp [rot90, mul, sub, frobSq, frobInner]

/-! ### Family 4: Functional-vs-Mechanistic Separation & Exact 2x2 Orthogonal Similarity Completeness -/

/-- Functional-vs-Mechanistic Separation Theorem:
    Constructs two circuits `(W1_A, W2_A)` and `(W1_B, W2_B)` with:
      1. Identical linear product `W2_A * W1_A = W2_B * W1_B`,
      2. Identical nonlinear ReLU I/O `reluNet A x = reluNet B x` for ALL non-negative
         inputs `x` (`0 <= x.v1 /\ 0 <= x.v2`, representing the shared training domain),
      3. STRICTLY DISTINCT internal path-covariance spectral invariants (`trace` and `det`
         of `pathCov`), proving canonical internal invariants strictly refine input-output equivalence. -/
theorem functional_vs_mechanistic_separation :
    ∃ (W1A W2A W1B W2B : Mat2),
      mul W2A W1A = mul W2B W1B ∧
      (∀ x : Vec2, 0 ≤ x.v1 → 0 ≤ x.v2 → reluNet W1A W2A x = reluNet W1B W2B x) ∧
      trace (pathCov W1A W2A) ≠ trace (pathCov W1B W2B) ∧
      det (pathCov W1A W2A) ≠ det (pathCov W1B W2B) := by
  -- Circuit A: decoupled rank-1 basis neurons (sparse orthogonal mechanism).
  -- Circuit B: rotated/mixed balanced neurons computing the exact same sum on R_+^2.
  let W1A : Mat2 := ⟨2, 0, 0, 2⟩
  let W2A : Mat2 := ⟨1, 0, 0, 1⟩
  let W1B : Mat2 := ⟨1, 1, 1, 1⟩
  let W2B : Mat2 := ⟨2, 0, 0, 2⟩
  -- Wait: check W2B * W1B = [[2,2],[2,2]] vs W2A * W1A = [[2,0],[0,2]] — adjust W1A, W2A to BOTH give [[2,2],[2,2]]!
  -- Circuit A (single-rank shared direction + zero dead neuron): W1A = [[2,2],[0,0]], W2A = [[1,0],[1,0]] -> W2A*W1A = [[2,2],[2,2]].
  -- Circuit B (split across two equal neurons): W1B = [[1,1],[1,1]], W2B = [[1,1],[1,1]] -> W2B*W1B = [[2,2],[2,2]]!
  -- Check pathCov:
  --   A: ||col1 W2A||^2 = 2, row1 W1A = (2,2) -> outer = [[4,4],[4,4]], pathCov A = [[8,8],[8,8]] -> trace = 16!
  --   B: each neuron has ||col||^2 = 2, row = (1,1) -> outer = [[1,1],[1,1]], sum of 2 = [[4,4],[4,4]] -> trace = 8!
  -- Even better for det separation too:
  --   Circuit A: W1A = [[2,0],[0,2]], W2A = [[1,1],[1,1]] -> W2A*W1A = [[2,2],[2,2]]!
  --     reluNet A (x1, x2) for x1,x2 >= 0: relu(2x1, 2x2) = (2x1, 2x2), W2A*(2x1,2x2) = (2x1+2x2, 2x1+2x2)!
  --     pathCov A: col1 W2A=(1,1) normSq=2, row1=(2,0) -> [[8,0],[0,0]]; col2 normSq=2, row2=(0,2) -> [[0,0],[0,8]]
  --     -> pathCov A = [[8,0],[0,8]] -> trace = 16, det = 64!
  --   Circuit B: W1B = [[1,1],[1,1]], W2B = [[1,1],[1,1]] -> W2B*W1B = [[2,2],[2,2]]!
  --     reluNet B (x1, x2) for x1,x2 >= 0: relu(x1+x2, x1+x2) = (x1+x2, x1+x2), W2B*(...) = (2x1+2x2, 2x1+2x2)!
  --     pathCov B = [[4,4],[4,4]] -> trace = 8, det = 0!
  refine ⟨⟨2, 0, 0, 2⟩, ⟨1, 1, 1, 1⟩, ⟨1, 1, 1, 1⟩, ⟨1, 1, 1, 1⟩, ?_, ?_, ?_, ?_⟩
  · simp [mul]
  · intro x hx1 hx2
    cases x with
    | mk x1 x2 =>
      dsimp at hx1 hx2
      have h2x1 : 0 ≤ 2 * x1 + 0 * x2 := by omega
      have h2x2 : 0 ≤ 0 * x1 + 2 * x2 := by omega
      have hsum : 0 ≤ 1 * x1 + 1 * x2 := by omega
      simp only [reluNet, mulVec, Vec2.relu, Vec2.reluInt, h2x1, h2x2, hsum, ↓reduceIte, Vec2.mk.injEq]
      omega
  · simp [pathCov, trace, add, smul, outer, row1, row2, col1, col2, Vec2.normSq]
  · simp [pathCov, det, add, smul, outer, row1, row2, col1, col2, Vec2.normSq]

/-- Exact Frobenius-trace-determinant identity for symmetric 2x2 matrices. -/
theorem sym2_frobSq_eq_trace_det (A : Mat2) (hA : IsSym A) :
    frobSq A = trace A * trace A - 2 * det A := by
  cases A with
  | mk a11 a12 a21 a22 =>
    simp only [IsSym, transpose, Mat2.mk.injEq] at hA
    simp only [frobSq, frobInner, trace, det]
    grind

/-- Exact skew-part norm identity for arbitrary (possibly non-symmetric) 2x2 matrices:
    `frobSq A - (trace A)^2 + 2 * det A = (a12 - a21)^2`. -/
theorem general2_skew_sq_identity (A : Mat2) :
    frobSq A - trace A * trace A + 2 * det A = (A.a12 - A.a21) * (A.a12 - A.a21) := by
  cases A
  simp only [frobSq, frobInner, trace, det]
  grind

/-- Exact converse direction: scaled orthogonal similarity `M A M^T = k * B` (`k > 0`)
    preserves `trace`, `det`, and `frobSq` identically. -/
theorem scaled_ortho_preserves_invariants (A B M : Mat2) (k : Int)
    (hk : 0 < k) (hM : IsScaledOrtho M k) (hSim : mul (mul M A) (transpose M) = smul k B) :
    trace A = trace B ∧ det A = det B ∧ frobSq A = frobSq B := by
  have hk_ne : k ≠ 0 := by omega
  have htr : trace A = trace B := by
    have h1 : k * trace B = trace (smul k B) := (trace_smul k B).symm
    have h2 : trace (mul (mul M A) (transpose M)) = k * trace A := by
      rw [trace_mul_comm (mul M A) (transpose M), ← mul_assoc (transpose M) M A,
          hM.1, smul_mul, id_mul, trace_smul]
    rw [hSim] at h2
    have hEq : k * trace A = k * trace B := by rw [← h2, ← h1]
    exact (Int.mul_eq_mul_left_iff hk_ne).mp hEq
  have hdetM_sq : det M * det M = k * k := by
    have h1 : det (mul (transpose M) M) = det (smul k id) := congrArg det hM.1
    rw [det_mul, det_transpose, det_smul, det_id, Int.mul_one] at h1
    exact h1
  have hdet : det A = det B := by
    have h1 : det (mul (mul M A) (transpose M)) = det (smul k B) := congrArg det hSim
    rw [det_mul, det_mul, det_transpose, det_smul] at h1
    have h2 : (det M * det M) * det A = k * k * det B := by grind
    rw [hdetM_sq] at h2
    have hkk_ne : k * k ≠ 0 := Int.mul_ne_zero hk_ne hk_ne
    exact (Int.mul_eq_mul_left_iff hkk_ne).mp h2
  have hfrob : frobSq A = frobSq B := by
    have h1 : frobSq (mul (mul M A) (transpose M)) = frobSq (smul k B) := congrArg frobSq hSim
    rw [frobSq_smul] at h1
    have h2 : frobSq (mul (mul M A) (transpose M)) = k * k * frobSq A := by
      rw [frobSq, frobInner_eq_trace_transpose_mul]
      rw [transpose_mul (mul M A) (transpose M), transpose_transpose, transpose_mul M A]
      calc
        trace (mul (mul M (mul (transpose A) (transpose M))) (mul (mul M A) (transpose M)))
            = trace (mul (mul M (transpose A)) (mul (mul (transpose M) M) (mul A (transpose M)))) := by
              rw [← mul_assoc M (transpose A) (transpose M)]
              rw [mul_assoc (mul M (transpose A)) (transpose M) (mul (mul M A) (transpose M))]
              rw [← mul_assoc (transpose M) (mul M A) (transpose M)]
              rw [← mul_assoc (transpose M) M A]
              rw [mul_assoc (mul (transpose M) M) A (transpose M)]
        _ = trace (mul (mul M (transpose A)) (mul (smul k id) (mul A (transpose M)))) := by
              rw [hM.1]
        _ = k * trace (mul (mul M (transpose A)) (mul A (transpose M))) := by
              rw [smul_mul, id_mul, mul_smul, trace_smul]
        _ = k * trace (mul (transpose M) (mul (mul M (transpose A)) A)) := by
              rw [← mul_assoc (mul M (transpose A)) A (transpose M)]
              rw [trace_mul_comm _ (transpose M)]
        _ = k * trace (mul (mul (transpose M) M) (mul (transpose A) A)) := by
              rw [mul_assoc M (transpose A) A, ← mul_assoc (transpose M) M (mul (transpose A) A)]
        _ = k * trace (mul (smul k id) (mul (transpose A) A)) := by
              rw [hM.1]
        _ = k * k * frobSq A := by
              rw [smul_mul, id_mul, trace_smul, frobSq, frobInner_eq_trace_transpose_mul]
              grind
    rw [h2] at h1
    have hkk_ne : k * k ≠ 0 := Int.mul_ne_zero hk_ne hk_ne
    exact (Int.mul_eq_mul_left_iff hkk_ne).mp h1
  exact ⟨htr, hdet, hfrob⟩

/-- Constructive exact 2x2 Symmetric Orthogonal Similarity Completeness Theorem:
    Two symmetric 2x2 matrices share `(trace, det)` IF AND ONLY IF they are
    orthogonally similar (witnessed constructively with zero square roots via
    bisector reflection or 90-degree rotation). -/
theorem sym2_ortho_similarity_complete (A B : Mat2) (hA : IsSym A) (hB : IsSym B) :
    (trace A = trace B ∧ det A = det B) ↔
      ∃ (M : Mat2) (k : Int), 0 < k ∧ IsScaledOrtho M k ∧ mul (mul M A) (transpose M) = smul k B := by
  constructor
  · rintro ⟨htr, hdet⟩
    cases A with
    | mk a11 a12 a21 a22 =>
      cases B with
      | mk b11 b12 b21 b22 =>
        simp only [IsSym, transpose, Mat2.mk.injEq] at hA hB
        simp only [trace, det] at htr hdet
        let x : Int := (a11 - a22) + (b11 - b22)
        let y : Int := 2 * a12 + 2 * b12
        by_cases hxy : x = 0 ∧ y = 0
        · -- Antipodal traceless parts (`B0 = -A0`): exact 90-degree rotation `rot90` works with `k = 1`!
          refine ⟨rot90, 1, by omega, ?_, ?_⟩
          · simp [IsScaledOrtho, rot90, transpose, mul, smul, id]
          · simp only [rot90, transpose, mul, smul, Mat2.mk.injEq]
            refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
        · -- General case: exact bisector reflection `F = [[x, y], [y, -x]]` with `k = x^2 + y^2 > 0`!
          let F : Mat2 := ⟨x, y, y, -x⟩
          let k : Int := x * x + y * y
          have hk : 0 < k := by
            have hx2 : 0 ≤ x * x := by
              by_cases h : 0 ≤ x
              · exact Int.mul_nonneg h h
              · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
            have hy2 : 0 ≤ y * y := by
              by_cases h : 0 ≤ y
              · exact Int.mul_nonneg h h
              · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
            by_cases hx0 : x = 0
            · have hy0 : y ≠ 0 := fun hy => hxy ⟨hx0, hy⟩
              have hypos : 0 < y * y := by
                have : y < 0 ∨ 0 < y := by omega
                rcases this with h | h
                · exact Int.mul_pos_of_neg_of_neg h h
                · exact Int.mul_pos h h
              omega
            · have hxpos : 0 < x * x := by
                have : x < 0 ∨ 0 < x := by omega
                rcases this with h | h
                · exact Int.mul_pos_of_neg_of_neg h h
                · exact Int.mul_pos h h
              omega
          refine ⟨F, k, hk, ?_, ?_⟩
          · simp only [IsScaledOrtho, F, k, transpose, mul, smul, id, Mat2.mk.injEq]
            refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
          · simp only [F, k, x, y, transpose, mul, smul, Mat2.mk.injEq]
            refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  · rintro ⟨M, k, hk, hM, hSim⟩
    have hInv := scaled_ortho_preserves_invariants A B M k hk hM hSim
    exact ⟨hInv.1, hInv.2.1⟩

/-- Helper lemma: positive sum of two squares when not both zero. -/
private theorem sum_sq_pos (x y : Int) (h : ¬ (x = 0 ∧ y = 0)) : 0 < x * x + y * y := by
  have hsq_nonneg : ∀ z : Int, 0 ≤ z * z := fun z => by
    by_cases hz : 0 ≤ z
    · exact Int.mul_nonneg hz hz
    · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
  have hsq_pos : ∀ z : Int, z ≠ 0 → 0 < z * z := fun z hz => by
    have : z < 0 ∨ 0 < z := by omega
    rcases this with hlt | hgt
    · exact Int.mul_pos_of_neg_of_neg hlt hlt
    · exact Int.mul_pos hgt hgt
  by_cases hx : x = 0
  · have hy : y ≠ 0 := fun hy0 => h ⟨hx, hy0⟩
    have hypos := hsq_pos y hy
    have hxnn := hsq_nonneg x
    omega
  · have hxpos := hsq_pos x hx
    have hynn := hsq_nonneg y
    omega

/-- Constructive Full 2x2 Specht Orthogonal Similarity Completeness Theorem:
    Two ARBITRARY (possibly non-symmetric) 2x2 matrices `A, B` share the canonical
    invariant triple `(trace, det, frobSq)` IF AND ONLY IF they are orthogonally
    similar (`M A M^T = k * B` with `M^T M = M M^T = k * I`, `k > 0`). -/
theorem general2_specht_ortho_similarity_complete (A B : Mat2) :
    (trace A = trace B ∧ det A = det B ∧ frobSq A = frobSq B) ↔
      ∃ (M : Mat2) (k : Int), 0 < k ∧ IsScaledOrtho M k ∧ mul (mul M A) (transpose M) = smul k B := by
  constructor
  · rintro ⟨htr, hdet, hfrob⟩
    cases A with
    | mk a11 a12 a21 a22 =>
      cases B with
      | mk b11 b12 b21 b22 =>
        have hskew_sq : (a12 - a21) * (a12 - a21) = (b12 - b21) * (b12 - b21) := by
          have hA := general2_skew_sq_identity ⟨a11, a12, a21, a22⟩
          have hB := general2_skew_sq_identity ⟨b11, b12, b21, b22⟩
          rw [htr, hdet, hfrob] at hA
          rw [← hA, hB]
        simp only [trace, det, frobSq, frobInner] at htr hdet hfrob
        have hskew_pm : (b12 - b21) = (a12 - a21) ∨ (b12 - b21) = -(a12 - a21) := by
          have hfact : ((b12 - b21) - (a12 - a21)) * ((b12 - b21) + (a12 - a21)) = 0 := by grind
          rcases Int.mul_eq_zero.mp hfact with h1 | h2
          · left; omega
          · right; omega
        -- Symmetric traceless vectors: u = (a11 - a22, a12 + a21), v = (b11 - b22, b12 + b21).
        let u1 : Int := a11 - a22
        let u2 : Int := a12 + a21
        let v1 : Int := b11 - b22
        let v2 : Int := b12 + b21
        have hnorm : u1 * u1 + u2 * u2 = v1 * v1 + v2 * v2 := by grind
        rcases hskew_pm with hsame | hflip
        · -- Same skew sign (`det M > 0` rotation needed):
          -- Construct explicit rotation `R = [[c, -s], [s, c]]` matching `u -> v`.
          -- For `R` to rotate `u -> v` by double angle, solve `(u1 - v1)c...`:
          -- Wait: if `u = 0` then `v = 0` and `A = B`, so `M = id` works!
          -- If `u + v != 0`: reflection `F = [[u1+v1, u2+v2], [u2+v2, -(u1+v1)]]` sends `u -> v` with `det < 0`,
          -- and eigen-axis reflection `E_B = [[v1, v2], [v2, -v1]]` fixes `v` with `det < 0`,
          -- so `E_B * F` sends `u -> v` with `det > 0` (exact rotation)!
          -- Wait: if `u + v = 0`: `rot90` ALREADY has `det > 0` and sends `u -> -u = v`!
          by_cases hsum : (u1 + v1 = 0 ∧ u2 + v2 = 0)
          · refine ⟨rot90, 1, by omega, ?_, ?_⟩
            · simp [IsScaledOrtho, rot90, transpose, mul, smul, id]
            · simp only [rot90, transpose, mul, smul, Mat2.mk.injEq]
              refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
          · by_cases hv0 : (v1 = 0 ∧ v2 = 0)
            · -- Then `u = 0` too, so `A = B` identically; `M = id` works!
              have hu0 : u1 = 0 ∧ u2 = 0 := by
                have : u1 * u1 + u2 * u2 = 0 := by rw [hnorm, hv0.1, hv0.2]; simp
                have hu1s : 0 ≤ u1 * u1 := by
                  by_cases h : 0 ≤ u1
                  · exact Int.mul_nonneg h h
                  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
                have hu2s : 0 ≤ u2 * u2 := by
                  by_cases h : 0 ≤ u2
                  · exact Int.mul_nonneg h h
                  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
                have hu1z : u1 * u1 = 0 := by omega
                have hu2z : u2 * u2 = 0 := by omega
                exact ⟨(Int.mul_eq_zero.mp hu1z).elim (fun h => h) (fun h => h),
                       (Int.mul_eq_zero.mp hu2z).elim (fun h => h) (fun h => h)⟩
              refine ⟨id, 1, by omega, ?_, ?_⟩
              · simp [IsScaledOrtho, id, transpose, mul, smul]
              · simp only [id, transpose, mul, smul, Mat2.mk.injEq]
                refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
            · let x := u1 + v1
              let y := u2 + v2
              let F : Mat2 := ⟨x, y, y, -x⟩
              let Eb : Mat2 := ⟨v1, v2, v2, -v1⟩
              let M : Mat2 := mul Eb F
              let k1 : Int := x * x + y * y
              let k2 : Int := v1 * v1 + v2 * v2
              have hk1 : 0 < k1 := sum_sq_pos x y hsum
              have hk2 : 0 < k2 := sum_sq_pos v1 v2 hv0
              refine ⟨M, k2 * k1, Int.mul_pos hk2 hk1, ?_, ?_⟩
              · simp only [IsScaledOrtho, M, Eb, F, k1, k2, transpose, mul, smul, id, Mat2.mk.injEq]
                refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
              · simp only [M, Eb, F, k1, k2, x, y, u1, u2, v1, v2, transpose, mul, smul, Mat2.mk.injEq]
                refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
        · -- Opposite skew sign (`det M < 0` reflection needed):
          -- If `u + v != 0`: bisector reflection `F` ALREADY has `det < 0` and sends `u -> v`!
          -- If `u + v = 0`:
          --   if `v = 0` then `u = 0` so `reflectX` fixes scalar symmetric part and flips skew part!
          --   if `v != 0` then `Eb * rot90` has `det < 0` and sends `u -> -u = v`!
          by_cases hsum : (u1 + v1 = 0 ∧ u2 + v2 = 0)
          · by_cases hv0 : (v1 = 0 ∧ v2 = 0)
            · refine ⟨reflectX, 1, by omega, ?_, ?_⟩
              · simp [IsScaledOrtho, reflectX, transpose, mul, smul, id]
              · simp only [reflectX, transpose, mul, smul, Mat2.mk.injEq]
                refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
            · let Eb : Mat2 := ⟨v1, v2, v2, -v1⟩
              let M : Mat2 := mul Eb rot90
              let k2 : Int := v1 * v1 + v2 * v2
              have hk2 : 0 < k2 := sum_sq_pos v1 v2 hv0
              refine ⟨M, k2, hk2, ?_, ?_⟩
              · simp only [IsScaledOrtho, M, Eb, rot90, k2, transpose, mul, smul, id, Mat2.mk.injEq]
                refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
              · simp only [M, Eb, rot90, k2, v1, v2, transpose, mul, smul, Mat2.mk.injEq]
                refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
          · let x := u1 + v1
            let y := u2 + v2
            let F : Mat2 := ⟨x, y, y, -x⟩
            let k1 : Int := x * x + y * y
            have hk1 : 0 < k1 := sum_sq_pos x y hsum
            refine ⟨F, k1, hk1, ?_, ?_⟩
            · simp only [IsScaledOrtho, F, k1, transpose, mul, smul, id, Mat2.mk.injEq]
              refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> grind
            · simp only [F, k1, x, y, u1, u2, v1, v2, transpose, mul, smul, Mat2.mk.injEq]
              refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  · rintro ⟨M, k, hk, hM, hSim⟩
    exact scaled_ortho_preserves_invariants A B M k hk hM hSim

end Mat2

end GaugeInvariantCircuitEquiv
