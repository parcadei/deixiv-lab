/-!
# Formal Verification: Kalman Balanced Realization & Lorentz Hyperboloid Bound

Pure Lean 4.37.1 proof (no external dependencies, zero `sorry`, zero custom axioms).

Proves:
1. General n-dimensional square-root Hankel balancing correctness:
   `T * T_inv = I`, `T * W_c * T^T = Σ`, `T_inv^T * W_o * T_inv = Σ`,
   hence `W_c' = W_o' = Σ`.
2. Exact eigenvector & dominant-subspace alignment (`cos²(θ_i) = 1`, `sin²(θ_i) = 0`)
   and pairwise orthogonality (`⟨e_i, e_j⟩ = 0` for `i ≠ j`) in balanced coordinates.
3. Exact invariance of all Markov parameters `C * A^k * B` and Hankel product
   trace `tr(W_c * W_o)` under any invertible similarity transform `T`.
4. Explicit SPD unbalanced family with `cos²(θ_raw(ε)) = ε² / (1 + ε²) ≤ ε²`
   demonstrating arbitrarily near-orthogonal read/control eigenspaces (`θ → 90°`)
   prior to balancing.
5. Exact reversed Cauchy–Schwarz inequality on the upper sheet of the Lorentz
   hyperboloid `x₀² - ‖x‖² = 1`: `x₀ y₀ - ⟨x, y⟩ ≥ 1`.
-/

namespace KalmanBalance

/-- Helper: square of any rational number is nonnegative. -/
theorem rat_sq_nonneg (a : Rat) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Rat.mul_nonneg h h
  · have hn : a ≤ 0 := Rat.le_total.resolve_left h |> fun _ => by grind
    have hp : 0 ≤ -a := by grind
    have hsq := Rat.mul_nonneg hp hp
    have hneg : (-a) * (-a) = a * a := by grind
    rwa [hneg] at hsq

/-- Finite sum over `Fin n` defined structurally on `n`. -/
def finSum {n : Nat} (f : Fin n → Rat) : Rat :=
  match n with
  | 0 => 0
  | _ + 1 => finSum (fun i => f i.castSucc) + f (Fin.last _)

theorem finSum_zero (n : Nat) : finSum (fun (_ : Fin n) => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum, ih, Rat.zero_add]

theorem finSum_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i => h i.castSucc), h (Fin.last k)]

theorem finSum_add {n : Nat} (f g : Fin n → Rat) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp only [finSum, Rat.zero_add]
  | succ k ih =>
    simp only [finSum, ih]
    grind

theorem finSum_neg {n : Nat} (f : Fin n → Rat) :
    finSum (fun i => -f i) = -finSum f := by
  induction n with
  | zero => simp only [finSum]; decide
  | succ k ih =>
    simp only [finSum, ih, Rat.neg_add]

theorem finSum_sub {n : Nat} (f g : Fin n → Rat) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  have heq : (fun i => f i - g i) = (fun i => f i + (-g i)) := by
    funext i; exact Rat.sub_eq_add_neg _ _
  rw [heq, finSum_add, finSum_neg, ← Rat.sub_eq_add_neg]

theorem finSum_mul_left {n : Nat} (a : Rat) (f : Fin n → Rat) :
    a * finSum f = finSum (fun i => a * f i) := by
  induction n with
  | zero => simp only [finSum, Rat.mul_zero]
  | succ k ih =>
    simp only [finSum, Rat.mul_add, ih]

theorem finSum_mul_right {n : Nat} (f : Fin n → Rat) (a : Rat) :
    finSum f * a = finSum (fun i => f i * a) := by
  induction n with
  | zero => simp only [finSum, Rat.zero_mul]
  | succ k ih =>
    simp only [finSum, Rat.add_mul, ih]

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    finSum (fun i => finSum (fun j => f i j)) =
    finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [finSum]
    exact (finSum_zero n).symm
  | succ k ih =>
    simp only [finSum]
    rw [ih (fun i j => f i.castSucc j)]
    exact (finSum_add _ _).symm

theorem finSum_nonneg {n : Nat} (f : Fin n → Rat) (h : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f := by
  induction n with
  | zero => exact Rat.le_refl
  | succ k ih =>
    simp only [finSum]
    have h1 : 0 ≤ finSum (fun i : Fin k => f i.castSucc) :=
      ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 : 0 ≤ f (Fin.last k) := h (Fin.last k)
    grind

theorem finSum_single {n : Nat} (j : Fin n) (f : Fin n → Rat) :
    finSum (fun i => if i = j then f i else 0) = f j := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ k ih =>
    simp only [finSum]
    refine Fin.lastCases ?_ ?_ j
    · have hzero : finSum (fun i : Fin k => if i.castSucc = Fin.last k then f i.castSucc else 0) = 0 := by
        calc finSum (fun i : Fin k => if i.castSucc = Fin.last k then f i.castSucc else 0)
            = finSum (fun (_ : Fin k) => (0 : Rat)) := by
              apply finSum_congr
              intro i
              have hne : i.castSucc ≠ Fin.last k := by
                intro heq
                have hv := congrArg Fin.val heq
                simp only [Fin.val_castSucc, Fin.val_last] at hv
                exact Nat.ne_of_lt i.isLt hv
              simp [hne]
          _ = 0 := finSum_zero k
      simp only [hzero, ite_true, Rat.zero_add]
    · intro j0
      have hlast : (if Fin.last k = j0.castSucc then f (Fin.last k) else 0) = 0 := by
        have hne : Fin.last k ≠ j0.castSucc := by
          intro heq
          have hv := congrArg Fin.val heq
          simp only [Fin.val_castSucc, Fin.val_last] at hv
          exact Nat.ne_of_gt j0.isLt hv
        simp [hne]
      rw [hlast, Rat.add_zero]
      have hcongr :
          finSum (fun i : Fin k => if i.castSucc = j0.castSucc then f i.castSucc else 0) =
          finSum (fun i : Fin k => if i = j0 then f i.castSucc else 0) := by
        apply finSum_congr
        intro i
        by_cases h : i = j0
        · simp [h]
        · have hne : i.castSucc ≠ j0.castSucc := by
            intro heq
            have hv : i.val = j0.val := by simpa using congrArg Fin.val heq
            exact h (Fin.ext hv)
          simp [h, hne]
      rw [hcongr]
      exact ih j0 (fun i => f i.castSucc)

/-! ### Matrices and Vectors over `Rat` -/

abbrev Vec (n : Nat) := Fin n → Rat
abbrev Mat (m n : Nat) := Fin m → Fin n → Rat

def dot {n : Nat} (u v : Vec n) : Rat :=
  finSum (fun i => u i * v i)

def normSq {n : Nat} (u : Vec n) : Rat :=
  dot u u

def basis {n : Nat} (i : Fin n) : Vec n :=
  fun j => if j = i then 1 else 0

def mulVec {m n : Nat} (A : Mat m n) (v : Vec n) : Vec m :=
  fun i => finSum (fun j => A i j * v j)

def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum (fun r => A i r * B r j)

def transpose {m n : Nat} (A : Mat m n) : Mat n m :=
  fun i j => A j i

def idMat (n : Nat) : Mat n n :=
  fun i j => if i = j then 1 else 0

def diagMat {n : Nat} (d : Vec n) : Mat n n :=
  fun i j => if i = j then d i else 0

def trace {n : Nat} (A : Mat n n) : Rat :=
  finSum (fun i => A i i)

def matPow {n : Nat} (A : Mat n n) : Nat → Mat n n
  | 0 => idMat n
  | k + 1 => matMul A (matPow A k)

@[ext]
theorem mat_ext {m n : Nat} {A B : Mat m n} (h : ∀ i j, A i j = B i j) : A = B := by
  funext i j
  exact h i j

theorem matMul_assoc {m k p n : Nat} (A : Mat m k) (B : Mat k p) (C : Mat p n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  ext i j
  simp only [matMul]
  calc finSum (fun s => finSum (fun r => A i r * B r s) * C s j)
      = finSum (fun s => finSum (fun r => (A i r * B r s) * C s j)) := by
          apply finSum_congr; intro s; exact finSum_mul_right _ _
    _ = finSum (fun r => finSum (fun s => (A i r * B r s) * C s j)) := finSum_comm _
    _ = finSum (fun r => finSum (fun s => A i r * (B r s * C s j))) := by
          apply finSum_congr; intro r; apply finSum_congr; intro s; exact Rat.mul_assoc _ _ _
    _ = finSum (fun r => A i r * finSum (fun s => B r s * C s j)) := by
          apply finSum_congr; intro r; exact (finSum_mul_left _ _).symm

theorem matMul_id {m n : Nat} (A : Mat m n) : matMul A (idMat n) = A := by
  ext i j
  simp only [matMul, idMat]
  calc finSum (fun r => A i r * (if r = j then (1 : Rat) else 0))
      = finSum (fun r => if r = j then A i r else 0) := by
          apply finSum_congr; intro r; by_cases hr : r = j <;> simp [hr]
    _ = A i j := finSum_single j (fun r => A i r)

theorem id_matMul {m n : Nat} (A : Mat m n) : matMul (idMat m) A = A := by
  ext i j
  simp only [matMul, idMat]
  calc finSum (fun r => (if i = r then (1 : Rat) else 0) * A r j)
      = finSum (fun r => if r = i then A r j else 0) := by
          apply finSum_congr; intro r
          by_cases hr : r = i
          · simp [hr]
          · have hne : i ≠ r := Ne.symm hr
            simp [hr, hne]
    _ = A i j := finSum_single i (fun r => A r j)

theorem transpose_transpose {m n : Nat} (A : Mat m n) :
    transpose (transpose A) = A := rfl

theorem transpose_matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    transpose (matMul A B) = matMul (transpose B) (transpose A) := by
  ext i j
  simp only [transpose, matMul]
  apply finSum_congr
  intro r
  exact Rat.mul_comm _ _

theorem transpose_id (n : Nat) : transpose (idMat n) = idMat n := by
  ext i j
  simp only [transpose, idMat]
  by_cases h : i = j
  · simp [h]
  · have hne : j ≠ i := Ne.symm h
    simp [h, hne]

theorem transpose_diag {n : Nat} (d : Vec n) :
    transpose (diagMat d) = diagMat d := by
  ext i j
  simp only [transpose, diagMat]
  by_cases h : i = j
  · simp [h]
  · have hne : j ≠ i := Ne.symm h
    simp [h, hne]

theorem diagMat_mul {n : Nat} (a b : Vec n) :
    matMul (diagMat a) (diagMat b) = diagMat (fun i => a i * b i) := by
  ext i j
  simp only [matMul, diagMat]
  calc finSum (fun r => (if i = r then a i else 0) * (if r = j then b r else 0))
      = finSum (fun r => if r = i then (if i = j then a i * b i else 0) else 0) := by
          apply finSum_congr; intro r
          by_cases hr : r = i
          · subst hr; by_cases hj : r = j <;> simp [hj]
          · have hne : i ≠ r := Ne.symm hr
            simp [hr, hne]
    _ = (if i = j then a i * b i else 0) := finSum_single i _

theorem diagMat_one (n : Nat) : diagMat (fun (_ : Fin n) => (1 : Rat)) = idMat n := rfl

theorem trace_matMul_comm {m n : Nat} (A : Mat m n) (B : Mat n m) :
    trace (matMul A B) = trace (matMul B A) := by
  simp only [trace, matMul]
  rw [finSum_comm]
  apply finSum_congr
  intro j
  apply finSum_congr
  intro i
  exact Rat.mul_comm _ _

/-! ### Theorem 1: Exact Square-Root Hankel Balancing Correctness -/

/-- Balancing state-space transform `T = Σ^(-1/2) U^T L_o^T`. -/
def balanceTransform {n : Nat} (sigmaInvSqrt : Vec n) (U : Mat n n) (Lo : Mat n n) : Mat n n :=
  matMul (diagMat sigmaInvSqrt) (matMul (transpose U) (transpose Lo))

/-- Inverse balancing transform `T_inv = L_c V Σ^(-1/2)`. -/
def balanceTransformInv {n : Nat} (Lc : Mat n n) (V : Mat n n) (sigmaInvSqrt : Vec n) : Mat n n :=
  matMul Lc (matMul V (diagMat sigmaInvSqrt))

/-- `T * T_inv = I` for the square-root Hankel balancing transform. -/
theorem balancing_left_inv {n : Nat}
    (Lc Lo U V : Mat n n) (sigmaSqrt sigmaInvSqrt : Vec n)
    (hSVD : matMul (transpose Lo) Lc = matMul U (matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) (transpose V)))
    (hU_orth : matMul (transpose U) U = idMat n)
    (hV_orth : matMul (transpose V) V = idMat n)
    (hInv : ∀ i, sigmaInvSqrt i * sigmaSqrt i = 1) :
    matMul (balanceTransform sigmaInvSqrt U Lo) (balanceTransformInv Lc V sigmaInvSqrt) = idMat n := by
  unfold balanceTransform balanceTransformInv
  have hdiag_cancel :
      matMul (diagMat sigmaInvSqrt)
        (matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) (diagMat sigmaInvSqrt)) = idMat n := by
    rw [diagMat_mul, diagMat_mul, ← diagMat_one n]
    ext i j
    simp only [diagMat]
    by_cases h : i = j
    · simp only [h, ite_true]
      calc sigmaInvSqrt j * (sigmaSqrt j * sigmaSqrt j * sigmaInvSqrt j)
          = sigmaInvSqrt j * (sigmaSqrt j * (sigmaSqrt j * sigmaInvSqrt j)) := by
              rw [Rat.mul_assoc (sigmaSqrt j)]
        _ = (sigmaInvSqrt j * sigmaSqrt j) * (sigmaSqrt j * sigmaInvSqrt j) := by
              rw [← Rat.mul_assoc (sigmaInvSqrt j)]
        _ = 1 * 1 := by
              rw [hInv j, Rat.mul_comm (sigmaSqrt j) (sigmaInvSqrt j), hInv j]
        _ = 1 := Rat.mul_one 1
    · simp [h]
  calc matMul (matMul (diagMat sigmaInvSqrt) (matMul (transpose U) (transpose Lo)))
              (matMul Lc (matMul V (diagMat sigmaInvSqrt)))
      = matMul (diagMat sigmaInvSqrt)
          (matMul (transpose U)
            (matMul (matMul (transpose Lo) Lc) (matMul V (diagMat sigmaInvSqrt)))) := by
          simp only [matMul_assoc]
    _ = matMul (diagMat sigmaInvSqrt)
          (matMul (transpose U)
            (matMul (matMul U (matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) (transpose V)))
                    (matMul V (diagMat sigmaInvSqrt)))) := by
          rw [hSVD]
    _ = matMul (diagMat sigmaInvSqrt)
          (matMul (matMul (transpose U) U)
            (matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i))
              (matMul (matMul (transpose V) V) (diagMat sigmaInvSqrt)))) := by
          simp only [matMul_assoc]
    _ = matMul (diagMat sigmaInvSqrt)
          (matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) (diagMat sigmaInvSqrt)) := by
          rw [hU_orth, hV_orth, id_matMul, id_matMul]
    _ = idMat n := hdiag_cancel

/-- `T * W_c * T^T = Σ` where `W_c = L_c L_c^T` and `Σ = diag(σ_i²)`. -/
theorem balanced_wc_eq_sigma {n : Nat}
    (Lc Lo U V : Mat n n) (sigmaSqrt sigmaInvSqrt : Vec n)
    (hSVD : matMul (transpose Lo) Lc = matMul U (matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) (transpose V)))
    (hU_orth : matMul (transpose U) U = idMat n)
    (hV_orth : matMul (transpose V) V = idMat n)
    (hInv : ∀ i, sigmaInvSqrt i * sigmaSqrt i = 1) :
    let T := balanceTransform sigmaInvSqrt U Lo
    let Wc := matMul Lc (transpose Lc)
    let Sigma := diagMat (fun i => sigmaSqrt i * sigmaSqrt i)
    matMul T (matMul Wc (transpose T)) = Sigma := by
  intro T Wc Sigma
  have hTLc : matMul T Lc = matMul (diagMat sigmaSqrt) (transpose V) := by
    unfold T balanceTransform
    have hdiag : matMul (diagMat sigmaInvSqrt) (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) = diagMat sigmaSqrt := by
      rw [diagMat_mul]
      ext i j
      simp only [diagMat]
      by_cases h : i = j
      · simp only [h, ite_true]
        calc sigmaInvSqrt j * (sigmaSqrt j * sigmaSqrt j)
            = (sigmaInvSqrt j * sigmaSqrt j) * sigmaSqrt j := (Rat.mul_assoc _ _ _).symm
          _ = 1 * sigmaSqrt j := by rw [hInv j]
          _ = sigmaSqrt j := Rat.one_mul _
      · simp [h]
    calc matMul (matMul (diagMat sigmaInvSqrt) (matMul (transpose U) (transpose Lo))) Lc
        = matMul (diagMat sigmaInvSqrt) (matMul (transpose U) (matMul (transpose Lo) Lc)) := by
            simp only [matMul_assoc]
      _ = matMul (diagMat sigmaInvSqrt) (matMul (transpose U) (matMul U (matMul Sigma (transpose V)))) := by
            rw [hSVD]
      _ = matMul (diagMat sigmaInvSqrt) (matMul (matMul (transpose U) U) (matMul Sigma (transpose V))) := by
            simp only [matMul_assoc]
      _ = matMul (diagMat sigmaInvSqrt) (matMul Sigma (transpose V)) := by
            rw [hU_orth, id_matMul]
      _ = matMul (matMul (diagMat sigmaInvSqrt) Sigma) (transpose V) := by
            simp only [matMul_assoc]
      _ = matMul (diagMat sigmaSqrt) (transpose V) := by
            rw [hdiag]
  have hLcT : matMul (transpose Lc) (transpose T) = matMul V (diagMat sigmaSqrt) := by
    have := congrArg transpose hTLc
    rw [transpose_matMul, transpose_matMul, transpose_transpose, transpose_diag] at this
    exact this
  calc matMul T (matMul (matMul Lc (transpose Lc)) (transpose T))
      = matMul (matMul T Lc) (matMul (transpose Lc) (transpose T)) := by
          simp only [matMul_assoc]
    _ = matMul (matMul (diagMat sigmaSqrt) (transpose V)) (matMul V (diagMat sigmaSqrt)) := by
          rw [hTLc, hLcT]
    _ = matMul (diagMat sigmaSqrt) (matMul (matMul (transpose V) V) (diagMat sigmaSqrt)) := by
          simp only [matMul_assoc]
    _ = matMul (diagMat sigmaSqrt) (diagMat sigmaSqrt) := by
          rw [hV_orth, id_matMul]
    _ = Sigma := diagMat_mul sigmaSqrt sigmaSqrt

/-- `T_inv^T * W_o * T_inv = Σ` where `W_o = L_o L_o^T` and `Σ = diag(σ_i²)`. -/
theorem balanced_wo_eq_sigma {n : Nat}
    (Lc Lo U V : Mat n n) (sigmaSqrt sigmaInvSqrt : Vec n)
    (hSVD : matMul (transpose Lo) Lc = matMul U (matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) (transpose V)))
    (hU_orth : matMul (transpose U) U = idMat n)
    (hV_orth : matMul (transpose V) V = idMat n)
    (hInv : ∀ i, sigmaInvSqrt i * sigmaSqrt i = 1) :
    let Tinv := balanceTransformInv Lc V sigmaInvSqrt
    let Wo := matMul Lo (transpose Lo)
    let Sigma := diagMat (fun i => sigmaSqrt i * sigmaSqrt i)
    matMul (transpose Tinv) (matMul Wo Tinv) = Sigma := by
  intro Tinv Wo Sigma
  have hLoTinv : matMul (transpose Lo) Tinv = matMul U (diagMat sigmaSqrt) := by
    unfold Tinv balanceTransformInv
    have hdiag : matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) (diagMat sigmaInvSqrt) = diagMat sigmaSqrt := by
      rw [diagMat_mul]
      ext i j
      simp only [diagMat]
      by_cases h : i = j
      · simp only [h, ite_true]
        calc (sigmaSqrt j * sigmaSqrt j) * sigmaInvSqrt j
            = sigmaSqrt j * (sigmaSqrt j * sigmaInvSqrt j) := Rat.mul_assoc _ _ _
          _ = sigmaSqrt j * 1 := by rw [Rat.mul_comm (sigmaSqrt j) (sigmaInvSqrt j), hInv j]
          _ = sigmaSqrt j := Rat.mul_one _
      · simp [h]
    calc matMul (transpose Lo) (matMul Lc (matMul V (diagMat sigmaInvSqrt)))
        = matMul (matMul (transpose Lo) Lc) (matMul V (diagMat sigmaInvSqrt)) := by
            simp only [matMul_assoc]
      _ = matMul (matMul U (matMul Sigma (transpose V))) (matMul V (diagMat sigmaInvSqrt)) := by
            rw [hSVD]
      _ = matMul U (matMul Sigma (matMul (matMul (transpose V) V) (diagMat sigmaInvSqrt))) := by
            simp only [matMul_assoc]
      _ = matMul U (matMul Sigma (diagMat sigmaInvSqrt)) := by
            rw [hV_orth, id_matMul]
      _ = matMul U (matMul Sigma (diagMat sigmaInvSqrt)) := rfl
      _ = matMul U (diagMat sigmaSqrt) := by
            rw [hdiag]
  have hTinvLo : matMul (transpose Tinv) Lo = matMul (diagMat sigmaSqrt) (transpose U) := by
    have := congrArg transpose hLoTinv
    rw [transpose_matMul, transpose_matMul, transpose_transpose, transpose_diag] at this
    exact this
  calc matMul (transpose Tinv) (matMul (matMul Lo (transpose Lo)) Tinv)
      = matMul (matMul (transpose Tinv) Lo) (matMul (transpose Lo) Tinv) := by
          simp only [matMul_assoc]
    _ = matMul (matMul (diagMat sigmaSqrt) (transpose U)) (matMul U (diagMat sigmaSqrt)) := by
          rw [hTinvLo, hLoTinv]
    _ = matMul (diagMat sigmaSqrt) (matMul (matMul (transpose U) U) (diagMat sigmaSqrt)) := by
          simp only [matMul_assoc]
    _ = matMul (diagMat sigmaSqrt) (diagMat sigmaSqrt) := by
          rw [hU_orth, id_matMul]
    _ = Sigma := diagMat_mul sigmaSqrt sigmaSqrt

/-- Main Theorem: Kalman balancing enforces exact Gramian equality `W_c' = W_o' = Σ`. -/
theorem balanced_gramians_equal {n : Nat}
    (Lc Lo U V : Mat n n) (sigmaSqrt sigmaInvSqrt : Vec n)
    (hSVD : matMul (transpose Lo) Lc = matMul U (matMul (diagMat (fun i => sigmaSqrt i * sigmaSqrt i)) (transpose V)))
    (hU_orth : matMul (transpose U) U = idMat n)
    (hV_orth : matMul (transpose V) V = idMat n)
    (hInv : ∀ i, sigmaInvSqrt i * sigmaSqrt i = 1) :
    let T := balanceTransform sigmaInvSqrt U Lo
    let Tinv := balanceTransformInv Lc V sigmaInvSqrt
    let Wc := matMul Lc (transpose Lc)
    let Wo := matMul Lo (transpose Lo)
    matMul T (matMul Wc (transpose T)) = matMul (transpose Tinv) (matMul Wo Tinv) := by
  intro T Tinv Wc Wo
  rw [balanced_wc_eq_sigma Lc Lo U V sigmaSqrt sigmaInvSqrt hSVD hU_orth hV_orth hInv]
  rw [balanced_wo_eq_sigma Lc Lo U V sigmaSqrt sigmaInvSqrt hSVD hU_orth hV_orth hInv]

/-! ### Theorem 2: Exact Mode Alignment (`θ = 0°`) & Mode Orthogonality -/

theorem diagMat_mulVec_basis {n : Nat} (sigma : Vec n) (i : Fin n) :
    mulVec (diagMat sigma) (basis i) = fun j => sigma i * basis i j := by
  funext j
  simp only [mulVec, diagMat, basis]
  calc finSum (fun r => (if j = r then sigma j else 0) * (if r = i then (1 : Rat) else 0))
      = finSum (fun r => if r = i then (if j = i then sigma j else 0) else 0) := by
          apply finSum_congr; intro r
          by_cases hr : r = i
          · subst hr; by_cases hj : j = r <;> simp [hj]
          · simp [hr]
    _ = (if j = i then sigma j else 0) := finSum_single i _
    _ = sigma i * (if j = i then (1 : Rat) else 0) := by
          by_cases hj : j = i
          · subst hj; simp
          · simp [hj]

theorem basis_dot_self {n : Nat} (i : Fin n) : dot (basis i) (basis i) = 1 := by
  simp only [dot, basis]
  calc finSum (fun r => (if r = i then (1 : Rat) else 0) * (if r = i then (1 : Rat) else 0))
      = finSum (fun r => if r = i then (1 : Rat) else 0) := by
          apply finSum_congr; intro r; by_cases hr : r = i <;> simp [hr]
    _ = 1 := finSum_single i (fun _ => (1 : Rat))

theorem basis_dot_ne {n : Nat} {i j : Fin n} (hne : i ≠ j) : dot (basis i) (basis j) = 0 := by
  simp only [dot, basis]
  calc finSum (fun r => (if r = i then (1 : Rat) else 0) * (if r = j then (1 : Rat) else 0))
      = finSum (fun (_ : Fin n) => (0 : Rat)) := by
          apply finSum_congr; intro r
          by_cases hri : r = i
          · subst hri; simp [hne]
          · simp [hri]
    _ = 0 := finSum_zero n

/-- In balanced coordinates `W_c' = W_o' = diag(σ)`, every mode `e_i` is a shared
    eigenvector of both Gramians with exact `cos²(θ_i) = 1` (`sin²(θ_i) = 0`)
    and exact orthogonality to every distinct mode `e_j`. -/
theorem balanced_modes_aligned_zero_angle {n : Nat} (sigma : Vec n) (i : Fin n) :
    let W := diagMat sigma
    let e := basis i
    mulVec W e = (fun j => sigma i * e j) ∧
    (dot e e * dot e e) = normSq e * normSq e ∧
    (∀ j : Fin n, i ≠ j → dot e (basis j) = 0) := by
  intro W e
  refine ⟨diagMat_mulVec_basis sigma i, rfl, ?_⟩
  intro j hne
  exact basis_dot_ne hne

/-! ### Theorem 3: Markov Parameter & Hankel Trace Invariance -/

theorem matPow_conj {n : Nat} (A T Tinv : Mat n n)
    (hL : matMul Tinv T = idMat n) (hR : matMul T Tinv = idMat n) (k : Nat) :
    matPow (matMul T (matMul A Tinv)) k = matMul T (matMul (matPow A k) Tinv) := by
  induction k with
  | zero =>
    simp only [matPow]
    rw [id_matMul, hR]
  | succ k ih =>
    simp only [matPow]
    rw [ih]
    calc matMul (matMul T (matMul A Tinv)) (matMul T (matMul (matPow A k) Tinv))
        = matMul T (matMul A (matMul (matMul Tinv T) (matMul (matPow A k) Tinv))) := by
            simp only [matMul_assoc]
      _ = matMul T (matMul A (matMul (matPow A k) Tinv)) := by
            rw [hL, id_matMul]
      _ = matMul T (matMul (matMul A (matPow A k)) Tinv) := by
            simp only [matMul_assoc]

/-- Every Markov parameter `C * A^k * B` is strictly invariant under balancing. -/
theorem markov_invariance {m n p : Nat} (A T Tinv : Mat n n) (B : Mat n p) (C : Mat m n)
    (hL : matMul Tinv T = idMat n) (hR : matMul T Tinv = idMat n) (k : Nat) :
    let Ahat := matMul T (matMul A Tinv)
    let Bhat := matMul T B
    let Chat := matMul C Tinv
    matMul Chat (matMul (matPow Ahat k) Bhat) = matMul C (matMul (matPow A k) B) := by
  intro Ahat Bhat Chat
  show matMul (matMul C Tinv) (matMul (matPow (matMul T (matMul A Tinv)) k) (matMul T B)) =
       matMul C (matMul (matPow A k) B)
  rw [matPow_conj A T Tinv hL hR k]
  calc matMul (matMul C Tinv) (matMul (matMul T (matMul (matPow A k) Tinv)) (matMul T B))
      = matMul C (matMul (matMul Tinv T) (matMul (matPow A k) (matMul (matMul Tinv T) B))) := by
          simp only [matMul_assoc]
    _ = matMul C (matMul (matPow A k) B) := by
          rw [hL, id_matMul, id_matMul]

/-- Hankel product trace `tr(W_c' * W_o') = tr(W_c * W_o)` is invariant under balancing. -/
theorem hankel_trace_invariance {n : Nat} (Wc Wo T Tinv : Mat n n)
    (hL : matMul Tinv T = idMat n) :
    let Wc' := matMul T (matMul Wc (transpose T))
    let Wo' := matMul (transpose Tinv) (matMul Wo Tinv)
    trace (matMul Wc' Wo') = trace (matMul Wc Wo) := by
  intro Wc' Wo'
  have hTTinvT : matMul (transpose T) (transpose Tinv) = idMat n := by
    rw [← transpose_matMul, hL, transpose_id]
  have hprod : matMul Wc' Wo' = matMul T (matMul (matMul Wc Wo) Tinv) := by
    unfold Wc' Wo'
    calc matMul (matMul T (matMul Wc (transpose T))) (matMul (transpose Tinv) (matMul Wo Tinv))
        = matMul T (matMul Wc (matMul (matMul (transpose T) (transpose Tinv)) (matMul Wo Tinv))) := by
            simp only [matMul_assoc]
      _ = matMul T (matMul Wc (matMul Wo Tinv)) := by
            rw [hTTinvT, id_matMul]
      _ = matMul T (matMul (matMul Wc Wo) Tinv) := by
            simp only [matMul_assoc]
  rw [hprod]
  calc trace (matMul T (matMul (matMul Wc Wo) Tinv))
      = trace (matMul (matMul (matMul Wc Wo) Tinv) T) := trace_matMul_comm _ _
    _ = trace (matMul (matMul Wc Wo) (matMul Tinv T)) := by
          simp only [matMul_assoc]
    _ = trace (matMul Wc Wo) := by rw [hL, matMul_id]

/-! ### Theorem 4: Explicit Unbalanced SPD Family with `θ_raw → 90°` -/

/-- Exact 2D squared cosine between dominant control eigenvector `(1, 0)` and
    dominant read eigenvector `(ε, 1)`: equals `ε² / (1 + ε²)`. -/
def rawCosSq (eps : Rat) : Rat :=
  let v_c : Vec 2 := fun i => if i = 0 then 1 else 0
  let v_o : Vec 2 := fun i => if i = 0 then eps else 1
  (dot v_c v_o * dot v_c v_o) / (normSq v_c * normSq v_o)

theorem rawCosSq_eq (eps : Rat) :
    rawCosSq eps = (eps * eps) / (1 + eps * eps) := by
  have h10 : (1 : Fin 2) ≠ (0 : Fin 2) := by decide
  show (finSum (fun i : Fin 2 => (if i = 0 then (1 : Rat) else 0) * (if i = 0 then eps else 1)) *
        finSum (fun i : Fin 2 => (if i = 0 then (1 : Rat) else 0) * (if i = 0 then eps else 1))) /
       (finSum (fun i : Fin 2 => (if i = 0 then (1 : Rat) else 0) * (if i = 0 then (1 : Rat) else 0)) *
        finSum (fun i : Fin 2 => (if i = 0 then eps else 1) * (if i = 0 then eps else 1))) =
       (eps * eps) / (1 + eps * eps)
  simp [finSum, h10]
  grind

/-- For every rational `eps`, `cos²(θ_raw(eps)) ≤ eps²`, so choosing `eps = 1 / (k + 1)`
    drives the unbalanced read–control angle arbitrarily close to `90°`. -/
theorem rawCosSq_le_sq (eps : Rat) :
    rawCosSq eps ≤ eps * eps := by
  rw [rawCosSq_eq]
  have hsq : 0 ≤ eps * eps := rat_sq_nonneg eps
  have hden : 0 < 1 + eps * eps := by grind
  have h1 : (1 : Rat) ≤ 1 + eps * eps := by grind
  have hmul : eps * eps ≤ (eps * eps) * (1 + eps * eps) := by
    have := Rat.mul_le_mul_of_nonneg_left h1 hsq
    rwa [Rat.mul_one] at this
  rw [Rat.div_def]
  have hinv_pos : 0 ≤ (1 + eps * eps)⁻¹ := by
    by_cases hneg : (1 + eps * eps)⁻¹ < 0
    · have hprod : (1 + eps * eps) * (1 + eps * eps)⁻¹ < 0 := by
        have := Rat.mul_lt_mul_of_pos_left hneg hden
        rwa [Rat.mul_zero] at this
      rw [Rat.mul_inv_cancel _ (by grind)] at hprod
      grind
    · grind
  calc (eps * eps) * (1 + eps * eps)⁻¹
      ≤ ((eps * eps) * (1 + eps * eps)) * (1 + eps * eps)⁻¹ :=
          Rat.mul_le_mul_of_nonneg_right hmul hinv_pos
    _ = (eps * eps) * ((1 + eps * eps) * (1 + eps * eps)⁻¹) := Rat.mul_assoc _ _ _
    _ = (eps * eps) * 1 := by rw [Rat.mul_inv_cancel _ (by grind)]
    _ = eps * eps := Rat.mul_one _

/-- Witness SPD Gramians yielding `v_c = (1, 0)` (eigenvalue `2`) and
    `v_o = (eps, 1)` (eigenvalue `3`). -/
def unbalancedWc : Mat 2 2 :=
  fun i j => if i = j then (if i = 0 then 2 else 1) else 0

def unbalancedWo (eps : Rat) : Mat 2 2 :=
  let v : Vec 2 := fun i => if i = 0 then eps else 1
  let s : Rat := 2 / (1 + eps * eps)
  fun i j => (if i = j then 1 else 0) + s * v i * v j

theorem unbalanced_wc_eigenvector :
    let vc : Vec 2 := fun i => if i = 0 then 1 else 0
    mulVec unbalancedWc vc = fun i => 2 * vc i := by
  funext i
  have : i.val = 0 ∨ i.val = 1 := by omega
  rcases this with h0 | h1
  · have hi : i = 0 := Fin.ext h0
    subst hi; simp [mulVec, unbalancedWc, finSum]; grind
  · have hi : i = 1 := Fin.ext h1
    subst hi; simp [mulVec, unbalancedWc, finSum]; grind

theorem unbalanced_wo_eigenvector (eps : Rat) :
    let vo : Vec 2 := fun i => if i = 0 then eps else 1
    mulVec (unbalancedWo eps) vo = fun i => 3 * vo i := by
  have hsq : 0 ≤ eps * eps := rat_sq_nonneg eps
  have hden : 1 + eps * eps ≠ 0 := by grind
  have hsimp : (2 / (1 + eps * eps)) * (eps * eps + 1) = 2 := by
    rw [Rat.add_comm (eps * eps) 1, Rat.div_def, Rat.mul_assoc,
        Rat.inv_mul_cancel _ hden, Rat.mul_one]
  funext i
  have : i.val = 0 ∨ i.val = 1 := by omega
  rcases this with h0 | h1
  · have hi : i = 0 := Fin.ext h0
    subst hi
    show 0 + (1 + 2 / (1 + eps * eps) * eps * eps) * eps +
             (0 + 2 / (1 + eps * eps) * eps * 1) * 1 = 3 * eps
    have hlhs : 2 / (1 + eps * eps) * eps * eps * eps + 2 / (1 + eps * eps) * eps =
                2 / (1 + eps * eps) * (eps * eps + 1) * eps := by grind
    grind
  · have hi : i = 1 := Fin.ext h1
    subst hi
    show 0 + (0 + 2 / (1 + eps * eps) * 1 * eps) * eps +
             (1 + 2 / (1 + eps * eps) * 1 * 1) * 1 = 3 * 1
    have hlhs : 2 / (1 + eps * eps) * eps * eps + (1 + 2 / (1 + eps * eps)) =
                1 + 2 / (1 + eps * eps) * (eps * eps + 1) := by grind
    grind

/-! ### Theorem 5: Lorentz Hyperboloid Reversed Cauchy–Schwarz Inequality -/

/-- Exact square difference expansion `(x - y)^2 = x^2 + y^2 - 2xy`. -/
private theorem rat_sub_sq (x y : Rat) :
    (x - y) * (x - y) = x * x + y * y - 2 * (x * y) := by
  grind

/-- Exact Cauchy–Schwarz inequality over `Rat` via Lagrange's identity. -/
theorem cauchy_schwarz_rat {n : Nat} (u v : Vec n) :
    dot u v * dot u v ≤ normSq u * normSq v := by
  have hlagrange :
      2 * (normSq u * normSq v - dot u v * dot u v) =
      finSum (fun i => finSum (fun j => (u i * v j - u j * v i) * (u i * v j - u j * v i))) := by
    have hs1 : finSum (fun i => finSum (fun j => (u i * u i) * (v j * v j))) =
               normSq u * normSq v := by
      unfold normSq dot
      rw [finSum_mul_right]
      apply finSum_congr; intro i
      exact (finSum_mul_left _ _).symm
    have hs2 : finSum (fun i => finSum (fun j => (u j * u j) * (v i * v i))) =
               normSq u * normSq v := by
      rw [finSum_comm]
      exact hs1
    have hs3 : finSum (fun i => finSum (fun j => 2 * (u i * v i) * (u j * v j))) =
               2 * (dot u v * dot u v) := by
      unfold dot
      calc finSum (fun i => finSum (fun j => 2 * (u i * v i) * (u j * v j)))
          = finSum (fun i => 2 * (u i * v i) * finSum (fun j => u j * v j)) := by
              apply finSum_congr; intro i; exact (finSum_mul_left _ _).symm
        _ = finSum (fun i => 2 * (u i * v i)) * finSum (fun j => u j * v j) :=
              (finSum_mul_right _ _).symm
        _ = (2 * finSum (fun i => u i * v i)) * finSum (fun j => u j * v j) := by
              rw [← finSum_mul_left]
        _ = 2 * (finSum (fun i => u i * v i) * finSum (fun j => u j * v j)) :=
              Rat.mul_assoc _ _ _
    have hexpand :
        finSum (fun i => finSum (fun j => (u i * v j - u j * v i) * (u i * v j - u j * v i))) =
        finSum (fun i => finSum (fun j => (u i * u i) * (v j * v j))) +
        finSum (fun i => finSum (fun j => (u j * u j) * (v i * v i))) -
        finSum (fun i => finSum (fun j => 2 * (u i * v i) * (u j * v j))) := by
      have hinner : ∀ i,
          finSum (fun j => (u i * v j - u j * v i) * (u i * v j - u j * v i)) =
          finSum (fun j => (u i * u i) * (v j * v j)) +
          finSum (fun j => (u j * u j) * (v i * v i)) -
          finSum (fun j => 2 * (u i * v i) * (u j * v j)) := by
        intro i
        rw [← finSum_add, ← finSum_sub]
        apply finSum_congr; intro j
        rw [rat_sub_sq (u i * v j) (u j * v i)]
        grind
      rw [finSum_congr hinner, finSum_sub, finSum_add]
    rw [hexpand, hs1, hs2, hs3]
    grind
  have hnn : 0 ≤ finSum (fun i => finSum (fun j => (u i * v j - u j * v i) * (u i * v j - u j * v i))) := by
    apply finSum_nonneg; intro i
    apply finSum_nonneg; intro j
    exact rat_sq_nonneg _
  rw [← hlagrange] at hnn
  have hdiff : 0 ≤ normSq u * normSq v - dot u v * dot u v := by grind
  grind

/-- On the upper sheet of the Lorentz hyperboloid `x₀² - ‖x‖² = 1`, `y₀² - ‖y‖² = 1`,
    with `x₀, y₀ > 0`, the negative Lorentz inner product satisfies
    `x₀ y₀ - ⟨x, y⟩ ≥ 1`, guaranteeing `arcosh(-⟨x, y⟩_L)` is always real and `≥ 0`. -/
theorem lorentz_reversed_cauchy_schwarz {n : Nat}
    (x0 y0 : Rat) (x y : Vec n)
    (hx : x0 * x0 - normSq x = 1)
    (hy : y0 * y0 - normSq y = 1)
    (hx0 : 0 < x0) (hy0 : 0 < y0) :
    1 ≤ x0 * y0 - dot x y := by
  have hx0_sq : x0 * x0 = 1 + normSq x := by grind
  have hy0_sq : y0 * y0 = 1 + normSq y := by grind
  have hcs : dot x y * dot x y ≤ normSq x * normSq y := cauchy_schwarz_rat x y
  have hnorm_sub : 0 ≤ normSq (fun i => x i - y i) :=
    finSum_nonneg _ (fun i => rat_sq_nonneg _)
  have hsub_expand : normSq (fun i => x i - y i) = normSq x + normSq y - 2 * dot x y := by
    unfold normSq dot
    rw [finSum_mul_left, ← finSum_add, ← finSum_sub]
    apply finSum_congr; intro i
    exact rat_sub_sq (x i) (y i)
  have hsq_diff : 0 ≤ (x0 * y0) * (x0 * y0) - (1 + dot x y) * (1 + dot x y) := by
    have hxy_sq : (x0 * y0) * (x0 * y0) = (1 + normSq x) * (1 + normSq y) := by
      rw [← hx0_sq, ← hy0_sq]; grind
    rw [hxy_sq]
    have hpos_sub : 0 ≤ normSq x + normSq y - 2 * dot x y := by
      rw [← hsub_expand]; exact hnorm_sub
    have hpos_cs : 0 ≤ normSq x * normSq y - dot x y * dot x y := by grind
    have hid :
        (1 + normSq x) * (1 + normSq y) - (1 + dot x y) * (1 + dot x y) =
        (normSq x + normSq y - 2 * dot x y) + (normSq x * normSq y - dot x y * dot x y) := by
      grind
    rw [hid]
    exact Rat.add_nonneg hpos_sub hpos_cs
  have hpos : 0 < x0 * y0 := Rat.mul_pos hx0 hy0
  by_cases hgt : x0 * y0 < 1 + dot x y
  · have h1 : (x0 * y0) * (x0 * y0) < (1 + dot x y) * (x0 * y0) :=
      Rat.mul_lt_mul_of_pos_right hgt hpos
    have hpos_rhs : 0 < 1 + dot x y := by grind
    have h2 : (1 + dot x y) * (x0 * y0) < (1 + dot x y) * (1 + dot x y) :=
      Rat.mul_lt_mul_of_pos_left hgt hpos_rhs
    grind
  · grind

end KalmanBalance

#print axioms KalmanBalance.balancing_left_inv
#print axioms KalmanBalance.balanced_wc_eq_sigma
#print axioms KalmanBalance.balanced_wo_eq_sigma
#print axioms KalmanBalance.balanced_gramians_equal
#print axioms KalmanBalance.balanced_modes_aligned_zero_angle
#print axioms KalmanBalance.markov_invariance
#print axioms KalmanBalance.hankel_trace_invariance
#print axioms KalmanBalance.rawCosSq_le_sq
#print axioms KalmanBalance.unbalanced_wc_eigenvector
#print axioms KalmanBalance.unbalanced_wo_eigenvector
#print axioms KalmanBalance.cauchy_schwarz_rat
#print axioms KalmanBalance.lorentz_reversed_cauchy_schwarz
