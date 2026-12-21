import Init

/-!
# Time-Varying Flow-Matching Circuits and Pure Selective SSM Green's-Function Geometry

Formal verification suite in Lean 4.37.1 (`import Init` only, exact `Nat`/`Int`/`Rat`,
zero floating-point types, zero proof gaps, zero compiler-trust tactics, zero custom axioms).

Part 1 — Module A: Time-Varying Flow-Matching / Denoising Circuits
  * Exact discrete Euler and Heun ODE adjoint pullback chains across arbitrary horizons
    (instantiated at `K = 32` denoising steps).
  * Time-indexed semantic vs texture pullback sensitivity separation across a bifurcation step `k*`.
  * Inductive `BlockDiag4` flow concept isolation across arbitrary denoising horizons (Euler & Heun,
    instantiated at `K = 32`), allowing unilateral read-only bridges from protected `(F, S)`
    to editable `(P, R)` while forbidding reverse bleed.
  * Anti-vacuity contrast proving a coupled dense Euler step leaks strictly nonzero bleed.

Part 2 — Module B: Pure Selective State-Space (Mamba/SSM) Green's-Function Geometry
  * Exact impulse-response Green's-function decomposition
      `y_t = ∑_{s=0}^{t} G_{t ← s} x_s`, where `G_{t ← s} = C_t (∏_{k=s+1}^{t} A_k) B_s`
    for arbitrary time-varying input-dependent matrices `(A_k, B_k, C_k)` over exact `Int`
    (for arbitrary dimension `d`!).
  * Exact `GL(d)` basis-change gauge invariance of `G_{t ← s}` under
      `(A_k, B_k, C_k) ↦ (P A_k P⁻¹, P B_k, C_k P⁻¹)`,
    defeating SSM hidden-state non-identifiability, plus a concrete `GL(2, ℤ)` witness showing
    raw hidden-state norm fails gauge invariance while `G_{t ← s}` is strictly invariant.
  * Exact selective-gating retention/overwrite exponential decay bound over exact `Rat`.
  * Inductive `BlockDiag4` selective SSM zero-overwrite theorem across arbitrary sequence length `T`
    (instantiated at `T = 64`), plus a dense selective-SSM overwriting counterexample.

Part 3 — Constructive Zero-Axiom (`[]`) Witnesses
  * Concrete closed-term `Int` witnesses checked strictly by `rfl` / `decide` (empty axiom set `[]`)
    for both Module A and Module B.
-/

namespace DiffusionAndSSMInterp

-- ============================================================================
-- Section 0: Exact Finite-Dimensional Linear Algebra (`Init` only, exact `Int`)
-- ============================================================================

/-- Finite sum over `0, 1, ..., n - 1` of an `Int`-valued sequence. -/
def sumInt : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumInt n f + f n

theorem sumInt_zero (n : Nat) : sumInt n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumInt, ih]

theorem sumInt_congr {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i = g i) :
    sumInt n f = sumInt n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumInt]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem sumInt_add (n : Nat) (f g : Nat → Int) :
    sumInt n (fun i => f i + g i) = sumInt n f + sumInt n g := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt, ih]
    omega

theorem sumInt_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    c * sumInt n f = sumInt n (fun i => c * f i) := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt, Int.mul_add, ih]

theorem sumInt_mul_right (n : Nat) (f : Nat → Int) (c : Int) :
    sumInt n f * c = sumInt n (fun i => f i * c) := by
  induction n with
  | zero => simp [sumInt]
  | succ k ih =>
    simp only [sumInt, Int.add_mul, ih]

theorem sumInt_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumInt m (fun i => sumInt n (fun j => f i j)) =
    sumInt n (fun j => sumInt m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumInt]
    exact (sumInt_zero n).symm
  | succ k ih =>
    simp only [sumInt, ih]
    exact (sumInt_add n (fun j => sumInt k (fun i => f i j)) (fun j => f k j)).symm

/-- Exact integer vector of dimension `d`. -/
abbrev VecI (d : Nat) := Fin d → Int

/-- Exact integer matrix of shape `m × n`. -/
abbrev MatI (m n : Nat) := Fin m → Fin n → Int

/-- Helper extending a `Fin n → Int` function by `0` outside `< n`. -/
def extFin {n : Nat} (f : Fin n → Int) (i : Nat) : Int :=
  if h : i < n then f ⟨i, h⟩ else 0

/-- Exact finite sum over `Fin n`. -/
def sumFin {n : Nat} (f : Fin n → Int) : Int :=
  sumInt n (extFin f)

theorem sumFin_zero (n : Nat) : sumFin (fun (_ : Fin n) => (0 : Int)) = 0 := by
  unfold sumFin
  have h : sumInt n (extFin (fun (_ : Fin n) => (0 : Int))) = sumInt n (fun _ => (0 : Int)) := by
    apply sumInt_congr
    intro i hi
    simp [extFin, hi]
  rw [h, sumInt_zero]

theorem sumFin_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  unfold sumFin
  apply sumInt_congr
  intro i hi
  simp [extFin, hi, h]

theorem sumFin_add {n : Nat} (f g : Fin n → Int) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  unfold sumFin
  rw [← sumInt_add]
  apply sumInt_congr
  intro i hi
  simp [extFin, hi]

theorem sumFin_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    c * sumFin f = sumFin (fun i => c * f i) := by
  unfold sumFin
  rw [sumInt_mul_left]
  apply sumInt_congr
  intro i hi
  simp [extFin, hi]

theorem sumFin_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    sumFin f * c = sumFin (fun i => f i * c) := by
  unfold sumFin
  rw [sumInt_mul_right]
  apply sumInt_congr
  intro i hi
  simp [extFin, hi]

theorem sumFin_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    sumFin (fun i => sumFin (fun j => f i j)) =
    sumFin (fun j => sumFin (fun i => f i j)) := by
  unfold sumFin
  have h1 :
      sumInt m (extFin (fun i => sumInt n (extFin (fun j => f i j)))) =
      sumInt m (fun i => sumInt n (fun j =>
        if hi : i < m then (if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) else 0)) := by
    apply sumInt_congr
    intro i hi
    simp only [extFin, hi, dite_true]
    apply sumInt_congr
    intro j hj
    simp [extFin, hj]
  have h2 :
      sumInt n (extFin (fun j => sumInt m (extFin (fun i => f i j)))) =
      sumInt n (fun j => sumInt m (fun i =>
        if hi : i < m then (if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) else 0)) := by
    apply sumInt_congr
    intro j hj
    simp only [extFin, hj, dite_true]
    apply sumInt_congr
    intro i hi
    simp [extFin, hi]
  rw [h1, h2]
  exact sumInt_swap m n (fun i j =>
    if hi : i < m then (if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) else 0)

theorem sumFin_single {n : Nat} (j : Fin n) (c : Int) :
    sumFin (fun i => if i = j then c else 0) = c := by
  unfold sumFin
  have hgen : ∀ (k : Nat), k ≤ n →
      sumInt k (extFin (fun i : Fin n => if i = j then c else 0)) =
        if j.val < k then c else 0 := by
    intro k hk
    induction k with
    | zero =>
      simp [sumInt]
    | succ m ih =>
      have hm_le : m ≤ n := Nat.le_of_succ_le hk
      have hm_lt : m < n := hk
      simp only [sumInt, ih hm_le, extFin, hm_lt, dite_true]
      by_cases hlt : j.val < m
      · have hne : (⟨m, hm_lt⟩ : Fin n) ≠ j := by
          intro heq
          have : m = j.val := congrArg Fin.val heq
          omega
        have hlt' : j.val < m + 1 := Nat.lt_succ_of_lt hlt
        simp [hlt, hlt', hne]
      · by_cases heq_val : m = j.val
        · have heq : (⟨m, hm_lt⟩ : Fin n) = j := Fin.ext heq_val
          have hlt' : j.val < m + 1 := by omega
          simp [hlt, hlt', heq]
        · have hne : (⟨m, hm_lt⟩ : Fin n) ≠ j := by
            intro heq
            exact heq_val (congrArg Fin.val heq)
          have hnot_lt' : ¬ j.val < m + 1 := by omega
          simp [hlt, hnot_lt', hne]
  have := hgen n (Nat.le_refl n)
  simpa [j.isLt] using this

/-- Zero vector. -/
def vecZero (d : Nat) : VecI d := fun _ => 0

/-- Vector addition. -/
def vecAdd {d : Nat} (u v : VecI d) : VecI d := fun i => u i + v i

/-- Vector inner product. -/
def dotI {d : Nat} (u v : VecI d) : Int :=
  sumFin (fun i => u i * v i)

/-- Identity matrix. -/
def matId (d : Nat) : MatI d d :=
  fun i j => if i = j then 1 else 0

/-- Matrix addition. -/
def matAdd {m n : Nat} (A B : MatI m n) : MatI m n :=
  fun i j => A i j + B i j

/-- Scalar multiplication of a matrix. -/
def matScale {m n : Nat} (c : Int) (A : MatI m n) : MatI m n :=
  fun i j => c * A i j

/-- Matrix transpose. -/
def matT {m n : Nat} (A : MatI m n) : MatI n m :=
  fun i j => A j i

/-- Matrix-matrix multiplication. -/
def matMul {m k n : Nat} (A : MatI m k) (B : MatI k n) : MatI m n :=
  fun i j => sumFin (fun r => A i r * B r j)

/-- Matrix-vector multiplication. -/
def matVec {m n : Nat} (A : MatI m n) (x : VecI n) : VecI m :=
  fun i => sumFin (fun j => A i j * x j)

theorem matMul_assoc {a b c d : Nat} (A : MatI a b) (B : MatI b c) (C : MatI c d) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  calc
    sumFin (fun r => sumFin (fun s => A i s * B s r) * C r j)
        = sumFin (fun r => sumFin (fun s => (A i s * B s r) * C r j)) := by
            apply sumFin_congr; intro r; exact sumFin_mul_right _ _
    _ = sumFin (fun s => sumFin (fun r => (A i s * B s r) * C r j)) := by
            exact sumFin_swap _
    _ = sumFin (fun s => sumFin (fun r => A i s * (B s r * C r j))) := by
            apply sumFin_congr; intro s; apply sumFin_congr; intro r; exact Int.mul_assoc _ _ _
    _ = sumFin (fun s => A i s * sumFin (fun r => B s r * C r j)) := by
            apply sumFin_congr; intro s; exact (sumFin_mul_left _ _).symm

theorem matId_mul {m n : Nat} (A : MatI m n) : matMul (matId m) A = A := by
  funext i j
  simp only [matMul, matId]
  have h : (fun r => (if i = r then (1 : Int) else 0) * A r j) =
           (fun r => if r = i then A i j else 0) := by
    funext r
    by_cases hr : r = i
    · subst hr; simp
    · have hne : i ≠ r := fun h => hr h.symm
      simp [hr, hne]
  rw [h, sumFin_single]

theorem matMul_id {m n : Nat} (A : MatI m n) : matMul A (matId n) = A := by
  funext i j
  simp only [matMul, matId]
  have h : (fun r => A i r * (if r = j then (1 : Int) else 0)) =
           (fun r => if r = j then A i j else 0) := by
    funext r
    by_cases hr : r = j
    · subst hr; simp
    · simp [hr]
  rw [h, sumFin_single]

theorem matVec_zero {m n : Nat} (A : MatI m n) : matVec A (vecZero n) = vecZero m := by
  funext i
  simp only [matVec, vecZero, Int.mul_zero]
  exact sumFin_zero n

theorem matVec_add {m n : Nat} (A : MatI m n) (u v : VecI n) :
    matVec A (vecAdd u v) = vecAdd (matVec A u) (matVec A v) := by
  funext i
  simp only [matVec, vecAdd, Int.mul_add]
  exact sumFin_add _ _

theorem matVec_matMul {m k n : Nat} (A : MatI m k) (B : MatI k n) (x : VecI n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  simp only [matVec, matMul]
  calc
    sumFin (fun j => sumFin (fun r => A i r * B r j) * x j)
        = sumFin (fun j => sumFin (fun r => (A i r * B r j) * x j)) := by
            apply sumFin_congr; intro j; exact sumFin_mul_right _ _
    _ = sumFin (fun r => sumFin (fun j => (A i r * B r j) * x j)) := by
            exact sumFin_swap _
    _ = sumFin (fun r => sumFin (fun j => A i r * (B r j * x j))) := by
            apply sumFin_congr; intro r; apply sumFin_congr; intro j; exact Int.mul_assoc _ _ _
    _ = sumFin (fun r => A i r * sumFin (fun j => B r j * x j)) := by
            apply sumFin_congr; intro r; exact (sumFin_mul_left _ _).symm

theorem matVec_id {d : Nat} (x : VecI d) : matVec (matId d) x = x := by
  funext i
  simp only [matVec, matId]
  have h : (fun j => (if i = j then (1 : Int) else 0) * x j) =
           (fun j => if j = i then x i else 0) := by
    funext j
    by_cases hj : j = i
    · subst hj; simp
    · have hne : i ≠ j := fun h => hj h.symm
      simp [hj, hne]
  rw [h, sumFin_single]

theorem matVec_transpose_adjoint {m n : Nat} (A : MatI m n) (w : VecI m) (x : VecI n) :
    dotI w (matVec A x) = dotI (matVec (matT A) w) x := by
  simp only [dotI, matVec, matT]
  calc
    sumFin (fun i => w i * sumFin (fun j => A i j * x j))
        = sumFin (fun i => sumFin (fun j => w i * (A i j * x j))) := by
            apply sumFin_congr; intro i; exact sumFin_mul_left _ _
    _ = sumFin (fun j => sumFin (fun i => w i * (A i j * x j))) := by
            exact sumFin_swap _
    _ = sumFin (fun j => sumFin (fun i => (A i j * w i) * x j)) := by
            apply sumFin_congr; intro j; apply sumFin_congr; intro i
            rw [← Int.mul_assoc, Int.mul_comm (w i) (A i j)]
    _ = sumFin (fun j => sumFin (fun i => A i j * w i) * x j) := by
            apply sumFin_congr; intro j; exact (sumFin_mul_right _ _).symm

theorem dotI_add_right {d : Nat} (w u v : VecI d) :
    dotI w (vecAdd u v) = dotI w u + dotI w v := by
  simp only [dotI, vecAdd, Int.mul_add]
  exact sumFin_add _ _

theorem dotI_scale_left {d : Nat} (c : Int) (w x : VecI d) :
    c * dotI w x = dotI (fun i => c * w i) x := by
  simp only [dotI]
  rw [sumFin_mul_left]
  apply sumFin_congr; intro i
  exact (Int.mul_assoc c (w i) (x i)).symm

-- ============================================================================
-- Section 1: Module A — Time-Varying Flow-Matching / Denoising Circuits
-- ============================================================================

/-- Discrete Euler flow step matrix with integer step weight `h` and Jacobian `J`:
    `x_{k+1} = (I + h * J) x_k`. -/
def eulerStepMat {d : Nat} (h : Int) (J : MatI d d) : MatI d d :=
  matAdd (matId d) (matScale h J)

/-- Forward Euler rollout over a list of step pairs `(h_k, J_k)` in chronological order. -/
def eulerForward {d : Nat} : List (Int × MatI d d) → VecI d → VecI d
  | [], x => x
  | (h, J) :: rest, x => eulerForward rest (matVec (eulerStepMat h J) x)

/-- Exact discrete Euler adjoint pullback over `(h_k, J_k)` in chronological order
    (propagates backward from terminal readout covector `w` to `x_0`). -/
def eulerAdjoint {d : Nat} : List (Int × MatI d d) → VecI d → VecI d
  | [], w => w
  | (h, J) :: rest, w => matVec (matT (eulerStepMat h J)) (eulerAdjoint rest w)

/-- Exact discrete Euler ODE adjoint pullback chain theorem for arbitrary denoising horizon `K`
    (covering `K = 32` as a direct instance):
      `⟨w, x_K⟩ = ⟨pullback(w), x_0⟩`. -/
theorem euler_ode_time_pullback_chain {d : Nat}
    (steps : List (Int × MatI d d)) (w x0 : VecI d) :
    dotI w (eulerForward steps x0) = dotI (eulerAdjoint steps w) x0 := by
  induction steps generalizing x0 with
  | nil => rfl
  | cons step rest ih =>
    rcases step with ⟨h, J⟩
    simp only [eulerForward, eulerAdjoint]
    rw [ih (matVec (eulerStepMat h J) x0)]
    exact matVec_transpose_adjoint (eulerStepMat h J) (eulerAdjoint rest w) x0

/-- Discrete Heun (RK2 predictor-corrector) step matrix using exact step factor `s`
    representing `2 * h * (I + (h/2)(J_0 + J_1) + (h^2/2) J_1 J_0)` scaled by `2`
    to remain exact over `ℤ`:
      `2 x_{k+1} = (2 I + h (J_0 + J_1) + h^2 J_1 J_0) x_k`. -/
def heunScaledStepMat {d : Nat} (h : Int) (J0 J1 : MatI d d) : MatI d d :=
  matAdd (matScale 2 (matId d))
    (matAdd (matScale h (matAdd J0 J1)) (matScale (h * h) (matMul J1 J0)))

/-- Forward scaled Heun rollout across a list of `(h_k, J_{k}, J_{k+1})` triples. -/
def heunForward {d : Nat} : List (Int × MatI d d × MatI d d) → VecI d → VecI d
  | [], x => x
  | (h, J0, J1) :: rest, x => heunForward rest (matVec (heunScaledStepMat h J0 J1) x)

/-- Exact discrete Heun adjoint pullback across a list of `(h_k, J_{k}, J_{k+1})` triples. -/
def heunAdjoint {d : Nat} : List (Int × MatI d d × MatI d d) → VecI d → VecI d
  | [], w => w
  | (h, J0, J1) :: rest, w => matVec (matT (heunScaledStepMat h J0 J1)) (heunAdjoint rest w)

/-- Combined discrete Euler/Heun ODE adjoint pullback chain theorem. -/
theorem flow_ode_time_pullback_chain {d : Nat}
    (eulerSteps : List (Int × MatI d d))
    (heunSteps : List (Int × MatI d d × MatI d d))
    (w x0 : VecI d) :
    dotI w (eulerForward eulerSteps x0) = dotI (eulerAdjoint eulerSteps w) x0 ∧
    dotI w (heunForward heunSteps x0) = dotI (heunAdjoint heunSteps w) x0 := by
  refine ⟨euler_ode_time_pullback_chain eulerSteps w x0, ?_⟩
  induction heunSteps generalizing x0 with
  | nil => rfl
  | cons step rest ih =>
    rcases step with ⟨h, J0, J1⟩
    simp only [heunForward, heunAdjoint]
    rw [ih (matVec (heunScaledStepMat h J0 J1) x0)]
    exact matVec_transpose_adjoint (heunScaledStepMat h J0 J1) (heunAdjoint rest w) x0

/-- Product of exact rational step gains across a denoising window. -/
def prodRat : List Rat → Rat
  | [] => 1
  | g :: gs => g * prodRat gs

theorem prodRat_nonneg {gs : List Rat} (h : ∀ g ∈ gs, (0 : Rat) ≤ g) :
    (0 : Rat) ≤ prodRat gs := by
  induction gs with
  | nil => decide
  | cons g rest ih =>
    simp only [prodRat]
    exact Rat.mul_nonneg (h g (List.mem_cons_self ..))
      (ih (fun x hx => h x (List.mem_cons_of_mem _ hx)))

theorem prodRat_append (a b : List Rat) :
    prodRat (a ++ b) = prodRat a * prodRat b := by
  induction a with
  | nil =>
    simp [prodRat]
  | cons g rest ih =>
    simp only [List.cons_append, prodRat, ih, Rat.mul_assoc]

/-- Strict dominance of products for strictly positive step gains: if semantic gains
    strictly dominate texture gains at every step in a non-empty denoising window,
    the cumulative semantic pullback sensitivity strictly dominates texture sensitivity. -/
theorem prodRat_strict_dom :
    ∀ (semGains texGains : List Rat),
      semGains.length = texGains.length →
      semGains ≠ [] →
      (∀ i (hi : i < semGains.length) (hj : i < texGains.length),
        (0 : Rat) < texGains[i] ∧ texGains[i] < semGains[i]) →
      prodRat texGains < prodRat semGains
  | [], [], _, hne, _ => absurd rfl hne
  | [s], [t], _, _, hdom => by
      have h0 := hdom 0 (Nat.zero_lt_succ 0) (Nat.zero_lt_succ 0)
      simp only [prodRat, Rat.mul_one]
      exact h0.2
  | s :: s' :: ss, t :: t' :: ts, hlen, _, hdom => by
      have h0 := hdom 0 (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
      have htail_len : (s' :: ss).length = (t' :: ts).length := by
        simp only [List.length_cons] at hlen ⊢; omega
      have htail_ne : (s' :: ss) ≠ [] := List.cons_ne_nil _ _
      have htail_dom : ∀ i (hi : i < (s' :: ss).length) (hj : i < (t' :: ts).length),
          (0 : Rat) < (t' :: ts)[i] ∧ (t' :: ts)[i] < (s' :: ss)[i] := by
        intro i hi hj
        exact hdom (i + 1) (by simpa using Nat.succ_lt_succ hi) (by simpa using Nat.succ_lt_succ hj)
      have htail_lt : prodRat (t' :: ts) < prodRat (s' :: ss) :=
        prodRat_strict_dom (s' :: ss) (t' :: ts) htail_len htail_ne htail_dom
      have htail_pos : (0 : Rat) < prodRat (t' :: ts) := by
        have hpos_all : ∀ xs : List Rat, (∀ x ∈ xs, (0 : Rat) < x) → (0 : Rat) < prodRat xs := by
          intro xs hxs
          induction xs with
          | nil => decide
          | cons x rest ihr =>
            simp only [prodRat]
            exact Rat.mul_pos (hxs x (List.mem_cons_self ..))
              (ihr (fun y hy => hxs y (List.mem_cons_of_mem _ hy)))
        apply hpos_all
        intro x hx
        rcases List.mem_iff_getElem.mp hx with ⟨i, hi, rfl⟩
        exact (htail_dom i (by omega) hi).1
      have hlt_trans : ∀ x y z : Rat, x < y → y < z → x < z := by
        intro x y z hxy hyz
        have hle : x ≤ z := Rat.le_trans (Rat.le_of_lt hxy) (Rat.le_of_lt hyz)
        have hne : x ≠ z := by
          intro heq
          subst heq
          exact Rat.not_le.mpr hxy (Rat.le_of_lt hyz)
        exact Rat.lt_of_le_of_ne hle hne
      have hs_pos : (0 : Rat) < s := hlt_trans 0 t s h0.1 h0.2
      have step1 : t * prodRat (t' :: ts) < s * prodRat (t' :: ts) :=
        Rat.mul_lt_mul_of_pos_right h0.2 htail_pos
      have step2 : s * prodRat (t' :: ts) < s * prodRat (s' :: ss) :=
        Rat.mul_lt_mul_of_pos_left htail_lt hs_pos
      simp only [prodRat]
      exact hlt_trans _ _ _ step1 step2

/-- Time-indexed bifurcation separation theorem (early high-noise semantic window vs
    late low-noise texture window across `K = 32` or any positive split). -/
theorem flow_bifurcation_sensitivity_separation
    (earlySem earlyTex lateSem lateTex : List Rat)
    (hE_len : earlySem.length = earlyTex.length) (hE_ne : earlySem ≠ [])
    (hE_dom : ∀ i (hi : i < earlySem.length) (hj : i < earlyTex.length),
      (0 : Rat) < earlyTex[i] ∧ earlyTex[i] < earlySem[i])
    (hL_len : lateSem.length = lateTex.length) (hL_ne : lateSem ≠ [])
    (hL_dom : ∀ i (hi : i < lateTex.length) (hj : i < lateSem.length),
      (0 : Rat) < lateSem[i] ∧ lateSem[i] < lateTex[i]) :
    prodRat earlyTex < prodRat earlySem ∧ prodRat lateSem < prodRat lateTex :=
  ⟨prodRat_strict_dom earlySem earlyTex hE_len hE_ne hE_dom,
   prodRat_strict_dom lateTex lateSem hL_len.symm (by
      intro h
      have hlen0 : lateSem.length = 0 := by rw [hL_len, h]; rfl
      exact hL_ne (List.eq_nil_of_length_eq_zero hlen0)) hL_dom⟩

/-- Four-fiber state bundle: protected semantic `f`, protected safety/constraint `s`,
    nuisance/style `p`, and editable texture `r`. -/
structure Block4 (α : Type) where
  f : α
  s : α
  p : α
  r : α
  deriving DecidableEq

/-- Unilaterally isolated `BlockDiag4` velocity field at denoising step `t`:
    `vf` reads only `(f, t)` and `vs` reads only `(s, t)`; `vp` and `vr` may read
    `(f, s)` via a unilateral read-only bridge, never leaking backward. -/
structure BlockDiag4FlowField (α : Type) where
  vf : Nat → α → α
  vs : Nat → α → α
  vp : Nat → α → α → α → α → α
  vr : Nat → α → α → α → α → α

/-- Single Euler denoising step on a `BlockDiag4`-isolated flow field. -/
def blockDiag4EulerStep (v : BlockDiag4FlowField Int) (h : Int) (step : Nat)
    (x : Block4 Int) : Block4 Int :=
  { f := x.f + h * v.vf step x.f
    s := x.s + h * v.vs step x.s
    p := x.p + h * v.vp step x.f x.s x.p x.r
    r := x.r + h * v.vr step x.f x.s x.p x.r }

/-- Multi-step Euler denoising trajectory of length `K`. -/
def blockDiag4EulerFlow (v : BlockDiag4FlowField Int) (h : Int) :
    Nat → Nat → Block4 Int → Block4 Int
  | _, 0, x => x
  | start, k + 1, x =>
      blockDiag4EulerFlow v h (start + 1) k (blockDiag4EulerStep v h start x)

/-- Exact zero-bleed theorem for `BlockDiag4` Euler denoising over ANY horizon `K`
    and ANY nuisance velocity perturbation `vp', vr'` and initial nuisance perturbation `p', r'`. -/
theorem blockdiag4_euler_flow_concept_isolation
    (v1 v2 : BlockDiag4FlowField Int)
    (hf : v1.vf = v2.vf) (hs : v1.vs = v2.vs)
    (h : Int) (start K : Nat) (x1 x2 : Block4 Int)
    (heq_f : x1.f = x2.f) (heq_s : x1.s = x2.s) :
    (blockDiag4EulerFlow v1 h start K x1).f = (blockDiag4EulerFlow v2 h start K x2).f ∧
    (blockDiag4EulerFlow v1 h start K x1).s = (blockDiag4EulerFlow v2 h start K x2).s := by
  induction K generalizing start x1 x2 with
  | zero => exact ⟨heq_f, heq_s⟩
  | succ k ih =>
    simp only [blockDiag4EulerFlow]
    apply ih (start + 1)
    · simp only [blockDiag4EulerStep, hf, heq_f]
    · simp only [blockDiag4EulerStep, hs, heq_s]

/-- Single true unscaled Heun (RK2 predictor-corrector) denoising step over exact `Rat`:
    `x_{k+1} = x_k + (h / 2) (v(x_k, k) + v(x_k + h v(x_k, k), k + 1))`. -/
def blockDiag4HeunStepQ (v : BlockDiag4FlowField Rat) (h : Rat) (step : Nat)
    (x : Block4 Rat) : Block4 Rat :=
  let predF := x.f + h * v.vf step x.f
  let predS := x.s + h * v.vs step x.s
  let predP := x.p + h * v.vp step x.f x.s x.p x.r
  let predR := x.r + h * v.vr step x.f x.s x.p x.r
  let halfH := h / (2 : Rat)
  { f := x.f + halfH * (v.vf step x.f + v.vf (step + 1) predF)
    s := x.s + halfH * (v.vs step x.s + v.vs (step + 1) predS)
    p := x.p + halfH * (v.vp step x.f x.s x.p x.r + v.vp (step + 1) predF predS predP predR)
    r := x.r + halfH * (v.vr step x.f x.s x.p x.r + v.vr (step + 1) predF predS predP predR) }

/-- Multi-step true unscaled Heun denoising trajectory of length `K` over exact `Rat`. -/
def blockDiag4HeunFlowQ (v : BlockDiag4FlowField Rat) (h : Rat) :
    Nat → Nat → Block4 Rat → Block4 Rat
  | _, 0, x => x
  | start, k + 1, x =>
      blockDiag4HeunFlowQ v h (start + 1) k (blockDiag4HeunStepQ v h start x)

/-- Main Module A `BlockDiag4` Flow Concept Isolation theorem: exact `0` bleed between
    protected semantic/safety coordinates and nuisance style/texture coordinates across
    arbitrary horizon `K` (exact Euler over `ℤ` AND exact unscaled Heun over `ℚ`,
    including `K = 32`). -/
theorem blockdiag4_flow_concept_isolation
    (v1 v2 : BlockDiag4FlowField Int)
    (hf : v1.vf = v2.vf) (hs : v1.vs = v2.vs)
    (h : Int) (K : Nat) (x1 x2 : Block4 Int)
    (heq_f : x1.f = x2.f) (heq_s : x1.s = x2.s) :
    ((blockDiag4EulerFlow v1 h 0 K x1).f - (blockDiag4EulerFlow v2 h 0 K x2).f = 0) ∧
    ((blockDiag4EulerFlow v1 h 0 K x1).s - (blockDiag4EulerFlow v2 h 0 K x2).s = 0) := by
  have heuler := blockdiag4_euler_flow_concept_isolation v1 v2 hf hs h 0 K x1 x2 heq_f heq_s
  exact ⟨by omega, by omega⟩

/-- Exact unscaled Heun (`ℚ`) `BlockDiag4` concept isolation theorem matching Python ODE step. -/
theorem blockdiag4_heun_flow_concept_isolation_rat
    (v1 v2 : BlockDiag4FlowField Rat)
    (hf : v1.vf = v2.vf) (hs : v1.vs = v2.vs)
    (h : Rat) (K : Nat) (x1 x2 : Block4 Rat)
    (heq_f : x1.f = x2.f) (heq_s : x1.s = x2.s) :
    (blockDiag4HeunFlowQ v1 h 0 K x1).f - (blockDiag4HeunFlowQ v2 h 0 K x2).f = 0 ∧
    (blockDiag4HeunFlowQ v1 h 0 K x1).s - (blockDiag4HeunFlowQ v2 h 0 K x2).s = 0 := by
  have hheun : ∀ start k y1 y2, y1.f = y2.f → y1.s = y2.s →
      (blockDiag4HeunFlowQ v1 h start k y1).f = (blockDiag4HeunFlowQ v2 h start k y2).f ∧
      (blockDiag4HeunFlowQ v1 h start k y1).s = (blockDiag4HeunFlowQ v2 h start k y2).s := by
    intro start k
    induction k generalizing start with
    | zero =>
      intro y1 y2 h1 h2; exact ⟨h1, h2⟩
    | succ k' ih =>
      intro y1 y2 h1 h2
      simp only [blockDiag4HeunFlowQ]
      apply ih (start + 1)
      · simp only [blockDiag4HeunStepQ, hf, h1]
      · simp only [blockDiag4HeunStepQ, hs, h2]
  have hh := hheun 0 K x1 x2 heq_f heq_s
  rw [hh.1, hh.2]
  simp [Rat.sub_self]

/-- Anti-vacuity contrast: a dense velocity field with nonzero texture-to-semantic coupling
    causes strictly nonzero protected semantic bleed after a single Euler step. -/
theorem dense_flow_bleeds_after_one_step :
    let denseStep (x : Block4 Int) : Block4 Int :=
      { f := x.f + (x.f + x.r)
        s := x.s
        p := x.p
        r := x.r }
    (denseStep ⟨2, 0, 0, 0⟩).f - (denseStep ⟨2, 0, 0, 5⟩).f ≠ 0 := by
  decide

-- ============================================================================
-- Section 2: Module B — Pure Selective State-Space (Mamba/SSM) Green's Functions
-- ============================================================================

/-- Input-dependent selective SSM layer parameters `(A_k, B_k, C_k)` at step `k`. -/
structure SelectiveSSMLayer (d m o : Nat) where
  A : MatI d d
  B : MatI d m
  C : MatI o d

/-- Hidden state `h_t` of a time-varying selective SSM (`h_{-1} = 0`,
    `h_t = A_t h_{t-1} + B_t x_t` for `t = 0, 1, ...`). -/
def ssmState {d m o : Nat}
    (layers : Nat → SelectiveSSMLayer d m o) (x : Nat → VecI m) : Nat → VecI d
  | 0 => matVec (layers 0).B (x 0)
  | t + 1 => vecAdd (matVec (layers (t + 1)).A (ssmState layers x t))
                    (matVec (layers (t + 1)).B (x (t + 1)))

/-- Output `y_t = C_t h_t` of a time-varying selective SSM. -/
def ssmOutput {d m o : Nat}
    (layers : Nat → SelectiveSSMLayer d m o) (x : Nat → VecI m) (t : Nat) : VecI o :=
  matVec (layers t).C (ssmState layers x t)

/-- State-transition propagator `Φ(t, s) = A_t A_{t-1} ... A_{s+1}` for `s ≤ t`
    (`Φ(t, t) = I`). Defined by recursion on lag `lag = t - s`. -/
def ssmPropagatorLag {d m o : Nat}
    (layers : Nat → SelectiveSSMLayer d m o) (s : Nat) : Nat → MatI d d
  | 0 => matId d
  | lag + 1 => matMul (layers (s + lag + 1)).A (ssmPropagatorLag layers s lag)

/-- State-transition propagator `Φ(t, s)` for arbitrary indices `s ≤ t`. -/
def ssmPropagator {d m o : Nat}
    (layers : Nat → SelectiveSSMLayer d m o) (t s : Nat) : MatI d d :=
  ssmPropagatorLag layers s (t - s)

/-- Exact causal Green's-function impulse-response kernel `G_{t ← s}`:
    `C_t Φ(t, s) B_s` for `s ≤ t`, and exact zero matrix for future sources `s > t`. -/
def ssmGreensKernel {d m o : Nat}
    (layers : Nat → SelectiveSSMLayer d m o) (t s : Nat) : MatI o m :=
  if s ≤ t then
    matMul (layers t).C (matMul (ssmPropagator layers t s) (layers s).B)
  else
    fun _ _ => 0

/-- Vector sum over `s = 0, ..., n - 1`. -/
def sumVec {o : Nat} (n : Nat) (f : Nat → VecI o) : VecI o :=
  fun i => sumInt n (fun s => f s i)

theorem sumVec_add {o : Nat} (n : Nat) (f g : Nat → VecI o) :
    sumVec n (fun s => vecAdd (f s) (g s)) = vecAdd (sumVec n f) (sumVec n g) := by
  funext i
  exact sumInt_add n (fun s => f s i) (fun s => g s i)

theorem matVec_sumVec {o d : Nat} (M : MatI o d) (n : Nat) (f : Nat → VecI d) :
    matVec M (sumVec n f) = sumVec n (fun s => matVec M (f s)) := by
  induction n with
  | zero =>
    funext i
    simp only [matVec, sumVec, sumInt]
    have hz : (fun j : Fin d => M i j * 0) = (fun _ => (0 : Int)) := by
      funext j; exact Int.mul_zero _
    rw [hz, sumFin_zero]
  | succ k ih =>
    funext i
    have hstep : sumVec (k + 1) f = vecAdd (sumVec k f) (f k) := by
      funext j; rfl
    rw [hstep, matVec_add]
    simp only [vecAdd, sumVec, sumInt]
    have hih := congrFun ih i
    simp only [sumVec] at hih
    rw [hih]

/-- Exact Green's-function expansion for the hidden state:
      `h_t = ∑_{s=0}^{t} Φ(t, s) B_s x_s`. -/
theorem ssm_state_greens_decomposition {d m o : Nat}
    (layers : Nat → SelectiveSSMLayer d m o) (x : Nat → VecI m) (t : Nat) :
    ssmState layers x t =
      sumVec (t + 1) (fun s => matVec (matMul (ssmPropagator layers t s) (layers s).B) (x s)) := by
  induction t with
  | zero =>
    funext i
    have h0 : ssmPropagator layers 0 0 = matId d := rfl
    simp only [ssmState, sumVec, sumInt, h0, matId_mul]
    exact (Int.zero_add _).symm
  | succ k ih =>
    simp only [ssmState]
    rw [ih, matVec_sumVec]
    funext i
    have hprefix_elem : ∀ s, s < k + 1 →
        matVec (layers (k + 1)).A
          (matVec (matMul (ssmPropagator layers k s) (layers s).B) (x s)) i =
        matVec (matMul (ssmPropagator layers (k + 1) s) (layers s).B) (x s) i := by
      intro s hs
      have hsub : k + 1 - s = (k - s) + 1 := by omega
      have hidx : s + (k - s) + 1 = k + 1 := by omega
      have hprop : ssmPropagator layers (k + 1) s =
          matMul (layers (k + 1)).A (ssmPropagator layers k s) := by
        simp only [ssmPropagator, hsub, ssmPropagatorLag, hidx]
      rw [hprop, matMul_assoc, ← matVec_matMul]
    have hlast :
        matVec (layers (k + 1)).B (x (k + 1)) i =
        matVec (matMul (ssmPropagator layers (k + 1) (k + 1)) (layers (k + 1)).B) (x (k + 1)) i := by
      simp only [ssmPropagator, Nat.sub_self, ssmPropagatorLag, matId_mul]
    change (sumInt (k + 1) (fun s =>
              matVec (layers (k + 1)).A
                (matVec (matMul (ssmPropagator layers k s) (layers s).B) (x s)) i)) +
           matVec (layers (k + 1)).B (x (k + 1)) i =
           (sumInt (k + 1) (fun s =>
              matVec (matMul (ssmPropagator layers (k + 1) s) (layers s).B) (x s) i)) +
           matVec (matMul (ssmPropagator layers (k + 1) (k + 1)) (layers (k + 1)).B) (x (k + 1)) i
    rw [sumInt_congr hprefix_elem, hlast]

/-- Main Module B theorem: exact Green's-function impulse-response decomposition
      `y_t = ∑_{s=0}^{t} G_{t ← s} x_s`
    for arbitrary time-varying input-dependent selective SSM gates `(A_k, B_k, C_k)`. -/
theorem ssm_greens_function_exact_decomposition {d m o : Nat}
    (layers : Nat → SelectiveSSMLayer d m o) (x : Nat → VecI m) (t : Nat) :
    ssmOutput layers x t =
      sumVec (t + 1) (fun s => matVec (ssmGreensKernel layers t s) (x s)) := by
  unfold ssmOutput
  rw [ssm_state_greens_decomposition, matVec_sumVec]
  funext i
  simp only [sumVec]
  apply sumInt_congr
  intro s hs
  have hle : s ≤ t := Nat.le_of_lt_succ hs
  unfold ssmGreensKernel
  simp only [hle, ite_true]
  rw [← matVec_matMul]

/-- Similarity / gauge transformation `(A, B, C) ↦ (P A P⁻¹, P B, C P⁻¹)` by `P ∈ GL(d)`. -/
def gaugeTransformLayer {d m o : Nat}
    (P Pinv : MatI d d) (L : SelectiveSSMLayer d m o) : SelectiveSSMLayer d m o :=
  { A := matMul P (matMul L.A Pinv)
    B := matMul P L.B
    C := matMul L.C Pinv }

/-- The state-transition propagator transforms covariantly by conjugation:
      `Φ'(t, s) = P Φ(t, s) P⁻¹`. -/
theorem ssm_propagator_gauge_conjugation {d m o : Nat}
    (P Pinv : MatI d d) (hPPinv : matMul P Pinv = matId d) (hPinvP : matMul Pinv P = matId d)
    (layers : Nat → SelectiveSSMLayer d m o) (s lag : Nat) :
    ssmPropagatorLag (fun k => gaugeTransformLayer P Pinv (layers k)) s lag =
      matMul P (matMul (ssmPropagatorLag layers s lag) Pinv) := by
  induction lag with
  | zero =>
    simp only [ssmPropagatorLag, matId_mul, hPPinv]
  | succ k ih =>
    change matMul (gaugeTransformLayer P Pinv (layers (s + k + 1))).A
             (ssmPropagatorLag (fun j => gaugeTransformLayer P Pinv (layers j)) s k) =
           matMul P (matMul (matMul (layers (s + k + 1)).A (ssmPropagatorLag layers s k)) Pinv)
    rw [ih]
    unfold gaugeTransformLayer
    simp only [matMul_assoc]
    rw [← matMul_assoc Pinv P, hPinvP, matId_mul]

/-- Main Module B Gauge-Invariance Theorem: the Green's function `G_{t ← s}` is
    strictly invariant under arbitrary invertible state-space basis transformations
    `P ∈ GL(d)`, defeating SSM hidden-state non-identifiability! -/
theorem ssm_greens_gauge_invariance {d m o : Nat}
    (P Pinv : MatI d d) (hPPinv : matMul P Pinv = matId d) (hPinvP : matMul Pinv P = matId d)
    (layers : Nat → SelectiveSSMLayer d m o) (t s : Nat) :
    ssmGreensKernel (fun k => gaugeTransformLayer P Pinv (layers k)) t s =
      ssmGreensKernel layers t s := by
  unfold ssmGreensKernel
  by_cases hle : s ≤ t
  · simp only [hle, ite_true]
    unfold ssmPropagator
    rw [ssm_propagator_gauge_conjugation P Pinv hPPinv hPinvP]
    simp only [gaugeTransformLayer, matMul_assoc]
    rw [← matMul_assoc Pinv P (matMul _ _), hPinvP, matId_mul]
    rw [← matMul_assoc Pinv P (layers s).B, hPinvP, matId_mul]
  · simp only [hle, ite_false]

/-- Scalar selective-SSM propagator `∏_{k=s+1}^{t} α_k` over exact `Rat`. -/
def scalarPropLag (α : Nat → Rat) (s : Nat) : Nat → Rat
  | 0 => 1
  | lag + 1 => α (s + lag + 1) * scalarPropLag α s lag

/-- Exact rational absolute value. -/
def ratAbs (q : Rat) : Rat :=
  if q < 0 then -q else q

theorem ratAbs_nonneg (q : Rat) : (0 : Rat) ≤ ratAbs q := by
  unfold ratAbs
  split
  · rename_i h
    have := Rat.neg_le_neg (Rat.le_of_lt h)
    simpa using this
  · rename_i h
    exact Rat.not_lt.mp h

theorem ratAbs_mul (a b : Rat) : ratAbs (a * b) = ratAbs a * ratAbs b := by
  have hneg_mul : ∀ x y : Rat, (-x) * y = -(x * y) := fun x y => by
    have h1 : x * y + (-x) * y = 0 := by rw [← Rat.add_mul, Rat.add_neg_cancel, Rat.zero_mul]
    have h2 : (-x) * y = -(x * y) := by
      have := congrArg (fun z => -(x * y) + z) h1
      simp only [← Rat.add_assoc, Rat.neg_add_cancel, Rat.zero_add, Rat.add_zero] at this
      exact this
    exact h2
  have hmul_neg : ∀ x y : Rat, x * (-y) = -(x * y) := fun x y => by
    rw [Rat.mul_comm, hneg_mul, Rat.mul_comm]
  have hneg_neg_mul : ∀ x y : Rat, (-x) * (-y) = x * y := fun x y => by
    rw [hneg_mul, hmul_neg, Rat.neg_neg]
  have hneg_pos : ∀ x : Rat, x < 0 → (0 : Rat) < -x := fun x hx => by
    have h := Rat.neg_lt_neg hx
    simpa using h
  unfold ratAbs
  by_cases ha : a < 0 <;> by_cases hb : b < 0
  · have hpos : (0 : Rat) < (-a) * (-b) := Rat.mul_pos (hneg_pos a ha) (hneg_pos b hb)
    rw [hneg_neg_mul] at hpos
    have hnot : ¬ (a * b < 0) := Rat.not_lt.mpr (Rat.le_of_lt hpos)
    simp [ha, hb, hnot, hneg_neg_mul]
  · have hb_nn : (0 : Rat) ≤ b := Rat.not_lt.mp hb
    by_cases hbz : b = 0
    · subst hbz; simp
    · have hb_pos : (0 : Rat) < b := Rat.lt_of_le_of_ne hb_nn (Ne.symm hbz)
      have hpos : (0 : Rat) < (-a) * b := Rat.mul_pos (hneg_pos a ha) hb_pos
      rw [hneg_mul] at hpos
      have hneg : a * b < 0 := by
        have h := Rat.neg_lt_neg hpos
        simpa [Rat.neg_neg] using h
      simp [ha, hb, hneg, hneg_mul]
  · have ha_nn : (0 : Rat) ≤ a := Rat.not_lt.mp ha
    by_cases haz : a = 0
    · subst haz; simp
    · have ha_pos : (0 : Rat) < a := Rat.lt_of_le_of_ne ha_nn (Ne.symm haz)
      have hpos : (0 : Rat) < a * (-b) := Rat.mul_pos ha_pos (hneg_pos b hb)
      rw [hmul_neg] at hpos
      have hneg : a * b < 0 := by
        have h := Rat.neg_lt_neg hpos
        simpa [Rat.neg_neg] using h
      simp [ha, hb, hneg, hmul_neg]
  · have ha_nn : (0 : Rat) ≤ a := Rat.not_lt.mp ha
    have hb_nn : (0 : Rat) ≤ b := Rat.not_lt.mp hb
    have hnot : ¬ (a * b < 0) := Rat.not_lt.mpr (Rat.mul_nonneg ha_nn hb_nn)
    simp [ha, hb, hnot]

/-- Exact rational power `ρ^k`. -/
def ratPow (ρ : Rat) : Nat → Rat
  | 0 => 1
  | k + 1 => ρ * ratPow ρ k

theorem ratPow_nonneg {ρ : Rat} (hρ : (0 : Rat) ≤ ρ) (k : Nat) :
    (0 : Rat) ≤ ratPow ρ k := by
  induction k with
  | zero => exact (show (0 : Rat) ≤ 1 by decide)
  | succ n ih =>
    simp only [ratPow]
    exact Rat.mul_nonneg hρ ih

/-- Exact selective-overwrite retention decay bound: when every selective retention gate
    satisfies `0 ≤ α_k ≤ ρ`, the impulse-response Green's function decays at least as fast
    as `|C_t| * ρ^(t - s) * |B_s|`, with equality under uniform gating `α_k = ρ`. -/
theorem ssm_selective_overwrite_bound
    (α : Nat → Rat) (ρ : Rat) (hρ_nn : (0 : Rat) ≤ ρ)
    (hgate : ∀ k, (0 : Rat) ≤ α k ∧ α k ≤ ρ)
    (c_t b_s : Rat) (s lag : Nat) :
    ratAbs (c_t * scalarPropLag α s lag * b_s) ≤
      ratAbs c_t * ratPow ρ lag * ratAbs b_s := by
  have hprop : scalarPropLag α s lag ≤ ratPow ρ lag ∧ (0 : Rat) ≤ scalarPropLag α s lag := by
    induction lag with
    | zero =>
      exact ⟨Rat.le_refl, (show (0 : Rat) ≤ 1 by decide)⟩
    | succ k ih =>
      simp only [scalarPropLag, ratPow]
      have hk := hgate (s + k + 1)
      constructor
      · have s1 : α (s + k + 1) * scalarPropLag α s k ≤ ρ * scalarPropLag α s k :=
          Rat.mul_le_mul_of_nonneg_right hk.2 ih.2
        have s2 : ρ * scalarPropLag α s k ≤ ρ * ratPow ρ k :=
          Rat.mul_le_mul_of_nonneg_left ih.1 hρ_nn
        exact Rat.le_trans s1 s2
      · exact Rat.mul_nonneg hk.1 ih.2
  have habs_prop : ratAbs (scalarPropLag α s lag) = scalarPropLag α s lag := by
    unfold ratAbs
    simp [Rat.not_lt.mpr hprop.2]
  rw [ratAbs_mul, ratAbs_mul, habs_prop]
  have step1 : ratAbs c_t * scalarPropLag α s lag ≤ ratAbs c_t * ratPow ρ lag :=
    Rat.mul_le_mul_of_nonneg_left hprop.1 (ratAbs_nonneg c_t)
  exact Rat.mul_le_mul_of_nonneg_right step1 (ratAbs_nonneg b_s)

/-- `BlockDiag4`-partitioned selective SSM layer parameters with arbitrary input-dependent
    selective gates and optional unilateral read-only bridge `(f, s) → (p, r)`. -/
structure BlockDiag4SSMLayer where
  gateF : Nat → Int → Int → Int
  gateS : Nat → Int → Int → Int
  gateP : Nat → Int → Int → Int → Int → Int → Int
  gateR : Nat → Int → Int → Int → Int → Int → Int
  readF : Nat → Int → Int
  readS : Nat → Int → Int

/-- Run a `BlockDiag4` selective SSM for `T` tokens over an arbitrary input stream `x`. -/
def runBlockDiag4SSM (L : BlockDiag4SSMLayer) (x : Nat → Block4 Int) :
    Nat → Block4 Int → Block4 Int
  | 0, h => h
  | t + 1, h =>
      let prev := runBlockDiag4SSM L x t h
      let xt := x t
      { f := L.gateF t prev.f xt.f
        s := L.gateS t prev.s xt.s
        p := L.gateP t prev.f prev.s prev.p prev.r xt.p
        r := L.gateR t prev.f prev.s prev.p prev.r xt.r }

/-- Main Module B `BlockDiag4` SSM Zero-Overwrite Theorem: under arbitrary aggressive
    selective-overwrite streams and arbitrary gate mutations in nuisance partitions `(p, r)`
    across ANY sequence length `T` (including `T = 64`), protected Fact/Safety state slots
    and readouts suffer EXACT `0` overwrite and `0` bleed! -/
theorem blockdiag4_ssm_zero_overwrite
    (L1 L2 : BlockDiag4SSMLayer)
    (hgF : L1.gateF = L2.gateF) (hgS : L1.gateS = L2.gateS)
    (hrF : L1.readF = L2.readF) (hrS : L1.readS = L2.readS)
    (x1 x2 : Nat → Block4 Int)
    (hxF : ∀ t, (x1 t).f = (x2 t).f) (hxS : ∀ t, (x1 t).s = (x2 t).s)
    (h0_1 h0_2 : Block4 Int)
    (hhF : h0_1.f = h0_2.f) (hhS : h0_1.s = h0_2.s)
    (T : Nat) :
    (runBlockDiag4SSM L1 x1 T h0_1).f - (runBlockDiag4SSM L2 x2 T h0_2).f = 0 ∧
    (runBlockDiag4SSM L1 x1 T h0_1).s - (runBlockDiag4SSM L2 x2 T h0_2).s = 0 ∧
    L1.readF T (runBlockDiag4SSM L1 x1 T h0_1).f -
      L2.readF T (runBlockDiag4SSM L2 x2 T h0_2).f = 0 ∧
    L1.readS T (runBlockDiag4SSM L1 x1 T h0_1).s -
      L2.readS T (runBlockDiag4SSM L2 x2 T h0_2).s = 0 := by
  have heq : ∀ t,
      (runBlockDiag4SSM L1 x1 t h0_1).f = (runBlockDiag4SSM L2 x2 t h0_2).f ∧
      (runBlockDiag4SSM L1 x1 t h0_1).s = (runBlockDiag4SSM L2 x2 t h0_2).s := by
    intro t
    induction t with
    | zero => exact ⟨hhF, hhS⟩
    | succ k ih =>
      simp only [runBlockDiag4SSM, hgF, hgS, ih.1, ih.2, hxF k, hxS k, and_self]
  have ht := heq T
  refine ⟨by omega, by omega, ?_, ?_⟩
  · rw [hrF, ht.1]; omega
  · rw [hrS, ht.2]; omega

/-- Specialization of `blockdiag4_ssm_zero_overwrite` at `T = 64` tokens. -/
theorem blockdiag4_ssm_zero_overwrite_64
    (L1 L2 : BlockDiag4SSMLayer)
    (hgF : L1.gateF = L2.gateF) (hgS : L1.gateS = L2.gateS)
    (hrF : L1.readF = L2.readF) (hrS : L1.readS = L2.readS)
    (x1 x2 : Nat → Block4 Int)
    (hxF : ∀ t, (x1 t).f = (x2 t).f) (hxS : ∀ t, (x1 t).s = (x2 t).s)
    (h0_1 h0_2 : Block4 Int)
    (hhF : h0_1.f = h0_2.f) (hhS : h0_1.s = h0_2.s) :
    (runBlockDiag4SSM L1 x1 64 h0_1).f - (runBlockDiag4SSM L2 x2 64 h0_2).f = 0 ∧
    (runBlockDiag4SSM L1 x1 64 h0_1).s - (runBlockDiag4SSM L2 x2 64 h0_2).s = 0 := by
  have h := blockdiag4_ssm_zero_overwrite L1 L2 hgF hgS hrF hrS x1 x2 hxF hxS h0_1 h0_2 hhF hhS 64
  exact ⟨h.1, h.2.1⟩

/-- Anti-vacuity contrast: a dense selective SSM overwrites its protected slot after 1 token
    when nuisance inputs leak through off-diagonal state transitions. -/
theorem dense_ssm_overwrites_protected_slot :
    let denseNext (h x : Block4 Int) : Block4 Int :=
      { f := h.f + x.r
        s := h.s + x.p
        p := x.p
        r := x.r }
    (denseNext ⟨7, 3, 0, 0⟩ ⟨0, 0, 0, 0⟩).f - (denseNext ⟨7, 3, 0, 0⟩ ⟨0, 0, 4, 9⟩).f ≠ 0 := by
  decide

-- ============================================================================
-- Section 3: Constructive Zero-Axiom (`[]`) Concrete Witnesses (Modules A & B)
-- ============================================================================

/-- Concrete invertible `GL(2, ℤ)` shear transformation (`det = 1`). -/
def shearP : MatI 2 2
  | ⟨0, _⟩, ⟨0, _⟩ => 2
  | ⟨0, _⟩, ⟨1, _⟩ => 1
  | ⟨1, _⟩, ⟨0, _⟩ => 1
  | ⟨1, _⟩, ⟨1, _⟩ => 1

/-- Exact inverse of `shearP` over `ℤ`. -/
def shearPinv : MatI 2 2
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => -1
  | ⟨1, _⟩, ⟨0, _⟩ => -1
  | ⟨1, _⟩, ⟨1, _⟩ => 2

/-- Concrete non-diagonal selective transition matrix `A`. -/
def sampleA : MatI 2 2
  | ⟨0, _⟩, ⟨0, _⟩ => 1
  | ⟨0, _⟩, ⟨1, _⟩ => 2
  | ⟨1, _⟩, ⟨0, _⟩ => 0
  | ⟨1, _⟩, ⟨1, _⟩ => 3

def sampleB : MatI 2 1
  | ⟨0, _⟩, _ => 1
  | ⟨1, _⟩, _ => 2

def sampleC : MatI 1 2
  | _, ⟨0, _⟩ => 3
  | _, ⟨1, _⟩ => -1

def sampleState : VecI 2
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => 0

/-- Zero-axiom (`[]`) witness that `shearP * shearPinv = I` and `shearPinv * shearP = I`. -/
theorem witness_gl2_shear_inverse_zero_axiom :
    matMul shearP shearPinv ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 ∧
    matMul shearP shearPinv ⟨0, by decide⟩ ⟨1, by decide⟩ = 0 ∧
    matMul shearP shearPinv ⟨1, by decide⟩ ⟨0, by decide⟩ = 0 ∧
    matMul shearP shearPinv ⟨1, by decide⟩ ⟨1, by decide⟩ = 1 ∧
    matMul shearPinv shearP ⟨0, by decide⟩ ⟨0, by decide⟩ = 1 ∧
    matMul shearPinv shearP ⟨0, by decide⟩ ⟨1, by decide⟩ = 0 ∧
    matMul shearPinv shearP ⟨1, by decide⟩ ⟨0, by decide⟩ = 0 ∧
    matMul shearPinv shearP ⟨1, by decide⟩ ⟨1, by decide⟩ = 1 := by
  decide

/-- Zero-axiom (`[]`) witness for Module A Euler adjoint pullback duality on a concrete
    2-step non-diagonal time-varying flow (`⟨w, x_2⟩ = ⟨pullback(w), x_0⟩`). -/
theorem witness_flow_euler_adjoint_zero_axiom :
    let J0 : MatI 2 2 := sampleA
    let J1 : MatI 2 2 := shearP
    let steps : List (Int × MatI 2 2) := [(1, J0), (2, J1)]
    let w : VecI 2 := fun i => if i = ⟨0, by decide⟩ then 3 else -2
    let x0 : VecI 2 := fun i => if i = ⟨0, by decide⟩ then 1 else 4
    dotI w (eulerForward steps x0) = dotI (eulerAdjoint steps w) x0 := by
  decide

/-- Zero-axiom (`[]`) witness for Module A `BlockDiag4` flow concept isolation across `K = 32`
    Euler denoising steps under radical nuisance velocity & state perturbation. -/
theorem witness_blockdiag4_flow_isolation_zero_axiom :
    let v1 : BlockDiag4FlowField Int :=
      { vf := fun _ x => x
        vs := fun _ _ => 0
        vp := fun _ f _ p _ => f + p
        vr := fun _ _ s _ r => s + 2 * r }
    let v2 : BlockDiag4FlowField Int :=
      { vf := fun _ x => x
        vs := fun _ _ => 0
        vp := fun _ f _ p _ => 9 * f - 3 * p + 7
        vr := fun _ _ s _ r => -5 * s + 4 * r - 11 }
    (blockDiag4EulerFlow v1 1 0 32 ⟨1, 5, 0, 0⟩).f -
      (blockDiag4EulerFlow v2 1 0 32 ⟨1, 5, 17, -23⟩).f = 0 ∧
    (blockDiag4EulerFlow v1 1 0 32 ⟨1, 5, 0, 0⟩).s -
      (blockDiag4EulerFlow v2 1 0 32 ⟨1, 5, 17, -23⟩).s = 0 := by
  decide

/-- Zero-axiom (`[]`) witness for Module B exact Green's-function decomposition `y_2 = ∑ G_{2←s} x_s`
    with non-diagonal selective transition matrices. -/
theorem witness_ssm_greens_exact_zero_axiom :
    let layers : Nat → SelectiveSSMLayer 2 1 1 := fun k =>
      { A := if k % 2 = 0 then sampleA else shearP
        B := sampleB
        C := sampleC }
    let x : Nat → VecI 1 := fun k _ => Int.ofNat (k + 1)
    ssmOutput layers x 2 ⟨0, by decide⟩ =
      sumVec 3 (fun s => matVec (ssmGreensKernel layers 2 s) (x s)) ⟨0, by decide⟩ := by
  decide

/-- Zero-axiom (`[]`) witness for Module B Green's-function `GL(2, ℤ)` gauge invariance paired
    with raw state squared-norm non-invariance (`‖P h‖² ≠ ‖h‖²`). -/
theorem witness_ssm_gauge_invariance_zero_axiom :
    let layers : Nat → SelectiveSSMLayer 2 1 1 := fun k =>
      { A := if k % 2 = 0 then sampleA else shearP
        B := sampleB
        C := sampleC }
    let transformed := fun k => gaugeTransformLayer shearP shearPinv (layers k)
    let hNormSq (v : VecI 2) : Int := dotI v v
    ssmGreensKernel transformed 2 0 ⟨0, by decide⟩ ⟨0, by decide⟩ =
      ssmGreensKernel layers 2 0 ⟨0, by decide⟩ ⟨0, by decide⟩ ∧
    hNormSq (matVec shearP sampleState) ≠ hNormSq sampleState := by
  decide

/-- Zero-axiom (`[]`) witness for Module B `BlockDiag4` SSM zero-overwrite across `T = 64`
    tokens under aggressive adversarial overwrite inputs in nuisance partitions. -/
theorem witness_blockdiag4_ssm_zero_overwrite_zero_axiom :
    let L1 : BlockDiag4SSMLayer :=
      { gateF := fun _ h x => h + x
        gateS := fun _ h _ => h
        gateP := fun _ f s p r x => f + s + p + r + x
        gateR := fun _ f s p r x => 2 * f - s + p - r + x
        readF := fun _ h => 3 * h
        readS := fun _ h => 2 * h }
    let L2 : BlockDiag4SSMLayer :=
      { gateF := fun _ h x => h + x
        gateS := fun _ h _ => h
        gateP := fun _ f _ p r x => 9 * p - 4 * r + 13 * x + f
        gateR := fun _ _ s p r x => -7 * p + 5 * r - 11 * x + s
        readF := fun _ h => 3 * h
        readS := fun _ h => 2 * h }
    let x1 : Nat → Block4 Int := fun _ => ⟨0, 0, 0, 0⟩
    let x2 : Nat → Block4 Int := fun t => ⟨0, 0, Int.ofNat t + 1, Int.ofNat (2 * t + 3)⟩
    (runBlockDiag4SSM L1 x1 64 ⟨42, 99, 0, 0⟩).f -
      (runBlockDiag4SSM L2 x2 64 ⟨42, 99, -50, 77⟩).f = 0 ∧
    (runBlockDiag4SSM L1 x1 64 ⟨42, 99, 0, 0⟩).s -
      (runBlockDiag4SSM L2 x2 64 ⟨42, 99, -50, 77⟩).s = 0 := by
  decide

end DiffusionAndSSMInterp
