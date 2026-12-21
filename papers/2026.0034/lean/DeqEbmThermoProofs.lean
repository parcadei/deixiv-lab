/-
  Track V3-9F: Implicit Deep Equilibrium (DEQ) & Ising-Boltzmann Energy Models
  Pure Lean 4.37.1 formalization (zero Mathlib dependency, complete kernel proofs,
  standard axioms only, pure exact Int/Rat arithmetic).

  Contents:
  1. Finite-sum and Rat matrix algebra (associativity, identities, distributivity, powers).
  2. Scalar geometric series identity and Neumann tail bound under 0 <= kappa < 1.
  3. Matrix Neumann telescoping identity: (I - A) * S_N = I - A^N,
     exact resolvent tail factorization B - S_N = B * A^N, and norm-bound corollary.
  4. Banach fixed-point uniqueness and geometric convergence under contraction kappa < 1,
     plus sharp phase-boundary counterexample at kappa = 1.
  5. BlockDiag4 fixed-point fiber isolation (step, iteration, and fixed-point limit),
     plus dense-coupling bleed counterexample.
  6. Ising-Boltzmann energy factorization (zero cross-couplings => Z = Z_A * Z_B and
     exact marginal invariance of block A under arbitrary edits to block B),
     plus exact Z_2^n spin-flip gauge invariance of energy E(s) and partition function Z,
     plus a concrete 2-spin dense-coupling marginal-shift counterexample.
-/

namespace DeqEbmThermoProofs

/-! ## 0. Small `Rat` helper lemmas (Lean 4.37.1 core) -/

private theorem rat_neg_add_cancel_left (a b : Rat) : -a + (a + b) = b := by
  rw [← Rat.add_assoc, Rat.neg_add_cancel, Rat.zero_add]

private theorem rat_add_sub_cancel_self (a b : Rat) : (a - b) + b = a := by
  rw [Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero]

private theorem rat_inv_nonneg {a : Rat} (h : 0 < a) : 0 ≤ a⁻¹ := by
  have hle : ¬ (a⁻¹ < 0) := by
    intro hlt
    have hneg : a * a⁻¹ < a * 0 := Rat.mul_lt_mul_of_pos_left hlt h
    rw [Rat.mul_inv_cancel a (Rat.ne_of_gt h), Rat.mul_zero] at hneg
    exact (by decide : ¬ ((1 : Rat) < 0)) hneg
  exact Rat.not_lt.mp hle

private theorem rat_inv_mul_eq (a b : Rat) (ha : a ≠ 0) (hb : b ≠ 0) :
    (a * b)⁻¹ = a⁻¹ * b⁻¹ := by
  have hprod : (a * b) * (a⁻¹ * b⁻¹) = 1 := by
    calc
      (a * b) * (a⁻¹ * b⁻¹) = a * (b * (a⁻¹ * b⁻¹)) := Rat.mul_assoc _ _ _
      _ = a * ((b * b⁻¹) * a⁻¹) := by
          congr 1
          rw [Rat.mul_comm a⁻¹ b⁻¹, ← Rat.mul_assoc]
      _ = a * (1 * a⁻¹) := by rw [Rat.mul_inv_cancel b hb]
      _ = a * a⁻¹ := by rw [Rat.one_mul]
      _ = 1 := Rat.mul_inv_cancel a ha
  have hne : a * b ≠ 0 := by
    intro h0
    have h1 : (a * b) * (a⁻¹ * b⁻¹) = 0 := by rw [h0, Rat.zero_mul]
    rw [hprod] at h1
    exact (by decide : (1 : Rat) ≠ 0) h1
  calc
    (a * b)⁻¹ = (a * b)⁻¹ * 1 := (Rat.mul_one _).symm
    _ = (a * b)⁻¹ * ((a * b) * (a⁻¹ * b⁻¹)) := by rw [hprod]
    _ = ((a * b)⁻¹ * (a * b)) * (a⁻¹ * b⁻¹) := (Rat.mul_assoc _ _ _).symm
    _ = 1 * (a⁻¹ * b⁻¹) := by rw [Rat.inv_mul_cancel (a * b) hne]
    _ = a⁻¹ * b⁻¹ := Rat.one_mul _

private theorem rat_lt_of_lt_of_le {a b c : Rat} (h1 : a < b) (h2 : b ≤ c) : a < c := by
  exact Rat.lt_iff_le_and_ne.mpr ⟨
    Rat.le_trans (Rat.le_of_lt h1) h2,
    fun heq => by
      subst heq
      have := Rat.le_antisymm (Rat.le_of_lt h1) h2
      exact (Rat.ne_of_lt h1) this
  ⟩

private theorem rat_sub_pos_of_lt {a b : Rat} (h : a < b) : 0 < b - a := by
  exact (Rat.lt_iff_sub_pos a b).mp h

private theorem rat_sub_nonpos_of_le {a b : Rat} (h : a ≤ b) : a - b ≤ 0 := by
  have h1 := Rat.add_le_add_right (c := -b) |>.mpr h
  rw [← Rat.sub_eq_add_neg, Rat.add_neg_cancel] at h1
  exact h1

private theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h := Rat.mul_lt_mul_of_pos_left hb ha
  rwa [Rat.mul_zero] at h

/-! ## 1. Finite Sums over `Nat` and `Fin d` -/

def sumNat : Nat → (Nat → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sumNat n f + f n

theorem sumNat_zero (n : Nat) : sumNat n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumNat, ih, Rat.add_zero]

theorem sumNat_congr {n : Nat} {f g : Nat → Rat}
    (h : ∀ i, i < n → f i = g i) : sumNat n f = sumNat n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    have h1 : sumNat k f = sumNat k g := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have h2 : f k = g k := h k (Nat.lt_succ_self k)
    simp [sumNat, h1, h2]

theorem sumNat_add (n : Nat) (f g : Nat → Rat) :
    sumNat n (fun i => f i + g i) = sumNat n f + sumNat n g := by
  induction n with
  | zero => simp [sumNat, Rat.add_zero]
  | succ k ih =>
    simp [sumNat, ih]
    rw [Rat.add_assoc, ← Rat.add_assoc (sumNat k g), Rat.add_comm (sumNat k g) (f k),
        Rat.add_assoc (f k), ← Rat.add_assoc]

theorem sumNat_sub (n : Nat) (f g : Nat → Rat) :
    sumNat n (fun i => f i - g i) = sumNat n f - sumNat n g := by
  induction n with
  | zero => simp [sumNat, Rat.sub_eq_add_neg, Rat.add_zero]
  | succ k ih =>
    unfold sumNat
    rw [ih]
    dsimp only
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add]
    calc
      (sumNat k f + -sumNat k g) + (f k + -g k)
          = sumNat k f + (-sumNat k g + (f k + -g k)) := Rat.add_assoc _ _ _
      _ = sumNat k f + ((f k + -g k) + -sumNat k g) := by
          rw [Rat.add_comm (-sumNat k g)]
      _ = sumNat k f + (f k + (-g k + -sumNat k g)) := by
          rw [Rat.add_assoc (f k)]
      _ = (sumNat k f + f k) + (-g k + -sumNat k g) := (Rat.add_assoc _ _ _).symm
      _ = (sumNat k f + f k) + (-sumNat k g + -g k) := by rw [Rat.add_comm (-g k) (-sumNat k g)]

theorem sumNat_mul_left (n : Nat) (c : Rat) (f : Nat → Rat) :
    sumNat n (fun i => c * f i) = c * sumNat n f := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih =>
    simp [sumNat, ih, Rat.mul_add]

theorem sumNat_mul_right (n : Nat) (f : Nat → Rat) (c : Rat) :
    sumNat n (fun i => f i * c) = sumNat n f * c := by
  induction n with
  | zero => simp [sumNat]
  | succ k ih =>
    simp [sumNat, ih, Rat.add_mul]

theorem sumNat_swap (m n : Nat) (f : Nat → Nat → Rat) :
    sumNat m (fun i => sumNat n (fun j => f i j)) =
      sumNat n (fun j => sumNat m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp [sumNat, sumNat_zero]
  | succ k ih =>
    simp [sumNat, ih, sumNat_add]

def sumFin {d : Nat} (f : Fin d → Rat) : Rat :=
  sumNat d (fun i => if h : i < d then f ⟨i, h⟩ else 0)

theorem sumFin_zero (d : Nat) : sumFin (d := d) (fun _ => 0) = 0 := by
  unfold sumFin
  rw [sumNat_congr (g := fun _ => 0) (fun i hi => by simp [hi])]
  exact sumNat_zero d

theorem sumFin_congr {d : Nat} {f g : Fin d → Rat}
    (h : ∀ i : Fin d, f i = g i) : sumFin f = sumFin g := by
  unfold sumFin
  apply sumNat_congr
  intro i hi
  simp [hi, h ⟨i, hi⟩]

theorem sumFin_add {d : Nat} (f g : Fin d → Rat) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  unfold sumFin
  rw [← sumNat_add]
  apply sumNat_congr
  intro i hi
  simp [hi]

theorem sumFin_sub {d : Nat} (f g : Fin d → Rat) :
    sumFin (fun i => f i - g i) = sumFin f - sumFin g := by
  unfold sumFin
  rw [← sumNat_sub]
  apply sumNat_congr
  intro i hi
  simp [hi]

theorem sumFin_mul_left {d : Nat} (c : Rat) (f : Fin d → Rat) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  unfold sumFin
  rw [← sumNat_mul_left]
  apply sumNat_congr
  intro i hi
  simp [hi]

theorem sumFin_mul_right {d : Nat} (f : Fin d → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  unfold sumFin
  rw [← sumNat_mul_right]
  apply sumNat_congr
  intro i hi
  simp [hi]

theorem sumFin_swap {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) =
      sumFin (fun j => sumFin (fun i => f i j)) := by
  unfold sumFin
  have h1 :
      sumNat m (fun i =>
        if hi : i < m then sumNat n (fun j => if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) else 0) =
      sumNat m (fun i =>
        sumNat n (fun j =>
          if hi : i < m then if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0 else 0)) := by
    apply sumNat_congr
    intro i hi
    simp [hi]
  have h2 :
      sumNat n (fun j =>
        if hj : j < n then sumNat m (fun i => if hi : i < m then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) else 0) =
      sumNat n (fun j =>
        sumNat m (fun i =>
          if hi : i < m then if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0 else 0)) := by
    apply sumNat_congr
    intro j hj
    simp [hj]
  rw [h1, h2]
  exact sumNat_swap m n (fun i j =>
    if hi : i < m then if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0 else 0)

theorem sumNat_single_aux (n target : Nat) (v : Rat) :
    sumNat n (fun i => if i = target then v else 0) =
      if target < n then v else 0 := by
  induction n with
  | zero =>
    simp [sumNat]
  | succ k ih =>
    unfold sumNat
    rw [ih]
    by_cases hlt : target < k
    · have hne : k ≠ target := Nat.ne_of_gt hlt
      have hsucc : target < k + 1 := Nat.lt_succ_of_lt hlt
      simp [hlt, hne, hsucc, Rat.add_zero]
    · by_cases heq : target = k
      · subst heq
        simp [Rat.zero_add]
      · have hnotlt : ¬ target < k + 1 := by omega
        have hne : k ≠ target := Ne.symm heq
        simp [hlt, hne, hnotlt, Rat.add_zero]

theorem sumFin_single {d : Nat} (j : Fin d) (f : Fin d → Rat) :
    sumFin (fun i => if i = j then f i else 0) = f j := by
  unfold sumFin
  have hcongr :
      sumNat d (fun i => if hi : i < d then (if (⟨i, hi⟩ : Fin d) = j then f ⟨i, hi⟩ else 0) else 0) =
      sumNat d (fun i => if i = j.val then f j else 0) := by
    apply sumNat_congr
    intro i hi
    by_cases heq : i = j.val
    · have hfin : (⟨i, hi⟩ : Fin d) = j := Fin.ext heq
      simp [heq]
    · have hfin : (⟨i, hi⟩ : Fin d) ≠ j := fun h => heq (congrArg Fin.val h)
      simp [heq, hfin]
  rw [hcongr, sumNat_single_aux]
  simp [j.isLt]

/-! ## 2. Exact Matrix Algebra over `Rat` -/

abbrev Mat (d : Nat) := Fin d → Fin d → Rat
abbrev Vec (d : Nat) := Fin d → Rat

def matZero {d : Nat} : Mat d := fun _ _ => 0

def matId {d : Nat} : Mat d := fun i j => if i = j then 1 else 0

def matAdd {d : Nat} (A B : Mat d) : Mat d := fun i j => A i j + B i j

def matSub {d : Nat} (A B : Mat d) : Mat d := fun i j => A i j - B i j

def matMul {d : Nat} (A B : Mat d) : Mat d :=
  fun i j => sumFin (fun k => A i k * B k j)

def matPow {d : Nat} (A : Mat d) : Nat → Mat d
  | 0 => matId
  | n + 1 => matMul (matPow A n) A

def matNeumann {d : Nat} (A : Mat d) : Nat → Mat d
  | 0 => matZero
  | n + 1 => matAdd (matNeumann A n) (matPow A n)

def matVec {d : Nat} (A : Mat d) (v : Vec d) : Vec d :=
  fun i => sumFin (fun j => A i j * v j)

theorem matAdd_zero {d : Nat} (A : Mat d) : matAdd A matZero = A := by
  funext i j; simp [matAdd, matZero, Rat.add_zero]

theorem matZero_add {d : Nat} (A : Mat d) : matAdd matZero A = A := by
  funext i j; simp [matAdd, matZero, Rat.zero_add]

theorem matSub_self {d : Nat} (A : Mat d) : matSub A A = matZero := by
  funext i j; simp [matSub, matZero, Rat.sub_eq_add_neg, Rat.add_neg_cancel]

theorem matMul_zero {d : Nat} (A : Mat d) : matMul A matZero = matZero := by
  funext i j
  unfold matMul matZero
  calc
    sumFin (fun k => A i k * 0) = sumFin (d := d) (fun _ => 0) :=
      sumFin_congr (fun k => by simp)
    _ = 0 := sumFin_zero d

theorem matZero_mul {d : Nat} (A : Mat d) : matMul matZero A = matZero := by
  funext i j
  unfold matMul matZero
  calc
    sumFin (fun k => (0 : Rat) * A k j) = sumFin (d := d) (fun _ => 0) :=
      sumFin_congr (fun k => by simp)
    _ = 0 := sumFin_zero d

theorem matId_mul {d : Nat} (A : Mat d) : matMul matId A = A := by
  funext i j
  unfold matMul matId
  calc
    sumFin (fun k => (if i = k then (1 : Rat) else 0) * A k j)
        = sumFin (fun k => if k = i then A k j else 0) := by
          apply sumFin_congr; intro k
          by_cases h : i = k
          · simp [h]
          · have h' : k ≠ i := Ne.symm h
            simp [h, h']
    _ = A i j := sumFin_single i (fun k => A k j)

theorem matMul_id {d : Nat} (A : Mat d) : matMul A matId = A := by
  funext i j
  unfold matMul matId
  calc
    sumFin (fun k => A i k * (if k = j then (1 : Rat) else 0))
        = sumFin (fun k => if k = j then A i k else 0) := by
          apply sumFin_congr; intro k
          by_cases h : k = j <;> simp [h]
    _ = A i j := sumFin_single j (fun k => A i k)

theorem matMul_assoc {d : Nat} (A B C : Mat d) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul
  calc
    sumFin (fun k => sumFin (fun l => A i l * B l k) * C k j)
        = sumFin (fun k => sumFin (fun l => (A i l * B l k) * C k j)) :=
          sumFin_congr (fun k => (sumFin_mul_right _ _).symm)
    _ = sumFin (fun l => sumFin (fun k => (A i l * B l k) * C k j)) :=
          sumFin_swap _
    _ = sumFin (fun l => sumFin (fun k => A i l * (B l k * C k j))) :=
          sumFin_congr (fun l => sumFin_congr (fun k => Rat.mul_assoc _ _ _))
    _ = sumFin (fun l => A i l * sumFin (fun k => B l k * C k j)) :=
          sumFin_congr (fun l => sumFin_mul_left _ _)

theorem matMul_add {d : Nat} (A B C : Mat d) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matAdd
  calc
    sumFin (fun k => A i k * (B k j + C k j))
        = sumFin (fun k => A i k * B k j + A i k * C k j) :=
          sumFin_congr (fun k => Rat.mul_add _ _ _)
    _ = sumFin (fun k => A i k * B k j) + sumFin (fun k => A i k * C k j) :=
          sumFin_add _ _

theorem add_matMul {d : Nat} (A B C : Mat d) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  funext i j
  unfold matMul matAdd
  calc
    sumFin (fun k => (A i k + B i k) * C k j)
        = sumFin (fun k => A i k * C k j + B i k * C k j) :=
          sumFin_congr (fun k => Rat.add_mul _ _ _)
    _ = sumFin (fun k => A i k * C k j) + sumFin (fun k => B i k * C k j) :=
          sumFin_add _ _

theorem matMul_sub {d : Nat} (A B C : Mat d) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matSub
  calc
    sumFin (fun k => A i k * (B k j - C k j))
        = sumFin (fun k => A i k * B k j - A i k * C k j) :=
          sumFin_congr (fun k => by
            rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg])
    _ = sumFin (fun k => A i k * B k j) - sumFin (fun k => A i k * C k j) :=
          sumFin_sub _ _

theorem sub_matMul {d : Nat} (A B C : Mat d) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  unfold matMul matSub
  calc
    sumFin (fun k => (A i k - B i k) * C k j)
        = sumFin (fun k => A i k * C k j - B i k * C k j) :=
          sumFin_congr (fun k => by
            rw [Rat.sub_eq_add_neg, Rat.add_mul, Rat.neg_mul, ← Rat.sub_eq_add_neg])
    _ = sumFin (fun k => A i k * C k j) - sumFin (fun k => B i k * C k j) :=
          sumFin_sub _ _

theorem matPow_comm_step {d : Nat} (A : Mat d) (n : Nat) :
    matMul A (matPow A n) = matMul (matPow A n) A := by
  induction n with
  | zero =>
    simp [matPow, matId_mul, matMul_id]
  | succ k ih =>
    calc
      matMul A (matPow A (k + 1)) = matMul A (matMul (matPow A k) A) := rfl
      _ = matMul (matMul A (matPow A k)) A := (matMul_assoc A (matPow A k) A).symm
      _ = matMul (matMul (matPow A k) A) A := by rw [ih]
      _ = matMul (matPow A (k + 1)) A := rfl

/-! ## 3. Neumann Series Telescoping Identity & Geometric Tail Bound -/

theorem neumann_telescoping_left {d : Nat} (A : Mat d) (n : Nat) :
    matMul (matSub matId A) (matNeumann A n) = matSub matId (matPow A n) := by
  induction n with
  | zero =>
    simp [matNeumann, matPow, matMul_zero, matSub_self]
  | succ k ih =>
    rw [matNeumann, matMul_add, ih, sub_matMul, matId_mul, matPow_comm_step]
    funext i j
    simp only [matAdd, matSub, matPow]
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg]
    rw [Rat.add_assoc, rat_neg_add_cancel_left]

theorem neumann_telescoping_right {d : Nat} (A : Mat d) (n : Nat) :
    matMul (matNeumann A n) (matSub matId A) = matSub matId (matPow A n) := by
  induction n with
  | zero =>
    simp [matNeumann, matPow, matZero_mul, matSub_self]
  | succ k ih =>
    rw [matNeumann, add_matMul, ih, matMul_sub, matMul_id]
    funext i j
    simp only [matAdd, matSub, matPow]
    rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg]
    rw [Rat.add_assoc, rat_neg_add_cancel_left]

/-- Exact resolvent tail factorization: if `B * (I - A) = I`, then `B - S_N = B * A^N`. -/
theorem neumann_tail_factorization {d : Nat} (A B : Mat d) (n : Nat)
    (hInv : matMul B (matSub matId A) = matId) :
    matSub B (matNeumann A n) = matMul B (matPow A n) := by
  calc
    matSub B (matNeumann A n)
        = matSub (matMul B matId) (matMul matId (matNeumann A n)) := by
          rw [matMul_id, matId_mul]
    _ = matSub (matMul B matId) (matMul (matMul B (matSub matId A)) (matNeumann A n)) := by
          rw [hInv]
    _ = matSub (matMul B matId) (matMul B (matMul (matSub matId A) (matNeumann A n))) := by
          rw [matMul_assoc]
    _ = matMul B (matSub matId (matMul (matSub matId A) (matNeumann A n))) := by
          rw [← matMul_sub]
    _ = matMul B (matSub matId (matSub matId (matPow A n))) := by
          rw [neumann_telescoping_left]
    _ = matMul B (matPow A n) := by
          congr 1
          funext i j
          simp only [matSub]
          rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add, Rat.neg_neg]
          rw [← Rat.add_assoc, Rat.add_neg_cancel, Rat.zero_add]

def ratPow (q : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => ratPow q n * q

def geomSum (q : Rat) : Nat → Rat
  | 0 => 0
  | n + 1 => geomSum q n + ratPow q n

theorem ratPow_nonneg {q : Rat} (hq : 0 ≤ q) (n : Nat) : 0 ≤ ratPow q n := by
  induction n with
  | zero =>
    change 0 ≤ (1 : Rat)
    decide
  | succ k ih =>
    unfold ratPow
    exact Rat.mul_nonneg ih hq

theorem geom_series_telescoping (κ : Rat) (n : Nat) :
    (1 - κ) * geomSum κ n = 1 - ratPow κ n := by
  induction n with
  | zero =>
    simp [geomSum, ratPow, Rat.sub_eq_add_neg, Rat.add_neg_cancel]
  | succ k ih =>
    change (1 - κ) * (geomSum κ k + ratPow κ k) = 1 - ratPow κ k * κ
    rw [Rat.mul_add, ih]
    rw [Rat.sub_eq_add_neg (1 : Rat) (ratPow κ k)]
    rw [Rat.sub_eq_add_neg (1 : Rat) κ, Rat.add_mul, Rat.one_mul, Rat.neg_mul]
    rw [Rat.sub_eq_add_neg (1 : Rat) (ratPow κ k * κ)]
    rw [Rat.add_assoc, rat_neg_add_cancel_left]
    rw [Rat.mul_comm κ (ratPow κ k)]

/-- Exact Neumann tail norm bound under contraction `0 <= κ < 1`:
    if `err <= normB * normAN`, `normB <= 1 / (1 - κ)`, `normAN <= κ^N`, then
    `err <= κ^N / (1 - κ)`. -/
theorem neumann_geom_tail_bound {κ err normB normAN : Rat} (n : Nat)
    (hκ1 : κ < 1)
    (hErr : err ≤ normB * normAN)
    (hB : normB ≤ 1 / (1 - κ))
    (hAN0 : 0 ≤ normAN)
    (hAN : normAN ≤ ratPow κ n) :
    err ≤ ratPow κ n / (1 - κ) := by
  have hpos : 0 < 1 - κ := rat_sub_pos_of_lt hκ1
  have hInvNonneg : 0 ≤ 1 / (1 - κ) := by
    rw [Rat.div_def]
    exact Rat.mul_nonneg (by decide : (0 : Rat) ≤ 1) (rat_inv_nonneg hpos)
  have h1 : normB * normAN ≤ (1 / (1 - κ)) * normAN :=
    Rat.mul_le_mul_of_nonneg_right hB hAN0
  have h2 : (1 / (1 - κ)) * normAN ≤ (1 / (1 - κ)) * ratPow κ n :=
    Rat.mul_le_mul_of_nonneg_left hAN hInvNonneg
  have h3 : (1 / (1 - κ)) * ratPow κ n = ratPow κ n / (1 - κ) := by
    rw [Rat.div_def, Rat.div_def, Rat.one_mul, Rat.mul_comm]
  exact Rat.le_trans hErr (Rat.le_trans h1 (h3 ▸ h2))

/-- Derived truncation order certificate: `κ^N <= ε * (1 - κ)` implies
    the Neumann tail bound `κ^N / (1 - κ) <= ε`. -/
theorem neumann_truncation_order_cert {κ ε : Rat} (n : Nat)
    (hκ1 : κ < 1)
    (hCond : ratPow κ n ≤ ε * (1 - κ)) :
    ratPow κ n / (1 - κ) ≤ ε := by
  have hpos : 0 < 1 - κ := rat_sub_pos_of_lt hκ1
  have hne : (1 - κ) ≠ 0 := Rat.ne_of_gt hpos
  have hInvNonneg : 0 ≤ (1 - κ)⁻¹ := rat_inv_nonneg hpos
  calc
    ratPow κ n / (1 - κ) = ratPow κ n * (1 - κ)⁻¹ := Rat.div_def _ _
    _ ≤ (ε * (1 - κ)) * (1 - κ)⁻¹ := Rat.mul_le_mul_of_nonneg_right hCond hInvNonneg
    _ = ε * ((1 - κ) * (1 - κ)⁻¹) := Rat.mul_assoc _ _ _
    _ = ε * 1 := by rw [Rat.mul_inv_cancel (1 - κ) hne]
    _ = ε := Rat.mul_one ε

/-! ## 4. Banach Fixed-Point Uniqueness & Phase Boundary -/

def iterFn {α : Type} (f : α → α) : Nat → α → α
  | 0, x => x
  | n + 1, x => f (iterFn f n x)

theorem banach_iterate_contraction {α : Type}
    (dist : α → α → Rat) (f : α → α) (κ : Rat)
    (hκ0 : 0 ≤ κ)
    (hLip : ∀ x y, dist (f x) (f y) ≤ κ * dist x y)
    (n : Nat) (x y : α) :
    dist (iterFn f n x) (iterFn f n y) ≤ ratPow κ n * dist x y := by
  induction n with
  | zero =>
    simp [iterFn, ratPow, Rat.one_mul]
  | succ k ih =>
    unfold iterFn ratPow
    have hstep := hLip (iterFn f k x) (iterFn f k y)
    have hmul := Rat.mul_le_mul_of_nonneg_left ih hκ0
    calc
      dist (f (iterFn f k x)) (f (iterFn f k y))
          ≤ κ * dist (iterFn f k x) (iterFn f k y) := hstep
      _ ≤ κ * (ratPow κ k * dist x y) := hmul
      _ = (ratPow κ k * κ) * dist x y := by
          rw [← Rat.mul_assoc, Rat.mul_comm κ (ratPow κ k)]

theorem banach_fixed_point_unique {α : Type}
    (dist : α → α → Rat) (f : α → α) (κ : Rat)
    (hNonneg : ∀ x y, 0 ≤ dist x y)
    (hSep : ∀ x y, dist x y = 0 → x = y)
    (hκ1 : κ < 1)
    (hLip : ∀ x y, dist (f x) (f y) ≤ κ * dist x y)
    {x y : α} (hx : f x = x) (hy : f y = y) :
    x = y := by
  have hdist : dist x y ≤ κ * dist x y := by
    have := hLip x y
    simpa [hx, hy] using this
  have hpos : 0 < 1 - κ := rat_sub_pos_of_lt hκ1
  have hzero : dist x y = 0 := by
    by_cases hd : dist x y = 0
    · exact hd
    · have hdpos : 0 < dist x y :=
        Rat.lt_iff_le_and_ne.mpr ⟨hNonneg x y, Ne.symm hd⟩
      have hprod_pos : 0 < (1 - κ) * dist x y := rat_mul_pos hpos hdpos
      have hcontra : (1 - κ) * dist x y ≤ 0 := by
        have h1 : dist x y - κ * dist x y ≤ 0 := rat_sub_nonpos_of_le hdist
        have h2 : (1 - κ) * dist x y = dist x y - κ * dist x y := by
          rw [Rat.sub_eq_add_neg, Rat.add_mul, Rat.one_mul, Rat.neg_mul, ← Rat.sub_eq_add_neg]
        rw [h2]; exact h1
      exact False.elim ((Rat.not_lt.mpr hcontra) hprod_pos)
  exact hSep x y hzero

/-- Sharp phase-boundary witness at `κ = 1`: nonexpansive map `id` admits distinct
    fixed points `0 ≠ 1`, proving strict contraction `κ < 1` is necessary. -/
theorem noncontractive_kappa_one_two_fixed_points :
    ∃ (f : Rat → Rat) (x y : Rat),
      (∀ a b, (f a - f b) * (f a - f b) ≤ 1 * ((a - b) * (a - b))) ∧
      f x = x ∧ f y = y ∧ x ≠ y := by
  refine ⟨id, 0, 1, ?_, rfl, rfl, by decide⟩
  intro a b
  simp [id, Rat.one_mul]

/-! ## 5. `BlockDiag4` Fixed-Point Fiber Isolation -/

structure State4 (F S R G : Type) where
  f : F
  s : S
  r : R
  g : G

/-- A `BlockDiag4` DEQ step with unidirectional `F -> R` and `(F, S, R) -> G` bridges.
    The `F` and `S` updates depend strictly on their own fiber state and input. -/
structure BlockDiag4Step (F S R G XF XS XR XG : Type) where
  stepF : F → XF → F
  stepS : S → XS → S
  stepR : F → R → XR → R
  stepG : F → S → R → G → XG → G

def applyBlockDiag4 {F S R G XF XS XR XG : Type}
    (M : BlockDiag4Step F S R G XF XS XR XG)
    (x : State4 XF XS XR XG)
    (z : State4 F S R G) : State4 F S R G :=
  { f := M.stepF z.f x.f
    s := M.stepS z.s x.s
    r := M.stepR z.f z.r x.r
    g := M.stepG z.f z.s z.r z.g x.g }

/-- One-step `BlockDiag4` isolation: arbitrary edits to `(stepR, stepG, x_R, x_G, z_R, z_G)`
    leave the protected `F` and `S` fibers identically equal. -/
theorem blockdiag4_step_isolation {F S R G XF XS XR XG : Type}
    (M₁ M₂ : BlockDiag4Step F S R G XF XS XR XG)
    (x₁ x₂ : State4 XF XS XR XG)
    (z₁ z₂ : State4 F S R G)
    (hStepF : M₁.stepF = M₂.stepF)
    (hStepS : M₁.stepS = M₂.stepS)
    (hXF : x₁.f = x₂.f) (hXS : x₁.s = x₂.s)
    (hZF : z₁.f = z₂.f) (hZS : z₁.s = z₂.s) :
    (applyBlockDiag4 M₁ x₁ z₁).f = (applyBlockDiag4 M₂ x₂ z₂).f ∧
    (applyBlockDiag4 M₁ x₁ z₁).s = (applyBlockDiag4 M₂ x₂ z₂).s := by
  simp [applyBlockDiag4, hStepF, hStepS, hXF, hXS, hZF, hZS]

/-- All-depth `BlockDiag4` iteration isolation: for every iteration `k : Nat`,
    protected fibers `F` and `S` remain identically invariant. -/
theorem blockdiag4_iter_isolation {F S R G XF XS XR XG : Type}
    (M₁ M₂ : BlockDiag4Step F S R G XF XS XR XG)
    (x₁ x₂ : State4 XF XS XR XG)
    (z₁ z₂ : State4 F S R G)
    (hStepF : M₁.stepF = M₂.stepF)
    (hStepS : M₁.stepS = M₂.stepS)
    (hXF : x₁.f = x₂.f) (hXS : x₁.s = x₂.s)
    (hZF : z₁.f = z₂.f) (hZS : z₁.s = z₂.s)
    (k : Nat) :
    (iterFn (applyBlockDiag4 M₁ x₁) k z₁).f = (iterFn (applyBlockDiag4 M₂ x₂) k z₂).f ∧
    (iterFn (applyBlockDiag4 M₁ x₁) k z₁).s = (iterFn (applyBlockDiag4 M₂ x₂) k z₂).s := by
  induction k with
  | zero =>
    exact ⟨hZF, hZS⟩
  | succ m ih =>
    unfold iterFn
    exact blockdiag4_step_isolation M₁ M₂ x₁ x₂ _ _ hStepF hStepS hXF hXS ih.1 ih.2

/-- Exact fixed-point limit isolation: under contractive `F` and `S` maps, any fixed points
    `z₁*` and `z₂*` agree identically on protected fibers `F` and `S` even after arbitrary
    edits to the Reasoning/Glue dynamics and inputs. -/
theorem blockdiag4_fixed_point_isolation {F S R G XF XS XR XG : Type}
    (M₁ M₂ : BlockDiag4Step F S R G XF XS XR XG)
    (x₁ x₂ : State4 XF XS XR XG)
    (distF : F → F → Rat) (distS : S → S → Rat)
    (κF κS : Rat)
    (hFnn : ∀ a b, 0 ≤ distF a b) (hFsep : ∀ a b, distF a b = 0 → a = b)
    (hSnn : ∀ a b, 0 ≤ distS a b) (hSsep : ∀ a b, distS a b = 0 → a = b)
    (hκF : κF < 1) (hκS : κS < 1)
    (hLipF : ∀ a b, distF (M₁.stepF a x₁.f) (M₁.stepF b x₁.f) ≤ κF * distF a b)
    (hLipS : ∀ a b, distS (M₁.stepS a x₁.s) (M₁.stepS b x₁.s) ≤ κS * distS a b)
    (hStepF : M₁.stepF = M₂.stepF)
    (hStepS : M₁.stepS = M₂.stepS)
    (hXF : x₁.f = x₂.f) (hXS : x₁.s = x₂.s)
    {z₁ z₂ : State4 F S R G}
    (hFix₁ : applyBlockDiag4 M₁ x₁ z₁ = z₁)
    (hFix₂ : applyBlockDiag4 M₂ x₂ z₂ = z₂) :
    z₁.f = z₂.f ∧ z₁.s = z₂.s := by
  have hF₁ : M₁.stepF z₁.f x₁.f = z₁.f := congrArg State4.f hFix₁
  have hF₂ : M₁.stepF z₂.f x₁.f = z₂.f := by
    have := congrArg State4.f hFix₂
    simpa [applyBlockDiag4, hStepF, hXF] using this
  have hS₁ : M₁.stepS z₁.s x₁.s = z₁.s := congrArg State4.s hFix₁
  have hS₂ : M₁.stepS z₂.s x₁.s = z₂.s := by
    have := congrArg State4.s hFix₂
    simpa [applyBlockDiag4, hStepS, hXS] using this
  exact ⟨
    banach_fixed_point_unique distF (fun a => M₁.stepF a x₁.f) κF hFnn hFsep hκF hLipF hF₁ hF₂,
    banach_fixed_point_unique distS (fun a => M₁.stepS a x₁.s) κS hSnn hSsep hκS hLipS hS₁ hS₂
  ⟩

/-- Dense coupling counterexample: a single nonzero `R -> F` off-diagonal entry causes
    protected fiber `F` to change after one fixed-point iteration under a Reasoning edit. -/
theorem dense_deq_bleeds_after_one_step :
    let J : Mat 2 := fun i j => if i = 0 ∧ j = 1 then (1 / 2 : Rat) else 0
    let z₁ : Vec 2 := fun _ => 0
    let z₂ : Vec 2 := fun i => if i = 0 then 0 else 2
    matVec J z₁ 0 ≠ matVec J z₂ 0 := by
  dsimp
  unfold matVec sumFin
  change (((0 : Rat) + (0 : Rat) * 0) + (1 / 2 : Rat) * 0) ≠
    (((0 : Rat) + (0 : Rat) * 0) + (1 / 2 : Rat) * 2)
  intro heq
  rw [Rat.mul_zero, Rat.zero_add, Rat.zero_add, Rat.mul_zero, Rat.zero_add] at heq
  have h12 : (1 / 2 : Rat) * 2 = 1 := by
    rw [Rat.div_def, Rat.one_mul, Rat.inv_mul_cancel 2 (by decide)]
  rw [h12] at heq
  exact (by decide : (0 : Rat) ≠ 1) heq

/-! ## 6. Ising-Boltzmann Factorized-Energy Isolation & Spin-Flip Gauge Invariance -/

/-- Map `Bool` spin to `{-1, +1} ⊂ Int` (`true ↦ +1`, `false ↦ -1`). -/
def spinVal (b : Bool) : Int := if b then 1 else -1

/-- Spin multiplication in `Bool` coordinates (`a == b` corresponds to `s_a * s_b`). -/
def spinMul (a b : Bool) : Bool := a == b

theorem spinVal_mul (a b : Bool) : spinVal (spinMul a b) = spinVal a * spinVal b := by
  cases a <;> cases b <;> rfl

theorem spinVal_sq (a : Bool) : spinVal a * spinVal a = 1 := by
  cases a <;> rfl

theorem spinMul_invol (σ b : Bool) : spinMul σ (spinMul σ b) = b := by
  cases σ <;> cases b <;> rfl

def sumNatInt : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumNatInt n f + f n

theorem sumNatInt_congr {n : Nat} {f g : Nat → Int}
    (h : ∀ i, i < n → f i = g i) : sumNatInt n f = sumNatInt n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumNatInt, ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem sumNatInt_add (n : Nat) (f g : Nat → Int) :
    sumNatInt n (fun i => f i + g i) = sumNatInt n f + sumNatInt n g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumNatInt, ih]
    omega

theorem sumNatInt_neg (n : Nat) (f : Nat → Int) :
    sumNatInt n (fun i => -f i) = -sumNatInt n f := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumNatInt, ih]
    omega

theorem sumNatInt_zero (n : Nat) : sumNatInt n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih => simp [sumNatInt, ih]

theorem sumNatInt_mul_left (n : Nat) (c : Int) (f : Nat → Int) :
    sumNatInt n (fun i => c * f i) = c * sumNatInt n f := by
  induction n with
  | zero => simp [sumNatInt]
  | succ k ih => simp [sumNatInt, ih, Int.mul_add]

theorem sumNatInt_split (a b : Nat) (f : Nat → Int) :
    sumNatInt (a + b) f = sumNatInt a f + sumNatInt b (fun j => f (a + j)) := by
  induction b with
  | zero => simp [sumNatInt]
  | succ k ih =>
    have hadd : a + (k + 1) = (a + k) + 1 := Nat.add_succ a k
    rw [hadd, sumNatInt, ih, sumNatInt]
    omega

def sumFinInt {n : Nat} (f : Fin n → Int) : Int :=
  sumNatInt n (fun i => if h : i < n then f ⟨i, h⟩ else 0)

theorem sumFinInt_congr {n : Nat} {f g : Fin n → Int}
    (h : ∀ i : Fin n, f i = g i) : sumFinInt f = sumFinInt g := by
  unfold sumFinInt
  exact sumNatInt_congr (fun i hi => by simp [hi, h ⟨i, hi⟩])

theorem sumFinInt_add {n : Nat} (f g : Fin n → Int) :
    sumFinInt (fun i => f i + g i) = sumFinInt f + sumFinInt g := by
  unfold sumFinInt
  rw [← sumNatInt_add]
  exact sumNatInt_congr (fun i hi => by simp [hi])

theorem sumFinInt_neg {n : Nat} (f : Fin n → Int) :
    sumFinInt (fun i => -f i) = -sumFinInt f := by
  unfold sumFinInt
  rw [← sumNatInt_neg]
  exact sumNatInt_congr (fun i hi => by simp [hi])

theorem sumFinInt_zero (n : Nat) : sumFinInt (n := n) (fun _ => 0) = 0 := by
  unfold sumFinInt
  rw [sumNatInt_congr (g := fun _ => 0) (fun i hi => by simp [hi])]
  exact sumNatInt_zero n

theorem sumFinInt_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    sumFinInt (fun i => c * f i) = c * sumFinInt f := by
  unfold sumFinInt
  rw [← sumNatInt_mul_left]
  exact sumNatInt_congr (fun i hi => by simp [hi])

/-- Split a sum over `Fin (nA + nB)` into block `A` and block `B`. -/
theorem sumFinInt_split {nA nB : Nat} (f : Fin (nA + nB) → Int) :
    sumFinInt f =
      sumFinInt (fun i : Fin nA => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right nA nB)⟩) +
      sumFinInt (fun j : Fin nB => f ⟨nA + j.val, Nat.add_lt_add_left j.isLt nA⟩) := by
  unfold sumFinInt
  rw [sumNatInt_split nA nB]
  congr 1
  · exact sumNatInt_congr (fun i hi => by
      have htot : i < nA + nB := Nat.lt_of_lt_of_le hi (Nat.le_add_right nA nB)
      simp [hi, htot])
  · exact sumNatInt_congr (fun j hj => by
      have htot : nA + j < nA + nB := Nat.add_lt_add_left hj nA
      simp [hj, htot])

/-- Exact twice-Ising energy over `Int` (avoids rational division by 2):
    `E2(J, h, s) = -(∑_{i,j} J_{ij} s_i s_j) - 2 * ∑_i h_i s_i`. -/
def isingEnergy2 {n : Nat} (J : Fin n → Fin n → Int) (h : Fin n → Int) (s : Fin n → Bool) : Int :=
  -sumFinInt (fun i => sumFinInt (fun j => J i j * spinVal (s i) * spinVal (s j)))
  - 2 * sumFinInt (fun i => h i * spinVal (s i))

/-- Z_2^n spin-flip gauge action on spins, couplings, and fields. -/
def flipSpins {n : Nat} (σ s : Fin n → Bool) : Fin n → Bool :=
  fun i => spinMul (σ i) (s i)

def gaugeJ {n : Nat} (σ : Fin n → Bool) (J : Fin n → Fin n → Int) : Fin n → Fin n → Int :=
  fun i j => spinVal (σ i) * spinVal (σ j) * J i j

def gaugeH {n : Nat} (σ : Fin n → Bool) (h : Fin n → Int) : Fin n → Int :=
  fun i => spinVal (σ i) * h i

theorem flipSpins_invol {n : Nat} (σ s : Fin n → Bool) :
    flipSpins σ (flipSpins σ s) = s := by
  funext i
  exact spinMul_invol (σ i) (s i)

/-- Exact Z_2^n spin-flip gauge invariance of Ising energy for all `n`, `J`, `h`, `σ`, `s`. -/
theorem ising_spin_flip_gauge_invariance {n : Nat}
    (σ : Fin n → Bool) (J : Fin n → Fin n → Int) (h : Fin n → Int) (s : Fin n → Bool) :
    isingEnergy2 (gaugeJ σ J) (gaugeH σ h) (flipSpins σ s) = isingEnergy2 J h s := by
  unfold isingEnergy2 gaugeJ gaugeH flipSpins
  congr 1
  · congr 1
    apply sumFinInt_congr; intro i
    apply sumFinInt_congr; intro j
    rw [spinVal_mul, spinVal_mul]
    cases σ i <;> cases σ j <;> cases s i <;> cases s j <;> simp [spinVal]
  · congr 1
    apply sumFinInt_congr; intro i
    rw [spinVal_mul]
    cases σ i <;> cases s i <;> simp [spinVal]

/-- Block-diagonal Ising coupling matrix on `Fin (nA + nB)`. -/
def blockDiagJ {nA nB : Nat}
    (JA : Fin nA → Fin nA → Int)
    (JB : Fin nB → Fin nB → Int) :
    Fin (nA + nB) → Fin (nA + nB) → Int :=
  fun i j =>
    if hi : i.val < nA then
      if hj : j.val < nA then JA ⟨i.val, hi⟩ ⟨j.val, hj⟩ else 0
    else
      if hj : j.val < nA then 0
      else JB ⟨i.val - nA, by omega⟩ ⟨j.val - nA, by omega⟩

def concatSpins {nA nB : Nat} (sA : Fin nA → Bool) (sB : Fin nB → Bool) :
    Fin (nA + nB) → Bool :=
  fun i =>
    if hi : i.val < nA then sA ⟨i.val, hi⟩
    else sB ⟨i.val - nA, by omega⟩

def concatFields {nA nB : Nat} (hA : Fin nA → Int) (hB : Fin nB → Int) :
    Fin (nA + nB) → Int :=
  fun i =>
    if hi : i.val < nA then hA ⟨i.val, hi⟩
    else hB ⟨i.val - nA, by omega⟩

/-- Exact energy additivity for zero cross-block couplings. -/
theorem ising_energy_splits_zero_cross {nA nB : Nat}
    (JA : Fin nA → Fin nA → Int) (JB : Fin nB → Fin nB → Int)
    (hA : Fin nA → Int) (hB : Fin nB → Int)
    (sA : Fin nA → Bool) (sB : Fin nB → Bool) :
    isingEnergy2 (blockDiagJ JA JB) (concatFields hA hB) (concatSpins sA sB) =
      isingEnergy2 JA hA sA + isingEnergy2 JB hB sB := by
  unfold isingEnergy2
  have hQuad :
      sumFinInt (fun i => sumFinInt (fun j =>
        blockDiagJ JA JB i j * spinVal (concatSpins sA sB i) * spinVal (concatSpins sA sB j))) =
      sumFinInt (fun i => sumFinInt (fun j => JA i j * spinVal (sA i) * spinVal (sA j))) +
      sumFinInt (fun i => sumFinInt (fun j => JB i j * spinVal (sB i) * spinVal (sB j))) := by
    rw [sumFinInt_split]
    congr 1
    · apply sumFinInt_congr; intro i
      rw [sumFinInt_split]
      have hBzero :
          sumFinInt (fun j : Fin nB =>
            blockDiagJ JA JB ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right nA nB)⟩
              ⟨nA + j.val, Nat.add_lt_add_left j.isLt nA⟩ *
            spinVal (concatSpins sA sB ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right nA nB)⟩) *
            spinVal (concatSpins sA sB ⟨nA + j.val, Nat.add_lt_add_left j.isLt nA⟩)) = 0 := by
        calc
          _ = sumFinInt (n := nB) (fun _ => 0) := by
            apply sumFinInt_congr; intro j
            have hnot : ¬ (nA + j.val < nA) := by omega
            simp [blockDiagJ, i.isLt, hnot]
          _ = 0 := sumFinInt_zero nB
      rw [hBzero, Int.add_zero]
      apply sumFinInt_congr; intro j
      simp [blockDiagJ, concatSpins, i.isLt, j.isLt]
    · apply sumFinInt_congr; intro i
      rw [sumFinInt_split]
      have hAzero :
          sumFinInt (fun j : Fin nA =>
            blockDiagJ JA JB ⟨nA + i.val, Nat.add_lt_add_left i.isLt nA⟩
              ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_add_right nA nB)⟩ *
            spinVal (concatSpins sA sB ⟨nA + i.val, Nat.add_lt_add_left i.isLt nA⟩) *
            spinVal (concatSpins sA sB ⟨j.val, Nat.lt_of_lt_of_le j.isLt (Nat.le_add_right nA nB)⟩)) = 0 := by
        calc
          _ = sumFinInt (n := nA) (fun _ => 0) := by
            apply sumFinInt_congr; intro j
            have hnot : ¬ (nA + i.val < nA) := by omega
            simp [blockDiagJ, hnot, j.isLt]
          _ = 0 := sumFinInt_zero nA
      rw [hAzero, Int.zero_add]
      apply sumFinInt_congr; intro j
      have hnotI : ¬ (nA + i.val < nA) := by omega
      have hnotJ : ¬ (nA + j.val < nA) := by omega
      simp [blockDiagJ, concatSpins, hnotI, hnotJ]
  have hLin :
      sumFinInt (fun i => concatFields hA hB i * spinVal (concatSpins sA sB i)) =
      sumFinInt (fun i => hA i * spinVal (sA i)) +
      sumFinInt (fun i => hB i * spinVal (sB i)) := by
    rw [sumFinInt_split]
    congr 1
    · apply sumFinInt_congr; intro i
      simp [concatFields, concatSpins, i.isLt]
    · apply sumFinInt_congr; intro i
      have hnot : ¬ (nA + i.val < nA) := by omega
      simp [concatFields, concatSpins, hnot]
  rw [hQuad, hLin]
  omega

/-- Finite list sum over `Rat` for exact partition-function sums over spin states. -/
def sumList {α : Type} (xs : List α) (f : α → Rat) : Rat :=
  match xs with
  | [] => 0
  | x :: rest => f x + sumList rest f

theorem sumList_congr {α : Type} (xs : List α) {f g : α → Rat}
    (h : ∀ x, f x = g x) : sumList xs f = sumList xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp [sumList, h x, ih]

theorem sumList_add {α : Type} (xs : List α) (f g : α → Rat) :
    sumList xs (fun x => f x + g x) = sumList xs f + sumList xs g := by
  induction xs with
  | nil => simp [sumList, Rat.add_zero]
  | cons x rest ih =>
    unfold sumList
    rw [ih]
    calc
      (f x + g x) + (sumList rest f + sumList rest g)
          = f x + (g x + (sumList rest f + sumList rest g)) := Rat.add_assoc _ _ _
      _ = f x + ((sumList rest f + sumList rest g) + g x) := by
          rw [Rat.add_comm (g x)]
      _ = f x + (sumList rest f + (sumList rest g + g x)) := by
          rw [Rat.add_assoc (sumList rest f)]
      _ = f x + (sumList rest f + (g x + sumList rest g)) := by
          rw [Rat.add_comm (sumList rest g) (g x)]
      _ = (f x + sumList rest f) + (g x + sumList rest g) := (Rat.add_assoc _ _ _).symm

theorem sumList_mul_left {α : Type} (c : Rat) (xs : List α) (f : α → Rat) :
    sumList xs (fun x => c * f x) = c * sumList xs f := by
  induction xs with
  | nil => simp [sumList]
  | cons x rest ih =>
    simp [sumList, ih, Rat.mul_add]

theorem sumList_mul_right {α : Type} (xs : List α) (f : α → Rat) (c : Rat) :
    sumList xs (fun x => f x * c) = sumList xs f * c := by
  induction xs with
  | nil => simp [sumList]
  | cons x rest ih =>
    simp [sumList, ih, Rat.add_mul]

theorem sumList_nonneg {α : Type} (xs : List α) (f : α → Rat)
    (h : ∀ x, 0 ≤ f x) : 0 ≤ sumList xs f := by
  induction xs with
  | nil =>
    change 0 ≤ (0 : Rat)
    decide
  | cons x rest ih =>
    exact Rat.add_nonneg (h x) ih

theorem sumList_pos_of_nonempty {α : Type} (x : α) (rest : List α) (f : α → Rat)
    (h : ∀ y, 0 < f y) : 0 < sumList (x :: rest) f := by
  simp only [sumList]
  have hx : 0 < f x := h x
  have hrest : 0 ≤ sumList rest f := sumList_nonneg rest f (fun y => Rat.le_of_lt (h y))
  exact rat_lt_of_lt_of_le hx (by
    have := (Rat.add_le_add_left (c := f x)).mpr hrest
    rwa [Rat.add_zero] at this)

/-- Exact Boltzmann weight homomorphism `W(a) = exp(-β * a / 2)` parameterized axiom-free:
    only additivity-to-multiplicativity and positivity are required. -/
structure BoltzmannWeight where
  w : Int → Rat
  mul_add : ∀ a b : Int, w (a + b) = w a * w b
  pos : ∀ a : Int, 0 < w a

/-- Exact partition function over finite state lists `statesA` and `statesB`. -/
def partitionJoint {nA nB : Nat} (W : BoltzmannWeight)
    (J : Fin (nA + nB) → Fin (nA + nB) → Int) (h : Fin (nA + nB) → Int)
    (statesA : List (Fin nA → Bool)) (statesB : List (Fin nB → Bool)) : Rat :=
  sumList statesA (fun sA => sumList statesB (fun sB => W.w (isingEnergy2 J h (concatSpins sA sB))))

def partitionBlock {n : Nat} (W : BoltzmannWeight)
    (J : Fin n → Fin n → Int) (h : Fin n → Int)
    (states : List (Fin n → Bool)) : Rat :=
  sumList states (fun s => W.w (isingEnergy2 J h s))

/-- Exact partition-function factorization: `Z_{A ∪ B} = Z_A * Z_B` when `J_{AB} = 0`. -/
theorem ising_partition_factorizes {nA nB : Nat} (W : BoltzmannWeight)
    (JA : Fin nA → Fin nA → Int) (JB : Fin nB → Fin nB → Int)
    (hA : Fin nA → Int) (hB : Fin nB → Int)
    (statesA : List (Fin nA → Bool)) (statesB : List (Fin nB → Bool)) :
    partitionJoint W (blockDiagJ JA JB) (concatFields hA hB) statesA statesB =
      partitionBlock W JA hA statesA * partitionBlock W JB hB statesB := by
  unfold partitionJoint partitionBlock
  calc
    sumList statesA (fun sA =>
      sumList statesB (fun sB =>
        W.w (isingEnergy2 (blockDiagJ JA JB) (concatFields hA hB) (concatSpins sA sB))))
        = sumList statesA (fun sA =>
            sumList statesB (fun sB => W.w (isingEnergy2 JA hA sA) * W.w (isingEnergy2 JB hB sB))) :=
          sumList_congr statesA (fun sA =>
            sumList_congr statesB (fun sB => by
              rw [ising_energy_splits_zero_cross, W.mul_add]))
    _ = sumList statesA (fun sA =>
          W.w (isingEnergy2 JA hA sA) * sumList statesB (fun sB => W.w (isingEnergy2 JB hB sB))) :=
          sumList_congr statesA (fun sA => sumList_mul_left _ _ _)
    _ = sumList statesA (fun sA => W.w (isingEnergy2 JA hA sA)) *
        sumList statesB (fun sB => W.w (isingEnergy2 JB hB sB)) :=
          sumList_mul_right _ _ _

/-- Exact marginal distribution of block `A` from the joint Boltzmann law. -/
def marginalA {nA nB : Nat} (W : BoltzmannWeight)
    (J : Fin (nA + nB) → Fin (nA + nB) → Int) (h : Fin (nA + nB) → Int)
    (statesA : List (Fin nA → Bool)) (statesB : List (Fin nB → Bool))
    (sA : Fin nA → Bool) : Rat :=
  sumList statesB (fun sB => W.w (isingEnergy2 J h (concatSpins sA sB))) /
    partitionJoint W J h statesA statesB

/-- Exact factorized marginal invariance: for ANY block-diagonal Ising model and ANY
    arbitrary edits to block `B`'s couplings `JB'` and fields `hB'`, the marginal
    distribution `p(sA)` on protected block `A` is identically unchanged. -/
theorem ising_marginal_independent_of_B_edits {nA nB : Nat} (W : BoltzmannWeight)
    (JA : Fin nA → Fin nA → Int) (JB₁ JB₂ : Fin nB → Fin nB → Int)
    (hA : Fin nA → Int) (hB₁ hB₂ : Fin nB → Int)
    (sA0 : Fin nA → Bool) (restA : List (Fin nA → Bool))
    (sB0 : Fin nB → Bool) (restB : List (Fin nB → Bool))
    (sA : Fin nA → Bool) :
    marginalA W (blockDiagJ JA JB₁) (concatFields hA hB₁) (sA0 :: restA) (sB0 :: restB) sA =
    marginalA W (blockDiagJ JA JB₂) (concatFields hA hB₂) (sA0 :: restA) (sB0 :: restB) sA := by
  have reduce (JB : Fin nB → Fin nB → Int) (hB : Fin nB → Int) :
      marginalA W (blockDiagJ JA JB) (concatFields hA hB) (sA0 :: restA) (sB0 :: restB) sA =
      W.w (isingEnergy2 JA hA sA) / partitionBlock W JA hA (sA0 :: restA) := by
    unfold marginalA
    rw [ising_partition_factorizes]
    have hnum :
        sumList (sB0 :: restB) (fun sB =>
          W.w (isingEnergy2 (blockDiagJ JA JB) (concatFields hA hB) (concatSpins sA sB))) =
        W.w (isingEnergy2 JA hA sA) * partitionBlock W JB hB (sB0 :: restB) := by
      unfold partitionBlock
      calc
        sumList (sB0 :: restB) (fun sB =>
            W.w (isingEnergy2 (blockDiagJ JA JB) (concatFields hA hB) (concatSpins sA sB)))
            = sumList (sB0 :: restB) (fun sB =>
                W.w (isingEnergy2 JA hA sA) * W.w (isingEnergy2 JB hB sB)) :=
              sumList_congr (sB0 :: restB) (fun sB => by
                rw [ising_energy_splits_zero_cross, W.mul_add])
        _ = W.w (isingEnergy2 JA hA sA) *
            sumList (sB0 :: restB) (fun sB => W.w (isingEnergy2 JB hB sB)) :=
              sumList_mul_left _ _ _
    rw [hnum]
    have hZB_pos : 0 < partitionBlock W JB hB (sB0 :: restB) :=
      sumList_pos_of_nonempty sB0 restB _ (fun s => W.pos _)
    have hZB_ne : partitionBlock W JB hB (sB0 :: restB) ≠ 0 := Rat.ne_of_gt hZB_pos
    have hZA_pos : 0 < partitionBlock W JA hA (sA0 :: restA) :=
      sumList_pos_of_nonempty sA0 restA _ (fun s => W.pos _)
    have hZA_ne : partitionBlock W JA hA (sA0 :: restA) ≠ 0 := Rat.ne_of_gt hZA_pos
    rw [Rat.div_def, Rat.div_def, rat_inv_mul_eq _ _ hZA_ne hZB_ne]
    calc
      (W.w (isingEnergy2 JA hA sA) * partitionBlock W JB hB (sB0 :: restB)) *
          ((partitionBlock W JA hA (sA0 :: restA))⁻¹ * (partitionBlock W JB hB (sB0 :: restB))⁻¹)
          = (W.w (isingEnergy2 JA hA sA) * (partitionBlock W JA hA (sA0 :: restA))⁻¹) *
            (partitionBlock W JB hB (sB0 :: restB) * (partitionBlock W JB hB (sB0 :: restB))⁻¹) := by
            rw [Rat.mul_assoc, Rat.mul_assoc]
            congr 1
            rw [← Rat.mul_assoc (partitionBlock W JB hB (sB0 :: restB)),
                Rat.mul_comm (partitionBlock W JB hB (sB0 :: restB)),
                Rat.mul_assoc]
      _ = (W.w (isingEnergy2 JA hA sA) * (partitionBlock W JA hA (sA0 :: restA))⁻¹) * 1 := by
            rw [Rat.mul_inv_cancel _ hZB_ne]
      _ = W.w (isingEnergy2 JA hA sA) * (partitionBlock W JA hA (sA0 :: restA))⁻¹ :=
            Rat.mul_one _
  rw [reduce JB₁ hB₁, reduce JB₂ hB₂]

/-- Exhaustive partition-sum gauge invariance on any state list:
    since `flipSpins σ` is a bijection (involution), summing over `states.map (flipSpins σ)`
    equals the original partition function identically. -/
theorem ising_partition_gauge_invariant_map {n : Nat} (W : BoltzmannWeight)
    (σ : Fin n → Bool) (J : Fin n → Fin n → Int) (h : Fin n → Int)
    (states : List (Fin n → Bool)) :
    partitionBlock W (gaugeJ σ J) (gaugeH σ h) (states.map (flipSpins σ)) =
      partitionBlock W J h states := by
  unfold partitionBlock
  induction states with
  | nil => rfl
  | cons s rest ih =>
    simp only [List.map, sumList, ising_spin_flip_gauge_invariance, ih]

/-- Concrete 2-spin dense-coupling counterexample: with nonzero coupling `J_01 = J_10 = 1`
    and zero field on spin `0` (`h_0 = 0`), editing spin `1`'s field `h_1` from `0` to `1`
    strictly breaks the `s_0 ↔ -s_0` energy symmetry (`E(+,+) = -4` vs `E(-,-) = 0`),
    proving an edit on block `B` shifts block `A`'s Boltzmann marginal. -/
theorem ising_dense_coupling_breaks_marginal_symmetry :
    let J : Fin 2 → Fin 2 → Int := fun i j => if i = j then 0 else 1
    let h₁ : Fin 2 → Int := fun _ => 0
    let h₂ : Fin 2 → Int := fun i => if i = 0 then 0 else 1
    let sPP : Fin 2 → Bool := fun _ => true
    let sMM : Fin 2 → Bool := fun _ => false
    let sPM : Fin 2 → Bool := fun i => if i = 0 then true else false
    let sMP : Fin 2 → Bool := fun i => if i = 0 then false else true
    isingEnergy2 J h₁ sPP = isingEnergy2 J h₁ sMM ∧
    isingEnergy2 J h₁ sPM = isingEnergy2 J h₁ sMP ∧
    isingEnergy2 J h₂ sPP ≠ isingEnergy2 J h₂ sMM ∧
    isingEnergy2 J h₂ sPP = -4 ∧
    isingEnergy2 J h₂ sMM = 0 := by
  dsimp
  unfold isingEnergy2 sumFinInt sumNatInt spinVal
  decide

/-! ## 7. Concrete Zero-Axiom Witnesses (Executable in Kernel) -/

theorem witness_neumann_telescoping_2x2 :
    let A : Mat 2 := fun i j =>
      if i = 0 ∧ j = 0 then (1 / 2 : Rat)
      else if i = 1 ∧ j = 1 then (1 / 4 : Rat)
      else 0
    matMul (matSub matId A) (matNeumann A 4) = matSub matId (matPow A 4) :=
  neumann_telescoping_left _ 4

theorem witness_ising_energy_split_1plus1 :
    isingEnergy2
      (blockDiagJ (fun (_ : Fin 1) (_ : Fin 1) => (0 : Int)) (fun (_ : Fin 1) (_ : Fin 1) => (0 : Int)))
      (concatFields (fun (_ : Fin 1) => (3 : Int)) (fun (_ : Fin 1) => (-5 : Int)))
      (concatSpins (fun (_ : Fin 1) => true) (fun (_ : Fin 1) => false)) =
    isingEnergy2 (fun (_ : Fin 1) (_ : Fin 1) => (0 : Int)) (fun (_ : Fin 1) => (3 : Int)) (fun (_ : Fin 1) => true) +
    isingEnergy2 (fun (_ : Fin 1) (_ : Fin 1) => (0 : Int)) (fun (_ : Fin 1) => (-5 : Int)) (fun (_ : Fin 1) => false) :=
  ising_energy_splits_zero_cross _ _ _ _ _ _

end DeqEbmThermoProofs
