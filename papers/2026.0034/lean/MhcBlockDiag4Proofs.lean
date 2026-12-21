/-
  MhcBlockDiag4Proofs.lean

  Machine-checked Lean 4.37.1 formalization for Track V3-9C:
  Multi-Lane Sinkhorn Hyper-Connections (mHC-4 Birkhoff Doubly-Stochastic Streams)
  composed with Fiber-Partitioned BlockDiag4 Isolation and Looped Depth.

  All theorems are proved over exact rationals (`Rat`) and finite matrices
  (`Fin n -> Fin n -> Rat`) with zero Mathlib dependency, zero incomplete holes,
  zero custom axioms, zero floating-point types, pure kernel reduction, and
  `-DwarningAsError=true`.

  Main theorems:
    1. `birkhoff_mul_closed`, `birkhoff_prod_closed`, `birkhoff_loop_prod_closed`:
       Closure of doubly-stochastic matrices B_n under matrix multiplication,
       arbitrary L-layer stacks, and arbitrary R-loop powers.
    2. `fiberBirkhoff_mul_closed`, `fiberBirkhoff_prod_closed`,
       `fiberBirkhoff_loop_prod_closed`:
       Closure of Fiber-Partitioned Birkhoff matrices (H in B_n with zero
       off-block entries w.r.t. `fiber : Fin n -> Fin F`) under arbitrary
       L-layer stacks and arbitrary R-loop powers.
    3. `birkhoff_linf_entry_bound`, `birkhoff_l1_nonexpansive`,
       `birkhoff_loop_linf_entry_bound`, `birkhoff_loop_l1_nonexpansive`:
       Exact l_infinity and l_1 norm non-expansion across arbitrary L layers
       and R loops.
    4. `fiberBirkhoff_loop_zero_bleed`, `sg_bridge_backward_zero_drift`:
       Exact 0-drift cross-fiber isolation for both pure block-diagonal
       forward/backward paths and stop-gradient F -> R bridged backward
       Jacobians across arbitrary L layers and R loops.
    5. `blockDiag4_witness_is_fiberBirkhoff` and `blockDiag4_loop_witness`:
       Concrete non-identity B_2^(+4) witness on n=8 sub-lanes partitioned
       into 4 fibers (Fact, Safety, Reasoning, Glue).
-/

namespace MhcBlockDiag4

/-! ## Section 1: Exact Rational Order and Absolute Value Helpers -/

def qabs (x : Rat) : Rat :=
  if 0 ≤ x then x else -x

theorem rat_neg_nonneg_of_not_nonneg {x : Rat} (h : ¬ (0 ≤ x)) : 0 ≤ -x := by
  have htot : 0 ≤ x ∨ x ≤ 0 := Rat.le_total
  cases htot with
  | inl hx => exact absurd hx h
  | inr hx =>
    have hneg : -0 ≤ -x := Rat.neg_le_neg hx
    simpa [Rat.neg_zero] using hneg

theorem qabs_nonneg (x : Rat) : 0 ≤ qabs x := by
  unfold qabs
  split
  · assumption
  · rename_i h
    exact rat_neg_nonneg_of_not_nonneg h

theorem qabs_zero : qabs 0 = 0 := by
  unfold qabs
  simp

theorem qabs_le_of_bounds {x M : Rat} (hpos : x ≤ M) (hneg : -x ≤ M) : qabs x ≤ M := by
  unfold qabs
  split
  · exact hpos
  · exact hneg

theorem le_qabs_self (x : Rat) : x ≤ qabs x := by
  unfold qabs
  split
  · exact Rat.le_refl
  · rename_i h
    have hx : x ≤ 0 := by
      cases (Rat.le_total (a := 0) (b := x)) with
      | inl h0 => exact absurd h0 h
      | inr h0 => exact h0
    exact Rat.le_trans hx (rat_neg_nonneg_of_not_nonneg h)

theorem neg_le_qabs_self (x : Rat) : -x ≤ qabs x := by
  unfold qabs
  split
  · rename_i h
    have hneg : -x ≤ -0 := Rat.neg_le_neg h
    have hneg' : -x ≤ 0 := by simpa [Rat.neg_zero] using hneg
    exact Rat.le_trans hneg' h
  · exact Rat.le_refl

theorem qabs_add_le (a b : Rat) : qabs (a + b) ≤ qabs a + qabs b := by
  apply qabs_le_of_bounds
  · have ha : a ≤ qabs a := le_qabs_self a
    have hb : b ≤ qabs b := le_qabs_self b
    have h1 : a + b ≤ qabs a + b := by
      simpa [Rat.add_comm] using (Rat.add_le_add_left (c := b)).mpr ha
    have h2 : qabs a + b ≤ qabs a + qabs b :=
      (Rat.add_le_add_left (c := qabs a)).mpr hb
    exact Rat.le_trans h1 h2
  · have hneg : -(a + b) = (-a) + (-b) := Rat.neg_add
    rw [hneg]
    have ha : -a ≤ qabs a := neg_le_qabs_self a
    have hb : -b ≤ qabs b := neg_le_qabs_self b
    have h1 : (-a) + (-b) ≤ qabs a + (-b) := by
      simpa [Rat.add_comm] using (Rat.add_le_add_left (c := -b)).mpr ha
    have h2 : qabs a + (-b) ≤ qabs a + qabs b :=
      (Rat.add_le_add_left (c := qabs a)).mpr hb
    exact Rat.le_trans h1 h2

theorem qabs_mul_of_nonneg_left {a b : Rat} (ha : 0 ≤ a) :
    qabs (a * b) = a * qabs b := by
  unfold qabs
  by_cases hb : 0 ≤ b
  · have hab : 0 ≤ a * b := Rat.mul_nonneg ha hb
    simp [hb, hab]
  · have hnb : 0 ≤ -b := rat_neg_nonneg_of_not_nonneg hb
    have hanb : 0 ≤ a * (-b) := Rat.mul_nonneg ha hnb
    have hmulneg : a * (-b) = -(a * b) := by
      have hsum : a * (-b) + a * b = 0 := by
        rw [← Rat.mul_add]
        simp [Rat.neg_add_cancel, Rat.mul_zero]
      calc a * (-b)
          = (a * (-b) + a * b) + -(a * b) := by
              rw [Rat.add_assoc, Rat.add_neg_cancel, Rat.add_zero]
        _ = 0 + -(a * b) := by rw [hsum]
        _ = -(a * b) := Rat.zero_add _
    by_cases hab : 0 ≤ a * b
    · have hzero : a * b = 0 := by
        have hnegle : -(a * b) ≤ 0 := by
          have := Rat.neg_le_neg hab
          simpa [Rat.neg_zero] using this
        have hboth : 0 ≤ -(a * b) := hmulneg ▸ hanb
        have hz : -(a * b) = 0 := Rat.le_antisymm hnegle hboth
        have hdouble : a * b = -(-(a * b)) := (Rat.neg_neg (a * b)).symm
        rw [hdouble, hz, Rat.neg_zero]
      simp [hb, hzero, hmulneg]
    · simp [hb, hab, hmulneg]

/-! ## Section 2: Finite Sums over `Fin n` -/

def sumAux : (k : Nat) → (Nat → Rat) → Rat
  | 0, _ => 0
  | k + 1, f => sumAux k f + f k

def sumFin {n : Nat} (f : Fin n → Rat) : Rat :=
  sumAux n (fun k => if h : k < n then f ⟨k, h⟩ else 0)

theorem sumAux_congr {k : Nat} {f g : Nat → Rat} (h : ∀ i, i < k → f i = g i) :
    sumAux k f = sumAux k g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [sumAux]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem sumAux_zero (k : Nat) : sumAux k (fun _ => 0) = 0 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [sumAux, ih, Rat.add_zero]

theorem sumAux_add (k : Nat) (f g : Nat → Rat) :
    sumAux k (fun i => f i + g i) = sumAux k f + sumAux k g := by
  induction k with
  | zero => simp [sumAux, Rat.add_zero]
  | succ k ih =>
    simp only [sumAux, ih]
    rw [Rat.add_assoc, Rat.add_assoc]
    congr 1
    rw [← Rat.add_assoc, Rat.add_comm (sumAux k g) (f k), Rat.add_assoc]

theorem sumAux_mul_left (k : Nat) (c : Rat) (f : Nat → Rat) :
    sumAux k (fun i => c * f i) = c * sumAux k f := by
  induction k with
  | zero => simp [sumAux, Rat.mul_zero]
  | succ k ih => simp [sumAux, ih, Rat.mul_add]

theorem sumAux_mul_right (k : Nat) (f : Nat → Rat) (c : Rat) :
    sumAux k (fun i => f i * c) = sumAux k f * c := by
  induction k with
  | zero => simp [sumAux, Rat.zero_mul]
  | succ k ih => simp [sumAux, ih, Rat.add_mul]

theorem sumAux_swap (m n : Nat) (f : Nat → Nat → Rat) :
    sumAux m (fun i => sumAux n (fun j => f i j)) =
    sumAux n (fun j => sumAux m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumAux]
    exact (sumAux_zero n).symm
  | succ m ih =>
    simp only [sumAux, ih]
    exact (sumAux_add n (fun j => sumAux m (fun i => f i j)) (fun j => f m j)).symm

theorem sumAux_nonneg {k : Nat} {f : Nat → Rat} (h : ∀ i, i < k → 0 ≤ f i) :
    0 ≤ sumAux k f := by
  induction k with
  | zero => exact Rat.le_refl
  | succ k ih =>
    simp only [sumAux]
    exact Rat.add_nonneg (ih (fun i hi => h i (Nat.lt_succ_of_lt hi))) (h k (Nat.lt_succ_self k))

theorem sumAux_le {k : Nat} {f g : Nat → Rat} (h : ∀ i, i < k → f i ≤ g i) :
    sumAux k f ≤ sumAux k g := by
  induction k with
  | zero => exact Rat.le_refl
  | succ k ih =>
    simp only [sumAux]
    have h1 : sumAux k f ≤ sumAux k g := ih (fun i hi => h i (Nat.lt_succ_of_lt hi))
    have h2 : f k ≤ g k := h k (Nat.lt_succ_self k)
    have hstep1 : sumAux k f + f k ≤ sumAux k g + f k := by
      simpa [Rat.add_comm] using (Rat.add_le_add_left (c := f k)).mpr h1
    have hstep2 : sumAux k g + f k ≤ sumAux k g + g k :=
      (Rat.add_le_add_left (c := sumAux k g)).mpr h2
    exact Rat.le_trans hstep1 hstep2

theorem sumAux_qabs_le (k : Nat) (f : Nat → Rat) :
    qabs (sumAux k f) ≤ sumAux k (fun i => qabs (f i)) := by
  induction k with
  | zero =>
    simp [sumAux, qabs_zero]
  | succ k ih =>
    simp only [sumAux]
    have htri : qabs (sumAux k f + f k) ≤ qabs (sumAux k f) + qabs (f k) :=
      qabs_add_le (sumAux k f) (f k)
    have hstep : qabs (sumAux k f) + qabs (f k) ≤ sumAux k (fun i => qabs (f i)) + qabs (f k) := by
      simpa [Rat.add_comm] using (Rat.add_le_add_left (c := qabs (f k))).mpr ih
    exact Rat.le_trans htri hstep

theorem sumAux_single {k target : Nat} (ht : target < k) (f : Nat → Rat)
    (hzero : ∀ i, i < k → i ≠ target → f i = 0) :
    sumAux k f = f target := by
  induction k with
  | zero => exact absurd ht (Nat.not_lt_zero target)
  | succ k ih =>
    simp only [sumAux]
    by_cases hEq : k = target
    · subst hEq
      have hz : sumAux k f = 0 := by
        rw [sumAux_congr (g := fun _ => 0)]
        · exact sumAux_zero k
        · intro i hi
          exact hzero i (Nat.lt_succ_of_lt hi) (Nat.ne_of_lt hi)
      simp [hz, Rat.zero_add]
    · have hlt : target < k := Nat.lt_of_le_of_ne (Nat.le_of_lt_succ ht) (Ne.symm hEq)
      have hz_k : f k = 0 := hzero k (Nat.lt_succ_self k) hEq
      rw [ih hlt (fun i hi hne => hzero i (Nat.lt_succ_of_lt hi) hne), hz_k, Rat.add_zero]

theorem sumFin_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  unfold sumFin
  apply sumAux_congr
  intro i hi
  simp [hi, h ⟨i, hi⟩]

theorem sumFin_zero {n : Nat} : sumFin (fun _ : Fin n => (0 : Rat)) = 0 := by
  unfold sumFin
  rw [sumAux_congr (g := fun _ => 0)]
  · exact sumAux_zero n
  · intro i hi
    simp [hi]

theorem sumFin_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  unfold sumFin
  rw [← sumAux_mul_left]
  apply sumAux_congr
  intro i hi
  simp [hi]

theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  unfold sumFin
  rw [← sumAux_mul_right]
  apply sumAux_congr
  intro i hi
  simp [hi]

theorem sumFin_swap {n : Nat} (f : Fin n → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) =
    sumFin (fun j => sumFin (fun i => f i j)) := by
  unfold sumFin
  have hL :
      sumAux n (fun k => if hk : k < n then sumAux n (fun j => if hj : j < n then f ⟨k, hk⟩ ⟨j, hj⟩ else 0) else 0) =
      sumAux n (fun k => sumAux n (fun j => if hk : k < n then if hj : j < n then f ⟨k, hk⟩ ⟨j, hj⟩ else 0 else 0)) := by
    apply sumAux_congr
    intro k hk
    simp [hk]
  have hR :
      sumAux n (fun j => if hj : j < n then sumAux n (fun k => if hk : k < n then f ⟨k, hk⟩ ⟨j, hj⟩ else 0) else 0) =
      sumAux n (fun j => sumAux n (fun k => if hk : k < n then if hj : j < n then f ⟨k, hk⟩ ⟨j, hj⟩ else 0 else 0)) := by
    apply sumAux_congr
    intro j hj
    simp [hj]
  rw [hL, hR]
  exact sumAux_swap n n _

theorem sumFin_nonneg {n : Nat} {f : Fin n → Rat} (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin f := by
  unfold sumFin
  apply sumAux_nonneg
  intro i hi
  simp [hi, h ⟨i, hi⟩]

theorem sumFin_le {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i ≤ g i) :
    sumFin f ≤ sumFin g := by
  unfold sumFin
  apply sumAux_le
  intro i hi
  simp [hi, h ⟨i, hi⟩]

theorem sumFin_qabs_le {n : Nat} (f : Fin n → Rat) :
    qabs (sumFin f) ≤ sumFin (fun i => qabs (f i)) := by
  unfold sumFin
  refine Rat.le_trans (sumAux_qabs_le n _) ?_
  apply sumAux_le
  intro i hi
  simp [hi]

theorem sumFin_single {n : Nat} (target : Fin n) (f : Fin n → Rat)
    (hzero : ∀ i, i ≠ target → f i = 0) :
    sumFin f = f target := by
  unfold sumFin
  have := sumAux_single target.isLt (fun k => if hk : k < n then f ⟨k, hk⟩ else 0) (by
    intro i hi hne
    simp only [hi, dite_true]
    apply hzero ⟨i, hi⟩
    intro heq
    exact hne (congrArg Fin.val heq))
  simpa [target.isLt] using this

/-! ## Section 3: Exact Finite Matrices, Layer Products, and Loops -/

abbrev Vec (n : Nat) := Fin n → Rat
abbrev Mat (n : Nat) := Fin n → Fin n → Rat

def matId (n : Nat) : Mat n :=
  fun i j => if i = j then 1 else 0

def matTranspose {n : Nat} (A : Mat n) : Mat n :=
  fun i j => A j i

def matMul {n : Nat} (A B : Mat n) : Mat n :=
  fun i j => sumFin (fun k => A i k * B k j)

def matVec {n : Nat} (A : Mat n) (x : Vec n) : Vec n :=
  fun i => sumFin (fun j => A i j * x j)

def matProd {n : Nat} : List (Mat n) → Mat n
  | [] => matId n
  | H :: rest => matMul H (matProd rest)

def matPow {n : Nat} (A : Mat n) : Nat → Mat n
  | 0 => matId n
  | R + 1 => matMul A (matPow A R)

theorem matVec_id {n : Nat} (x : Vec n) : matVec (matId n) x = x := by
  funext i
  unfold matVec matId
  rw [sumFin_single i]
  · simp [Rat.one_mul]
  · intro j hj
    have hij : i ≠ j := Ne.symm hj
    simp [hij, Rat.zero_mul]

theorem matVec_mul {n : Nat} (A B : Mat n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec matMul
  have h1 :
      sumFin (fun j => sumFin (fun k => A i k * B k j) * x j) =
      sumFin (fun j => sumFin (fun k => (A i k * B k j) * x j)) := by
    apply sumFin_congr
    intro j
    exact (sumFin_mul_right (fun k => A i k * B k j) (x j)).symm
  rw [h1, sumFin_swap]
  apply sumFin_congr
  intro k
  rw [← sumFin_mul_left]
  apply sumFin_congr
  intro j
  exact Rat.mul_assoc (A i k) (B k j) (x j)

/-! ## Section 4: Birkhoff Doubly-Stochastic Closure (mHC-4) -/

structure IsBirkhoff {n : Nat} (A : Mat n) : Prop where
  nonneg : ∀ i j, 0 ≤ A i j
  row_sum_one : ∀ i, sumFin (fun j => A i j) = 1
  col_sum_one : ∀ j, sumFin (fun i => A i j) = 1

theorem birkhoff_id (n : Nat) : IsBirkhoff (matId n) where
  nonneg := by
    intro i j
    unfold matId
    split
    · decide
    · exact Rat.le_refl
  row_sum_one := by
    intro i
    unfold matId
    rw [sumFin_single i]
    · simp
    · intro j hj
      have hij : i ≠ j := Ne.symm hj
      simp [hij]
  col_sum_one := by
    intro j
    unfold matId
    rw [sumFin_single j]
    · simp
    · intro i hi
      simp [hi]

theorem birkhoff_transpose_closed {n : Nat} {A : Mat n} (hA : IsBirkhoff A) :
    IsBirkhoff (matTranspose A) where
  nonneg := fun i j => hA.nonneg j i
  row_sum_one := fun i => hA.col_sum_one i
  col_sum_one := fun j => hA.row_sum_one j

theorem birkhoff_mul_closed {n : Nat} {A B : Mat n}
    (hA : IsBirkhoff A) (hB : IsBirkhoff B) :
    IsBirkhoff (matMul A B) where
  nonneg := by
    intro i j
    unfold matMul
    apply sumFin_nonneg
    intro k
    exact Rat.mul_nonneg (hA.nonneg i k) (hB.nonneg k j)
  row_sum_one := by
    intro i
    unfold matMul
    rw [sumFin_swap]
    have hinner : ∀ k : Fin n, sumFin (fun j => A i k * B k j) = A i k := by
      intro k
      rw [sumFin_mul_left, hB.row_sum_one k, Rat.mul_one]
    rw [sumFin_congr hinner, hA.row_sum_one i]
  col_sum_one := by
    intro j
    unfold matMul
    rw [sumFin_swap]
    have hinner : ∀ k : Fin n, sumFin (fun i => A i k * B k j) = B k j := by
      intro k
      rw [sumFin_mul_right, hA.col_sum_one k, Rat.one_mul]
    rw [sumFin_congr hinner, hB.col_sum_one j]

theorem birkhoff_prod_closed {n : Nat} (layers : List (Mat n))
    (hAll : ∀ H, H ∈ layers → IsBirkhoff H) :
    IsBirkhoff (matProd layers) := by
  induction layers with
  | nil => exact birkhoff_id n
  | cons H rest ih =>
    simp only [matProd]
    exact birkhoff_mul_closed
      (hAll H (List.mem_cons_self ..))
      (ih (fun K hK => hAll K (List.mem_cons_of_mem H hK)))

theorem birkhoff_pow_closed {n : Nat} {A : Mat n} (hA : IsBirkhoff A) (R : Nat) :
    IsBirkhoff (matPow A R) := by
  induction R with
  | zero => exact birkhoff_id n
  | succ R ih => exact birkhoff_mul_closed hA ih

theorem birkhoff_loop_prod_closed {n : Nat} (layers : List (Mat n)) (R : Nat)
    (hAll : ∀ H, H ∈ layers → IsBirkhoff H) :
    IsBirkhoff (matPow (matProd layers) R) :=
  birkhoff_pow_closed (birkhoff_prod_closed layers hAll) R

/-! ## Section 5: Fiber-Partitioned Birkhoff Sub-Polytope (mHC-4 x BlockDiag4) -/

def IsBlockDiag {n F : Nat} (fiber : Fin n → Fin F) (A : Mat n) : Prop :=
  ∀ i j, fiber i ≠ fiber j → A i j = 0

structure IsFiberBirkhoff {n F : Nat} (fiber : Fin n → Fin F) (A : Mat n) : Prop where
  birkhoff : IsBirkhoff A
  block_diag : IsBlockDiag fiber A

theorem isBlockDiag_id {n F : Nat} (fiber : Fin n → Fin F) :
    IsBlockDiag fiber (matId n) := by
  intro i j hne
  unfold matId
  have hij : i ≠ j := by
    intro heq
    exact hne (congrArg fiber heq)
  simp [hij]

theorem isBlockDiag_transpose {n F : Nat} {fiber : Fin n → Fin F} {A : Mat n}
    (hA : IsBlockDiag fiber A) : IsBlockDiag fiber (matTranspose A) := by
  intro i j hne
  exact hA j i (Ne.symm hne)

theorem isBlockDiag_mul_closed {n F : Nat} {fiber : Fin n → Fin F} {A B : Mat n}
    (hA : IsBlockDiag fiber A) (hB : IsBlockDiag fiber B) :
    IsBlockDiag fiber (matMul A B) := by
  intro i j hne
  unfold matMul
  rw [sumFin_congr (g := fun _ => 0)]
  · exact sumFin_zero
  · intro k
    by_cases hfk : fiber i = fiber k
    · have hkj : fiber k ≠ fiber j := by
        intro heq
        exact hne (Eq.trans hfk heq)
      simp [hB k j hkj, Rat.mul_zero]
    · simp [hA i k hfk, Rat.zero_mul]

theorem isBlockDiag_prod_closed {n F : Nat} (fiber : Fin n → Fin F) (layers : List (Mat n))
    (hAll : ∀ H, H ∈ layers → IsBlockDiag fiber H) :
    IsBlockDiag fiber (matProd layers) := by
  induction layers with
  | nil => exact isBlockDiag_id fiber
  | cons H rest ih =>
    simp only [matProd]
    exact isBlockDiag_mul_closed
      (hAll H (List.mem_cons_self ..))
      (ih (fun K hK => hAll K (List.mem_cons_of_mem H hK)))

theorem isBlockDiag_pow_closed {n F : Nat} {fiber : Fin n → Fin F} {A : Mat n}
    (hA : IsBlockDiag fiber A) (R : Nat) :
    IsBlockDiag fiber (matPow A R) := by
  induction R with
  | zero => exact isBlockDiag_id fiber
  | succ R ih => exact isBlockDiag_mul_closed hA ih

theorem fiberBirkhoff_id {n F : Nat} (fiber : Fin n → Fin F) :
    IsFiberBirkhoff fiber (matId n) where
  birkhoff := birkhoff_id n
  block_diag := isBlockDiag_id fiber

theorem fiberBirkhoff_transpose_closed {n F : Nat} {fiber : Fin n → Fin F} {A : Mat n}
    (hA : IsFiberBirkhoff fiber A) :
    IsFiberBirkhoff fiber (matTranspose A) where
  birkhoff := birkhoff_transpose_closed hA.birkhoff
  block_diag := isBlockDiag_transpose hA.block_diag

theorem fiberBirkhoff_mul_closed {n F : Nat} {fiber : Fin n → Fin F} {A B : Mat n}
    (hA : IsFiberBirkhoff fiber A) (hB : IsFiberBirkhoff fiber B) :
    IsFiberBirkhoff fiber (matMul A B) where
  birkhoff := birkhoff_mul_closed hA.birkhoff hB.birkhoff
  block_diag := isBlockDiag_mul_closed hA.block_diag hB.block_diag

theorem fiberBirkhoff_prod_closed {n F : Nat} (fiber : Fin n → Fin F) (layers : List (Mat n))
    (hAll : ∀ H, H ∈ layers → IsFiberBirkhoff fiber H) :
    IsFiberBirkhoff fiber (matProd layers) where
  birkhoff := birkhoff_prod_closed layers (fun H hH => (hAll H hH).birkhoff)
  block_diag := isBlockDiag_prod_closed fiber layers (fun H hH => (hAll H hH).block_diag)

theorem fiberBirkhoff_loop_prod_closed {n F : Nat} (fiber : Fin n → Fin F)
    (layers : List (Mat n)) (R : Nat)
    (hAll : ∀ H, H ∈ layers → IsFiberBirkhoff fiber H) :
    IsFiberBirkhoff fiber (matPow (matProd layers) R) where
  birkhoff := birkhoff_loop_prod_closed layers R (fun H hH => (hAll H hH).birkhoff)
  block_diag := isBlockDiag_pow_closed
    (isBlockDiag_prod_closed fiber layers (fun H hH => (hAll H hH).block_diag)) R

/-! ## Section 6: Exact l_infinity and l_1 Norm Non-Expansion -/

def l1Norm {n : Nat} (x : Vec n) : Rat :=
  sumFin (fun i => qabs (x i))

theorem birkhoff_linf_entry_bound {n : Nat} {H : Mat n} (hH : IsBirkhoff H)
    {x : Vec n} {M : Rat} (hx : ∀ j, qabs (x j) ≤ M) (i : Fin n) :
    qabs (matVec H x i) ≤ M := by
  unfold matVec
  have h1 : qabs (sumFin (fun j => H i j * x j)) ≤ sumFin (fun j => qabs (H i j * x j)) :=
    sumFin_qabs_le _
  have h2 : sumFin (fun j => qabs (H i j * x j)) = sumFin (fun j => H i j * qabs (x j)) := by
    apply sumFin_congr
    intro j
    exact qabs_mul_of_nonneg_left (hH.nonneg i j)
  have h3 : sumFin (fun j => H i j * qabs (x j)) ≤ sumFin (fun j => H i j * M) := by
    apply sumFin_le
    intro j
    exact Rat.mul_le_mul_of_nonneg_left (hx j) (hH.nonneg i j)
  have h4 : sumFin (fun j => H i j * M) = M := by
    rw [sumFin_mul_right, hH.row_sum_one i, Rat.one_mul]
  exact Rat.le_trans h1 (by rw [h2]; exact Rat.le_trans h3 (by rw [h4]; exact Rat.le_refl))

theorem birkhoff_l1_nonexpansive {n : Nat} {H : Mat n} (hH : IsBirkhoff H) (x : Vec n) :
    l1Norm (matVec H x) ≤ l1Norm x := by
  unfold l1Norm matVec
  have h1 :
      sumFin (fun i => qabs (sumFin (fun j => H i j * x j))) ≤
      sumFin (fun i => sumFin (fun j => H i j * qabs (x j))) := by
    apply sumFin_le
    intro i
    refine Rat.le_trans (sumFin_qabs_le _) ?_
    apply sumFin_le
    intro j
    rw [qabs_mul_of_nonneg_left (hH.nonneg i j)]
    exact Rat.le_refl
  have h2 :
      sumFin (fun i => sumFin (fun j => H i j * qabs (x j))) =
      sumFin (fun j => qabs (x j)) := by
    rw [sumFin_swap]
    apply sumFin_congr
    intro j
    rw [sumFin_mul_right, hH.col_sum_one j, Rat.one_mul]
  rw [← h2]
  exact h1

theorem birkhoff_loop_linf_entry_bound {n : Nat} (layers : List (Mat n)) (R : Nat)
    (hAll : ∀ H, H ∈ layers → IsBirkhoff H)
    {x : Vec n} {M : Rat} (hx : ∀ j, qabs (x j) ≤ M) (i : Fin n) :
    qabs (matVec (matPow (matProd layers) R) x i) ≤ M :=
  birkhoff_linf_entry_bound (birkhoff_loop_prod_closed layers R hAll) hx i

theorem birkhoff_loop_l1_nonexpansive {n : Nat} (layers : List (Mat n)) (R : Nat)
    (hAll : ∀ H, H ∈ layers → IsBirkhoff H) (x : Vec n) :
    l1Norm (matVec (matPow (matProd layers) R) x) ≤ l1Norm x :=
  birkhoff_l1_nonexpansive (birkhoff_loop_prod_closed layers R hAll) x

/-! ## Section 7: Exact 0-Drift Cross-Fiber Isolation & Stop-Grad F -> R Bridge -/

theorem blockDiag_fiber_agree {n F : Nat} {fiber : Fin n → Fin F} {H : Mat n}
    (hH : IsBlockDiag fiber H) (targetFiber : Fin F)
    {x x' : Vec n} (hAgree : ∀ j, fiber j = targetFiber → x j = x' j)
    (i : Fin n) (hi : fiber i = targetFiber) :
    matVec H x i = matVec H x' i := by
  unfold matVec
  apply sumFin_congr
  intro j
  by_cases hj : fiber j = targetFiber
  · rw [hAgree j hj]
  · have hne : fiber i ≠ fiber j := by
      intro heq
      exact hj (Eq.trans heq.symm hi)
    simp [hH i j hne, Rat.zero_mul]

theorem fiberBirkhoff_loop_zero_bleed {n F : Nat} (fiber : Fin n → Fin F)
    (layers : List (Mat n)) (R : Nat)
    (hAll : ∀ H, H ∈ layers → IsFiberBirkhoff fiber H)
    (targetFiber : Fin F)
    {x x' : Vec n} (hAgree : ∀ j, fiber j = targetFiber → x j = x' j)
    (i : Fin n) (hi : fiber i = targetFiber) :
    matVec (matPow (matProd layers) R) x i - matVec (matPow (matProd layers) R) x' i = 0 := by
  have hBD : IsBlockDiag fiber (matPow (matProd layers) R) :=
    (fiberBirkhoff_loop_prod_closed fiber layers R hAll).block_diag
  have hEq := blockDiag_fiber_agree hBD targetFiber hAgree i hi
  rw [hEq, Rat.sub_self]

/--
  Stop-gradient read-only bridge backward theorem:
  Even when a forward layer carries a read-only bridge from fiber `src` to fiber `dst`
  (e.g., Fact `0` -> Reasoning `2`), wrapping the read in `stop_grad` zeros the off-block
  Jacobian entry, so each layer's backward Jacobian `J_bwd` satisfies `IsBlockDiag fiber`.
  Across ANY depth `L` and ANY loop count `R`, a cotangent supported solely on `editedFiber`
  (e.g., Reasoning loss) induces EXACT `0` gradient on every other fiber (Fact, Safety, Glue).
-/
theorem sg_bridge_backward_zero_drift {n F : Nat} (fiber : Fin n → Fin F)
    (bwdJacobians : List (Mat n)) (R : Nat)
    (hBD : ∀ J, J ∈ bwdJacobians → IsBlockDiag fiber J)
    (editedFiber : Fin F) (cotangent : Vec n)
    (hSupp : ∀ j, fiber j ≠ editedFiber → cotangent j = 0)
    (i : Fin n) (hi : fiber i ≠ editedFiber) :
    matVec (matPow (matProd bwdJacobians) R) cotangent i = 0 := by
  have hTotal : IsBlockDiag fiber (matPow (matProd bwdJacobians) R) :=
    isBlockDiag_pow_closed (isBlockDiag_prod_closed fiber bwdJacobians hBD) R
  unfold matVec
  rw [sumFin_congr (g := fun _ => 0)]
  · exact sumFin_zero
  · intro j
    by_cases hj : fiber j = editedFiber
    · have hne : fiber i ≠ fiber j := by
        intro heq
        exact hi (Eq.trans heq hj)
      simp [hTotal i j hne, Rat.zero_mul]
    · simp [hSupp j hj, Rat.mul_zero]

/-! ## Section 8: Concrete BlockDiag4 Instantiation (n = 8 sub-lanes, 4 fibers) -/

/--
  4 canonical fibers with 2 internal Sinkhorn sub-lanes each (total 8 sub-lanes,
  matching 4 x 16 = 64 width with zero extra hidden dimension):
    - lanes 0, 1 -> Fiber 0 (Fact)
    - lanes 2, 3 -> Fiber 1 (Safety)
    - lanes 4, 5 -> Fiber 2 (Reasoning)
    - lanes 6, 7 -> Fiber 3 (Glue)
-/
def fiberOf8 (i : Fin 8) : Fin 4 :=
  ⟨i.val / 2, by omega⟩

/-- Concrete non-identity doubly-stochastic witness in B_2^(+4) subset B_8. -/
def witnessBlockDiag4 : Mat 8 := fun i j =>
  if fiberOf8 i ≠ fiberOf8 j then
    0
  else
    match (fiberOf8 i).val, i.val % 2 == j.val % 2 with
    | 0, true  => mkRat 3 4
    | 0, false => mkRat 1 4
    | 1, true  => mkRat 1 2
    | 1, false => mkRat 1 2
    | 2, true  => mkRat 2 3
    | 2, false => mkRat 1 3
    | _, true  => mkRat 4 5
    | _, false => mkRat 1 5

private theorem forall_fin8 {P : Fin 8 → Prop}
    (h0 : P ⟨0, by omega⟩) (h1 : P ⟨1, by omega⟩)
    (h2 : P ⟨2, by omega⟩) (h3 : P ⟨3, by omega⟩)
    (h4 : P ⟨4, by omega⟩) (h5 : P ⟨5, by omega⟩)
    (h6 : P ⟨6, by omega⟩) (h7 : P ⟨7, by omega⟩) :
    ∀ i : Fin 8, P i := by
  intro ⟨i, hi⟩
  have hcases : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega
  rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact h0
  · exact h1
  · exact h2
  · exact h3
  · exact h4
  · exact h5
  · exact h6
  · exact h7

private theorem mkRat_pair_one (a b : Nat) (d : Nat) (hd : 0 < d) (hab : a + b = d) :
    mkRat (a : Int) d + mkRat (b : Int) d = 1 := by
  have hd_ne : (d : Int) ≠ 0 := Int.ofNat_ne_zero.mpr (Nat.ne_of_gt hd)
  have hcast_eq : ∀ k : Nat, mkRat (k : Int) d = (k : Rat) * (d : Rat)⁻¹ := by
    intro k
    have h1 : mkRat (k : Int) d = Rat.divInt (k : Int) (d : Int) := by
      unfold Rat.divInt
      simp
    rw [h1, Rat.divInt_eq_div, Rat.div_def]
    simp [Rat.intCast_natCast]
  rw [hcast_eq a, hcast_eq b, ← Rat.add_mul]
  have hsum : (a : Rat) + (b : Rat) = (d : Rat) := by
    have : ((a + b : Nat) : Rat) = (d : Rat) := congrArg (fun k : Nat => (k : Rat)) hab
    simpa [Rat.natCast_add] using this
  rw [hsum]
  exact Rat.mul_inv_cancel (d : Rat) (by exact_mod_cast hd_ne)

theorem witnessBlockDiag4_is_fiberBirkhoff :
    IsFiberBirkhoff fiberOf8 witnessBlockDiag4 where
  birkhoff :=
    { nonneg := by
        apply forall_fin8 <;> apply forall_fin8 <;> decide
      row_sum_one := by
        apply forall_fin8 <;> (
          simp only [sumFin, sumAux, witnessBlockDiag4, fiberOf8]
          simp [Rat.zero_add, Rat.add_zero]
          first
            | exact mkRat_pair_one 3 1 4 (by omega) (by omega)
            | exact mkRat_pair_one 1 3 4 (by omega) (by omega)
            | exact mkRat_pair_one 1 1 2 (by omega) (by omega)
            | exact mkRat_pair_one 2 1 3 (by omega) (by omega)
            | exact mkRat_pair_one 1 2 3 (by omega) (by omega)
            | exact mkRat_pair_one 4 1 5 (by omega) (by omega)
            | exact mkRat_pair_one 1 4 5 (by omega) (by omega)
        )
      col_sum_one := by
        apply forall_fin8 <;> (
          simp only [sumFin, sumAux, witnessBlockDiag4, fiberOf8]
          simp [Rat.zero_add, Rat.add_zero]
          first
            | exact mkRat_pair_one 3 1 4 (by omega) (by omega)
            | exact mkRat_pair_one 1 3 4 (by omega) (by omega)
            | exact mkRat_pair_one 1 1 2 (by omega) (by omega)
            | exact mkRat_pair_one 2 1 3 (by omega) (by omega)
            | exact mkRat_pair_one 1 2 3 (by omega) (by omega)
            | exact mkRat_pair_one 4 1 5 (by omega) (by omega)
            | exact mkRat_pair_one 1 4 5 (by omega) (by omega)
        ) }
  block_diag := by
    intro i j hne
    unfold witnessBlockDiag4
    simp [hne]

theorem blockDiag4_witness_non_identity :
    witnessBlockDiag4 ⟨0, by omega⟩ ⟨1, by omega⟩ ≠ 0 := by
  decide

theorem blockDiag4_witness_cross_fiber_zero :
    witnessBlockDiag4 ⟨4, by omega⟩ ⟨0, by omega⟩ = 0 := by
  decide

theorem blockDiag4_loop_witness (R : Nat) :
    IsFiberBirkhoff fiberOf8 (matPow (matProd [witnessBlockDiag4, witnessBlockDiag4]) R) :=
  fiberBirkhoff_loop_prod_closed fiberOf8 [witnessBlockDiag4, witnessBlockDiag4] R (by
    intro H hH
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hH
    cases hH with
    | inl h1 => rw [h1]; exact witnessBlockDiag4_is_fiberBirkhoff
    | inr h2 => rw [h2]; exact witnessBlockDiag4_is_fiberBirkhoff)

/-! ## Section 9: Standard-Axiom Audit -/

#print axioms birkhoff_mul_closed
#print axioms birkhoff_loop_prod_closed
#print axioms fiberBirkhoff_mul_closed
#print axioms fiberBirkhoff_loop_prod_closed
#print axioms birkhoff_linf_entry_bound
#print axioms birkhoff_l1_nonexpansive
#print axioms birkhoff_loop_l1_nonexpansive
#print axioms fiberBirkhoff_loop_zero_bleed
#print axioms sg_bridge_backward_zero_drift
#print axioms witnessBlockDiag4_is_fiberBirkhoff
#print axioms blockDiag4_loop_witness

end MhcBlockDiag4
