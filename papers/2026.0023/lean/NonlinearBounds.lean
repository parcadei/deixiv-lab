/-!
# Exact Rational Nonlinear Building Blocks for 64-Layer Formal Chaining

Proves in pure Lean 4.37.1 (`Init` only, zero `Float`, zero proof escapes,
zero compiler-trust shortcuts, zero custom axioms):
1. Exact weighted Cauchy-Schwarz and rational Minkowski squared triangle inequality over `Rat`.
2. Shifted sector-bounded nonlinearities (`SiLU` incremental slope sector `[-1/10, 11/10]`):
   exact quadratic IQC form, absolute/squared norm bounds, and concrete zero-axiom grid check.
3. Exact Softmax Jacobian `1/2`-Lipschitz quadratic bound for arbitrary dimension `n`, plus
   the tight `p = (1/2, 1/2), v = (1, -1)` witness formally refuting the faulty `1/4` bound,
   and exact convex-hull attention value norm preservation.
4. Exact sphere chord diameter bound, arbitrary-depth and 64-layer `O(L)` additive residual
   state-norm chaining (no `2^64` blowup), and the explicit `KL-FERN` period-2 limit-cycle
   negative control proving bare sphere normalization fails to guarantee contraction.
-/

namespace NonlinearBounds

-- ============================================================================
-- Section 1: Exact Rational Order, Absolute Value, and Finite Summation
-- ============================================================================

/-- Exact finite sum of `f : Fin n → Rat`. -/
def sumFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sumFin (fun i : Fin n => f i.castSucc) + f (Fin.last n)

/-- Exact finite product of `f : Fin n → Rat`. -/
def prodFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 1
  | n + 1, f => prodFin (fun i : Fin n => f i.castSucc) * f (Fin.last n)

/-- Exact finite sum of `f : Fin n → Int`. -/
def sumFinInt : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFinInt (fun i : Fin n => f i.castSucc) + f (Fin.last n)

/-- Exact rational absolute value. -/
def ratAbs (q : Rat) : Rat :=
  if 0 ≤ q then q else -q

/-- Exact vector dot product over `Fin d → Rat`. -/
def dotProd {d : Nat} (u v : Fin d → Rat) : Rat :=
  sumFin (fun i => u i * v i)

/-- Exact squared Euclidean norm over `Fin d → Rat`. -/
def normSq {d : Nat} (u : Fin d → Rat) : Rat :=
  sumFin (fun i => u i * u i)

/-- Exact vector addition over `Fin d → Rat`. -/
def vecAdd {d : Nat} (u v : Fin d → Rat) : Fin d → Rat :=
  fun i => u i + v i

/-- Exact vector subtraction over `Fin d → Rat`. -/
def vecSub {d : Nat} (u v : Fin d → Rat) : Fin d → Rat :=
  fun i => u i - v i

/-- Exact scalar-vector multiplication over `Fin d → Rat`. -/
def vecScale {d : Nat} (s : Rat) (u : Fin d → Rat) : Fin d → Rat :=
  fun i => s * u i

/-- Exact matrix-vector product `(W x)_i = ∑_j W i j * x j`. -/
def matVec {m n : Nat} (W : Fin m → Fin n → Rat) (x : Fin n → Rat) (i : Fin m) : Rat :=
  sumFin (fun j => W i j * x j)

/-- Exact quadratic form `x^T M x`. -/
def quadForm {d : Nat} (M : Fin d → Fin d → Rat) (x : Fin d → Rat) : Rat :=
  sumFin (fun i => sumFin (fun j => x i * M i j * x j))

theorem rat_add_le_add {a b c d : Rat} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  have h1' : a + c ≤ b + c := by
    rw [Rat.add_comm a c, Rat.add_comm b c]
    exact (Rat.add_le_add_left (c := c)).mpr h1
  have h2' : b + c ≤ b + d := (Rat.add_le_add_left (c := b)).mpr h2
  exact Rat.le_trans h1' h2'

theorem rat_add_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  have h := rat_add_le_add ha hb
  have h0 : (0 : Rat) + 0 = 0 := by grind
  rw [h0] at h
  exact h

theorem rat_sub_nonneg_of_le {a b : Rat} (h : a ≤ b) : 0 ≤ b - a :=
  (Rat.le_iff_sub_nonneg a b).mp h

theorem rat_le_of_sub_nonneg {a b : Rat} (h : 0 ≤ b - a) : a ≤ b :=
  (Rat.le_iff_sub_nonneg a b).mpr h

theorem rat_neg_nonneg_of_le_zero {a : Rat} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 : 0 ≤ 0 - a := rat_sub_nonneg_of_le h
  have h2 : (0 : Rat) - a = -a := by grind
  rw [h2] at h1
  exact h1

theorem rat_le_zero_of_neg_nonneg {a : Rat} (h : 0 ≤ -a) : a ≤ 0 := by
  apply rat_le_of_sub_nonneg
  have h2 : (0 : Rat) - a = -a := by grind
  rw [h2]
  exact h

theorem rat_mul_le_mul_of_nonneg_right {a b c : Rat} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  rw [Rat.mul_comm a c, Rat.mul_comm b c]
  exact Rat.mul_le_mul_of_nonneg_left hab hc

theorem rat_sq_nonneg (a : Rat) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Rat.mul_nonneg h h
  · have hlt : a < 0 := Rat.not_le.mp h
    have hna : 0 ≤ -a := rat_neg_nonneg_of_le_zero (Rat.le_of_lt hlt)
    have hmul : 0 ≤ (-a) * (-a) := Rat.mul_nonneg hna hna
    have heq : (-a) * (-a) = a * a := by grind
    rw [heq] at hmul
    exact hmul

theorem rat_mul_nonneg_of_nonpos {a b : Rat} (ha : a ≤ 0) (hb : b ≤ 0) : 0 ≤ a * b := by
  have hna : 0 ≤ -a := rat_neg_nonneg_of_le_zero ha
  have hnb : 0 ≤ -b := rat_neg_nonneg_of_le_zero hb
  have hm := Rat.mul_nonneg hna hnb
  have heq : (-a) * (-b) = a * b := by grind
  rw [heq] at hm
  exact hm

theorem rat_ne_zero_of_pos {a : Rat} (h : 0 < a) : a ≠ 0 := by
  intro heq
  rw [heq] at h
  exact Rat.lt_irrefl h

theorem rat_lt_of_le_of_lt {a b c : Rat} (hab : a ≤ b) (hbc : b < c) : a < c := by
  have hle : a ≤ c := Rat.le_trans hab (Rat.le_of_lt hbc)
  by_cases hlt : a < c
  · exact hlt
  · have hge : c ≤ a := Rat.not_lt.mp hlt
    have heq : a = c := Rat.le_antisymm hle hge
    rw [heq] at hab
    have hcb : b = c := Rat.le_antisymm (Rat.le_of_lt hbc) hab
    rw [hcb] at hbc
    exact absurd hbc Rat.lt_irrefl

theorem rat_lt_of_lt_of_le {a b c : Rat} (hab : a < b) (hbc : b ≤ c) : a < c := by
  have hle : a ≤ c := Rat.le_trans (Rat.le_of_lt hab) hbc
  by_cases hlt : a < c
  · exact hlt
  · have hge : c ≤ a := Rat.not_lt.mp hlt
    have heq : a = c := Rat.le_antisymm hle hge
    rw [heq] at hab
    have hcb : c = b := Rat.le_antisymm (Rat.le_of_lt hab) hbc
    rw [hcb] at hab
    exact absurd hab Rat.lt_irrefl

theorem rat_inv_nonneg {a : Rat} (ha : 0 < a) : 0 ≤ a⁻¹ := by
  by_cases h : 0 ≤ a⁻¹
  · exact h
  · have hlt : a⁻¹ < 0 := Rat.not_le.mp h
    have hneg : 0 ≤ -a⁻¹ := rat_neg_nonneg_of_le_zero (Rat.le_of_lt hlt)
    have hm : 0 ≤ a * (-a⁻¹) := Rat.mul_nonneg (Rat.le_of_lt ha) hneg
    have hne : a ≠ 0 := rat_ne_zero_of_pos ha
    have heq : a * (-a⁻¹) = -(a * a⁻¹) := by grind
    rw [heq, Rat.mul_inv_cancel a hne] at hm
    have hbad : (0 : Rat) ≤ -1 := hm
    grind

theorem rat_le_of_mul_le_of_pos {a b c : Rat} (hc : 0 < c) (h : c * a ≤ c * b) : a ≤ b := by
  have hinv : 0 ≤ c⁻¹ := rat_inv_nonneg hc
  have hm := Rat.mul_le_mul_of_nonneg_left h hinv
  have hne : c ≠ 0 := rat_ne_zero_of_pos hc
  have hl : c⁻¹ * (c * a) = (c⁻¹ * c) * a := by grind
  have hr : c⁻¹ * (c * b) = (c⁻¹ * c) * b := by grind
  rw [hl, hr, Rat.inv_mul_cancel c hne, Rat.one_mul, Rat.one_mul] at hm
  exact hm

theorem ratAbs_nonneg (a : Rat) : 0 ≤ ratAbs a := by
  unfold ratAbs
  split
  · assumption
  · rename_i h
    exact rat_neg_nonneg_of_le_zero (Rat.le_of_lt (Rat.not_le.mp h))

theorem ratAbs_of_nonneg {a : Rat} (h : 0 ≤ a) : ratAbs a = a := by
  unfold ratAbs
  simp [h]

theorem ratAbs_of_neg {a : Rat} (h : ¬ 0 ≤ a) : ratAbs a = -a := by
  unfold ratAbs
  simp [h]

theorem ratAbs_of_nonpos {a : Rat} (h : a ≤ 0) : ratAbs a = -a := by
  by_cases h0 : 0 ≤ a
  · have ha : a = 0 := Rat.le_antisymm h h0
    rw [ha]
    decide
  · exact ratAbs_of_neg h0

theorem le_ratAbs (a : Rat) : a ≤ ratAbs a := by
  by_cases h : 0 ≤ a
  · rw [ratAbs_of_nonneg h]; exact Rat.le_refl
  · rw [ratAbs_of_neg h]
    have hlt : a < 0 := Rat.not_le.mp h
    have hna : 0 ≤ -a := rat_neg_nonneg_of_le_zero (Rat.le_of_lt hlt)
    exact Rat.le_trans (Rat.le_of_lt hlt) hna

theorem neg_le_ratAbs (a : Rat) : -a ≤ ratAbs a := by
  by_cases h : 0 ≤ a
  · rw [ratAbs_of_nonneg h]
    have hna : -a ≤ 0 := by
      apply rat_le_of_sub_nonneg
      have heq : (0 : Rat) - (-a) = a := by grind
      rw [heq]; exact h
    exact Rat.le_trans hna h
  · rw [ratAbs_of_neg h]; exact Rat.le_refl

theorem ratAbs_le_iff {a b : Rat} : ratAbs a ≤ b ↔ (-b ≤ a ∧ a ≤ b) := by
  constructor
  · intro h
    constructor
    · have h1 := neg_le_ratAbs a
      have h2 : -a ≤ b := Rat.le_trans h1 h
      apply rat_le_of_sub_nonneg
      have h3 := rat_sub_nonneg_of_le h2
      have heq : a - (-b) = b - (-a) := by grind
      rw [heq]; exact h3
    · exact Rat.le_trans (le_ratAbs a) h
  · intro ⟨hlo, hhi⟩
    by_cases h : 0 ≤ a
    · rw [ratAbs_of_nonneg h]; exact hhi
    · rw [ratAbs_of_neg h]
      apply rat_le_of_sub_nonneg
      have h1 := rat_sub_nonneg_of_le hlo
      have heq : b - (-a) = a - (-b) := by grind
      rw [heq]; exact h1

theorem ratAbs_sq (a : Rat) : ratAbs a * ratAbs a = a * a := by
  by_cases h : 0 ≤ a
  · rw [ratAbs_of_nonneg h]
  · rw [ratAbs_of_neg h]; grind

theorem ratAbs_mul (a b : Rat) : ratAbs (a * b) = ratAbs a * ratAbs b := by
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · rw [ratAbs_of_nonneg ha, ratAbs_of_nonneg hb, ratAbs_of_nonneg (Rat.mul_nonneg ha hb)]
  · have hnb : b ≤ 0 := Rat.le_of_lt (Rat.not_le.mp hb)
    have hnp : a * b ≤ 0 := by
      have hm := Rat.mul_nonneg ha (rat_neg_nonneg_of_le_zero hnb)
      have heq : a * (-b) = -(a * b) := by grind
      rw [heq] at hm
      exact rat_le_zero_of_neg_nonneg hm
    rw [ratAbs_of_nonneg ha, ratAbs_of_neg hb, ratAbs_of_nonpos hnp]; grind
  · have hna : a ≤ 0 := Rat.le_of_lt (Rat.not_le.mp ha)
    have hnp : a * b ≤ 0 := by
      have hm := Rat.mul_nonneg (rat_neg_nonneg_of_le_zero hna) hb
      have heq : (-a) * b = -(a * b) := by grind
      rw [heq] at hm
      exact rat_le_zero_of_neg_nonneg hm
    rw [ratAbs_of_neg ha, ratAbs_of_nonneg hb, ratAbs_of_nonpos hnp]; grind
  · have hna : a ≤ 0 := Rat.le_of_lt (Rat.not_le.mp ha)
    have hnb : b ≤ 0 := Rat.le_of_lt (Rat.not_le.mp hb)
    have hnn : 0 ≤ a * b := rat_mul_nonneg_of_nonpos hna hnb
    rw [ratAbs_of_neg ha, ratAbs_of_neg hb, ratAbs_of_nonneg hnn]; grind

theorem ratAbs_add_le (a b : Rat) : ratAbs (a + b) ≤ ratAbs a + ratAbs b := by
  apply ratAbs_le_iff.mpr
  constructor
  · have ha := (ratAbs_le_iff.mp (Rat.le_refl (a := ratAbs a))).1
    have hb := (ratAbs_le_iff.mp (Rat.le_refl (a := ratAbs b))).1
    have h := rat_add_le_add ha hb
    have heq : -(ratAbs a + ratAbs b) = -ratAbs a + -ratAbs b := by grind
    rw [heq]; exact h
  · exact rat_add_le_add (le_ratAbs a) (le_ratAbs b)

theorem rat_sq_le_sq_of_abs_le {a b : Rat} (h : ratAbs a ≤ b) : a * a ≤ b * b := by
  have ha0 : 0 ≤ ratAbs a := ratAbs_nonneg a
  have hb0 : 0 ≤ b := Rat.le_trans ha0 h
  have h1 : ratAbs a * ratAbs a ≤ b * ratAbs a := rat_mul_le_mul_of_nonneg_right h ha0
  have h2 : b * ratAbs a ≤ b * b := Rat.mul_le_mul_of_nonneg_left h hb0
  rw [← ratAbs_sq a]
  exact Rat.le_trans h1 h2

theorem rat_le_of_sq_le_sq {a b : Rat} (hb : 0 ≤ b) (h : a * a ≤ b * b) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have hgt : b < a := Rat.not_le.mp hle
    have hsub : 0 < a - b := (Rat.lt_iff_sub_pos b a).mp hgt
    have hsum : 0 < a + b := by
      have hba : 0 < a := rat_lt_of_le_of_lt hb hgt
      have hle2 : a ≤ a + b := by
        have h2 := rat_add_le_add (Rat.le_refl (a := a)) hb
        have heq : a + 0 = a := by grind
        rw [heq] at h2; exact h2
      exact rat_lt_of_lt_of_le hba hle2
    have hprod : 0 < (a - b) * (a + b) := Rat.mul_pos hsub hsum
    have heq : (a - b) * (a + b) = a * a - b * b := by grind
    rw [heq] at hprod
    have hnonpos : a * a - b * b ≤ 0 := by
      have hs := rat_sub_nonneg_of_le h
      have h2 : -(a * a - b * b) = b * b - a * a := by grind
      exact rat_le_zero_of_neg_nonneg (by rw [h2]; exact hs)
    exact absurd (rat_lt_of_lt_of_le hprod hnonpos) (Rat.lt_irrefl)

theorem sumFin_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem sumFin_zero {n : Nat} : sumFin (fun _ : Fin n => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih]; grind

theorem sumFin_eq_zero_of_all_zero {n : Nat} (f : Fin n → Rat) (h : ∀ i, f i = 0) :
    sumFin f = 0 := by
  rw [sumFin_congr h, sumFin_zero]

theorem sumFin_add {n : Nat} (f g : Fin n → Rat) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction n with
  | zero => simp only [sumFin]; grind
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    grind

theorem sumFin_sub {n : Nat} (f g : Fin n → Rat) :
    sumFin (fun i => f i - g i) = sumFin f - sumFin g := by
  induction n with
  | zero => simp only [sumFin]; grind
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    grind

theorem sumFin_neg {n : Nat} (f : Fin n → Rat) :
    sumFin (fun i => -(f i)) = -(sumFin f) := by
  induction n with
  | zero => simp only [sumFin]; grind
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc)]
    grind

theorem sumFin_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  induction n with
  | zero => simp only [sumFin]; grind
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc)]
    grind

theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  induction n with
  | zero => simp only [sumFin]; grind
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => f i.castSucc)]
    grind

theorem sumFin_nonneg {n : Nat} {f : Fin n → Rat} (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin f := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    simp only [sumFin]
    exact rat_add_nonneg (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem sumFin_le_sumFin {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i ≤ g i) :
    sumFin f ≤ sumFin g := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    simp only [sumFin]
    exact rat_add_le_add (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem sumFin_abs_le {n : Nat} (f : Fin n → Rat) :
    ratAbs (sumFin f) ≤ sumFin (fun i => ratAbs (f i)) := by
  induction n with
  | zero => simp [sumFin, ratAbs]
  | succ n ih =>
    simp only [sumFin]
    have h1 := ratAbs_add_le (sumFin (fun i : Fin n => f i.castSucc)) (f (Fin.last n))
    have h2 := rat_add_le_add (ih (fun i => f i.castSucc)) (Rat.le_refl (a := ratAbs (f (Fin.last n))))
    exact Rat.le_trans h1 h2

theorem sumFin_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) =
      sumFin (fun j => sumFin (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumFin]
    exact sumFin_zero.symm
  | succ m ih =>
    simp only [sumFin]
    rw [ih (fun i j => f i.castSucc j), ← sumFin_add]

theorem sumFin_split_diag {n : Nat} (f : Fin n → Rat) (k : Fin n) :
    sumFin f = f k + sumFin (fun j => if k = j then 0 else f j) := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [sumFin]
    by_cases hlast : k.val = n
    · have hk : k = Fin.last n := Fin.ext hlast
      subst hk
      have hne : ∀ j : Fin n, ¬ (Fin.last n = j.castSucc) := fun j h => by
        have := congrArg Fin.val h
        dsimp [Fin.last, Fin.castSucc] at this
        omega
      have hsum : sumFin (fun j : Fin n => if Fin.last n = j.castSucc then (0 : Rat) else f j.castSucc) =
          sumFin (fun j : Fin n => f j.castSucc) :=
        sumFin_congr (fun j => by simp [hne j])
      rw [hsum]
      simp only [↓reduceIte]
      grind
    · have hlt : k.val < n := by omega
      let k' : Fin n := ⟨k.val, hlt⟩
      have hk : k = k'.castSucc := Fin.ext rfl
      rw [hk]
      have hne_last : ¬ (k'.castSucc = Fin.last n) := fun h => by
        have := congrArg Fin.val h
        dsimp [Fin.last, Fin.castSucc, k'] at this
        omega
      have hcast_eq : ∀ j : Fin n, (k'.castSucc = j.castSucc) ↔ (k' = j) := fun j => by
        constructor
        · intro h; apply Fin.ext; have := congrArg Fin.val h; simpa using this
        · intro h; rw [h]
      have hinner : sumFin (fun j : Fin n => if k'.castSucc = j.castSucc then (0 : Rat) else f j.castSucc) =
          sumFin (fun j : Fin n => if k' = j then (0 : Rat) else f j.castSucc) :=
        sumFin_congr (fun j => by by_cases h : k' = j <;> simp [hcast_eq j, h])
      rw [hinner]
      simp only [hne_last, ↓reduceIte]
      have hih := ih (fun j => f j.castSucc) k'
      rw [hih]
      grind

theorem sumFinInt_cast {n : Nat} (f : Fin n → Int) :
    (sumFinInt f : Rat) = sumFin (fun i => (f i : Rat)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFinInt, sumFin, Rat.intCast_add]
    rw [ih (fun i => f i.castSucc)]

theorem normSq_nonneg {d : Nat} (u : Fin d → Rat) : 0 ≤ normSq u :=
  sumFin_nonneg (fun i => rat_sq_nonneg (u i))

theorem prodFin_nonneg {n : Nat} {f : Fin n → Rat} (h : ∀ i, 0 ≤ f i) : 0 ≤ prodFin f := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    simp only [prodFin]
    exact Rat.mul_nonneg (ih (fun i => h i.castSucc)) (h (Fin.last n))

theorem prodFin_le_one {n : Nat} {f : Fin n → Rat} (h0 : ∀ i, 0 ≤ f i) (h1 : ∀ i, f i ≤ 1) :
    prodFin f ≤ 1 := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    simp only [prodFin]
    have hp0 : 0 ≤ prodFin (fun i : Fin n => f i.castSucc) :=
      prodFin_nonneg (fun i => h0 i.castSucc)
    have hp1 : prodFin (fun i : Fin n => f i.castSucc) ≤ 1 :=
      ih (fun i => h0 i.castSucc) (fun i => h1 i.castSucc)
    have hstep1 : prodFin (fun i : Fin n => f i.castSucc) * f (Fin.last n) ≤
        prodFin (fun i : Fin n => f i.castSucc) * 1 :=
      Rat.mul_le_mul_of_nonneg_left (h1 (Fin.last n)) hp0
    have hmul1 : prodFin (fun i : Fin n => f i.castSucc) * 1 =
        prodFin (fun i : Fin n => f i.castSucc) := by grind
    rw [hmul1] at hstep1
    exact Rat.le_trans hstep1 hp1

-- ============================================================================
-- Section 2: Weighted Cauchy-Schwarz & Exact Rational Minkowski Triangle Bound
-- ============================================================================

/-- Exact weighted Cauchy-Schwarz over `Rat` (proved by double-sum Lagrange identity,
requiring zero square roots and zero classical axioms). -/
theorem weighted_cauchy_schwarz {n : Nat} (w a b : Fin n → Rat) (hw : ∀ i, 0 ≤ w i) :
    sumFin (fun i => w i * a i * b i) * sumFin (fun i => w i * a i * b i) ≤
      sumFin (fun i => w i * (a i * a i)) * sumFin (fun i => w i * (b i * b i)) := by
  have hlag : 0 ≤ sumFin (fun i => sumFin (fun j =>
      w i * w j * ((a i * b j - a j * b i) * (a i * b j - a j * b i)))) := by
    refine sumFin_nonneg (fun i => sumFin_nonneg (fun j => ?_))
    exact Rat.mul_nonneg (Rat.mul_nonneg (hw i) (hw j)) (rat_sq_nonneg _)
  have hexpand : sumFin (fun i => sumFin (fun j =>
        w i * w j * ((a i * b j - a j * b i) * (a i * b j - a j * b i)))) =
      2 * (sumFin (fun i => w i * (a i * a i)) * sumFin (fun j => w j * (b j * b j)) -
           sumFin (fun i => w i * a i * b i) * sumFin (fun j => w j * a j * b j)) := by
    have hsplit : sumFin (fun i => sumFin (fun j =>
          w i * w j * ((a i * b j - a j * b i) * (a i * b j - a j * b i)))) =
        sumFin (fun i => sumFin (fun j => (w i * (a i * a i)) * (w j * (b j * b j)))) +
        sumFin (fun i => sumFin (fun j => (w i * (b i * b i)) * (w j * (a j * a j)))) -
        2 * sumFin (fun i => sumFin (fun j => (w i * a i * b i) * (w j * a j * b j))) := by
      rw [← sumFin_mul_left]
      have hstep : sumFin (fun i => sumFin (fun j => (w i * (a i * a i)) * (w j * (b j * b j)))) +
          sumFin (fun i => sumFin (fun j => (w i * (b i * b i)) * (w j * (a j * a j)))) -
          sumFin (fun i => 2 * sumFin (fun j => (w i * a i * b i) * (w j * a j * b j))) =
          sumFin (fun i => sumFin (fun j =>
            (w i * (a i * a i)) * (w j * (b j * b j)) +
            (w i * (b i * b i)) * (w j * (a j * a j)) -
            2 * ((w i * a i * b i) * (w j * a j * b j)))) := by
        rw [← sumFin_add, ← sumFin_sub]
        refine sumFin_congr (fun i => ?_)
        rw [← sumFin_add, ← sumFin_mul_left, ← sumFin_sub]
      rw [hstep]
      refine sumFin_congr (fun i => sumFin_congr (fun j => ?_))
      grind
    have hfact1 : sumFin (fun i => sumFin (fun j => (w i * (a i * a i)) * (w j * (b j * b j)))) =
        sumFin (fun i => w i * (a i * a i)) * sumFin (fun j => w j * (b j * b j)) := by
      rw [← sumFin_mul_right]
      refine sumFin_congr (fun i => ?_)
      rw [← sumFin_mul_left]
    have hfact2 : sumFin (fun i => sumFin (fun j => (w i * (b i * b i)) * (w j * (a j * a j)))) =
        sumFin (fun i => w i * (b i * b i)) * sumFin (fun j => w j * (a j * a j)) := by
      rw [← sumFin_mul_right]
      refine sumFin_congr (fun i => ?_)
      rw [← sumFin_mul_left]
    have hfact3 : sumFin (fun i => sumFin (fun j => (w i * a i * b i) * (w j * a j * b j))) =
        sumFin (fun i => w i * a i * b i) * sumFin (fun j => w j * a j * b j) := by
      rw [← sumFin_mul_right]
      refine sumFin_congr (fun i => ?_)
      rw [← sumFin_mul_left]
    rw [hsplit, hfact1, hfact2, hfact3]
    grind
  rw [hexpand] at hlag
  apply rat_le_of_sub_nonneg
  have hhalf : 0 ≤ (1 / 2 : Rat) := by grind
  have hm := Rat.mul_nonneg hhalf hlag
  have hsimp : (1 / 2 : Rat) * (2 * (sumFin (fun i => w i * (a i * a i)) *
      sumFin (fun j => w j * (b j * b j)) -
      sumFin (fun i => w i * a i * b i) * sumFin (fun j => w j * a j * b j))) =
      sumFin (fun i => w i * (a i * a i)) * sumFin (fun j => w j * (b j * b j)) -
      sumFin (fun i => w i * a i * b i) * sumFin (fun j => w j * a j * b j) := by grind
  rw [hsimp] at hm
  exact hm

/-- Unweighted Cauchy-Schwarz over `Fin d → Rat`. -/
theorem cauchy_schwarz_sq {d : Nat} (a b : Fin d → Rat) :
    dotProd a b * dotProd a b ≤ normSq a * normSq b := by
  have h := weighted_cauchy_schwarz (fun _ : Fin d => (1 : Rat)) a b (fun _ => by decide)
  have h1 : sumFin (fun i => (1 : Rat) * a i * b i) = dotProd a b := by
    unfold dotProd; refine sumFin_congr (fun i => by grind)
  have h2 : sumFin (fun i => (1 : Rat) * (a i * a i)) = normSq a := by
    unfold normSq; refine sumFin_congr (fun i => by grind)
  have h3 : sumFin (fun i => (1 : Rat) * (b i * b i)) = normSq b := by
    unfold normSq; refine sumFin_congr (fun i => by grind)
  rw [h1, h2, h3] at h
  exact h

/-- Exact squared Euclidean expansion `‖a + b‖_2^2 = ‖a‖_2^2 + 2 ⟨a, b⟩ + ‖b‖_2^2`. -/
theorem normSq_vecAdd_expand {d : Nat} (a b : Fin d → Rat) :
    normSq (vecAdd a b) = normSq a + 2 * dotProd a b + normSq b := by
  unfold normSq dotProd vecAdd
  rw [← sumFin_mul_left, ← sumFin_add, ← sumFin_add]
  refine sumFin_congr (fun i => by grind)

/-- Exact squared Euclidean expansion `‖a - b‖_2^2 = ‖a‖_2^2 - 2 ⟨a, b⟩ + ‖b‖_2^2`. -/
theorem normSq_vecSub_expand {d : Nat} (a b : Fin d → Rat) :
    normSq (vecSub a b) = normSq a - 2 * dotProd a b + normSq b := by
  unfold normSq dotProd vecSub
  rw [← sumFin_mul_left, ← sumFin_sub, ← sumFin_add]
  refine sumFin_congr (fun i => by grind)

/-- Exact rational Minkowski squared triangle inequality (zero square roots):
`‖a‖_2^2 ≤ A^2`, `‖b‖_2^2 ≤ B^2`, `0 ≤ A`, `0 ≤ B` implies `‖a + b‖_2^2 ≤ (A + B)^2`. -/
theorem normSq_add_le_sq {d : Nat} (a b : Fin d → Rat) (A B : Rat)
    (ha : normSq a ≤ A * A) (hb : normSq b ≤ B * B) (hA : 0 ≤ A) (hB : 0 ≤ B) :
    normSq (vecAdd a b) ≤ (A + B) * (A + B) := by
  have hcs : dotProd a b * dotProd a b ≤ normSq a * normSq b := cauchy_schwarz_sq a b
  have hprod : normSq a * normSq b ≤ (A * B) * (A * B) := by
    have h1 : normSq a * normSq b ≤ (A * A) * normSq b :=
      rat_mul_le_mul_of_nonneg_right ha (normSq_nonneg b)
    have h2 : (A * A) * normSq b ≤ (A * A) * (B * B) :=
      Rat.mul_le_mul_of_nonneg_left hb (rat_sq_nonneg A)
    have h3 : (A * A) * (B * B) = (A * B) * (A * B) := by grind
    rw [← h3]
    exact Rat.le_trans h1 h2
  have hdot : dotProd a b ≤ A * B :=
    rat_le_of_sq_le_sq (Rat.mul_nonneg hA hB) (Rat.le_trans hcs hprod)
  rw [normSq_vecAdd_expand]
  have h2dot : 2 * dotProd a b ≤ 2 * (A * B) :=
    Rat.mul_le_mul_of_nonneg_left hdot (by decide)
  have hsum := rat_add_le_add (rat_add_le_add ha h2dot) hb
  have hrhs : A * A + 2 * (A * B) + B * B = (A + B) * (A + B) := by grind
  rw [hrhs] at hsum
  exact hsum

-- ============================================================================
-- Section 3: Exact Shifted Sector-Bounded Nonlinearities (SiLU / GELU)
-- ============================================================================

/-- Exact algebraic sector predicate `[α, β]` for input `u` and output `y` (or incremental
differences `Δu, Δy`): `(y - α * u) * (β * u - y) ≥ 0`. -/
def InSector (α β u y : Rat) : Prop :=
  0 ≤ (y - α * u) * (β * u - y)

/-- Theorem 3.1: Exact sector inequality implies the exact quadratic IQC form
`y^2 - (α + β) u y + α β u^2 ≤ 0`. -/
theorem sector_implies_iqc_quadratic {α β u y : Rat} (h : InSector α β u y) :
    y * y - (α + β) * u * y + α * β * (u * u) ≤ 0 := by
  unfold InSector at h
  apply rat_le_zero_of_neg_nonneg
  have heq : -(y * y - (α + β) * u * y + α * β * (u * u)) =
      (y - α * u) * (β * u - y) := by grind
  rw [heq]
  exact h

/-- Helper: sector containment implies `α * u ≤ y ≤ β * u` when `0 ≤ u` and `α ≤ β`. -/
theorem sector_interval_of_nonneg {α β u y : Rat} (hαβ : α ≤ β) (hu : 0 ≤ u)
    (h : InSector α β u y) : α * u ≤ y ∧ y ≤ β * u := by
  unfold InSector at h
  have hord : α * u ≤ β * u := rat_mul_le_mul_of_nonneg_right hαβ hu
  by_cases h1 : α * u ≤ y
  · constructor
    · exact h1
    · by_cases h2 : y ≤ β * u
      · exact h2
      · have hgt : β * u < y := Rat.not_le.mp h2
        have hpos1 : 0 < y - α * u := by
          have hlt : α * u < y := rat_lt_of_le_of_lt hord hgt
          exact (Rat.lt_iff_sub_pos (α * u) y).mp hlt
        have hpos2 : 0 < y - β * u := (Rat.lt_iff_sub_pos (β * u) y).mp hgt
        have hmul : 0 < (y - α * u) * (y - β * u) := Rat.mul_pos hpos1 hpos2
        have hneg : (y - α * u) * (β * u - y) = -((y - α * u) * (y - β * u)) := by grind
        rw [hneg] at h
        have hnp : (y - α * u) * (y - β * u) ≤ 0 := rat_le_zero_of_neg_nonneg h
        exact absurd (rat_lt_of_lt_of_le hmul hnp) (Rat.lt_irrefl)
  · have hlt1 : y < α * u := Rat.not_le.mp h1
    have hlt2 : y < β * u := rat_lt_of_lt_of_le hlt1 hord
    have hpos1 : 0 < α * u - y := (Rat.lt_iff_sub_pos y (α * u)).mp hlt1
    have hpos2 : 0 < β * u - y := (Rat.lt_iff_sub_pos y (β * u)).mp hlt2
    have hmul : 0 < (α * u - y) * (β * u - y) := Rat.mul_pos hpos1 hpos2
    have hneg : (y - α * u) * (β * u - y) = -((α * u - y) * (β * u - y)) := by grind
    rw [hneg] at h
    have hnp : (α * u - y) * (β * u - y) ≤ 0 := rat_le_zero_of_neg_nonneg h
    exact absurd (rat_lt_of_lt_of_le hmul hnp) (Rat.lt_irrefl)

/-- Theorem 3.2: Sector containment in `[α, β] ⊆ [-M, M]` implies exact Lipschitz-equivalent
magnitude bound `|y| ≤ M * |u|`. -/
theorem sector_implies_abs_bound {α β M u y : Rat} (hαβ : α ≤ β)
    (hlo : -M ≤ α) (hhi : β ≤ M) (h : InSector α β u y) :
    ratAbs y ≤ M * ratAbs u := by
  by_cases hu : 0 ≤ u
  · have ⟨h1, h2⟩ := sector_interval_of_nonneg hαβ hu h
    rw [ratAbs_of_nonneg hu]
    apply ratAbs_le_iff.mpr
    constructor
    · have hlow := rat_mul_le_mul_of_nonneg_right hlo hu
      have heq : -(M * u) = (-M) * u := by grind
      rw [heq]; exact Rat.le_trans hlow h1
    · exact Rat.le_trans h2 (rat_mul_le_mul_of_nonneg_right hhi hu)
  · have hnu : 0 ≤ -u := rat_neg_nonneg_of_le_zero (Rat.le_of_lt (Rat.not_le.mp hu))
    have hneg : InSector α β (-u) (-y) := by
      unfold InSector at h ⊢
      have heq : (-y - α * -u) * (β * -u - -y) = (y - α * u) * (β * u - y) := by grind
      rw [heq]; exact h
    have ⟨h1, h2⟩ := sector_interval_of_nonneg hαβ hnu hneg
    rw [ratAbs_of_neg hu]
    apply ratAbs_le_iff.mpr
    constructor
    · have hhigh := rat_mul_le_mul_of_nonneg_right hhi hnu
      have hny : -y ≤ M * (-u) := Rat.le_trans h2 hhigh
      apply rat_le_of_sub_nonneg
      have hs := rat_sub_nonneg_of_le hny
      have heq : y - -(M * (-u)) = M * (-u) - (-y) := by grind
      rw [heq]; exact hs
    · have hlow := rat_mul_le_mul_of_nonneg_right hlo hnu
      have hny : (-M) * (-u) ≤ -y := Rat.le_trans hlow h1
      apply rat_le_of_sub_nonneg
      have hs := rat_sub_nonneg_of_le hny
      have heq : M * (-u) - y = -y - (-M) * (-u) := by grind
      rw [heq]; exact hs

/-- Theorem 3.3: Sector containment in `[α, β] ⊆ [-M, M]` implies exact squared norm bound
`y^2 ≤ M^2 * u^2`. -/
theorem sector_implies_sq_bound {α β M u y : Rat} (hαβ : α ≤ β)
    (hlo : -M ≤ α) (hhi : β ≤ M) (h : InSector α β u y) :
    y * y ≤ (M * M) * (u * u) := by
  have habs := sector_implies_abs_bound hαβ hlo hhi h
  have hsq := rat_sq_le_sq_of_abs_le habs
  have heq : (M * ratAbs u) * (M * ratAbs u) = (M * M) * (ratAbs u * ratAbs u) := by grind
  rw [heq, ratAbs_sq u] at hsq
  exact hsq

/-- Exact SiLU global incremental sector `[-1/10, 11/10]` specialization (`M = 11/10`). -/
theorem silu_sector_bounds {u y : Rat} (h : InSector (-1 / 10 : Rat) (11 / 10 : Rat) u y) :
    y * y - u * y - (11 / 100 : Rat) * (u * u) ≤ 0 ∧
      ratAbs y ≤ (11 / 10 : Rat) * ratAbs u ∧
      y * y ≤ (121 / 100 : Rat) * (u * u) := by
  have hiqc := sector_implies_iqc_quadratic h
  have habs := sector_implies_abs_bound (M := (11 / 10 : Rat))
    (by grind) (by grind) (by grind) h
  have hsq := sector_implies_sq_bound (M := (11 / 10 : Rat))
    (by grind) (by grind) (by grind) h
  refine ⟨?_, habs, ?_⟩
  · have heq : y * y - u * y - (11 / 100 : Rat) * (u * u) =
        y * y - ((-1 / 10 : Rat) + (11 / 10 : Rat)) * u * y +
        ((-1 / 10 : Rat) * (11 / 10 : Rat)) * (u * u) := by grind
    rw [heq]; exact hiqc
  · have heq : (121 / 100 : Rat) = (11 / 10 : Rat) * (11 / 10 : Rat) := by grind
    rw [heq]; exact hsq

/-- Scaled-integer sector check (`1000 * y` vs `1000 * u` in `[-1/10, 11/10]`):
`(10 * y - (-u)) * (11 * u - 10 * y) ≥ 0`, pure zero-axiom integer check. -/
def checkSiluSectorScaled (uScaled yScaled : Int) : Bool :=
  decide (0 ≤ (10 * yScaled + uScaled) * (11 * uScaled - 10 * yScaled))

/-- 21-point live rational grid witness of exact SiLU values `(1000*x, round(1000*SiLU(x)))`
and exact incremental secants across `x ∈ [-5, 5]` (step `0.5`), verifying both function
sector and consecutive incremental slope containment inside `[-1/10, 11/10]`. -/
def siluLiveGridScaled : List (Int × Int) :=
  [ (-5000, -33), (-4500, -49), (-4000, -72), (-3500, -103), (-3000, -142),
    (-2500, -190), (-2000, -238), (-1500, -274), (-1000, -269), (-500, -189),
    (0, 0), (500, 311), (1000, 731), (1500, 1226), (2000, 1762),
    (2500, 2310), (3000, 2858), (3500, 3397), (4000, 3928), (4500, 4451), (5000, 4967) ]

def checkSiluGridPairs : List (Int × Int) → Bool
  | [] => true
  | [(u, y)] => checkSiluSectorScaled u y
  | (u1, y1) :: (u2, y2) :: rest =>
    checkSiluSectorScaled u1 y1 &&
    checkSiluSectorScaled (u2 - u1) (y2 - y1) &&
    checkSiluGridPairs ((u2, y2) :: rest)

/-- Concrete zero-axiom (`[]`) `rfl` proof that all 21 live SiLU points and all 20 consecutive
incremental secants lie strictly inside the `[-1/10, 11/10]` sector. -/
theorem silu_live_grid_sector_ok : checkSiluGridPairs siluLiveGridScaled = true := rfl

-- ============================================================================
-- Section 4: Exact Softmax 1/2-Lipschitz (KL-HERMES-LIPSCHITZ-2X Compliant)
-- ============================================================================

/-- Exact Softmax Jacobian quadratic form `v^T (diag(p) - p p^T) v = ∑ p_i v_i^2 - (∑ p_i v_i)^2`. -/
def softmaxQuadForm {n : Nat} (p v : Fin n → Rat) : Rat :=
  sumFin (fun i => p i * (v i * v i)) -
    sumFin (fun i => p i * v i) * sumFin (fun i => p i * v i)

/-- Helper: if `∀ i, p i ≤ 1/2`, then `softmaxQuadForm p v ≤ (1/2) * normSq v`. -/
theorem softmax_half_of_all_le_half {n : Nat} (p v : Fin n → Rat)
    (hle : ∀ i, p i ≤ (1 / 2 : Rat)) :
    softmaxQuadForm p v ≤ (1 / 2 : Rat) * normSq v := by
  unfold softmaxQuadForm normSq
  have h1 : sumFin (fun i => p i * (v i * v i)) ≤
      sumFin (fun i => (1 / 2 : Rat) * (v i * v i)) :=
    sumFin_le_sumFin (fun i => rat_mul_le_mul_of_nonneg_right (hle i) (rat_sq_nonneg (v i)))
  rw [sumFin_mul_left] at h1
  have hsq : 0 ≤ sumFin (fun i => p i * v i) * sumFin (fun i => p i * v i) := rat_sq_nonneg _
  apply rat_le_of_sub_nonneg
  have hd : (1 / 2 : Rat) * sumFin (fun i => v i * v i) -
      (sumFin (fun i => p i * (v i * v i)) -
        sumFin (fun i => p i * v i) * sumFin (fun i => p i * v i)) =
      ((1 / 2 : Rat) * sumFin (fun i => v i * v i) - sumFin (fun i => p i * (v i * v i))) +
      sumFin (fun i => p i * v i) * sumFin (fun i => p i * v i) := by grind
  rw [hd]
  exact rat_add_nonneg (rat_sub_nonneg_of_le h1) hsq

/-- Helper: if some index `k` has `p k > 1/2`, exact algebraic completion of the square
proves `softmaxQuadForm p v ≤ (1/2) * normSq v`. -/
theorem softmax_half_of_exists_gt_half {n : Nat} (p v : Fin n → Rat)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : sumFin p = 1) (k : Fin n) (hpk : (1 / 2 : Rat) < p k) :
    softmaxQuadForm p v ≤ (1 / 2 : Rat) * normSq v := by
  let s : Rat := sumFin (fun j => if k = j then 0 else p j)
  let u : Rat := sumFin (fun j => if k = j then 0 else p j * v j)
  let q : Fin n → Rat := fun j => if k = j then 0 else p j
  have hq0 : ∀ j, 0 ≤ q j := fun j => by
    dsimp [q]; split
    · exact Rat.le_refl
    · exact hp0 j
  have hps : p k + s = 1 := by
    have hsp := sumFin_split_diag p k
    rw [hp1] at hsp
    exact hsp.symm
  have hpk_eq : p k = 1 - s := by grind
  have hs0 : 0 ≤ s := sumFin_nonneg hq0
  have hs_lt : s < (1 / 2 : Rat) := by
    have hsub : 0 < p k - (1 / 2 : Rat) := (Rat.lt_iff_sub_pos (1 / 2 : Rat) (p k)).mp hpk
    have heq : (1 / 2 : Rat) - s = p k - (1 / 2 : Rat) := by grind
    exact (Rat.lt_iff_sub_pos s (1 / 2 : Rat)).mpr (by rw [heq]; exact hsub)
  have hhalf_sub_s_pos : 0 < (1 / 2 : Rat) - s :=
    (Rat.lt_iff_sub_pos s (1 / 2 : Rat)).mp hs_lt
  have hq_le_s : ∀ j, q j ≤ s := fun j => by
    have hsp := sumFin_split_diag q j
    have hrest : 0 ≤ sumFin (fun r => if j = r then 0 else q r) :=
      sumFin_nonneg (fun r => by
        by_cases hjr : j = r
        · simp only [hjr, ↓reduceIte]; exact Rat.le_refl
        · simp only [hjr, ↓reduceIte]; exact hq0 r)
    have heq : sumFin q = s := rfl
    rw [heq] at hsp
    apply rat_le_of_sub_nonneg
    have hd : s - q j = sumFin (fun r => if j = r then 0 else q r) := by grind
    rw [hd]; exact hrest
  -- Weighted Cauchy-Schwarz on u = ∑_{j≠k} q_j * 1 * v_j: u^2 ≤ s * ∑ q_j v_j^2 ≤ s^2 * ∑_{j≠k} v_j^2
  have hcs_u : u * u ≤ s * sumFin (fun j => q j * (v j * v j)) := by
    have hcs := weighted_cauchy_schwarz q (fun _ => (1 : Rat)) v hq0
    have hl : sumFin (fun j => q j * 1 * v j) = u := by
      refine sumFin_congr (fun j => ?_)
      dsimp [q]; split <;> grind
    have hr1 : sumFin (fun j => q j * (1 * 1)) = s := by
      refine sumFin_congr (fun j => ?_)
      dsimp [q]; split <;> grind
    rw [hl, hr1] at hcs
    exact hcs
  have hqv_le : sumFin (fun j => q j * (v j * v j)) ≤
      s * sumFin (fun j => if k = j then 0 else v j * v j) := by
    rw [← sumFin_mul_left]
    refine sumFin_le_sumFin (fun j => ?_)
    dsimp [q]
    by_cases hkj : k = j
    · simp only [hkj, ↓reduceIte]; grind
    · simp only [hkj, ↓reduceIte]
      have hle : p j ≤ s := by
        have hqj := hq_le_s j
        dsimp [q] at hqj
        simp only [hkj, ↓reduceIte] at hqj
        exact hqj
      exact rat_mul_le_mul_of_nonneg_right hle (rat_sq_nonneg (v j))
  have hu_sq : u * u ≤ (s * s) * sumFin (fun j => if k = j then 0 else v j * v j) := by
    have h1 := Rat.mul_le_mul_of_nonneg_left hqv_le hs0
    have heq : s * (s * sumFin (fun j => if k = j then 0 else v j * v j)) =
        (s * s) * sumFin (fun j => if k = j then 0 else v j * v j) := by grind
    rw [heq] at h1
    exact Rat.le_trans hcs_u h1
  -- Set A = 1/2 - s*(1-s) = (1/2 - s) + s^2 > s^2 ≥ 0
  let A : Rat := (1 / 2 : Rat) - s * (1 - s)
  have hA_gt_ss : s * s < A := by
    apply (Rat.lt_iff_sub_pos (s * s) A).mpr
    have heq : A - s * s = (1 / 2 : Rat) - s := by dsimp [A]; grind
    rw [heq]; exact hhalf_sub_s_pos
  have hA_pos : 0 < A := rat_lt_of_le_of_lt (rat_sq_nonneg s) hA_gt_ss
  have hA_ge_ss : s * s ≤ A := Rat.le_of_lt hA_gt_ss
  -- Split all sums at k
  have hnorm_split : normSq v = v k * v k + sumFin (fun j => if k = j then 0 else v j * v j) :=
    sumFin_split_diag (fun j => v j * v j) k
  have hquad_split : sumFin (fun j => p j * (v j * v j)) =
      (1 - s) * (v k * v k) + sumFin (fun j => if k = j then 0 else p j * (v j * v j)) := by
    have hsp := sumFin_split_diag (fun j => p j * (v j * v j)) k
    rw [hpk_eq] at hsp; exact hsp
  have hmean_split : sumFin (fun j => p j * v j) = (1 - s) * v k + u := by
    have hsp := sumFin_split_diag (fun j => p j * v j) k
    rw [hpk_eq] at hsp; exact hsp
  -- Compare A * ∑_{j≠k} (1/2 - p_j) v_j^2 ≥ A * (1/2 - s) * ∑_{j≠k} v_j^2 ≥ (1/2 - s) * u^2
  have htail_ge : ((1 / 2 : Rat) - s) * (u * u) ≤
      A * sumFin (fun j => if k = j then 0 else ((1 / 2 : Rat) - p j) * (v j * v j)) := by
    have h1 : ((1 / 2 : Rat) - s) * (u * u) ≤
        ((1 / 2 : Rat) - s) * ((s * s) * sumFin (fun j => if k = j then 0 else v j * v j)) :=
      Rat.mul_le_mul_of_nonneg_left hu_sq (Rat.le_of_lt hhalf_sub_s_pos)
    have h2 : ((1 / 2 : Rat) - s) * ((s * s) * sumFin (fun j => if k = j then 0 else v j * v j)) ≤
        A * (((1 / 2 : Rat) - s) * sumFin (fun j => if k = j then 0 else v j * v j)) := by
      have hv0 : 0 ≤ ((1 / 2 : Rat) - s) * sumFin (fun j => if k = j then 0 else v j * v j) :=
        Rat.mul_nonneg (Rat.le_of_lt hhalf_sub_s_pos)
          (sumFin_nonneg (fun j => by
            by_cases hkj : k = j
            · simp only [hkj, ↓reduceIte]; exact Rat.le_refl
            · simp only [hkj, ↓reduceIte]; exact rat_sq_nonneg (v j)))
      have hm := rat_mul_le_mul_of_nonneg_right hA_ge_ss hv0
      have hl : ((1 / 2 : Rat) - s) * ((s * s) * sumFin (fun j => if k = j then 0 else v j * v j)) =
          (s * s) * (((1 / 2 : Rat) - s) * sumFin (fun j => if k = j then 0 else v j * v j)) := by grind
      rw [hl]; exact hm
    have h3 : ((1 / 2 : Rat) - s) * sumFin (fun j => if k = j then 0 else v j * v j) ≤
        sumFin (fun j => if k = j then 0 else ((1 / 2 : Rat) - p j) * (v j * v j)) := by
      rw [← sumFin_mul_left]
      refine sumFin_le_sumFin (fun j => ?_)
      by_cases hkj : k = j
      · simp only [hkj, ↓reduceIte]; grind
      · simp only [hkj, ↓reduceIte]
        have hpj_le : p j ≤ s := by
          have hqj := hq_le_s j; dsimp [q] at hqj; simp only [hkj, ↓reduceIte] at hqj; exact hqj
        have hdiff : (1 / 2 : Rat) - s ≤ (1 / 2 : Rat) - p j := by
          apply rat_le_of_sub_nonneg
          have hsub := rat_sub_nonneg_of_le hpj_le
          have heq : ((1 / 2 : Rat) - p j) - ((1 / 2 : Rat) - s) = s - p j := by grind
          rw [heq]; exact hsub
        exact rat_mul_le_mul_of_nonneg_right hdiff (rat_sq_nonneg (v j))
    exact Rat.le_trans (Rat.le_trans h1 h2) (Rat.mul_le_mul_of_nonneg_left h3 (Rat.le_of_lt hA_pos))
  -- Exact algebraic identity: A * ((1/2) ‖v‖^2 - softmaxQuadForm p v) = (A v_k + (1-s) u)^2 + tail_diff
  have hsum_comb : (1 / 2 : Rat) * sumFin (fun j => if k = j then 0 else v j * v j) -
      sumFin (fun j => if k = j then 0 else p j * (v j * v j)) =
      sumFin (fun j => if k = j then 0 else ((1 / 2 : Rat) - p j) * (v j * v j)) := by
    rw [← sumFin_mul_left, ← sumFin_sub]
    refine sumFin_congr (fun j => ?_)
    by_cases hkj : k = j
    · simp only [hkj, ↓reduceIte]; grind
    · simp only [hkj, ↓reduceIte]; grind
  have hA_delta : 0 ≤ A * ((1 / 2 : Rat) * normSq v - softmaxQuadForm p v) := by
    have hident : A * ((1 / 2 : Rat) * normSq v - softmaxQuadForm p v) =
        (A * v k + (1 - s) * u) * (A * v k + (1 - s) * u) +
        (A * sumFin (fun j => if k = j then 0 else ((1 / 2 : Rat) - p j) * (v j * v j)) -
         ((1 / 2 : Rat) - s) * (u * u)) := by
      unfold softmaxQuadForm
      rw [hnorm_split, hquad_split, hmean_split, ← hsum_comb]
      dsimp [A]
      grind
    rw [hident]
    exact rat_add_nonneg (rat_sq_nonneg _) (rat_sub_nonneg_of_le htail_ge)
  apply rat_le_of_sub_nonneg
  have h0 : A * (0 : Rat) ≤ A * ((1 / 2 : Rat) * normSq v - softmaxQuadForm p v) := by
    have hz : A * (0 : Rat) = 0 := by grind
    rw [hz]; exact hA_delta
  exact rat_le_of_mul_le_of_pos hA_pos h0

/-- Helper decidable search for an index `k : Fin n` with `p k > 1/2`. -/
def findGtHalf : {n : Nat} → (Fin n → Rat) → Option (Fin n)
  | 0, _ => none
  | n + 1, p =>
    if (1 / 2 : Rat) < p (Fin.last n) then
      some (Fin.last n)
    else
      match findGtHalf (fun i : Fin n => p i.castSucc) with
      | some i => some i.castSucc
      | none => none

theorem findGtHalf_spec {n : Nat} (p : Fin n → Rat) :
    match findGtHalf p with
    | some k => (1 / 2 : Rat) < p k
    | none => ∀ i, p i ≤ (1 / 2 : Rat) := by
  induction n with
  | zero =>
    simp only [findGtHalf]
    intro i; exact Fin.elim0 i
  | succ n ih =>
    simp only [findGtHalf]
    by_cases hgt : (1 / 2 : Rat) < p (Fin.last n)
    · simp only [hgt, ↓reduceIte]
    · simp only [hgt, ↓reduceIte]
      have hlast : p (Fin.last n) ≤ (1 / 2 : Rat) := Rat.not_lt.mp hgt
      have hih := ih (fun i : Fin n => p i.castSucc)
      cases hres : findGtHalf (fun i : Fin n => p i.castSucc) with
      | some i =>
        rw [hres] at hih
        exact hih
      | none =>
        rw [hres] at hih
        intro j
        by_cases hj : j.val = n
        · have heq : j = Fin.last n := Fin.ext hj
          rw [heq]; exact hlast
        · have hlt : j.val < n := by omega
          have heq : j = (⟨j.val, hlt⟩ : Fin n).castSucc := Fin.ext rfl
          rw [heq]; exact hih ⟨j.val, hlt⟩

/-- Theorem 4.1 (Exact Softmax Jacobian `1/2`-Lipschitz, Arbitrary Dimension `n`):
for EVERY probability simplex `p : Fin n → Rat` (`p_i ≥ 0`, `∑ p_i = 1`) and EVERY `v : Fin n → Rat`,
`v^T (diag(p) - p p^T) v ≤ (1/2) ‖v‖_2^2`. -/
theorem softmax_jacobian_half_lipschitz {n : Nat} (p v : Fin n → Rat)
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : sumFin p = 1) :
    softmaxQuadForm p v ≤ (1 / 2 : Rat) * normSq v := by
  have hspec := findGtHalf_spec p
  cases hres : findGtHalf p with
  | some k =>
    rw [hres] at hspec
    exact softmax_half_of_exists_gt_half p v hp0 hp1 k hspec
  | none =>
    rw [hres] at hspec
    exact softmax_half_of_all_le_half p v hspec

/-- Tight witness simplex `p = (1/2, 1/2)`. -/
def softmaxTightP : Fin 2 → Rat
  | ⟨0, _⟩ => 1 / 2
  | ⟨1, _⟩ => 1 / 2

/-- Tight witness perturbation `v = (1, -1)`. -/
def softmaxTightV : Fin 2 → Rat
  | ⟨0, _⟩ => 1
  | ⟨1, _⟩ => -1

/-- Theorem 4.2 (Exact Tightness Witness at `1/2`):
at `p = (1/2, 1/2)` and `v = (1, -1)`, `v^T J_p v = 1 = (1/2) ‖v‖_2^2`. -/
theorem softmax_half_tight_witness :
    (∀ i : Fin 2, 0 ≤ softmaxTightP i) ∧
    sumFin softmaxTightP = 1 ∧
    softmaxQuadForm softmaxTightP softmaxTightV = (1 / 2 : Rat) * normSq softmaxTightV := by
  refine ⟨?_, ?_, ?_⟩
  · intro ⟨i, hi⟩
    have hcases : i = 0 ∨ i = 1 := by omega
    rcases hcases with rfl | rfl <;> dsimp [softmaxTightP] <;> grind
  · simp [sumFin, softmaxTightP]; grind
  · simp [softmaxQuadForm, normSq, sumFin, softmaxTightP, softmaxTightV]; grind

/-- Theorem 4.3 (`KL-HERMES-LIPSCHITZ-2X` Formal Refutation of the Faulty `1/4` Bound):
proves that `v^T J_p v ≤ (1/4) ‖v‖_2^2` is FALSE on the probability simplex! -/
theorem softmax_quarter_bound_refuted :
    ¬ (∀ (p v : Fin 2 → Rat), (∀ i, 0 ≤ p i) → sumFin p = 1 →
        softmaxQuadForm p v ≤ (1 / 4 : Rat) * normSq v) := by
  intro hall
  have ⟨hp0, hp1, _⟩ := softmax_half_tight_witness
  have hbad := hall softmaxTightP softmaxTightV hp0 hp1
  have hval : softmaxQuadForm softmaxTightP softmaxTightV = 1 := by
    simp [softmaxQuadForm, sumFin, softmaxTightP, softmaxTightV]; grind
  have hrhs : (1 / 4 : Rat) * normSq softmaxTightV = (1 / 2 : Rat) := by
    simp [normSq, sumFin, softmaxTightV]; grind
  rw [hval, hrhs] at hbad
  grind

/-- Theorem 4.4 (Exact Convex-Hull Attention Value Norm Preservation):
for any probability weights `p : Fin n → Rat` (`p_j ≥ 0`, `∑ p_j = 1`) and any value vectors
`V : Fin n → Fin d → Rat` with `‖V_j‖_2^2 ≤ M`, the convex combination `∑_j p_j V_j`
satisfies `‖∑_j p_j V_j‖_2^2 ≤ M`. -/
theorem attention_convex_hull_norm_bound {n d : Nat} (p : Fin n → Rat)
    (V : Fin n → Fin d → Rat) (M : Rat)
    (hp0 : ∀ j, 0 ≤ p j) (hp1 : sumFin p = 1) (hV : ∀ j, normSq (V j) ≤ M) :
    normSq (fun r : Fin d => sumFin (fun j : Fin n => p j * V j r)) ≤ M := by
  unfold normSq
  have hcoord : ∀ r : Fin d,
      sumFin (fun j : Fin n => p j * V j r) * sumFin (fun j : Fin n => p j * V j r) ≤
        sumFin (fun j : Fin n => p j * (V j r * V j r)) := by
    intro r
    have hcs := weighted_cauchy_schwarz p (fun _ => (1 : Rat)) (fun j => V j r) hp0
    have hl : sumFin (fun j => p j * 1 * V j r) = sumFin (fun j => p j * V j r) :=
      sumFin_congr (fun j => by grind)
    have hr1 : sumFin (fun j => p j * (1 * 1)) = 1 := by
      have heq : sumFin (fun j => p j * (1 * 1)) = sumFin p :=
        sumFin_congr (fun j => by grind)
      rw [heq, hp1]
    rw [hl, hr1, Rat.one_mul] at hcs
    exact hcs
  have hsum := sumFin_le_sumFin hcoord
  rw [sumFin_comm] at hsum
  have hbound : sumFin (fun j : Fin n => sumFin (fun r : Fin d => p j * (V j r * V j r))) ≤ M := by
    have h1 : sumFin (fun j : Fin n => sumFin (fun r : Fin d => p j * (V j r * V j r))) ≤
        sumFin (fun j : Fin n => p j * M) := by
      refine sumFin_le_sumFin (fun j => ?_)
      rw [sumFin_mul_left]
      exact Rat.mul_le_mul_of_nonneg_left (hV j) (hp0 j)
    rw [sumFin_mul_right, hp1, Rat.one_mul] at h1
    exact h1
  exact Rat.le_trans hsum hbound

-- ============================================================================
-- Section 5: Sphere Chord Bound, O(L) Additive Residual Bound & KL-FERN Witness
-- ============================================================================

/-- Theorem 5.1 (Pre-RMSNorm Sphere Chord Diameter Bound):
any two vectors on the exact rational sphere `‖u‖_2^2 = R` and `‖v‖_2^2 = R` satisfy
`‖u - v‖_2^2 ≤ 4 * R`. -/
theorem sphere_chord_diameter_bound {d : Nat} (u v : Fin d → Rat) (R : Rat)
    (hu : normSq u = R) (hv : normSq v = R) (hR : 0 ≤ R) :
    normSq (vecSub u v) ≤ 4 * R := by
  have hcs := cauchy_schwarz_sq u v
  rw [hu, hv] at hcs
  have hneg : -dotProd u v ≤ R := by
    have hsq : (-dotProd u v) * (-dotProd u v) ≤ R * R := by
      have heq : (-dotProd u v) * (-dotProd u v) = dotProd u v * dotProd u v := by grind
      rw [heq]; exact hcs
    exact rat_le_of_sq_le_sq hR hsq
  rw [normSq_vecSub_expand, hu, hv]
  have h2 : 2 * (-dotProd u v) ≤ 2 * R := Rat.mul_le_mul_of_nonneg_left hneg (by decide)
  apply rat_le_of_sub_nonneg
  have hd : 4 * R - (R - 2 * dotProd u v + R) = 2 * R - 2 * (-dotProd u v) := by grind
  rw [hd]
  exact rat_sub_nonneg_of_le h2

/-- Multi-layer residual trajectory iterator: `h_{l+1} = h_l + step l h_l`. -/
def residualIter {d : Nat} (step : Nat → (Fin d → Rat) → (Fin d → Rat))
    (h0 : Fin d → Rat) : Nat → (Fin d → Rat)
  | 0 => h0
  | l + 1 => vecAdd (residualIter step h0 l) (step l (residualIter step h0 l))

/-- Prefix sum of per-layer norm bounds `∑_{l < L} M l`. -/
def sumPrefix (M : Nat → Rat) : Nat → Rat
  | 0 => 0
  | l + 1 => sumPrefix M l + M l

theorem sumPrefix_nonneg (M : Nat → Rat) (hM : ∀ l, 0 ≤ M l) : ∀ L, 0 ≤ sumPrefix M L
  | 0 => Rat.le_refl
  | l + 1 => rat_add_nonneg (sumPrefix_nonneg M hM l) (hM l)

/-- Theorem 5.2 (Exact Arbitrary-Depth `O(L)` Additive Residual State-Norm Bound):
if `‖h_0‖_2^2 ≤ A_0^2` and each nonlinear residual branch satisfies `‖step l h_l‖_2^2 ≤ (M l)^2`,
then at EVERY depth `L : Nat`, `‖h_L‖_2^2 ≤ (A_0 + ∑_{l < L} M l)^2` — linear `O(L)` growth,
never `2^L` blowup. -/
theorem residual_additive_norm_bound {d : Nat}
    (step : Nat → (Fin d → Rat) → (Fin d → Rat))
    (h0 : Fin d → Rat) (A0 : Rat) (M : Nat → Rat)
    (hA0 : 0 ≤ A0) (hM0 : ∀ l, 0 ≤ M l)
    (hinit : normSq h0 ≤ A0 * A0)
    (hstep : ∀ l, normSq (step l (residualIter step h0 l)) ≤ M l * M l) :
    ∀ L : Nat, normSq (residualIter step h0 L) ≤ (A0 + sumPrefix M L) * (A0 + sumPrefix M L) := by
  intro L
  induction L with
  | zero =>
    simp only [residualIter, sumPrefix]
    have heq : A0 + (0 : Rat) = A0 := by grind
    rw [heq]; exact hinit
  | succ l ih =>
    simp only [residualIter, sumPrefix]
    have hA_cur : 0 ≤ A0 + sumPrefix M l := rat_add_nonneg hA0 (sumPrefix_nonneg M hM0 l)
    have htri := normSq_add_le_sq
      (residualIter step h0 l) (step l (residualIter step h0 l))
      (A0 + sumPrefix M l) (M l) ih (hstep l) hA_cur (hM0 l)
    have heq : (A0 + sumPrefix M l) + M l = A0 + (sumPrefix M l + M l) := by grind
    rw [heq] at htri
    exact htri

/-- Theorem 5.3 (Concrete 64-Layer `O(L)` Additive State-Norm Instantiation). -/
theorem residual_64layer_additive_norm_bound {d : Nat}
    (step : Nat → (Fin d → Rat) → (Fin d → Rat))
    (h0 : Fin d → Rat) (A0 : Rat) (M : Nat → Rat)
    (hA0 : 0 ≤ A0) (hM0 : ∀ l, 0 ≤ M l)
    (hinit : normSq h0 ≤ A0 * A0)
    (hstep : ∀ l, normSq (step l (residualIter step h0 l)) ≤ M l * M l) :
    normSq (residualIter step h0 64) ≤ (A0 + sumPrefix M 64) * (A0 + sumPrefix M 64) :=
  residual_additive_norm_bound step h0 A0 M hA0 hM0 hinit hstep 64

-- ----------------------------------------------------------------------------
-- Explicit KL-FERN Period-2 Limit-Cycle Negative Control on S^{d-1}
-- ----------------------------------------------------------------------------

/-- Zero-homogeneous sphere normalization followed by orthogonal flip `W = -I`:
for any vector on the unit-RMS sphere (`(1/d) ‖h‖_2^2 = 1`), `RMSNorm(h) = h`, so
`(-I) * RMSNorm(h) = -h`. -/
def fernFlipStep {d : Nat} (h : Fin d → Rat) : Fin d → Rat :=
  fun i => -(h i)

/-- Trajectory of the bare RMSNorm + orthogonal-flip map across `t` layers. -/
def fernIter {d : Nat} (h0 : Fin d → Rat) : Nat → (Fin d → Rat)
  | 0 => h0
  | t + 1 => fernFlipStep (fernIter h0 t)

/-- Concrete initial state on the unit-RMS sphere in `ℚ^4`: `h_0 = (1, 1, 1, 1)`
with `‖h_0‖_2^2 = 4`, `rms^2 = (1/4) * 4 = 1`. -/
def fernInit4 : Fin 4 → Rat := fun _ => 1

/-- Theorem 5.4 (`KL-FERN` Norm-Ratio Invariance):
the period-2 limit cycle preserves exact Euclidean norm `‖h_{t+1}‖_2^2 = ‖h_t‖_2^2` at every
step `t`, passing `100%` of norm-ratio audits (`ratio = 1`). -/
theorem kl_fern_norm_ratio_invariant {d : Nat} (h0 : Fin d → Rat) (t : Nat) :
    normSq (fernIter h0 (t + 1)) = normSq (fernIter h0 t) := by
  simp only [fernIter, fernFlipStep, normSq]
  refine sumFin_congr (fun i => by grind)

/-- Theorem 5.5 (`KL-FERN` Exact Period-2 Limit Cycle):
`h_{t+2} = h_t` identically for all `t`. -/
theorem kl_fern_period2_cycle {d : Nat} (h0 : Fin d → Rat) (t : Nat) :
    fernIter h0 (t + 2) = fernIter h0 t := by
  funext i
  simp only [fernIter, fernFlipStep]
  grind

/-- Theorem 5.6 (`KL-FERN` Non-Decaying Step Residual Forever):
for `h_0 = (1, 1, 1, 1)` on the unit-RMS sphere (`rms^2(h_t) = 1`), EVERY step `t`
(including `t = 64`) satisfies `‖h_{t+1} - h_t‖_2^2 = 16 > 0` — proving bare RMSNorm
sphere projection does NOT contract and never converges! -/
theorem kl_fern_period2_never_converges (t : Nat) :
    normSq (fernIter fernInit4 t) = 4 ∧
    normSq (vecSub (fernIter fernInit4 (t + 1)) (fernIter fernInit4 t)) = 16 := by
  have hnorm : normSq (fernIter fernInit4 t) = 4 := by
    induction t with
    | zero => simp [fernIter, fernInit4, normSq, sumFin]; grind
    | succ k ih => rw [kl_fern_norm_ratio_invariant, ih]
  have hdiff : normSq (vecSub (fernIter fernInit4 (t + 1)) (fernIter fernInit4 t)) =
      4 * normSq (fernIter fernInit4 t) := by
    simp only [fernIter, fernFlipStep, vecSub, normSq, ← sumFin_mul_left]
    refine sumFin_congr (fun i => by grind)
  refine ⟨hnorm, ?_⟩
  rw [hdiff, hnorm]
  grind

/-- Pure integer-state mirror of `fernIter` on `ℤ^4` for zero-axiom `rfl` kernel witness. -/
def fernIterInt : Nat → (Int × Int × Int × Int)
  | 0 => (1, 1, 1, 1)
  | t + 1 =>
    let (a, b, c, d) := fernIterInt t
    (-a, -b, -c, -d)

def normSq4Int (v : Int × Int × Int × Int) : Int :=
  let (a, b, c, d) := v
  a * a + b * b + c * c + d * d

def sub4Int (u v : Int × Int × Int × Int) : Int × Int × Int × Int :=
  let (a1, b1, c1, d1) := u
  let (a2, b2, c2, d2) := v
  (a1 - a2, b1 - b2, c1 - c2, d1 - d2)

/-- Concrete zero-axiom (`[]`) `rfl` check of the `KL-FERN` period-2 state at depth `64`:
`h_64 = h_0 = (1,1,1,1)`, `h_65 = (-1,-1,-1,-1)`, `‖h_65‖^2 = ‖h_64‖^2 = 4`,
`‖h_65 - h_64‖^2 = 16 > 0`. -/
def checkFernCycle64Int : Bool :=
  let h64 := fernIterInt 64
  let h65 := fernIterInt 65
  decide (normSq4Int h64 = 4 ∧ normSq4Int h65 = 4 ∧ normSq4Int (sub4Int h65 h64) = 16)

theorem kl_fern_period2_witness_64_ok : checkFernCycle64Int = true := rfl

end NonlinearBounds
