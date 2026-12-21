import Std
import BF16Exact

/-!
# Arbitrary-Dimension Exact Weighted Schur & Hierarchical Block-Composition Certifier

Proves exact rational operator-norm (`‖W x‖_2^2 ≤ B * ‖x‖_2^2`) soundness theorems
for arbitrary `m × n` matrices and arbitrary `P × Q` block partitions directly from
raw IEEE-754 BF16 16-bit integer patterns — using pure exact rational algebra,
zero floating-point types, zero proof escapes, and zero custom axioms.
-/

namespace SchurScale

open BF16Exact

-- ============================================================================
-- Section 1: Exact Finite Summation & Rational Order Helpers
-- ============================================================================

/-- Exact sum of a function `f : Fin n → Rat`. -/
def sumFin : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sumFin (fun i : Fin n => f i.castSucc) + f (Fin.last n)

/-- Exact sum of a function `f : Fin n → Nat`. -/
def sumFinNat : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => sumFinNat (fun i : Fin n => f i.castSucc) + f (Fin.last n)

/-- Exact rational absolute value. -/
def ratAbs (q : Rat) : Rat :=
  if 0 ≤ q then q else -q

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

theorem rat_ne_zero_of_pos {a : Rat} (h : 0 < a) : a ≠ 0 := by
  intro heq
  rw [heq] at h
  exact Rat.lt_irrefl h

theorem rat_not_lt_of_le {a b : Rat} (h : b ≤ a) : ¬ a < b := by
  intro hlt
  have hle : a ≤ b := Rat.le_of_lt hlt
  have heq : a = b := Rat.le_antisymm hle h
  rw [heq] at hlt
  exact Rat.lt_irrefl hlt

theorem rat_lt_of_ne_of_le {a b : Rat} (hle : a ≤ b) (hne : a ≠ b) : a < b := by
  by_cases hlt : a < b
  · exact hlt
  · have hge : b ≤ a := Rat.not_lt.mp hlt
    exact absurd (Rat.le_antisymm hle hge) hne

theorem rat_lt_or_gt_of_ne {a b : Rat} (hne : a ≠ b) : a < b ∨ b < a := by
  rcases Rat.le_total (a := a) (b := b) with h | h
  · exact Or.inl (rat_lt_of_ne_of_le h hne)
  · exact Or.inr (rat_lt_of_ne_of_le h (Ne.symm hne))

theorem rat_mul_le_mul_of_nonneg_right {a b c : Rat} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  rw [Rat.mul_comm a c, Rat.mul_comm b c]
  exact Rat.mul_le_mul_of_nonneg_left hab hc

theorem rat_neg_nonneg_of_le_zero {a : Rat} (h : a ≤ 0) : 0 ≤ -a := by
  have h1 : 0 ≤ 0 - a := (Rat.le_iff_sub_nonneg a 0).mp h
  have h2 : (0 : Rat) - a = -a := by grind
  rw [h2] at h1
  exact h1

theorem rat_le_zero_of_neg_nonneg {a : Rat} (h : 0 ≤ -a) : a ≤ 0 := by
  rw [Rat.le_iff_sub_nonneg]
  have h2 : (0 : Rat) - a = -a := by grind
  rw [h2]
  exact h

theorem rat_sq_nonneg (a : Rat) : 0 ≤ a * a := by
  rcases Rat.le_total (a := 0) (b := a) with h | h
  · exact Rat.mul_nonneg h h
  · have hn : 0 ≤ -a := rat_neg_nonneg_of_le_zero h
    have hmul : 0 ≤ (-a) * (-a) := Rat.mul_nonneg hn hn
    have heq : (-a) * (-a) = a * a := by grind
    rw [heq] at hmul
    exact hmul

theorem rat_sub_nonneg_of_le {a b : Rat} (h : a ≤ b) : 0 ≤ b - a :=
  (Rat.le_iff_sub_nonneg a b).mp h

theorem rat_le_of_sub_nonneg {a b : Rat} (h : 0 ≤ b - a) : a ≤ b :=
  (Rat.le_iff_sub_nonneg a b).mpr h

theorem rat_natCast_nonneg (n : Nat) : (0 : Rat) ≤ (n : Rat) :=
  (Rat.intCast_nonneg (a := (n : Int))).mpr (Int.natCast_nonneg n)

theorem rat_natCast_pos {n : Nat} (hn : 0 < n) : (0 : Rat) < (n : Rat) := by
  have h1 : (0 : Int) < (n : Int) := by omega
  exact (Rat.intCast_lt_intCast (a := 0) (b := (n : Int))).mpr h1

theorem rat_natCast_le {a b : Nat} (h : a ≤ b) : (a : Rat) ≤ (b : Rat) :=
  (Rat.intCast_le_intCast (a := (a : Int)) (b := (b : Int))).mpr (Int.ofNat_le.mpr h)

theorem rat_natCast_add (a b : Nat) : ((a + b : Nat) : Rat) = (a : Rat) + (b : Rat) := by
  change (((a + b : Nat) : Int) : Rat) = ((a : Int) : Rat) + ((b : Int) : Rat)
  rw [Int.natCast_add, Rat.intCast_add]

theorem rat_natCast_mul (a b : Nat) : ((a * b : Nat) : Rat) = (a : Rat) * (b : Rat) := by
  change (((a * b : Nat) : Int) : Rat) = ((a : Int) : Rat) * ((b : Int) : Rat)
  rw [Int.natCast_mul, Rat.intCast_mul]

theorem rat_div_nonneg {a b : Rat} (ha : 0 ≤ a) (hb : 0 < b) : 0 ≤ a / b := by
  rw [Rat.div_def]
  have hinv : 0 < b⁻¹ := (Rat.inv_pos (a := b)).mpr hb
  exact Rat.mul_nonneg ha (Rat.le_of_lt hinv)

theorem rat_inv_mul_eq {a b : Rat} (ha : a ≠ 0) (hb : b ≠ 0) :
    (a * b)⁻¹ = a⁻¹ * b⁻¹ := by
  have hca : a * a⁻¹ = 1 := Rat.mul_inv_cancel a ha
  have hcb : b * b⁻¹ = 1 := Rat.mul_inv_cancel b hb
  have hab : a * b ≠ 0 := by
    intro h
    have h1 := congrArg (fun t => t * b⁻¹) h
    have : a = 0 := by grind
    exact ha this
  have hcab : (a * b) * (a * b)⁻¹ = 1 := Rat.mul_inv_cancel (a * b) hab
  grind

theorem ratAbs_nonneg (q : Rat) : 0 ≤ ratAbs q := by
  unfold ratAbs
  by_cases h : 0 ≤ q
  · simp [h]
  · simp only [h, ↓reduceIte]
    have hle : q ≤ 0 := (Rat.le_total (a := 0) (b := q)).resolve_left h
    exact rat_neg_nonneg_of_le_zero hle

theorem ratAbs_of_nonneg {q : Rat} (h : 0 ≤ q) : ratAbs q = q := by
  unfold ratAbs; simp [h]

theorem ratAbs_of_neg {q : Rat} (h : ¬ 0 ≤ q) : ratAbs q = -q := by
  unfold ratAbs; simp [h]

theorem le_ratAbs (q : Rat) : q ≤ ratAbs q := by
  unfold ratAbs
  by_cases h : 0 ≤ q
  · simp [h]
  · simp only [h, ↓reduceIte]
    have hle0 : q ≤ 0 := (Rat.le_total (a := 0) (b := q)).resolve_left h
    exact Rat.le_trans hle0 (rat_neg_nonneg_of_le_zero hle0)

theorem neg_le_ratAbs (q : Rat) : -q ≤ ratAbs q := by
  unfold ratAbs
  by_cases h : 0 ≤ q
  · simp only [h, ↓reduceIte]
    have hneg : -q ≤ 0 := rat_le_zero_of_neg_nonneg (by grind)
    exact Rat.le_trans hneg h
  · simp [h]

theorem ratAbs_sq (q : Rat) : ratAbs q * ratAbs q = q * q := by
  unfold ratAbs
  by_cases h : 0 ≤ q
  · simp [h]
  · simp only [h, ↓reduceIte]; grind

theorem ratAbs_mul (a b : Rat) : ratAbs (a * b) = ratAbs a * ratAbs b := by
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · have hab : 0 ≤ a * b := Rat.mul_nonneg ha hb
    simp [ratAbs, ha, hb, hab]
  · have hb0 : b ≤ 0 := (Rat.le_total (a := 0) (b := b)).resolve_left hb
    have hnb : 0 ≤ -b := rat_neg_nonneg_of_le_zero hb0
    have hnab : 0 ≤ -(a * b) := by
      have h1 := Rat.mul_nonneg ha hnb
      have h2 : a * (-b) = -(a * b) := by grind
      rw [h2] at h1; exact h1
    by_cases hab : 0 ≤ a * b
    · have hzero : a * b = 0 := Rat.le_antisymm (rat_le_zero_of_neg_nonneg hnab) hab
      have hzero2 : a * (-b) = 0 := by grind
      simp [ratAbs, ha, hb, hzero, hzero2]
    · simp only [ratAbs, ha, hb, hab, ↓reduceIte]; grind
  · have ha0 : a ≤ 0 := (Rat.le_total (a := 0) (b := a)).resolve_left ha
    have hna : 0 ≤ -a := rat_neg_nonneg_of_le_zero ha0
    have hnab : 0 ≤ -(a * b) := by
      have h1 := Rat.mul_nonneg hna hb
      have h2 : (-a) * b = -(a * b) := by grind
      rw [h2] at h1; exact h1
    by_cases hab : 0 ≤ a * b
    · have hzero : a * b = 0 := Rat.le_antisymm (rat_le_zero_of_neg_nonneg hnab) hab
      have hzero2 : (-a) * b = 0 := by grind
      simp [ratAbs, ha, hb, hzero, hzero2]
    · simp only [ratAbs, ha, hb, hab, ↓reduceIte]; grind
  · have ha0 : a ≤ 0 := (Rat.le_total (a := 0) (b := a)).resolve_left ha
    have hb0 : b ≤ 0 := (Rat.le_total (a := 0) (b := b)).resolve_left hb
    have hab : 0 ≤ a * b := by
      have h1 := Rat.mul_nonneg (rat_neg_nonneg_of_le_zero ha0) (rat_neg_nonneg_of_le_zero hb0)
      have h2 : (-a) * (-b) = a * b := by grind
      rw [h2] at h1; exact h1
    simp only [ratAbs, ha, hb, hab, ↓reduceIte]; grind

theorem ratAbs_intCast_eq_natAbs (z : Int) : ratAbs (z : Rat) = (z.natAbs : Rat) := by
  cases z with
  | ofNat n =>
    have hnn : (0 : Rat) ≤ ((Int.ofNat n) : Rat) := rat_natCast_nonneg n
    rw [ratAbs_of_nonneg hnn]
    rfl
  | negSucc n =>
    have hneg : ¬ (0 : Rat) ≤ ((Int.negSucc n) : Rat) := by
      intro h
      have h1 : (0 : Int) ≤ Int.negSucc n := (Rat.intCast_nonneg (a := Int.negSucc n)).mp h
      omega
    rw [ratAbs_of_neg hneg]
    have hEq : -((Int.negSucc n) : Int) = ((n + 1 : Nat) : Int) := by omega
    rw [← Rat.intCast_neg, hEq]
    rfl

theorem rat_sq_le_sq_of_abs_le {a b : Rat} (h1 : a ≤ b) (h2 : -a ≤ b) :
    a * a ≤ b * b := by
  have hab : ratAbs a ≤ b := by
    unfold ratAbs
    by_cases h : 0 ≤ a <;> simp [h, h1, h2]
  have ha0 : 0 ≤ ratAbs a := ratAbs_nonneg a
  have hb0 : 0 ≤ b := Rat.le_trans ha0 hab
  rw [← ratAbs_sq a]
  exact Rat.le_trans (rat_mul_le_mul_of_nonneg_right hab ha0)
    (Rat.mul_le_mul_of_nonneg_left hab hb0)

-- ============================================================================
-- Section 2: Finite Summation Identities
-- ============================================================================

theorem sumFin_zero (n : Nat) : sumFin (fun _ : Fin n => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sumFin, ih]; grind

theorem sumFin_congr {n : Nat} {f g : Fin n → Rat} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFin]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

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
    sumFin (fun i => -f i) = -sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin, ih (fun i => f i.castSucc)]
    grind

theorem sumFin_mul_left {n : Nat} (c : Rat) (f : Fin n → Rat) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin, ih (fun i => f i.castSucc), Rat.mul_add]

theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (c : Rat) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp only [sumFin, ih (fun i => f i.castSucc), Rat.add_mul]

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

theorem sumFin_comm {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumFin]
    exact (sumFin_zero n).symm
  | succ m ih =>
    simp only [sumFin]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumFin_add]

theorem sumFinNat_cast {n : Nat} (f : Fin n → Nat) :
    (sumFinNat f : Rat) = sumFin (fun i => (f i : Rat)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFinNat, sumFin]
    rw [rat_natCast_add, ih (fun i => f i.castSucc)]

theorem sumFin_le_sumFin_abs {n : Nat} (f : Fin n → Rat) :
    sumFin f ≤ sumFin (fun i => ratAbs (f i)) :=
  sumFin_le_sumFin (fun i => le_ratAbs (f i))

theorem neg_sumFin_le_sumFin_abs {n : Nat} (f : Fin n → Rat) :
    -sumFin f ≤ sumFin (fun i => ratAbs (f i)) := by
  rw [← sumFin_neg]
  exact sumFin_le_sumFin (fun i => neg_le_ratAbs (f i))

theorem sq_sumFin_le_sq_sumFin_abs {n : Nat} (f : Fin n → Rat) :
    sumFin f * sumFin f ≤ sumFin (fun i => ratAbs (f i)) * sumFin (fun i => ratAbs (f i)) :=
  rat_sq_le_sq_of_abs_le (sumFin_le_sumFin_abs f) (neg_sumFin_le_sumFin_abs f)

-- ============================================================================
-- Section 3: Exact Rational Weighted Cauchy-Schwarz (Zero Square Roots!)
-- ============================================================================

/-- Exact algebraic Weighted Cauchy-Schwarz over `Rat`:
for nonnegative `a_j ≥ 0`, strictly positive `v_j > 0`, and any `x_j : Rat`,
`(∑ a_j x_j)^2 ≤ (∑ a_j v_j) * (∑ (a_j / v_j) x_j^2)`. -/
theorem rat_weighted_cauchy_schwarz {n : Nat} (a v x : Fin n → Rat)
    (ha : ∀ j, 0 ≤ a j) (hv : ∀ j, 0 < v j) :
    sumFin (fun j => a j * x j) * sumFin (fun j => a j * x j) ≤
      sumFin (fun j => a j * v j) * sumFin (fun j => (a j / v j) * (x j * x j)) := by
  have hv_ne : ∀ j, v j ≠ 0 := fun j => rat_ne_zero_of_pos (hv j)
  have hterm_nonneg : ∀ j k : Fin n,
      0 ≤ (a j * a k / (v j * v k)) *
        ((v k * x j - v j * x k) * (v k * x j - v j * x k)) := by
    intro j k
    have hnum : 0 ≤ a j * a k := Rat.mul_nonneg (ha j) (ha k)
    have hden : 0 < v j * v k := Rat.mul_pos (hv j) (hv k)
    exact Rat.mul_nonneg (rat_div_nonneg hnum hden) (rat_sq_nonneg _)
  have hterm_expand : ∀ j k : Fin n,
      (a j * a k / (v j * v k)) *
        ((v k * x j - v j * x k) * (v k * x j - v j * x k)) =
      (a k * v k) * ((a j / v j) * (x j * x j))
      + (a j * v j) * ((a k / v k) * (x k * x k))
      - 2 * ((a j * x j) * (a k * x k)) := by
    intro j k
    have hcj : v j * (v j)⁻¹ = 1 := Rat.mul_inv_cancel (v j) (hv_ne j)
    have hck : v k * (v k)⁻¹ = 1 := Rat.mul_inv_cancel (v k) (hv_ne k)
    have hinv : (v j * v k)⁻¹ = (v j)⁻¹ * (v k)⁻¹ := rat_inv_mul_eq (hv_ne j) (hv_ne k)
    rw [Rat.div_def, Rat.div_def, Rat.div_def, hinv]
    grind
  have hsum_nonneg : 0 ≤ sumFin (fun j => sumFin (fun k =>
      (a j * a k / (v j * v k)) *
        ((v k * x j - v j * x k) * (v k * x j - v j * x k)))) :=
    sumFin_nonneg (fun j => sumFin_nonneg (fun k => hterm_nonneg j k))
  have hsum_eq : sumFin (fun j => sumFin (fun k =>
      (a j * a k / (v j * v k)) *
        ((v k * x j - v j * x k) * (v k * x j - v j * x k)))) =
      2 * (sumFin (fun j => a j * v j) * sumFin (fun j => (a j / v j) * (x j * x j))
           - sumFin (fun j => a j * x j) * sumFin (fun j => a j * x j)) := by
    rw [sumFin_congr (fun j => sumFin_congr (fun k => hterm_expand j k))]
    rw [sumFin_congr (fun j => sumFin_sub _ _), sumFin_sub]
    rw [sumFin_congr (fun j => sumFin_add _ _), sumFin_add]
    have hA : sumFin (fun j => sumFin (fun k => (a k * v k) * ((a j / v j) * (x j * x j)))) =
        sumFin (fun j => a j * v j) * sumFin (fun j => (a j / v j) * (x j * x j)) := by
      rw [sumFin_congr (fun j => sumFin_mul_right (fun k => a k * v k) _)]
      rw [sumFin_mul_left]
    have hB : sumFin (fun j => sumFin (fun k => (a j * v j) * ((a k / v k) * (x k * x k)))) =
        sumFin (fun j => a j * v j) * sumFin (fun j => (a j / v j) * (x j * x j)) := by
      rw [sumFin_congr (fun j => sumFin_mul_left (a j * v j) (fun k => (a k / v k) * (x k * x k)))]
      rw [sumFin_mul_right]
    have hC : sumFin (fun j => sumFin (fun k => 2 * ((a j * x j) * (a k * x k)))) =
        2 * (sumFin (fun j => a j * x j) * sumFin (fun j => a j * x j)) := by
      rw [sumFin_congr (fun j => sumFin_mul_left 2 _), sumFin_mul_left]
      rw [sumFin_congr (fun j => sumFin_mul_left (a j * x j) (fun k => a k * x k))]
      rw [sumFin_mul_right]
    rw [hA, hB, hC]
    grind
  rw [hsum_eq] at hsum_nonneg
  have hhalf : (0 : Rat) < (2 : Rat)⁻¹ := (Rat.inv_pos (a := 2)).mpr (by decide)
  have hm := Rat.mul_nonneg (Rat.le_of_lt hhalf) hsum_nonneg
  have h2c : (2 : Rat) * (2 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel 2 (by decide)
  have hdiff_nonneg : 0 ≤ sumFin (fun j => a j * v j) * sumFin (fun j => (a j / v j) * (x j * x j))
      - sumFin (fun j => a j * x j) * sumFin (fun j => a j * x j) := by
    have heq : (2 : Rat)⁻¹ * (2 * (sumFin (fun j => a j * v j) * sumFin (fun j => (a j / v j) * (x j * x j))
        - sumFin (fun j => a j * x j) * sumFin (fun j => a j * x j))) =
        sumFin (fun j => a j * v j) * sumFin (fun j => (a j / v j) * (x j * x j))
        - sumFin (fun j => a j * x j) * sumFin (fun j => a j * x j) := by grind
    rw [heq] at hm; exact hm
  exact rat_le_of_sub_nonneg hdiff_nonneg

-- ============================================================================
-- Section 4: General Arbitrary m × n Weighted Schur Theorem
-- ============================================================================

/-- General Arbitrary-Dimension Two-Sided Perron-Frobenius Weighted Schur Theorem:
for any `m × n` rational matrix `W`, strictly positive row/column weights `u, v`,
and nonnegative bounds `R, C`, if every row satisfies `∑_j |W_ij| v_j ≤ R u_i` and
every column satisfies `∑_i |W_ij| u_i ≤ C v_j`, then for EVERY vector `x : Fin n → Rat`,
`‖W x‖_2^2 ≤ (R * C) * ‖x‖_2^2`. -/
theorem schur_weighted_bound {m n : Nat} (W : Fin m → Fin n → Rat)
    (u : Fin m → Rat) (v : Fin n → Rat) (R C : Rat)
    (_hu : ∀ i, 0 < u i) (hv : ∀ j, 0 < v j)
    (hR : 0 ≤ R)
    (hrow : ∀ i, sumFin (fun j => ratAbs (W i j) * v j) ≤ R * u i)
    (hcol : ∀ j, sumFin (fun i => ratAbs (W i j) * u i) ≤ C * v j)
    (x : Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => W i j * x j) * sumFin (fun j => W i j * x j)) ≤
      (R * C) * sumFin (fun j => x j * x j) := by
  have hrow_step : ∀ i : Fin m,
      sumFin (fun j => W i j * x j) * sumFin (fun j => W i j * x j) ≤
        (R * u i) * sumFin (fun j => (ratAbs (W i j) / v j) * (x j * x j)) := by
    intro i
    have h1 : sumFin (fun j => W i j * x j) * sumFin (fun j => W i j * x j) ≤
        sumFin (fun j => ratAbs (W i j) * ratAbs (x j)) *
        sumFin (fun j => ratAbs (W i j) * ratAbs (x j)) := by
      have habs : (fun j => ratAbs (W i j * x j)) = (fun j => ratAbs (W i j) * ratAbs (x j)) := by
        funext j; exact ratAbs_mul (W i j) (x j)
      simpa [habs] using sq_sumFin_le_sq_sumFin_abs (fun j => W i j * x j)
    have hcs := rat_weighted_cauchy_schwarz
      (fun j => ratAbs (W i j)) v (fun j => ratAbs (x j))
      (fun j => ratAbs_nonneg (W i j)) hv
    have hsq_eq : sumFin (fun j => (ratAbs (W i j) / v j) * (ratAbs (x j) * ratAbs (x j))) =
        sumFin (fun j => (ratAbs (W i j) / v j) * (x j * x j)) :=
      sumFin_congr (fun j => by rw [ratAbs_sq])
    rw [hsq_eq] at hcs
    have hsum_nn : 0 ≤ sumFin (fun j => (ratAbs (W i j) / v j) * (x j * x j)) :=
      sumFin_nonneg (fun j => Rat.mul_nonneg (rat_div_nonneg (ratAbs_nonneg _) (hv j)) (rat_sq_nonneg _))
    have h2 := rat_mul_le_mul_of_nonneg_right (hrow i) hsum_nn
    exact Rat.le_trans h1 (Rat.le_trans hcs h2)
  have hsum_rows := sumFin_le_sumFin hrow_step
  have hswap : sumFin (fun i => (R * u i) * sumFin (fun j => (ratAbs (W i j) / v j) * (x j * x j))) =
      R * sumFin (fun j => ((x j * x j) / v j) * sumFin (fun i => ratAbs (W i j) * u i)) := by
    have hpull : sumFin (fun i => (R * u i) * sumFin (fun j => (ratAbs (W i j) / v j) * (x j * x j))) =
        R * sumFin (fun i => sumFin (fun j => u i * ((ratAbs (W i j) / v j) * (x j * x j)))) := by
      rw [← sumFin_mul_left]
      exact sumFin_congr (fun i => by rw [Rat.mul_assoc, sumFin_mul_left])
    rw [hpull]
    congr 1
    rw [sumFin_comm]
    refine sumFin_congr (fun j => ?_)
    rw [← sumFin_mul_left]
    refine sumFin_congr (fun i => ?_)
    rw [Rat.div_def, Rat.div_def]
    grind
  have hcol_step : sumFin (fun j => ((x j * x j) / v j) * sumFin (fun i => ratAbs (W i j) * u i)) ≤
      C * sumFin (fun j => x j * x j) := by
    have hle : sumFin (fun j => ((x j * x j) / v j) * sumFin (fun i => ratAbs (W i j) * u i)) ≤
        sumFin (fun j => ((x j * x j) / v j) * (C * v j)) :=
      sumFin_le_sumFin (fun j =>
        Rat.mul_le_mul_of_nonneg_left (hcol j) (rat_div_nonneg (rat_sq_nonneg _) (hv j)))
    have hsimp : sumFin (fun j => ((x j * x j) / v j) * (C * v j)) =
        C * sumFin (fun j => x j * x j) := by
      rw [← sumFin_mul_left]
      refine sumFin_congr (fun j => ?_)
      have hv_ne : v j ≠ 0 := rat_ne_zero_of_pos (hv j)
      have hvc : v j * (v j)⁻¹ = 1 := Rat.mul_inv_cancel _ hv_ne
      rw [Rat.div_def]
      grind
    rw [← hsimp]
    exact hle
  calc sumFin (fun i => sumFin (fun j => W i j * x j) * sumFin (fun j => W i j * x j))
      ≤ R * sumFin (fun j => ((x j * x j) / v j) * sumFin (fun i => ratAbs (W i j) * u i)) := by
          rw [← hswap]; exact hsum_rows
    _ ≤ R * (C * sumFin (fun j => x j * x j)) :=
          Rat.mul_le_mul_of_nonneg_left hcol_step hR
    _ = (R * C) * sumFin (fun j => x j * x j) := (Rat.mul_assoc _ _ _).symm

/-- Classical unweighted Schur bound `‖W‖_2^2 ≤ ‖W‖_∞ * ‖W‖_1` as a specialization `u = v = 1`. -/
theorem schur_unweighted_bound {m n : Nat} (W : Fin m → Fin n → Rat) (R C : Rat)
    (hR : 0 ≤ R)
    (hrow : ∀ i, sumFin (fun j => ratAbs (W i j)) ≤ R)
    (hcol : ∀ j, sumFin (fun i => ratAbs (W i j)) ≤ C)
    (x : Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => W i j * x j) * sumFin (fun j => W i j * x j)) ≤
      (R * C) * sumFin (fun j => x j * x j) :=
  schur_weighted_bound W (fun _ => 1) (fun _ => 1) R C
    (fun _ => by decide) (fun _ => by decide) hR
    (fun i => by simpa [Rat.mul_one] using hrow i)
    (fun j => by simpa [Rat.mul_one] using hcol j) x

/-- Pure integer-weight Schur theorem: exact integer checks imply the rational spectral norm bound. -/
theorem schur_weighted_int_bound {m n : Nat} (W : Fin m → Fin n → Int)
    (u : Fin m → Nat) (v : Fin n → Nat) (R C : Nat)
    (hu : ∀ i, 0 < u i) (hv : ∀ j, 0 < v j)
    (hrow : ∀ i, sumFinNat (fun j => (W i j).natAbs * v j) ≤ R * u i)
    (hcol : ∀ j, sumFinNat (fun i => (W i j).natAbs * u i) ≤ C * v j)
    (x : Fin n → Rat) :
    sumFin (fun i => sumFin (fun j => (W i j : Rat) * x j) * sumFin (fun j => (W i j : Rat) * x j)) ≤
      ((R * C : Nat) : Rat) * sumFin (fun j => x j * x j) := by
  rw [rat_natCast_mul]
  refine schur_weighted_bound (fun i j => (W i j : Rat)) (fun i => (u i : Rat)) (fun j => (v j : Rat))
    (R : Rat) (C : Rat) (fun i => rat_natCast_pos (hu i)) (fun j => rat_natCast_pos (hv j))
    (rat_natCast_nonneg R) ?_ ?_ x
  · intro i
    have h1 : sumFin (fun j => ratAbs (W i j : Rat) * (v j : Rat)) =
        (sumFinNat (fun j => (W i j).natAbs * v j) : Rat) := by
      rw [sumFinNat_cast]
      refine sumFin_congr (fun j => ?_)
      rw [ratAbs_intCast_eq_natAbs, rat_natCast_mul]
    rw [h1, ← rat_natCast_mul]
    exact rat_natCast_le (hrow i)
  · intro j
    have h1 : sumFin (fun i => ratAbs (W i j : Rat) * (u i : Rat)) =
        (sumFinNat (fun i => (W i j).natAbs * u i) : Rat) := by
      rw [sumFinNat_cast]
      refine sumFin_congr (fun i => ?_)
      rw [ratAbs_intCast_eq_natAbs, rat_natCast_mul]
    rw [h1, ← rat_natCast_mul]
    exact rat_natCast_le (hcol j)

-- ============================================================================
-- Section 5: End-to-End Raw IEEE-754 BF16 Matrix → Spectral Norm Bridge
-- ============================================================================

/-- Exact BF16 Matrix Weighted Schur Soundness Theorem:
directly certifies `‖W_bf16 x‖_2^2 ≤ B * ‖x‖_2^2` from raw 16-bit BF16 integer bit patterns
using local exponent-floor exact integer arithmetic — zero floating-point trust assumptions. -/
theorem bf16_matrix_weighted_schur_sound {m n : Nat} (eBase : Nat) (heBase : 1 ≤ eBase)
    (raw : Fin m → Fin n → Nat)
    (hfit : ∀ i j, rawFitsFloor eBase (raw i j) = true)
    (u : Fin m → Nat) (v : Fin n → Nat) (R C : Nat)
    (hu : ∀ i, 0 < u i) (hv : ∀ j, 0 < v j)
    (hrow : ∀ i, sumFinNat (fun j => rawLocalAbs eBase (raw i j) * v j) ≤ R * u i)
    (hcol : ∀ j, sumFinNat (fun i => rawLocalAbs eBase (raw i j) * u i) ≤ C * v j)
    (x : Fin n → Rat) :
    let scale : Rat := ((2 ^ (eBase - 1) : Nat) : Rat) / (bf16QuantumDen : Rat)
    sumFin (fun i => sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) *
                     sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j)) ≤
      (((R * C : Nat) : Rat) * (scale * scale)) * sumFin (fun j => x j * x j) := by
  intro scale
  let Wloc : Fin m → Fin n → Int := fun i j => (BF16.ofRaw16 (raw i j)).localSignedInt eBase
  have hnatAbs : ∀ i j, (Wloc i j).natAbs = rawLocalAbs eBase (raw i j) := by
    intro i j
    dsimp [Wloc, BF16.localSignedInt]
    rw [rawLocalAbs_eq_ofRaw16]
    cases (BF16.ofRaw16 (raw i j)).sign <;> simp
  have hrow' : ∀ i, sumFinNat (fun j => (Wloc i j).natAbs * v j) ≤ R * u i := by
    intro i
    have hEq : (fun j => (Wloc i j).natAbs * v j) = (fun j => rawLocalAbs eBase (raw i j) * v j) := by
      funext j; rw [hnatAbs]
    rw [hEq]; exact hrow i
  have hcol' : ∀ j, sumFinNat (fun i => (Wloc i j).natAbs * u i) ≤ C * v j := by
    intro j
    have hEq : (fun i => (Wloc i j).natAbs * u i) = (fun i => rawLocalAbs eBase (raw i j) * u i) := by
      funext i; rw [hnatAbs]
    rw [hEq]; exact hcol j
  have hloc := schur_weighted_int_bound Wloc u v R C hu hv hrow' hcol' x
  have hscale_entry : ∀ i j, (BF16.ofRaw16 (raw i j)).toRat = scale * (Wloc i j : Rat) := by
    intro i j
    have hf := rawFitsFloor_implies eBase (raw i j) (hfit i j)
    rw [toRat_local_scale_exact eBase heBase (BF16.ofRaw16 (raw i j)) hf]
    dsimp [scale, Wloc]
    rw [Rat.div_def, Rat.div_def]
    grind
  have hlhs : sumFin (fun i => sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) *
                               sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j)) =
      (scale * scale) * sumFin (fun i => sumFin (fun j => (Wloc i j : Rat) * x j) *
                                         sumFin (fun j => (Wloc i j : Rat) * x j)) := by
    rw [← sumFin_mul_left]
    refine sumFin_congr (fun i => ?_)
    have hinner : sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) =
        scale * sumFin (fun j => (Wloc i j : Rat) * x j) := by
      rw [← sumFin_mul_left]
      exact sumFin_congr (fun j => by rw [hscale_entry, Rat.mul_assoc])
    rw [hinner]
    grind
  rw [hlhs]
  have hmul := Rat.mul_le_mul_of_nonneg_left hloc (rat_sq_nonneg scale)
  have hrhs_eq : scale * scale * (((R * C : Nat) : Rat) * sumFin (fun j => x j * x j)) =
      (((R * C : Nat) : Rat) * (scale * scale)) * sumFin (fun j => x j * x j) := by grind
  rw [hrhs_eq] at hmul
  exact hmul

-- ============================================================================
-- Section 6: Exact Lossless Block-Additive & Hierarchical Block-Norm Composition
-- ============================================================================

/-- Exact Lossless Tiled Block-Additive Schur Composition (`P × Q` tiles of `r × c`):
combining certified per-tile weighted row sums `Rblk` and col sums `Cblk` across all
tiles yields the exact full-matrix `(P * r) × (Q * c)` spectral norm bound with ZERO
tightness loss relative to monolithic full-matrix Schur. -/
theorem block_additive_schur_sound {P Q r c : Nat}
    (W : Fin P → Fin Q → Fin r → Fin c → Int)
    (u : Fin P → Fin r → Nat) (v : Fin Q → Fin c → Nat)
    (Rblk : Fin P → Fin Q → Fin r → Nat) (Cblk : Fin P → Fin Q → Fin c → Nat)
    (R C : Nat)
    (_hu : ∀ a i, 0 < u a i) (hv : ∀ b j, 0 < v b j)
    (htileR : ∀ a b i, sumFinNat (fun j => (W a b i j).natAbs * v b j) ≤ Rblk a b i)
    (htileC : ∀ a b j, sumFinNat (fun i => (W a b i j).natAbs * u a i) ≤ Cblk a b j)
    (hsumR : ∀ a i, sumFinNat (fun b => Rblk a b i) ≤ R * u a i)
    (hsumC : ∀ b j, sumFinNat (fun a => Cblk a b j) ≤ C * v b j)
    (x : Fin Q → Fin c → Rat) :
    sumFin (fun a => sumFin (fun i =>
        sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)) *
        sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)))) ≤
      ((R * C : Nat) : Rat) * sumFin (fun b => sumFin (fun j => x b j * x b j)) := by
  have hrow_cs : ∀ a i,
      sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)) *
      sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)) ≤
        ((R : Rat) * (u a i : Rat)) *
          sumFin (fun b => sumFin (fun j =>
            (((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j))) := by
    intro a i
    have hv_pos : ∀ b j, (0 : Rat) < (v b j : Rat) := fun b j => rat_natCast_pos (hv b j)
    have hA_le : sumFin (fun b => sumFin (fun j => ((W a b i j).natAbs : Rat) * (v b j : Rat))) ≤
        (R : Rat) * (u a i : Rat) := by
      have h1 : ∀ b, sumFin (fun j => ((W a b i j).natAbs : Rat) * (v b j : Rat)) ≤ (Rblk a b i : Rat) := by
        intro b
        have hcast : sumFin (fun j => ((W a b i j).natAbs : Rat) * (v b j : Rat)) =
            (sumFinNat (fun j => (W a b i j).natAbs * v b j) : Rat) := by
          rw [sumFinNat_cast]
          exact sumFin_congr (fun j => (rat_natCast_mul _ _).symm)
        rw [hcast]
        exact rat_natCast_le (htileR a b i)
      have h2 := sumFin_le_sumFin h1
      rw [← sumFinNat_cast] at h2
      have h3 : (sumFinNat (fun b => Rblk a b i) : Rat) ≤ ((R * u a i : Nat) : Rat) :=
        rat_natCast_le (hsumR a i)
      rw [rat_natCast_mul] at h3
      exact Rat.le_trans h2 h3
    let S1 : Rat := sumFin (fun b => sumFin (fun j => ((W a b i j).natAbs : Rat) * ratAbs (x b j)))
    let A : Rat := sumFin (fun b => sumFin (fun j => ((W a b i j).natAbs : Rat) * (v b j : Rat)))
    let B : Rat := sumFin (fun b => sumFin (fun j => (((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j)))
    have hS1_ge : sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)) *
        sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)) ≤ S1 * S1 := by
      have hle1 : sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)) ≤ S1 :=
        sumFin_le_sumFin (fun b => by
          refine Rat.le_trans (sumFin_le_sumFin_abs _) (sumFin_le_sumFin (fun j => ?_))
          rw [ratAbs_mul, ratAbs_intCast_eq_natAbs]; exact Rat.le_refl)
      have hle2 : -sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)) ≤ S1 := by
        rw [← sumFin_neg]
        exact sumFin_le_sumFin (fun b => by
          refine Rat.le_trans (neg_sumFin_le_sumFin_abs _) (sumFin_le_sumFin (fun j => ?_))
          rw [ratAbs_mul, ratAbs_intCast_eq_natAbs]; exact Rat.le_refl)
      exact rat_sq_le_sq_of_abs_le hle1 hle2
    have hquad : ∀ t : Rat, 0 ≤ t * t * A - 2 * t * S1 + B := by
      intro t
      have hnn : 0 ≤ sumFin (fun b => sumFin (fun j =>
          (((W a b i j).natAbs : Rat) / (v b j : Rat)) *
          ((t * (v b j : Rat) - ratAbs (x b j)) * (t * (v b j : Rat) - ratAbs (x b j))))) :=
        sumFin_nonneg (fun b => sumFin_nonneg (fun j =>
          Rat.mul_nonneg (rat_div_nonneg (rat_natCast_nonneg (W a b i j).natAbs) (hv_pos b j))
            (rat_sq_nonneg (t * (v b j : Rat) - ratAbs (x b j)))))
      have hexp : ∀ b j, (((W a b i j).natAbs : Rat) / (v b j : Rat)) *
          ((t * (v b j : Rat) - ratAbs (x b j)) * (t * (v b j : Rat) - ratAbs (x b j))) =
          t * t * (((W a b i j).natAbs : Rat) * (v b j : Rat))
          - 2 * t * (((W a b i j).natAbs : Rat) * ratAbs (x b j))
          + (((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j) := by
        intro b j
        have hvne : (v b j : Rat) ≠ 0 := rat_ne_zero_of_pos (hv_pos b j)
        have hvc : (v b j : Rat) * (v b j : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ hvne
        have hsqx : ratAbs (x b j) * ratAbs (x b j) = x b j * x b j := ratAbs_sq (x b j)
        rw [Rat.div_def]
        grind
      have htot : sumFin (fun b => sumFin (fun j => (((W a b i j).natAbs : Rat) / (v b j : Rat)) *
          ((t * (v b j : Rat) - ratAbs (x b j)) * (t * (v b j : Rat) - ratAbs (x b j))))) =
          t * t * A - 2 * t * S1 + B := by
        rw [sumFin_congr (fun b => sumFin_congr (fun j => hexp b j))]
        rw [sumFin_congr (fun b => sumFin_add _ _), sumFin_add]
        rw [sumFin_congr (fun b => sumFin_sub _ _), sumFin_sub]
        have hA' : sumFin (fun b => sumFin (fun j => t * t * (((W a b i j).natAbs : Rat) * (v b j : Rat)))) = t * t * A := by
          rw [sumFin_congr (fun b => sumFin_mul_left (t * t) _), sumFin_mul_left]
        have hS' : sumFin (fun b => sumFin (fun j => 2 * t * (((W a b i j).natAbs : Rat) * ratAbs (x b j)))) = 2 * t * S1 := by
          rw [sumFin_congr (fun b => sumFin_mul_left (2 * t) _), sumFin_mul_left]
        rw [hA', hS']
      rw [htot] at hnn
      exact hnn
    have hcs2 : S1 * S1 ≤ A * B := by
      by_cases hA0 : A = 0
      · have hS1_nn : 0 ≤ S1 := sumFin_nonneg (fun b => sumFin_nonneg (fun j =>
          Rat.mul_nonneg (rat_natCast_nonneg _) (ratAbs_nonneg _)))
        have hS1_0 : S1 = 0 := by
          by_cases h0 : S1 = 0
          · exact h0
          · have hS1_pos : 0 < S1 := rat_lt_of_ne_of_le hS1_nn (Ne.symm h0)
            let t0 : Rat := (B + 1) / (2 * S1)
            have hq := hquad t0
            have h2s_ne : 2 * S1 ≠ 0 := rat_ne_zero_of_pos (Rat.mul_pos (by decide) hS1_pos)
            have h2sc : (2 * S1) * (2 * S1)⁻¹ = 1 := Rat.mul_inv_cancel _ h2s_ne
            have hbad_eq : t0 * t0 * A - 2 * t0 * S1 + B = -1 := by
              dsimp [t0]
              rw [Rat.div_def]
              grind
            rw [hbad_eq] at hq
            exact absurd hq (by decide)
        rw [hS1_0, hA0, Rat.zero_mul, Rat.zero_mul]; exact Rat.le_refl
      · have hA_nn : 0 ≤ A := sumFin_nonneg (fun b => sumFin_nonneg (fun j =>
          Rat.mul_nonneg (rat_natCast_nonneg _) (Rat.le_of_lt (hv_pos b j))))
        have hq := hquad (S1 / A)
        have hmulA := Rat.mul_nonneg hA_nn hq
        have hAc : A * A⁻¹ = 1 := Rat.mul_inv_cancel A hA0
        have hsimp : A * ((S1 / A) * (S1 / A) * A - 2 * (S1 / A) * S1 + B) = A * B - S1 * S1 := by
          rw [Rat.div_def]
          grind
        rw [hsimp] at hmulA
        exact rat_le_of_sub_nonneg hmulA
    have hB_nn : 0 ≤ B := sumFin_nonneg (fun b => sumFin_nonneg (fun j =>
      Rat.mul_nonneg (rat_div_nonneg (rat_natCast_nonneg _) (hv_pos b j)) (rat_sq_nonneg _)))
    exact Rat.le_trans hS1_ge (Rat.le_trans hcs2 (rat_mul_le_mul_of_nonneg_right hA_le hB_nn))
  have hsum_rows := sumFin_le_sumFin (fun a => sumFin_le_sumFin (fun i => hrow_cs a i))
  have hswap : sumFin (fun a => sumFin (fun i =>
        ((R : Rat) * (u a i : Rat)) *
          sumFin (fun b => sumFin (fun j =>
            (((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j))))) =
      (R : Rat) * sumFin (fun b => sumFin (fun j =>
        ((x b j * x b j) / (v b j : Rat)) *
          sumFin (fun a => sumFin (fun i => ((W a b i j).natAbs : Rat) * (u a i : Rat))))) := by
    have h1 : sumFin (fun a => sumFin (fun i =>
          ((R : Rat) * (u a i : Rat)) *
            sumFin (fun b => sumFin (fun j =>
              (((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j))))) =
        (R : Rat) * sumFin (fun a => sumFin (fun b => sumFin (fun i => sumFin (fun j =>
          (u a i : Rat) * ((((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j)))))) := by
      rw [← sumFin_mul_left]
      refine sumFin_congr (fun a => ?_)
      have hinner : sumFin (fun i => ((R : Rat) * (u a i : Rat)) *
            sumFin (fun b => sumFin (fun j =>
              (((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j)))) =
          (R : Rat) * sumFin (fun i => sumFin (fun b => sumFin (fun j =>
            (u a i : Rat) * ((((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j))))) := by
        rw [← sumFin_mul_left]
        refine sumFin_congr (fun i => ?_)
        rw [Rat.mul_assoc]
        congr 1
        rw [← sumFin_mul_left]
        exact sumFin_congr (fun b => (sumFin_mul_left _ _).symm)
      rw [hinner]
      congr 1
      exact sumFin_comm _
    rw [h1]
    congr 1
    rw [sumFin_comm]
    refine sumFin_congr (fun b => ?_)
    have hsw_inner : sumFin (fun a => sumFin (fun i => sumFin (fun j =>
          (u a i : Rat) * ((((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j))))) =
        sumFin (fun a => sumFin (fun j => sumFin (fun i =>
          (u a i : Rat) * ((((W a b i j).natAbs : Rat) / (v b j : Rat)) * (x b j * x b j))))) :=
      sumFin_congr (fun a => sumFin_comm _)
    rw [hsw_inner, sumFin_comm]
    refine sumFin_congr (fun j => ?_)
    rw [← sumFin_mul_left]
    refine sumFin_congr (fun a => ?_)
    rw [← sumFin_mul_left]
    refine sumFin_congr (fun i => ?_)
    rw [Rat.div_def, Rat.div_def]
    grind
  have hcol_le : ∀ b j,
      sumFin (fun a => sumFin (fun i => ((W a b i j).natAbs : Rat) * (u a i : Rat))) ≤
        (C : Rat) * (v b j : Rat) := by
    intro b j
    have h1 : ∀ a, sumFin (fun i => ((W a b i j).natAbs : Rat) * (u a i : Rat)) ≤ (Cblk a b j : Rat) := by
      intro a
      have hcast : sumFin (fun i => ((W a b i j).natAbs : Rat) * (u a i : Rat)) =
          (sumFinNat (fun i => (W a b i j).natAbs * u a i) : Rat) := by
        rw [sumFinNat_cast]
        exact sumFin_congr (fun i => (rat_natCast_mul _ _).symm)
      rw [hcast]
      exact rat_natCast_le (htileC a b j)
    have h2 := sumFin_le_sumFin h1
    rw [← sumFinNat_cast] at h2
    have h3 : (sumFinNat (fun a => Cblk a b j) : Rat) ≤ ((C * v b j : Nat) : Rat) :=
      rat_natCast_le (hsumC b j)
    rw [rat_natCast_mul] at h3
    exact Rat.le_trans h2 h3
  have hcol_sum : sumFin (fun b => sumFin (fun j =>
      ((x b j * x b j) / (v b j : Rat)) *
        sumFin (fun a => sumFin (fun i => ((W a b i j).natAbs : Rat) * (u a i : Rat))))) ≤
      (C : Rat) * sumFin (fun b => sumFin (fun j => x b j * x b j)) := by
    have h1 := sumFin_le_sumFin (fun b => sumFin_le_sumFin (fun j =>
      Rat.mul_le_mul_of_nonneg_left (hcol_le b j)
        (rat_div_nonneg (rat_sq_nonneg (x b j)) (rat_natCast_pos (hv b j)))))
    have h2 : sumFin (fun b => sumFin (fun j =>
        ((x b j * x b j) / (v b j : Rat)) * ((C : Rat) * (v b j : Rat)))) =
        (C : Rat) * sumFin (fun b => sumFin (fun j => x b j * x b j)) := by
      rw [← sumFin_mul_left]
      refine sumFin_congr (fun b => ?_)
      rw [← sumFin_mul_left]
      refine sumFin_congr (fun j => ?_)
      have hvne : (v b j : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_natCast_pos (hv b j))
      have hvc : (v b j : Rat) * (v b j : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ hvne
      rw [Rat.div_def]
      grind
    rw [← h2]
    exact h1
  rw [rat_natCast_mul]
  calc sumFin (fun a => sumFin (fun i =>
        sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j)) *
        sumFin (fun b => sumFin (fun j => (W a b i j : Rat) * x b j))))
      ≤ (R : Rat) * sumFin (fun b => sumFin (fun j =>
          ((x b j * x b j) / (v b j : Rat)) *
            sumFin (fun a => sumFin (fun i => ((W a b i j).natAbs : Rat) * (u a i : Rat))))) := by
          rw [← hswap]; exact hsum_rows
    _ ≤ (R : Rat) * ((C : Rat) * sumFin (fun b => sumFin (fun j => x b j * x b j))) :=
          Rat.mul_le_mul_of_nonneg_left hcol_sum (rat_natCast_nonneg R)
    _ = ((R : Rat) * (C : Rat)) * sumFin (fun b => sumFin (fun j => x b j * x b j)) :=
          (Rat.mul_assoc _ _ _).symm

/-- Hierarchical Block-Norm Spectral Composition (`‖[W_ab]‖_2 ≤ ‖[B_ab]‖_2` over `Rat`, ZERO `sqrt`):
if every block `W a b : Fin r → Fin c → Rat` has certified spectral-norm bound `B a b ≥ 0`,
and the coarse `P × Q` block-norm matrix `B` satisfies weighted Schur `(U, V, R_M, C_M)`,
then the full `(P * r) × (Q * c)` block matrix satisfies `‖W x‖_2^2 ≤ (R_M * C_M) * ‖x‖_2^2`. -/
theorem block_norm_composition_sound {P Q r c : Nat}
    (W : Fin P → Fin Q → Fin r → Fin c → Rat)
    (B : Fin P → Fin Q → Rat)
    (U : Fin P → Rat) (V : Fin Q → Rat) (RM CM : Rat)
    (hB_nn : ∀ a b, 0 ≤ B a b)
    (_hU : ∀ a, 0 < U a) (hV : ∀ b, 0 < V b) (hRM : 0 ≤ RM)
    (hblk : ∀ a b (y : Fin c → Rat),
      sumFin (fun i => sumFin (fun j => W a b i j * y j) * sumFin (fun j => W a b i j * y j)) ≤
        (B a b * B a b) * sumFin (fun j => y j * y j))
    (hrowM : ∀ a, sumFin (fun b => B a b * V b) ≤ RM * U a)
    (hcolM : ∀ b, sumFin (fun a => B a b * U a) ≤ CM * V b)
    (x : Fin Q → Fin c → Rat) :
    sumFin (fun a => sumFin (fun i =>
        sumFin (fun b => sumFin (fun j => W a b i j * x b j)) *
        sumFin (fun b => sumFin (fun j => W a b i j * x b j)))) ≤
      (RM * CM) * sumFin (fun b => sumFin (fun j => x b j * x b j)) := by
  have hrow_block : ∀ a : Fin P,
      sumFin (fun i =>
        sumFin (fun b => sumFin (fun j => W a b i j * x b j)) *
        sumFin (fun b => sumFin (fun j => W a b i j * x b j))) ≤
      (RM * U a) * sumFin (fun b => (B a b / V b) * sumFin (fun j => x b j * x b j)) := by
    intro a
    let y : Fin Q → Fin r → Rat := fun b i => sumFin (fun j => W a b i j * x b j)
    have hy_zero : ∀ b i, B a b = 0 → y b i = 0 := by
      intro b i hB0
      have hbnd := hblk a b (x b)
      rw [hB0, Rat.zero_mul, Rat.zero_mul] at hbnd
      have hpart : ∀ (k : Nat) (g : Fin k → Rat), (∀ idx, 0 ≤ g idx) → ∀ idx, g idx ≤ sumFin g := by
        intro k
        induction k with
        | zero => intro g _ idx; exact Fin.elim0 idx
        | succ k ih =>
          intro g hgnn idx
          simp only [sumFin]
          by_cases hlast : idx.val = k
          · have heq : idx = Fin.last k := Fin.ext hlast
            rw [heq]
            have h0 := sumFin_nonneg (fun j : Fin k => hgnn j.castSucc)
            have h := rat_add_le_add h0 (Rat.le_refl (a := g (Fin.last k)))
            have hz : (0 : Rat) + g (Fin.last k) = g (Fin.last k) := by grind
            rw [hz] at h; exact h
          · have hlt : idx.val < k := by omega
            let idx' : Fin k := ⟨idx.val, hlt⟩
            have heq : idx = idx'.castSucc := Fin.ext rfl
            rw [heq]
            have h1 := ih (fun j => g j.castSucc) (fun j => hgnn j.castSucc) idx'
            have h2 := hgnn (Fin.last k)
            have h := rat_add_le_add h1 h2
            have hz : g idx'.castSucc + 0 = g idx'.castSucc := by grind
            rw [hz] at h; exact h
      have hle0 : y b i * y b i ≤ 0 :=
        Rat.le_trans (hpart r (fun idx => y b idx * y b idx) (fun idx => rat_sq_nonneg _) i) hbnd
      by_cases hy0 : y b i = 0
      · exact hy0
      · have hpos : 0 < y b i * y b i := by
          rcases rat_lt_or_gt_of_ne hy0 with hlt | hgt
          · have hn : 0 < -y b i := by
              have h1 : 0 < 0 - y b i := (Rat.lt_iff_sub_pos (y b i) 0).mp hlt
              have h2 : (0 : Rat) - y b i = -y b i := by grind
              rw [h2] at h1; exact h1
            have hmul := Rat.mul_pos hn hn
            have heq : (-y b i) * (-y b i) = y b i * y b i := by grind
            rw [heq] at hmul; exact hmul
          · exact Rat.mul_pos hgt hgt
        exact absurd hpos (rat_not_lt_of_le hle0)
    have hcoord : ∀ i : Fin r,
        sumFin (fun b => y b i) * sumFin (fun b => y b i) ≤
          sumFin (fun b => B a b * V b) *
            sumFin (fun b => if B a b = 0 then 0 else (1 / (B a b * V b)) * (y b i * y b i)) := by
      intro i
      let z : Fin Q → Rat := fun b => if B a b = 0 then 0 else y b i / B a b
      have heq_y : sumFin (fun b => y b i) = sumFin (fun b => B a b * z b) := by
        refine sumFin_congr (fun b => ?_)
        dsimp [z]
        by_cases hB0 : B a b = 0
        · simp [hB0, hy_zero b i hB0]
        · simp only [hB0, ↓reduceIte]
          have hBc : B a b * (B a b)⁻¹ = 1 := Rat.mul_inv_cancel _ hB0
          rw [Rat.div_def]; grind
      rw [heq_y]
      have hcs := rat_weighted_cauchy_schwarz (fun b => B a b) V z (fun b => hB_nn a b) hV
      have hrhs : sumFin (fun b => (B a b / V b) * (z b * z b)) =
          sumFin (fun b => if B a b = 0 then 0 else (1 / (B a b * V b)) * (y b i * y b i)) := by
        refine sumFin_congr (fun b => ?_)
        dsimp [z]
        by_cases hB0 : B a b = 0
        · simp [hB0]
        · simp only [hB0, ↓reduceIte]
          have hVne : V b ≠ 0 := rat_ne_zero_of_pos (hV b)
          have hBc : B a b * (B a b)⁻¹ = 1 := Rat.mul_inv_cancel _ hB0
          have hinv := rat_inv_mul_eq hB0 hVne
          rw [Rat.div_def, Rat.div_def, Rat.div_def, hinv]
          grind
      rw [hrhs] at hcs
      exact hcs
    have hsum_i := sumFin_le_sumFin hcoord
    rw [sumFin_mul_left, sumFin_comm] at hsum_i
    have hper_b : sumFin (fun b => sumFin (fun i =>
          if B a b = 0 then 0 else (1 / (B a b * V b)) * (y b i * y b i))) ≤
        sumFin (fun b => (B a b / V b) * sumFin (fun j => x b j * x b j)) := by
      refine sumFin_le_sumFin (fun b => ?_)
      by_cases hB0 : B a b = 0
      · simp only [hB0, ↓reduceIte]
        rw [sumFin_zero, Rat.div_def, Rat.zero_mul, Rat.zero_mul]
        exact Rat.le_refl
      · simp only [hB0, ↓reduceIte]
        rw [sumFin_mul_left]
        have hBpos : 0 < B a b := rat_lt_of_ne_of_le (hB_nn a b) (Ne.symm hB0)
        have hinv_nn : 0 ≤ 1 / (B a b * V b) :=
          rat_div_nonneg (by decide) (Rat.mul_pos hBpos (hV b))
        have hbnd := Rat.mul_le_mul_of_nonneg_left (hblk a b (x b)) hinv_nn
        have hVne : V b ≠ 0 := rat_ne_zero_of_pos (hV b)
        have hBc : B a b * (B a b)⁻¹ = 1 := Rat.mul_inv_cancel _ hB0
        have hinv := rat_inv_mul_eq hB0 hVne
        have hsimp : (1 / (B a b * V b)) * ((B a b * B a b) * sumFin (fun j => x b j * x b j)) =
            (B a b / V b) * sumFin (fun j => x b j * x b j) := by
          rw [Rat.div_def, Rat.div_def, hinv]
          grind
        rw [hsimp] at hbnd
        exact hbnd
    have hBV_nn : 0 ≤ sumFin (fun b => B a b * V b) :=
      sumFin_nonneg (fun b => Rat.mul_nonneg (hB_nn a b) (Rat.le_of_lt (hV b)))
    have hrhs_nn : 0 ≤ sumFin (fun b => (B a b / V b) * sumFin (fun j => x b j * x b j)) :=
      sumFin_nonneg (fun b => Rat.mul_nonneg (rat_div_nonneg (hB_nn a b) (hV b))
        (sumFin_nonneg (fun j => rat_sq_nonneg _)))
    exact Rat.le_trans hsum_i (Rat.le_trans
      (Rat.mul_le_mul_of_nonneg_left hper_b hBV_nn)
      (rat_mul_le_mul_of_nonneg_right (hrowM a) hrhs_nn))
  have hsum_a := sumFin_le_sumFin hrow_block
  have hswap : sumFin (fun a => (RM * U a) * sumFin (fun b => (B a b / V b) * sumFin (fun j => x b j * x b j))) =
      RM * sumFin (fun b => (sumFin (fun j => x b j * x b j) / V b) * sumFin (fun a => B a b * U a)) := by
    have hpull : sumFin (fun a => (RM * U a) * sumFin (fun b => (B a b / V b) * sumFin (fun j => x b j * x b j))) =
        RM * sumFin (fun a => sumFin (fun b => U a * ((B a b / V b) * sumFin (fun j => x b j * x b j)))) := by
      rw [← sumFin_mul_left]
      exact sumFin_congr (fun a => by rw [Rat.mul_assoc, sumFin_mul_left])
    rw [hpull]
    congr 1
    rw [sumFin_comm]
    refine sumFin_congr (fun b => ?_)
    rw [← sumFin_mul_left]
    refine sumFin_congr (fun a => ?_)
    rw [Rat.div_def, Rat.div_def]
    grind
  have hcol_step : sumFin (fun b => (sumFin (fun j => x b j * x b j) / V b) * sumFin (fun a => B a b * U a)) ≤
      CM * sumFin (fun b => sumFin (fun j => x b j * x b j)) := by
    have h1 := sumFin_le_sumFin (fun b =>
      Rat.mul_le_mul_of_nonneg_left (hcolM b)
        (rat_div_nonneg (sumFin_nonneg (fun j : Fin c => rat_sq_nonneg (x b j))) (hV b)))
    have h2 : sumFin (fun b => (sumFin (fun j => x b j * x b j) / V b) * (CM * V b)) =
        CM * sumFin (fun b => sumFin (fun j => x b j * x b j)) := by
      rw [← sumFin_mul_left]
      refine sumFin_congr (fun b => ?_)
      have hVne : V b ≠ 0 := rat_ne_zero_of_pos (hV b)
      have hVc : V b * (V b)⁻¹ = 1 := Rat.mul_inv_cancel _ hVne
      rw [Rat.div_def]
      grind
    rw [← h2]
    exact h1
  calc sumFin (fun a => sumFin (fun i =>
        sumFin (fun b => sumFin (fun j => W a b i j * x b j)) *
        sumFin (fun b => sumFin (fun j => W a b i j * x b j))))
      ≤ RM * sumFin (fun b => (sumFin (fun j => x b j * x b j) / V b) * sumFin (fun a => B a b * U a)) := by
          rw [← hswap]; exact hsum_a
    _ ≤ RM * (CM * sumFin (fun b => sumFin (fun j => x b j * x b j))) :=
          Rat.mul_le_mul_of_nonneg_left hcol_step hRM
    _ = (RM * CM) * sumFin (fun b => sumFin (fun j => x b j * x b j)) :=
          (Rat.mul_assoc _ _ _).symm

-- ============================================================================
-- Section 7: Proved-Sound Executable Boolean Checkers
-- ============================================================================

/-- Boolean quantifier over `Fin n` that executes without classical choice. -/
def allFin : (n : Nat) → (Fin n → Bool) → Bool
  | 0, _ => true
  | n + 1, p => allFin n (fun i => p i.castSucc) && p (Fin.last n)

theorem allFin_eq_true_iff {n : Nat} (p : Fin n → Bool) :
    allFin n p = true ↔ ∀ i : Fin n, p i = true := by
  induction n with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ n ih =>
    simp only [allFin, Bool.and_eq_true, ih]
    constructor
    · intro ⟨h1, h2⟩ i
      by_cases hlast : i.val = n
      · have : i = Fin.last n := Fin.ext hlast
        rw [this]; exact h2
      · have hlt : i.val < n := by omega
        exact h1 ⟨i.val, hlt⟩
    · intro h
      exact ⟨fun i => h i.castSucc, h (Fin.last n)⟩

/-- Executable raw BF16 weighted Schur checker whose soundness is machine-checked below. -/
def checkWeightedSchurBF16 {m n : Nat} (eBase : Nat) (raw : Fin m → Fin n → Nat)
    (u : Fin m → Nat) (v : Fin n → Nat) (R C : Nat) : Bool :=
  decide (1 ≤ eBase) &&
  allFin m (fun i => decide (0 < u i)) &&
  allFin n (fun j => decide (0 < v j)) &&
  allFin m (fun i => allFin n (fun j => rawFitsFloor eBase (raw i j))) &&
  allFin m (fun i => decide (sumFinNat (fun j => rawLocalAbs eBase (raw i j) * v j) ≤ R * u i)) &&
  allFin n (fun j => decide (sumFinNat (fun i => rawLocalAbs eBase (raw i j) * u i) ≤ C * v j))

/-- Soundness Theorem for the Executable BF16 Weighted Schur Checker:
if `checkWeightedSchurBF16` returns `true`, then every raw entry is finite and fits `eBase`,
and the exact rational BF16 operator norm is certified bounded by `R * C * scale^2`. -/
theorem checkWeightedSchurBF16_sound {m n : Nat} (eBase : Nat) (raw : Fin m → Fin n → Nat)
    (u : Fin m → Nat) (v : Fin n → Nat) (R C : Nat)
    (hok : checkWeightedSchurBF16 eBase raw u v R C = true) (x : Fin n → Rat) :
    let scale : Rat := ((2 ^ (eBase - 1) : Nat) : Rat) / (bf16QuantumDen : Rat)
    sumFin (fun i => sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) *
                     sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j)) ≤
      (((R * C : Nat) : Rat) * (scale * scale)) * sumFin (fun j => x j * x j) := by
  unfold checkWeightedSchurBF16 at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq, allFin_eq_true_iff] at hok
  rcases hok with ⟨⟨⟨⟨⟨heBase, hu⟩, hv⟩, hfit⟩, hrow⟩, hcol⟩
  exact bf16_matrix_weighted_schur_sound eBase heBase raw hfit u v R C hu hv hrow hcol x

/-- Executable coarse block-norm weighted Schur checker (`P × Q` nonnegative integer bounds). -/
def checkCoarseBlockSchur {P Q : Nat} (B : Fin P → Fin Q → Nat)
    (U : Fin P → Nat) (V : Fin Q → Nat) (RM CM : Nat) : Bool :=
  allFin P (fun a => decide (0 < U a)) &&
  allFin Q (fun b => decide (0 < V b)) &&
  allFin P (fun a => decide (sumFinNat (fun b => B a b * V b) ≤ RM * U a)) &&
  allFin Q (fun b => decide (sumFinNat (fun a => B a b * U a) ≤ CM * V b))

/-- Soundness Theorem for Coarse Block-Norm Composition Checker:
composes arbitrary `P × Q` per-block spectral certificates into a full `(P * r) × (Q * c)` bound. -/
theorem checkCoarseBlockSchur_sound {P Q r c : Nat}
    (W : Fin P → Fin Q → Fin r → Fin c → Rat)
    (B : Fin P → Fin Q → Nat) (scaleB : Rat) (hscale_nn : 0 ≤ scaleB)
    (U : Fin P → Nat) (V : Fin Q → Nat) (RM CM : Nat)
    (hok : checkCoarseBlockSchur B U V RM CM = true)
    (hblk : ∀ a b (y : Fin c → Rat),
      sumFin (fun i => sumFin (fun j => W a b i j * y j) * sumFin (fun j => W a b i j * y j)) ≤
        (((B a b : Rat) * scaleB) * ((B a b : Rat) * scaleB)) * sumFin (fun j => y j * y j))
    (x : Fin Q → Fin c → Rat) :
    sumFin (fun a => sumFin (fun i =>
        sumFin (fun b => sumFin (fun j => W a b i j * x b j)) *
        sumFin (fun b => sumFin (fun j => W a b i j * x b j)))) ≤
      ((((RM * CM : Nat) : Rat)) * (scaleB * scaleB)) * sumFin (fun b => sumFin (fun j => x b j * x b j)) := by
  unfold checkCoarseBlockSchur at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq, allFin_eq_true_iff] at hok
  rcases hok with ⟨⟨⟨hU, hV⟩, hrow⟩, hcol⟩
  have hcomp := block_norm_composition_sound W
    (fun a b => (B a b : Rat) * scaleB)
    (fun a => (U a : Rat)) (fun b => (V b : Rat))
    ((RM : Rat) * scaleB) ((CM : Rat) * scaleB)
    (fun a b => Rat.mul_nonneg (rat_natCast_nonneg _) hscale_nn)
    (fun a => rat_natCast_pos (hU a)) (fun b => rat_natCast_pos (hV b))
    (Rat.mul_nonneg (rat_natCast_nonneg RM) hscale_nn)
    hblk
    (fun a => by
      have h1 : sumFin (fun b => (B a b : Rat) * scaleB * (V b : Rat)) =
          scaleB * (sumFinNat (fun b => B a b * V b) : Rat) := by
        rw [sumFinNat_cast, ← sumFin_mul_left]
        refine sumFin_congr (fun b => ?_)
        rw [rat_natCast_mul]; grind
      rw [h1]
      have hle : (sumFinNat (fun b => B a b * V b) : Rat) ≤ (RM : Rat) * (U a : Rat) := by
        rw [← rat_natCast_mul]; exact rat_natCast_le (hrow a)
      have hm := Rat.mul_le_mul_of_nonneg_left hle hscale_nn
      have heq : scaleB * ((RM : Rat) * (U a : Rat)) = (RM : Rat) * scaleB * (U a : Rat) := by grind
      rw [heq] at hm; exact hm)
    (fun b => by
      have h1 : sumFin (fun a => (B a b : Rat) * scaleB * (U a : Rat)) =
          scaleB * (sumFinNat (fun a => B a b * U a) : Rat) := by
        rw [sumFinNat_cast, ← sumFin_mul_left]
        refine sumFin_congr (fun a => ?_)
        rw [rat_natCast_mul]; grind
      rw [h1]
      have hle : (sumFinNat (fun a => B a b * U a) : Rat) ≤ (CM : Rat) * (V b : Rat) := by
        rw [← rat_natCast_mul]; exact rat_natCast_le (hcol b)
      have hm := Rat.mul_le_mul_of_nonneg_left hle hscale_nn
      have heq : scaleB * ((CM : Rat) * (V b : Rat)) = (CM : Rat) * scaleB * (V b : Rat) := by grind
      rw [heq] at hm; exact hm)
    x
  have hcoeff : ((RM : Rat) * scaleB) * ((CM : Rat) * scaleB) =
      ((RM * CM : Nat) : Rat) * (scaleB * scaleB) := by
    rw [rat_natCast_mul]; grind
  rw [hcoeff] at hcomp
  exact hcomp

-- ============================================================================
-- Section 8: Constant-Depth O(1) Kernel Lookup Trees (Zero Linear List Indexing)
-- ============================================================================

/-- Constant-depth 2-way tuple for O(1) pure-kernel indexing. -/
structure Vec2 (α : Type) where
  x0 : α
  x1 : α

/-- Constant-depth 4-way tuple for O(1) pure-kernel indexing. -/
structure Vec4 (α : Type) where
  x0 : α
  x1 : α
  x2 : α
  x3 : α

/-- Constant-depth 8-way tuple for O(1) pure-kernel indexing. -/
structure Vec8 (α : Type) where
  x0 : α
  x1 : α
  x2 : α
  x3 : α
  x4 : α
  x5 : α
  x6 : α
  x7 : α

def get2 {α : Type} (v : Vec2 α) : Nat → α
  | 0 => v.x0
  | _ => v.x1

def get4 {α : Type} (v : Vec4 α) : Nat → α
  | 0 => v.x0
  | 1 => v.x1
  | 2 => v.x2
  | _ => v.x3

def get8 {α : Type} (v : Vec8 α) : Nat → α
  | 0 => v.x0
  | 1 => v.x1
  | 2 => v.x2
  | 3 => v.x3
  | 4 => v.x4
  | 5 => v.x5
  | 6 => v.x6
  | _ => v.x7

abbrev Vec16 (α : Type) := Vec2 (Vec8 α)
abbrev Vec32 (α : Type) := Vec4 (Vec8 α)
abbrev Vec64 (α : Type) := Vec8 (Vec8 α)
abbrev Vec128 (α : Type) := Vec2 (Vec64 α)
abbrev Vec256 (α : Type) := Vec4 (Vec64 α)

def get16 {α : Type} (v : Vec16 α) (i : Fin 16) : α :=
  get8 (get2 v (i.val / 8)) (i.val % 8)

def get32 {α : Type} (v : Vec32 α) (i : Fin 32) : α :=
  get8 (get4 v (i.val / 8)) (i.val % 8)

def get64 {α : Type} (v : Vec64 α) (i : Fin 64) : α :=
  get8 (get8 v (i.val / 8)) (i.val % 8)

def get128 {α : Type} (v : Vec128 α) (i : Fin 128) : α :=
  get64 (get2 v (i.val / 64)) ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩

def get256 {α : Type} (v : Vec256 α) (i : Fin 256) : α :=
  get64 (get4 v (i.val / 64)) ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩

end SchurScale
