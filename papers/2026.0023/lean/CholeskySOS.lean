import Std
import BF16Exact
import SchurScale

/-!
# Arbitrary-Dimension Higham-Rump Scaled-Integer Cholesky SPD & SOS Desingularization

Proves exact sum-of-squares (SOS) strict positive definiteness and certified minimum
eigenvalue lower bounds `x^T (G - Δ) x ≥ (μ / S^2) * ‖x‖_2^2 > 0` for arbitrary `n × n`
symmetric matrices `G` under arbitrary symmetric BF16 rounding perturbations `Δ` bounded
by row-L1 enclosure `epsRow` — pure exact rational proofs with zero custom axioms.
-/

namespace CholeskySOS

open BF16Exact
open SchurScale

/-- Exact integer summation over `Fin n`. -/
def sumFinInt : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFinInt (fun i : Fin n => f i.castSucc) + f (Fin.last n)

theorem sumFinInt_cast {n : Nat} (f : Fin n → Int) :
    (sumFinInt f : Rat) = sumFin (fun i => (f i : Rat)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [sumFinInt, sumFin, Rat.intCast_add]
    rw [ih (fun i => f i.castSucc)]

/-- Key 2-variable SOS inequality: for any `a x y : Rat`, `a * (x * y) ≥ -|a| * (x^2 + y^2) / 2`,
stated cleanly without division as `-(ratAbs a) * (x * x + y * y) ≤ 2 * (x * a * y)`. -/
theorem rat_two_cross_ge_neg_abs_sum_sq (a x y : Rat) :
    -(ratAbs a) * (x * x + y * y) ≤ 2 * (x * a * y) := by
  have ha0 : 0 ≤ ratAbs a := ratAbs_nonneg a
  by_cases h : 0 ≤ a
  · have habs : ratAbs a = a := ratAbs_of_nonneg h
    have hsq : 0 ≤ a * ((x + y) * (x + y)) := Rat.mul_nonneg h (rat_sq_nonneg (x + y))
    rw [habs]
    apply rat_le_of_sub_nonneg
    have heq : 2 * (x * a * y) - (-a * (x * x + y * y)) = a * ((x + y) * (x + y)) := by grind
    rw [heq]; exact hsq
  · have habs : ratAbs a = -a := ratAbs_of_neg h
    have hna : 0 ≤ -a := by rw [← habs]; exact ha0
    have hsq : 0 ≤ (-a) * ((x - y) * (x - y)) := Rat.mul_nonneg hna (rat_sq_nonneg (x - y))
    rw [habs]
    apply rat_le_of_sub_nonneg
    have heq : 2 * (x * a * y) - (-(-a) * (x * x + y * y)) = (-a) * ((x - y) * (x - y)) := by grind
    rw [heq]; exact hsq

/-- Splitting a single diagonal entry `i` out of `sumFin`:
`sumFin f = f i + sumFin (fun j => if i = j then 0 else f j)`. -/
theorem sumFin_split_diag {n : Nat} (f : Fin n → Rat) (i : Fin n) :
    sumFin f = f i + sumFin (fun j => if i = j then 0 else f j) := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    simp only [sumFin]
    by_cases hlast : i.val = n
    · have hi : i = Fin.last n := Fin.ext hlast
      subst hi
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
    · have hlt : i.val < n := by omega
      let i' : Fin n := ⟨i.val, hlt⟩
      have hi : i = i'.castSucc := Fin.ext rfl
      rw [hi]
      have hne_last : ¬ (i'.castSucc = Fin.last n) := fun h => by
        have := congrArg Fin.val h
        dsimp [Fin.last, Fin.castSucc, i'] at this
        omega
      have hcast_eq : ∀ j : Fin n, (i'.castSucc = j.castSucc) ↔ (i' = j) := fun j => by
        constructor
        · intro h; apply Fin.ext; have := congrArg Fin.val h; simpa using this
        · intro h; rw [h]
      have hinner : sumFin (fun j : Fin n => if i'.castSucc = j.castSucc then (0 : Rat) else f j.castSucc) =
          sumFin (fun j : Fin n => if i' = j then (0 : Rat) else f j.castSucc) :=
        sumFin_congr (fun j => by by_cases h : i' = j <;> simp [hcast_eq j, h])
      rw [hinner]
      simp only [hne_last, ↓reduceIte]
      have hih := ih (fun j => f j.castSucc) i'
      rw [hih]
      grind

/-- Exact Gershgorin Sum-of-Squares Lower Bound for Arbitrary `n × n` Symmetric Matrices:
if every row `i` satisfies `M_{ii} - ∑_{j ≠ i} |M_{ij}| ≥ μ`, then for ALL `x : Fin n → Rat`,
`x^T M x ≥ μ * ‖x‖_2^2`. -/
theorem sym_gershgorin_sos_lower_bound {n : Nat} (M : Fin n → Fin n → Rat)
    (hsym : ∀ i j, M i j = M j i) (μ : Rat)
    (hdom : ∀ i, μ ≤ M i i - sumFin (fun j => if i = j then 0 else ratAbs (M i j)))
    (x : Fin n → Rat) :
    μ * sumFin (fun i => x i * x i) ≤
      sumFin (fun i => sumFin (fun j => x i * M i j * x j)) := by
  -- Split x^T M x into diagonal + off-diagonal
  have hsplit : sumFin (fun i => sumFin (fun j => x i * M i j * x j)) =
      sumFin (fun i => M i i * (x i * x i)) +
      sumFin (fun i => sumFin (fun j => if i = j then 0 else x i * M i j * x j)) := by
    rw [← sumFin_add]
    refine sumFin_congr (fun i => ?_)
    have hs := sumFin_split_diag (fun j => x i * M i j * x j) i
    rw [hs]
    congr 1
    grind
  -- Bound 2 * offdiag ≥ - ∑_i ∑_{j≠i} |M_ij| * (x_i^2 + x_j^2) = - 2 * ∑_i (∑_{j≠i} |M_ij|) * x_i^2
  have hoff_ge : -(sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j)) * (x i * x i))) ≤
      sumFin (fun i => sumFin (fun j => if i = j then 0 else x i * M i j * x j)) := by
    have h2ge : sumFin (fun i => sumFin (fun j =>
          if i = j then 0 else -(ratAbs (M i j)) * (x i * x i + x j * x j))) ≤
        sumFin (fun i => sumFin (fun j =>
          if i = j then 0 else 2 * (x i * M i j * x j))) := by
      refine sumFin_le_sumFin (fun i => sumFin_le_sumFin (fun j => ?_))
      by_cases hij : i = j
      · simp [hij]
      · simp only [hij, ↓reduceIte]
        exact rat_two_cross_ge_neg_abs_sum_sq (M i j) (x i) (x j)
    have hrhs2 : sumFin (fun i => sumFin (fun j =>
          if i = j then 0 else 2 * (x i * M i j * x j))) =
        2 * sumFin (fun i => sumFin (fun j => if i = j then 0 else x i * M i j * x j)) := by
      rw [← sumFin_mul_left]
      refine sumFin_congr (fun i => ?_)
      rw [← sumFin_mul_left]
      refine sumFin_congr (fun j => ?_)
      by_cases hij : i = j <;> simp [hij]
    have hlhs2 : sumFin (fun i => sumFin (fun j =>
          if i = j then 0 else -(ratAbs (M i j)) * (x i * x i + x j * x j))) =
        2 * (-(sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j)) * (x i * x i)))) := by
      have hdecomp : sumFin (fun i => sumFin (fun j =>
            if i = j then 0 else -(ratAbs (M i j)) * (x i * x i + x j * x j))) =
          -(sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j) * (x i * x i))) +
            sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j) * (x j * x j)))) := by
        rw [← sumFin_add, ← sumFin_neg]
        refine sumFin_congr (fun i => ?_)
        rw [← sumFin_add, ← sumFin_neg]
        refine sumFin_congr (fun j => ?_)
        by_cases hij : i = j
        · simp only [hij, ↓reduceIte]; grind
        · simp only [hij, ↓reduceIte]; grind
      have hterm1 : sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j) * (x i * x i))) =
          sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j)) * (x i * x i)) := by
        refine sumFin_congr (fun i => ?_)
        rw [← sumFin_mul_right]
        refine sumFin_congr (fun j => ?_)
        by_cases hij : i = j <;> simp [hij]
      have hterm2 : sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j) * (x j * x j))) =
          sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j)) * (x i * x i)) := by
        rw [sumFin_comm]
        refine sumFin_congr (fun j => ?_)
        rw [← sumFin_mul_right]
        refine sumFin_congr (fun i => ?_)
        by_cases hji : j = i
        · subst hji; simp
        · have hij : ¬ i = j := fun h => hji h.symm
          simp only [hij, hji, ↓reduceIte, hsym i j]
      rw [hdecomp, hterm1, hterm2]
      grind
    rw [hlhs2, hrhs2] at h2ge
    have hhalf : (0 : Rat) < (2 : Rat)⁻¹ := (Rat.inv_pos (a := 2)).mpr (by decide)
    have hmul := Rat.mul_le_mul_of_nonneg_left h2ge (Rat.le_of_lt hhalf)
    have h2c : (2 : Rat) * (2 : Rat)⁻¹ = 1 := Rat.mul_inv_cancel 2 (by decide)
    have hl : (2 : Rat)⁻¹ * (2 * (-(sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j)) * (x i * x i))))) =
        -(sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j)) * (x i * x i))) := by grind
    have hr : (2 : Rat)⁻¹ * (2 * sumFin (fun i => sumFin (fun j => if i = j then 0 else x i * M i j * x j))) =
        sumFin (fun i => sumFin (fun j => if i = j then 0 else x i * M i j * x j)) := by grind
    rw [hl, hr] at hmul
    exact hmul
  -- Combine diagonal + off-diagonal lower bound
  have hcomb : sumFin (fun i => (M i i - sumFin (fun j => if i = j then 0 else ratAbs (M i j))) * (x i * x i)) ≤
      sumFin (fun i => sumFin (fun j => x i * M i j * x j)) := by
    rw [hsplit]
    have hrew : sumFin (fun i => (M i i - sumFin (fun j => if i = j then 0 else ratAbs (M i j))) * (x i * x i)) =
        sumFin (fun i => M i i * (x i * x i)) +
        -(sumFin (fun i => sumFin (fun j => if i = j then 0 else ratAbs (M i j)) * (x i * x i))) := by
      rw [← sumFin_neg, ← sumFin_add]
      refine sumFin_congr (fun i => ?_); grind
    rw [hrew]
    exact rat_add_le_add Rat.le_refl hoff_ge
  have hmu_le : μ * sumFin (fun i => x i * x i) ≤
      sumFin (fun i => (M i i - sumFin (fun j => if i = j then 0 else ratAbs (M i j))) * (x i * x i)) := by
    rw [← sumFin_mul_left]
    exact sumFin_le_sumFin (fun i => rat_mul_le_mul_of_nonneg_right (hdom i) (rat_sq_nonneg (x i)))
  exact Rat.le_trans hmu_le hcomb

/-- Exact Sum-of-Squares Gram Identity: `x^T (L L^T) x = ∑_k (∑_i L_{ik} x_i)^2 ≥ 0`. -/
theorem cholesky_factor_gram_nonneg {n : Nat} (L : Fin n → Fin n → Rat) (x : Fin n → Rat) :
    0 ≤ sumFin (fun i => sumFin (fun j => x i * sumFin (fun k => L i k * L j k) * x j)) := by
  have heq : sumFin (fun i => sumFin (fun j => x i * sumFin (fun k => L i k * L j k) * x j)) =
      sumFin (fun k => sumFin (fun i => L i k * x i) * sumFin (fun i => L i k * x i)) := by
    have h1 : sumFin (fun i => sumFin (fun j => x i * sumFin (fun k => L i k * L j k) * x j)) =
        sumFin (fun i => sumFin (fun k => sumFin (fun j => (L i k * x i) * (L j k * x j)))) := by
      refine sumFin_congr (fun i => ?_)
      have hinner : sumFin (fun j => x i * sumFin (fun k => L i k * L j k) * x j) =
          sumFin (fun j => sumFin (fun k => (L i k * x i) * (L j k * x j))) := by
        refine sumFin_congr (fun j => ?_)
        rw [← sumFin_mul_left, ← sumFin_mul_right]
        exact sumFin_congr (fun k => by grind)
      rw [hinner, sumFin_comm]
    rw [h1, sumFin_comm]
    refine sumFin_congr (fun k => ?_)
    rw [← sumFin_mul_right]
    refine sumFin_congr (fun i => ?_)
    rw [sumFin_mul_left]
  rw [heq]
  exact sumFin_nonneg (fun k => rat_sq_nonneg _)

/-- Nonzero vector implies strictly positive squared Euclidean norm over `Rat`. -/
theorem norm_sq_pos_of_nonzero {n : Nat} (x : Fin n → Rat) (hne : ∃ i, x i ≠ 0) :
    0 < sumFin (fun i => x i * x i) := by
  rcases hne with ⟨i0, hi0⟩
  have hxi_pos : 0 < x i0 * x i0 := by
    rcases rat_lt_or_gt_of_ne hi0 with hlt | hgt
    · have hn : 0 < -x i0 := by
        have h1 : 0 < 0 - x i0 := (Rat.lt_iff_sub_pos (x i0) 0).mp hlt
        have h2 : (0 : Rat) - x i0 = -x i0 := by grind
        rw [h2] at h1; exact h1
      have hm := Rat.mul_pos hn hn
      have heq : (-x i0) * (-x i0) = x i0 * x i0 := by grind
      rw [heq] at hm; exact hm
    · exact Rat.mul_pos hgt hgt
  have hsplit := sumFin_split_diag (fun i => x i * x i) i0
  have hrest_nn : 0 ≤ sumFin (fun j => if i0 = j then 0 else x j * x j) :=
    sumFin_nonneg (fun j => by by_cases h : i0 = j <;> simp [h, rat_sq_nonneg])
  rw [hsplit]
  have hle := rat_add_le_add (Rat.le_refl (a := x i0 * x i0)) hrest_nn
  have hz : x i0 * x i0 + 0 = x i0 * x i0 := by grind
  rw [hz] at hle
  have hne2 : x i0 * x i0 + sumFin (fun j => if i0 = j then 0 else x j * x j) ≠ 0 := by
    intro h0
    rw [h0] at hle
    exact rat_not_lt_of_le hle hxi_pos
  exact rat_lt_of_ne_of_le (Rat.le_trans (Rat.le_of_lt hxi_pos) hle) (Ne.symm hne2)

/-- Higham-Rump Scaled-Integer Cholesky SOS Strict-SPD Desingularization Theorem:
for ANY `n × n` symmetric integer Gram/Hessian matrix `G`, integer Cholesky factor `L`,
scale `S > 0`, row perturbation budget `epsRow`, and ANY symmetric perturbation `Δ`
satisfying `∀ i, ∑_j |Δ_{ij}| ≤ epsRow i` (covering exact BF16 rounding enclosure!):
if the exact integer residual `R = S^2 G - L L^T` satisfies the Gershgorin SOS margin
`R_{ii} - ∑_{j ≠ i} |R_{ij}| - S^2 * epsRow i ≥ μ > 0` for all `i`,
then `G - Δ` is STRICTLY POSITIVE DEFINITE with certified minimum eigenvalue `≥ μ / S^2`. -/
theorem higham_rump_cholesky_sos_spd {n : Nat}
    (G : Fin n → Fin n → Int) (L : Fin n → Fin n → Int) (S : Nat) (hS : 0 < S)
    (hsymG : ∀ i j, G i j = G j i)
    (epsRow : Fin n → Rat)
    (Δ : Fin n → Fin n → Rat)
    (hsymΔ : ∀ i j, Δ i j = Δ j i)
    (hΔ : ∀ i, sumFin (fun j => ratAbs (Δ i j)) ≤ epsRow i)
    (μ : Rat) (hμ : 0 < μ)
    (hmargin : ∀ i,
      let R : Fin n → Fin n → Int := fun r c =>
        ((S * S : Nat) : Int) * G r c - sumFinInt (fun k => L r k * L c k)
      μ ≤ (R i i : Rat) - sumFin (fun j => if i = j then 0 else ratAbs (R i j : Rat))
            - ((S * S : Nat) : Rat) * epsRow i) :
    (∀ x : Fin n → Rat,
      (μ / ((S * S : Nat) : Rat)) * sumFin (fun i => x i * x i) ≤
        sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j))) ∧
    (∀ x : Fin n → Rat, (∃ i, x i ≠ 0) →
      0 < sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j))) := by
  let R : Fin n → Fin n → Int := fun r c =>
    ((S * S : Nat) : Int) * G r c - sumFinInt (fun k => L r k * L c k)
  let S2 : Rat := ((S * S : Nat) : Rat)
  have hS2_pos : 0 < S2 := rat_natCast_pos (Nat.mul_pos hS hS)
  have hS2_nn : 0 ≤ S2 := Rat.le_of_lt hS2_pos
  have hS2_ne : S2 ≠ 0 := rat_ne_zero_of_pos hS2_pos
  have hsymR : ∀ i j, R i j = R j i := by
    intro i j
    dsimp [R]
    rw [hsymG i j]
    congr 1
    have hcast : (sumFinInt (fun k => L i k * L j k) : Rat) =
        (sumFinInt (fun k => L j k * L i k) : Rat) := by
      rw [sumFinInt_cast, sumFinInt_cast]
      exact sumFin_congr (fun k => by rw [Rat.intCast_mul, Rat.intCast_mul, Rat.mul_comm])
    exact (Rat.intCast_inj).mp hcast
  let M : Fin n → Fin n → Rat := fun i j => (R i j : Rat) - S2 * Δ i j
  have hsymM : ∀ i j, M i j = M j i := by
    intro i j; dsimp [M]; rw [hsymR i j, hsymΔ i j]
  have hdomM : ∀ i, μ ≤ M i i - sumFin (fun j => if i = j then 0 else ratAbs (M i j)) := by
    intro i
    -- Triangle inequality: |R_ij - S2 Δ_ij| ≤ |R_ij| + S2 |Δ_ij| and -S2 Δ_ii ≥ -S2 |Δ_ii|
    have habs_tri : ∀ a b : Rat, ratAbs (a - b) ≤ ratAbs a + ratAbs b := by
      intro a b
      have h1 : a - b ≤ ratAbs a + ratAbs b := by
        have ha := le_ratAbs a
        have hb := neg_le_ratAbs b
        have hs := rat_add_le_add ha hb
        have heq : a + -b = a - b := by grind
        rw [heq] at hs; exact hs
      have h2 : -(a - b) ≤ ratAbs a + ratAbs b := by
        have ha := neg_le_ratAbs a
        have hb := le_ratAbs b
        have hs := rat_add_le_add ha hb
        have heq : -a + b = -(a - b) := by grind
        rw [heq] at hs; exact hs
      by_cases h : 0 ≤ a - b
      · rw [ratAbs_of_nonneg h]; exact h1
      · rw [ratAbs_of_neg h]; exact h2
    have hoff_le : sumFin (fun j => if i = j then 0 else ratAbs (M i j)) ≤
        sumFin (fun j => if i = j then 0 else ratAbs (R i j : Rat)) +
        S2 * sumFin (fun j => if i = j then 0 else ratAbs (Δ i j)) := by
      rw [← sumFin_mul_left, ← sumFin_add]
      refine sumFin_le_sumFin (fun j => ?_)
      by_cases hij : i = j
      · simp only [hij, ↓reduceIte]; grind
      · simp only [hij, ↓reduceIte]
        have htri := habs_tri (R i j : Rat) (S2 * Δ i j)
        rw [ratAbs_mul, ratAbs_of_nonneg hS2_nn] at htri
        exact htri
    have hdiag_ge : (R i i : Rat) - S2 * ratAbs (Δ i i) ≤ M i i := by
      dsimp [M]
      have h1 : Δ i i ≤ ratAbs (Δ i i) := le_ratAbs (Δ i i)
      have h2 := Rat.mul_le_mul_of_nonneg_left h1 hS2_nn
      apply rat_le_of_sub_nonneg
      have heq : ((R i i : Rat) - S2 * Δ i i) - ((R i i : Rat) - S2 * ratAbs (Δ i i)) =
          S2 * ratAbs (Δ i i) - S2 * Δ i i := by grind
      rw [heq]; exact rat_sub_nonneg_of_le h2
    have hsum_Δ : ratAbs (Δ i i) + sumFin (fun j => if i = j then 0 else ratAbs (Δ i j)) =
        sumFin (fun j => ratAbs (Δ i j)) := (sumFin_split_diag (fun j => ratAbs (Δ i j)) i).symm
    have hΔ_bound : S2 * ratAbs (Δ i i) + S2 * sumFin (fun j => if i = j then 0 else ratAbs (Δ i j)) ≤
        S2 * epsRow i := by
      rw [← Rat.mul_add, hsum_Δ]
      exact Rat.mul_le_mul_of_nonneg_left (hΔ i) hS2_nn
    have hstep1 := hmargin i
    -- Chain: μ ≤ R_ii - off(R) - S2*epsRow ≤ R_ii - off(R) - S2*|Δ_ii| - S2*off(|Δ|) ≤ M_ii - off(M)
    apply Rat.le_trans hstep1
    apply rat_le_of_sub_nonneg
    have hdiff1 : 0 ≤ M i i - ((R i i : Rat) - S2 * ratAbs (Δ i i)) := rat_sub_nonneg_of_le hdiag_ge
    have hdiff2 : 0 ≤ (sumFin (fun j => if i = j then 0 else ratAbs (R i j : Rat)) +
        S2 * sumFin (fun j => if i = j then 0 else ratAbs (Δ i j))) -
        sumFin (fun j => if i = j then 0 else ratAbs (M i j)) := rat_sub_nonneg_of_le hoff_le
    have hdiff3 : 0 ≤ S2 * epsRow i - (S2 * ratAbs (Δ i i) +
        S2 * sumFin (fun j => if i = j then 0 else ratAbs (Δ i j))) := rat_sub_nonneg_of_le hΔ_bound
    have htot := rat_add_nonneg (rat_add_nonneg hdiff1 hdiff2) hdiff3
    have halg : (M i i - ((R i i : Rat) - S2 * ratAbs (Δ i i)) +
        (sumFin (fun j => if i = j then 0 else ratAbs (R i j : Rat)) +
          S2 * sumFin (fun j => if i = j then 0 else ratAbs (Δ i j)) -
          sumFin (fun j => if i = j then 0 else ratAbs (M i j)))) +
        (S2 * epsRow i - (S2 * ratAbs (Δ i i) +
          S2 * sumFin (fun j => if i = j then 0 else ratAbs (Δ i j)))) =
        (M i i - sumFin (fun j => if i = j then 0 else ratAbs (M i j))) -
        ((R i i : Rat) - sumFin (fun j => if i = j then 0 else ratAbs (R i j : Rat)) -
          S2 * epsRow i) := by grind
    rw [halg] at htot
    exact htot
  have hlower : ∀ x : Fin n → Rat,
      (μ / S2) * sumFin (fun i => x i * x i) ≤
        sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j)) := by
    intro x
    have hgersh := sym_gershgorin_sos_lower_bound M hsymM μ hdomM x
    have hgram := cholesky_factor_gram_nonneg (fun i j => (L i j : Rat)) x
    have hdecomp : S2 * sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j)) =
        sumFin (fun i => sumFin (fun j => x i * sumFin (fun k => (L i k : Rat) * (L j k : Rat)) * x j)) +
        sumFin (fun i => sumFin (fun j => x i * M i j * x j)) := by
      rw [← sumFin_mul_left, ← sumFin_add]
      refine sumFin_congr (fun i => ?_)
      rw [← sumFin_mul_left, ← sumFin_add]
      refine sumFin_congr (fun j => ?_)
      have hRcast : (R i j : Rat) = S2 * (G i j : Rat) - sumFin (fun k => (L i k : Rat) * (L j k : Rat)) := by
        dsimp [R, S2]
        rw [Rat.intCast_sub, Rat.intCast_mul, sumFinInt_cast]
        congr 1
        exact sumFin_congr (fun k => Rat.intCast_mul _ _)
      dsimp [M]
      rw [hRcast]
      grind
    have hS2_quad : μ * sumFin (fun i => x i * x i) ≤
        S2 * sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j)) := by
      rw [hdecomp]
      have h := rat_add_le_add hgram hgersh
      have hz : (0 : Rat) + μ * sumFin (fun i => x i * x i) = μ * sumFin (fun i => x i * x i) := by grind
      rw [hz] at h; exact h
    have hinv_pos : 0 < S2⁻¹ := (Rat.inv_pos (a := S2)).mpr hS2_pos
    have hmul := Rat.mul_le_mul_of_nonneg_left hS2_quad (Rat.le_of_lt hinv_pos)
    have hS2c : S2 * S2⁻¹ = 1 := Rat.mul_inv_cancel S2 hS2_ne
    have hl : S2⁻¹ * (μ * sumFin (fun i => x i * x i)) = (μ / S2) * sumFin (fun i => x i * x i) := by
      rw [Rat.div_def]; grind
    have hr : S2⁻¹ * (S2 * sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j))) =
        sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j)) := by grind
    rw [hl, hr] at hmul
    exact hmul
  refine ⟨hlower, fun x hne => ?_⟩
  have hnorm_pos := norm_sq_pos_of_nonzero x hne
  have hc_pos : 0 < μ / S2 := by
    rw [Rat.div_def]
    exact Rat.mul_pos hμ ((Rat.inv_pos (a := S2)).mpr hS2_pos)
  have hprod_pos : 0 < (μ / S2) * sumFin (fun i => x i * x i) := Rat.mul_pos hc_pos hnorm_pos
  have hle := hlower x
  have hne0 : sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j)) ≠ 0 := by
    intro h0; rw [h0] at hle; exact rat_not_lt_of_le hle hprod_pos
  exact rat_lt_of_ne_of_le (Rat.le_trans (Rat.le_of_lt hprod_pos) hle) (Ne.symm hne0)

-- ============================================================================
-- Section 2: Proved-Sound Executable Integer Cholesky SOS Checker
-- ============================================================================

/-- Exact integer Cholesky residual `R_{ij} = S^2 G_{ij} - ∑_k L_{ik} L_{jk}`. -/
def choleskyResidual {n : Nat} (G L : Fin n → Fin n → Int) (S : Nat) (i j : Fin n) : Int :=
  ((S * S : Nat) : Int) * G i j - sumFinInt (fun k => L i k * L j k)

/-- Executable pure-integer Higham-Rump Cholesky SOS checker (ZERO division, ZERO floats). -/
def checkCholeskySOSExec {n : Nat} (G L : Fin n → Fin n → Int) (S : Nat)
    (epsNum : Fin n → Nat) (epsDen muMin : Nat) : Bool :=
  decide (0 < S) &&
  decide (0 < epsDen) &&
  decide (0 < muMin) &&
  allFin n (fun i => allFin n (fun j => decide (G i j = G j i))) &&
  allFin n (fun i =>
    let Rii := choleskyResidual G L S i i
    let off := sumFinNat (fun j => if i = j then 0 else (choleskyResidual G L S i j).natAbs)
    decide (((muMin + off : Nat) : Int) * (epsDen : Int) +
            ((S * S * epsNum i : Nat) : Int) ≤ Rii * (epsDen : Int)))

/-- Soundness Theorem for Executable Cholesky SOS Checker:
if `checkCholeskySOSExec` returns `true`, then `G - Δ` is STRICTLY POSITIVE DEFINITE
for EVERY symmetric perturbation `Δ` bounded by `epsNum i / epsDen`, with certified
minimum eigenvalue `≥ muMin / S^2 > 0`. -/
theorem checkCholeskySOSExec_sound {n : Nat} (G L : Fin n → Fin n → Int) (S : Nat)
    (epsNum : Fin n → Nat) (epsDen muMin : Nat)
    (hok : checkCholeskySOSExec G L S epsNum epsDen muMin = true)
    (Δ : Fin n → Fin n → Rat)
    (hsymΔ : ∀ i j, Δ i j = Δ j i)
    (hΔ : ∀ i, sumFin (fun j => ratAbs (Δ i j)) ≤ (epsNum i : Rat) / (epsDen : Rat)) :
    (∀ x : Fin n → Rat,
      ((muMin : Rat) / ((S * S : Nat) : Rat)) * sumFin (fun i => x i * x i) ≤
        sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j))) ∧
    (∀ x : Fin n → Rat, (∃ i, x i ≠ 0) →
      0 < sumFin (fun i => sumFin (fun j => x i * ((G i j : Rat) - Δ i j) * x j))) := by
  unfold checkCholeskySOSExec at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq, allFin_eq_true_iff] at hok
  rcases hok with ⟨⟨⟨⟨hS, hden⟩, hmu⟩, hsymG⟩, hrow⟩
  refine higham_rump_cholesky_sos_spd G L S hS hsymG
    (fun i => (epsNum i : Rat) / (epsDen : Rat)) Δ hsymΔ hΔ (muMin : Rat) (rat_natCast_pos hmu) ?_
  intro i
  have hri := hrow i
  have hcast : ((((muMin + sumFinNat (fun j => if i = j then 0 else (choleskyResidual G L S i j).natAbs) : Nat) : Int)
        * (epsDen : Int) + ((S * S * epsNum i : Nat) : Int) : Int) : Rat) ≤
      ((choleskyResidual G L S i i * (epsDen : Int) : Int) : Rat) :=
    (Rat.intCast_le_intCast).mpr hri
  have hoff_eq : (sumFinNat (fun j => if i = j then 0 else (choleskyResidual G L S i j).natAbs) : Rat) =
      sumFin (fun j => if i = j then 0 else ratAbs (choleskyResidual G L S i j : Rat)) := by
    rw [sumFinNat_cast]
    refine sumFin_congr (fun j => ?_)
    by_cases hij : i = j
    · simp [hij]
    · simp only [hij, ↓reduceIte, ratAbs_intCast_eq_natAbs]
  have hden_pos : (0 : Rat) < (epsDen : Rat) := rat_natCast_pos hden
  have hden_ne : (epsDen : Rat) ≠ 0 := rat_ne_zero_of_pos hden_pos
  have hdenc : (epsDen : Rat) * (epsDen : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ hden_ne
  have hinv_pos : (0 : Rat) < (epsDen : Rat)⁻¹ := (Rat.inv_pos (a := (epsDen : Rat))).mpr hden_pos
  have hmul := Rat.mul_le_mul_of_nonneg_left hcast (Rat.le_of_lt hinv_pos)
  rw [Rat.intCast_add, Rat.intCast_mul, Rat.intCast_mul] at hmul
  have hm1 : (((muMin + sumFinNat (fun j => if i = j then 0 else (choleskyResidual G L S i j).natAbs) : Nat) : Int) : Rat) =
      (muMin : Rat) + sumFin (fun j => if i = j then 0 else ratAbs (choleskyResidual G L S i j : Rat)) := by
    change ((muMin + sumFinNat (fun j => if i = j then 0 else (choleskyResidual G L S i j).natAbs) : Nat) : Rat) = _
    rw [rat_natCast_add, hoff_eq]
  have hm2 : (((S * S * epsNum i : Nat) : Int) : Rat) = ((S * S : Nat) : Rat) * (epsNum i : Rat) := by
    change ((S * S * epsNum i : Nat) : Rat) = _
    rw [rat_natCast_mul]
  rw [hm1, hm2] at hmul
  have hgoal_le : (muMin : Rat) ≤
      (choleskyResidual G L S i i : Rat) -
      sumFin (fun j => if i = j then 0 else ratAbs (choleskyResidual G L S i j : Rat)) -
      ((S * S : Nat) : Rat) * ((epsNum i : Rat) / (epsDen : Rat)) := by
    apply rat_le_of_sub_nonneg
    have hnn := rat_sub_nonneg_of_le hmul
    rw [Rat.div_def]
    have halg : ((choleskyResidual G L S i i : Rat) -
          sumFin (fun j => if i = j then 0 else ratAbs (choleskyResidual G L S i j : Rat)) -
          ((S * S : Nat) : Rat) * ((epsNum i : Rat) * (epsDen : Rat)⁻¹)) - (muMin : Rat) =
        (epsDen : Rat)⁻¹ * ((choleskyResidual G L S i i : Rat) * (epsDen : Rat)) -
        (epsDen : Rat)⁻¹ * ((((muMin : Rat) +
          sumFin (fun j => if i = j then 0 else ratAbs (choleskyResidual G L S i j : Rat))) * (epsDen : Rat)) +
          ((S * S : Nat) : Rat) * (epsNum i : Rat)) := by grind
    rw [halg]
    exact hnn
  exact hgoal_le

/-- Higham's Exact Gamma Lemma (Lemma 3.1, Accuracy & Stability of Numerical Algorithms)
over exact `Rat` with ZERO `Float` or `Real`:
for unit roundoff `u = 1 / M` (e.g. `M = 256` for IEEE-754 BF16, `M = 16777216` for FP32)
and any inner-product length `k < M`,
`(1 + 1/M)^k ≤ 1 + k / (M - k) = M / (M - k)`. -/
def ratPow (a : Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => ratPow a n * a

theorem higham_gamma_bound (M : Nat) (hM : 0 < M) :
    ∀ k : Nat, k < M →
      ratPow (1 + (1 : Rat) / (M : Rat)) k ≤ (M : Rat) / ((M - k : Nat) : Rat) := by
  intro k
  induction k with
  | zero =>
    intro _
    dsimp [ratPow]
    have hM_ne : (M : Rat) ≠ 0 := rat_ne_zero_of_pos (rat_natCast_pos hM)
    have hMc : (M : Rat) * (M : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ hM_ne
    rw [Rat.div_def, hMc]
    exact Rat.le_refl
  | succ k ih =>
    intro hlt
    dsimp [ratPow]
    have hprev := ih (by omega)
    have hbase_nn : (0 : Rat) ≤ 1 + (1 : Rat) / (M : Rat) :=
      rat_add_nonneg (by decide) (rat_div_nonneg (by decide) (rat_natCast_pos hM))
    have hstep1 := rat_mul_le_mul_of_nonneg_right hprev hbase_nn
    -- Show (M / (M - k)) * (1 + 1/M) ≤ M / (M - (k + 1))
    have hMk_pos : (0 : Rat) < ((M - k : Nat) : Rat) := rat_natCast_pos (by omega)
    have hMk1_pos : (0 : Rat) < ((M - (k + 1) : Nat) : Rat) := rat_natCast_pos (by omega)
    have hM_pos : (0 : Rat) < (M : Rat) := rat_natCast_pos hM
    have hM_ne : (M : Rat) ≠ 0 := rat_ne_zero_of_pos hM_pos
    have hMk_ne : ((M - k : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos hMk_pos
    have hMk1_ne : ((M - (k + 1) : Nat) : Rat) ≠ 0 := rat_ne_zero_of_pos hMk1_pos
    have hMc : (M : Rat) * (M : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ hM_ne
    have hMkc : ((M - k : Nat) : Rat) * ((M - k : Nat) : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ hMk_ne
    have hMk1c : ((M - (k + 1) : Nat) : Rat) * ((M - (k + 1) : Nat) : Rat)⁻¹ = 1 :=
      Rat.mul_inv_cancel _ hMk1_ne
    have hMk_eq : ((M - k : Nat) : Rat) = ((M - (k + 1) : Nat) : Rat) + 1 := by
      have hn : M - k = (M - (k + 1)) + 1 := by omega
      rw [hn, rat_natCast_add]; rfl
    have hstep2 : ((M : Rat) / ((M - k : Nat) : Rat)) * (1 + (1 : Rat) / (M : Rat)) ≤
        (M : Rat) / ((M - (k + 1) : Nat) : Rat) := by
      apply rat_le_of_sub_nonneg
      have hden_pos : (0 : Rat) < ((M - k : Nat) : Rat) * ((M - (k + 1) : Nat) : Rat) :=
        Rat.mul_pos hMk_pos hMk1_pos
      have hk1_nn : (0 : Rat) ≤ ((k + 1 : Nat) : Rat) := rat_natCast_nonneg (k + 1)
      have hnum_eq : ((M - k : Nat) : Rat) * (M : Rat) -
          ((M : Rat) + 1) * ((M - (k + 1) : Nat) : Rat) = ((k + 1 : Nat) : Rat) := by
        have hM_split : (M : Rat) = ((M - (k + 1) : Nat) : Rat) + ((k + 1 : Nat) : Rat) := by
          rw [← rat_natCast_add]
          congr 1; omega
        grind
      have hfrac_nn : 0 ≤ (((M - k : Nat) : Rat) * (M : Rat) -
          ((M : Rat) + 1) * ((M - (k + 1) : Nat) : Rat)) /
          (((M - k : Nat) : Rat) * ((M - (k + 1) : Nat) : Rat)) := by
        rw [hnum_eq]
        exact rat_div_nonneg hk1_nn hden_pos
      have hinv := rat_inv_mul_eq hMk_ne hMk1_ne
      have heq : (M : Rat) / ((M - (k + 1) : Nat) : Rat) -
          ((M : Rat) / ((M - k : Nat) : Rat)) * (1 + (1 : Rat) / (M : Rat)) =
          (((M - k : Nat) : Rat) * (M : Rat) -
            ((M : Rat) + 1) * ((M - (k + 1) : Nat) : Rat)) /
            (((M - k : Nat) : Rat) * ((M - (k + 1) : Nat) : Rat)) := by
        rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.div_def, hinv]
        grind
      rw [heq]
      exact hfrac_nn
    exact Rat.le_trans hstep1 hstep2

end CholeskySOS
