/-!
# Formally Verified Neural Dimensional-Analysis Typechecker (`GaugeUnitVerifier`)

Zero-dependency Lean 4.37.1 formalization of coordinate-frame scaling-weight algebra
for neural network interpretability and mixed-precision fragility observables:

1. **Exact Positive Rationals (`PosRat`):** Constructive strictly positive rational
   arithmetic (`num / den`, `num > 0`, `den > 0`) with integer exponentiation `powInt`
   and exact multiplicative/additive congruence laws (zero floating-point arithmetic,
   zero placeholders, zero unchecked deciders, zero custom axioms).
2. **Coordinate-Frame & Scaling-Weight Algebra:** Per-layer frame scaling weights
   `FrameId -> Int` (`Residual(l) |-> +1`, `DualResidual(l) |-> -1`,
   `NormedSphere(l) |-> 0`, `BranchDelta(l) |-> +1`,
   `Weight(l_in -> l_out) |-> w(l_out) - w(l_in)`, `LogitProb |-> 0`).
3. **Full Formula AST & Typechecker (`checkGaugeInvariant`):** Covers `const`, `atom`,
   `mul`, `div`, `pow`, `add`, `sum`, `logRatio`, `inner`, `norm`, and `actSubspaceProj`,
   enforcing frame homogeneity on sums, dimensionless ratios inside logs, dual-frame
   compatibility inside activation-subspace projections, and total weight `0` in every
   layer frame.
4. **Dimensional Soundness Theorem:** If `checkGaugeInvariant expr = true`, then for
   every strictly positive per-layer coordinate rescaling `c : FrameId -> PosRat` and
   every strictly positive atom valuation `baseEnv`, the rescaled observable equals
   the unscaled observable identically.
5. **Dimensional Completeness / Leak Counterexample Theorem:** If `expr` has nonzero
   scaling weight `w != 0` in any layer frame `L`, then under the explicit positive
   rescaling `bumpEnv L` (`c(L) = 2`, `c(f) = 1` for `f != L`), `expr` strictly changes
   and therefore cannot serve as a coordinate-invariant cross-layer ranking metric.
6. **Constructive Sub-Branch Rank Inversion Theorem:** Demonstrates explicitly that
   dividing `||delta_h||` by `||h_post_rmsnorm||` strictly inverts sub-branch rankings
   under a valid positive rescaling while `||delta_h|| / ||H_block_out||` preserves
   exact rankings.
7. **Ten Concrete Zero-Axiom (`[]`) Formula Verdicts:** Five accepted valid formulas
   and five rejected broken historical formulas proved purely by kernel reduction.
-/

namespace GaugeUnitVerifier

/-! ## Section 1: Exact Strictly Positive Rationals (`PosRat`) -/

/-- Exact strictly positive rational number `num / den` with `num > 0` and `den > 0`. -/
structure PosRat where
  num : Nat
  den : Nat
  num_pos : 0 < num
  den_pos : 0 < den
deriving Repr

namespace PosRat

/-- Cross-multiplication equivalence on `PosRat`. -/
def equiv (a b : PosRat) : Prop :=
  a.num * b.den = b.num * a.den

/-- Strict order `a < b` on `PosRat`. -/
def lt (a b : PosRat) : Prop :=
  a.num * b.den < b.num * a.den

/-- Unit positive rational `1 / 1`. -/
def one : PosRat := ⟨1, 1, Nat.zero_lt_succ 0, Nat.zero_lt_succ 0⟩

/-- Positive rational `2 / 1` used for constructive leak counterexamples. -/
def two : PosRat := ⟨2, 1, Nat.zero_lt_succ 1, Nat.zero_lt_succ 0⟩

/-- Positive rational `4 / 1` used for constructive rank-inversion witnesses. -/
def four : PosRat := ⟨4, 1, Nat.zero_lt_succ 3, Nat.zero_lt_succ 0⟩

/-- Construct a `PosRat` from positive natural numerator and denominator. -/
def mkPos (n d : Nat) (hn : 0 < n) (hd : 0 < d) : PosRat := ⟨n, d, hn, hd⟩

/-- Multiplication on `PosRat`. -/
def mul (a b : PosRat) : PosRat :=
  ⟨a.num * b.num, a.den * b.den, Nat.mul_pos a.num_pos b.num_pos, Nat.mul_pos a.den_pos b.den_pos⟩

/-- Multiplicative inverse on `PosRat`. -/
def inv (a : PosRat) : PosRat :=
  ⟨a.den, a.num, a.den_pos, a.num_pos⟩

/-- Division on `PosRat`. -/
def div (a b : PosRat) : PosRat :=
  mul a (inv b)

/-- Addition on `PosRat`. -/
def add (a b : PosRat) : PosRat :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den,
   Nat.add_pos_left (Nat.mul_pos a.num_pos b.den_pos) _,
   Nat.mul_pos a.den_pos b.den_pos⟩

/-- Natural power on `PosRat`. -/
def powNat (a : PosRat) : Nat → PosRat
  | 0 => one
  | n + 1 => mul a (powNat a n)

/-- Integer power on `PosRat`. -/
def powInt (a : PosRat) : Int → PosRat
  | Int.ofNat n => powNat a n
  | Int.negSucc n => inv (powNat a (n + 1))

theorem equiv_refl (a : PosRat) : equiv a a := rfl

theorem equiv_symm {a b : PosRat} (h : equiv a b) : equiv b a := h.symm

theorem equiv_trans {a b c : PosRat} (hab : equiv a b) (hbc : equiv b c) : equiv a c := by
  unfold equiv at hab hbc ⊢
  have h1 : a.num * c.den * b.den = c.num * a.den * b.den := by
    calc
      a.num * c.den * b.den = (a.num * b.den) * c.den := by
        rw [Nat.mul_right_comm]
      _ = (b.num * a.den) * c.den := by rw [hab]
      _ = (b.num * c.den) * a.den := by
        rw [Nat.mul_right_comm]
      _ = (c.num * b.den) * a.den := by rw [hbc]
      _ = c.num * a.den * b.den := by
        rw [Nat.mul_right_comm]
  exact Nat.eq_of_mul_eq_mul_right b.den_pos h1

theorem mul_comm_equiv (a b : PosRat) : equiv (mul a b) (mul b a) := by
  unfold equiv mul
  simp only
  rw [Nat.mul_comm a.num b.num, Nat.mul_comm a.den b.den]

theorem mul_assoc_equiv (a b c : PosRat) : equiv (mul (mul a b) c) (mul a (mul b c)) := by
  unfold equiv mul
  simp only
  rw [Nat.mul_assoc a.num b.num c.num, Nat.mul_assoc a.den b.den c.den]

theorem one_mul_equiv (a : PosRat) : equiv (mul one a) a := by
  unfold equiv mul one
  simp

theorem mul_one_equiv (a : PosRat) : equiv (mul a one) a := by
  unfold equiv mul one
  simp

theorem mul_inv_equiv (a : PosRat) : equiv (mul a (inv a)) one := by
  unfold equiv mul inv one
  simp [Nat.mul_comm]

theorem inv_mul_equiv (a : PosRat) : equiv (mul (inv a) a) one := by
  unfold equiv mul inv one
  simp [Nat.mul_comm]

theorem mul_congr {a1 a2 b1 b2 : PosRat} (ha : equiv a1 a2) (hb : equiv b1 b2) :
    equiv (mul a1 b1) (mul a2 b2) := by
  unfold equiv at ha hb ⊢
  simp only [mul]
  calc
    a1.num * b1.num * (a2.den * b2.den)
        = (a1.num * a2.den) * (b1.num * b2.den) := by
          rw [Nat.mul_assoc, Nat.mul_left_comm b1.num a2.den b2.den, ← Nat.mul_assoc]
    _ = (a2.num * a1.den) * (b2.num * b1.den) := by rw [ha, hb]
    _ = a2.num * b2.num * (a1.den * b1.den) := by
          rw [Nat.mul_assoc, Nat.mul_left_comm a1.den b2.num b1.den, ← Nat.mul_assoc]

theorem inv_congr {a b : PosRat} (h : equiv a b) : equiv (inv a) (inv b) := by
  unfold equiv at h ⊢
  simp only [inv]
  rw [Nat.mul_comm a.den b.num, Nat.mul_comm b.den a.num]
  exact h.symm

theorem div_congr {a1 a2 b1 b2 : PosRat} (ha : equiv a1 a2) (hb : equiv b1 b2) :
    equiv (div a1 b1) (div a2 b2) :=
  mul_congr ha (inv_congr hb)

theorem add_congr {a1 a2 b1 b2 : PosRat} (ha : equiv a1 a2) (hb : equiv b1 b2) :
    equiv (add a1 b1) (add a2 b2) := by
  unfold equiv at ha hb ⊢
  simp only [add]
  rw [Nat.add_mul, Nat.add_mul]
  have h1 : a1.num * b1.den * (a2.den * b2.den) = a2.num * b2.den * (a1.den * b1.den) := by
    calc
      a1.num * b1.den * (a2.den * b2.den)
          = (a1.num * a2.den) * (b1.den * b2.den) := by
            rw [Nat.mul_assoc, Nat.mul_left_comm b1.den a2.den b2.den, ← Nat.mul_assoc]
      _ = (a2.num * a1.den) * (b1.den * b2.den) := by rw [ha]
      _ = a2.num * b2.den * (a1.den * b1.den) := by
            rw [Nat.mul_assoc, Nat.mul_comm b1.den b2.den,
                Nat.mul_left_comm a1.den b2.den b1.den, ← Nat.mul_assoc]
  have h2 : b1.num * a1.den * (a2.den * b2.den) = b2.num * a2.den * (a1.den * b1.den) := by
    calc
      b1.num * a1.den * (a2.den * b2.den)
          = (b1.num * b2.den) * (a1.den * a2.den) := by
            rw [Nat.mul_assoc, Nat.mul_comm a2.den b2.den,
                Nat.mul_left_comm a1.den b2.den a2.den, ← Nat.mul_assoc]
      _ = (b2.num * b1.den) * (a1.den * a2.den) := by rw [hb]
      _ = b2.num * a2.den * (a1.den * b1.den) := by
            rw [Nat.mul_assoc, Nat.mul_comm a1.den a2.den,
                Nat.mul_left_comm b1.den a2.den a1.den, ← Nat.mul_assoc,
                Nat.mul_comm b1.den a1.den]
  rw [h1, h2]

theorem mul_add_distrib (s a b : PosRat) :
    equiv (add (mul s a) (mul s b)) (mul s (add a b)) := by
  unfold equiv add mul
  simp only
  rw [Nat.add_mul, Nat.mul_add, Nat.add_mul]
  have h1 :
      s.num * a.num * (s.den * b.den) * (s.den * (a.den * b.den)) =
      s.num * (a.num * b.den) * (s.den * a.den * (s.den * b.den)) := by
    ac_rfl
  have h2 :
      s.num * b.num * (s.den * a.den) * (s.den * (a.den * b.den)) =
      s.num * (b.num * a.den) * (s.den * a.den * (s.den * b.den)) := by
    ac_rfl
  rw [h1, h2]

theorem inv_mul_distrib (a b : PosRat) : equiv (inv (mul a b)) (mul (inv a) (inv b)) := by
  unfold equiv inv mul
  simp

theorem inv_inv_equiv (a : PosRat) : equiv (inv (inv a)) a := rfl

theorem inv_one_equiv : equiv (inv one) one := rfl

theorem div_self_equiv (a : PosRat) : equiv (div a a) one :=
  mul_inv_equiv a

theorem mul_four_rearrange (s1 v1 s2 v2 : PosRat) :
    equiv (mul (mul s1 v1) (mul s2 v2)) (mul (mul s1 s2) (mul v1 v2)) := by
  unfold equiv mul
  simp only
  ac_rfl

theorem div_mul_rearrange (s1 v1 s2 v2 : PosRat) :
    equiv (div (mul s1 v1) (mul s2 v2)) (mul (div s1 s2) (div v1 v2)) := by
  unfold equiv div mul inv
  simp only
  ac_rfl

theorem powNat_congr {a b : PosRat} (h : equiv a b) (n : Nat) :
    equiv (powNat a n) (powNat b n) := by
  induction n with
  | zero => exact equiv_refl one
  | succ k ih => exact mul_congr h ih

theorem powInt_congr {a b : PosRat} (h : equiv a b) (z : Int) :
    equiv (powInt a z) (powInt b z) := by
  cases z with
  | ofNat n => exact powNat_congr h n
  | negSucc n => exact inv_congr (powNat_congr h (n + 1))

theorem powNat_one_base (n : Nat) : equiv (powNat one n) one := by
  induction n with
  | zero => exact equiv_refl one
  | succ k ih =>
    exact equiv_trans (mul_congr (equiv_refl one) ih) (one_mul_equiv one)

theorem powInt_one_base (z : Int) : equiv (powInt one z) one := by
  cases z with
  | ofNat n => exact powNat_one_base n
  | negSucc n => exact equiv_trans (inv_congr (powNat_one_base (n + 1))) inv_one_equiv

theorem powNat_add (a : PosRat) (m n : Nat) :
    equiv (powNat a (m + n)) (mul (powNat a m) (powNat a n)) := by
  induction m with
  | zero =>
    rw [Nat.zero_add]
    exact equiv_symm (one_mul_equiv (powNat a n))
  | succ k ih =>
    rw [Nat.succ_add]
    change equiv (mul a (powNat a (k + n))) (mul (mul a (powNat a k)) (powNat a n))
    exact equiv_trans (mul_congr (equiv_refl a) ih) (equiv_symm (mul_assoc_equiv a (powNat a k) (powNat a n)))

theorem powNat_mul_distrib (a b : PosRat) (n : Nat) :
    equiv (powNat (mul a b) n) (mul (powNat a n) (powNat b n)) := by
  induction n with
  | zero => exact equiv_symm (one_mul_equiv one)
  | succ k ih =>
    unfold powNat
    exact equiv_trans (mul_congr (equiv_refl (mul a b)) ih) (mul_four_rearrange a b (powNat a k) (powNat b k))

theorem powInt_mul_distrib (a b : PosRat) (z : Int) :
    equiv (powInt (mul a b) z) (mul (powInt a z) (powInt b z)) := by
  cases z with
  | ofNat n => exact powNat_mul_distrib a b n
  | negSucc n =>
    unfold powInt
    exact equiv_trans (inv_congr (powNat_mul_distrib a b (n + 1)))
      (inv_mul_distrib (powNat a (n + 1)) (powNat b (n + 1)))

theorem powNat_inv_equiv (a : PosRat) (n : Nat) :
    equiv (powNat (inv a) n) (inv (powNat a n)) := by
  induction n with
  | zero => exact equiv_symm inv_one_equiv
  | succ k ih =>
    unfold powNat
    exact equiv_trans (mul_congr (equiv_refl (inv a)) ih)
      (equiv_symm (inv_mul_distrib a (powNat a k)))

theorem powInt_neg (a : PosRat) (z : Int) :
    equiv (powInt a (-z)) (inv (powInt a z)) := by
  cases z with
  | ofNat n =>
    cases n with
    | zero => exact equiv_symm inv_one_equiv
    | succ k => exact equiv_refl (inv (powNat a (k + 1)))
  | negSucc n =>
    have hneg : -(Int.negSucc n) = Int.ofNat (n + 1) := rfl
    rw [hneg]
    exact equiv_symm (inv_inv_equiv (powNat a (n + 1)))

theorem mul_cancel_left_powNat_diff (a : PosRat) (m n : Nat) :
    equiv (mul (powNat a (m + n)) (inv (powNat a n))) (powNat a m) := by
  have h1 : equiv (mul (powNat a (m + n)) (inv (powNat a n)))
      (mul (mul (powNat a m) (powNat a n)) (inv (powNat a n))) :=
    mul_congr (powNat_add a m n) (equiv_refl _)
  have h2 : equiv (mul (mul (powNat a m) (powNat a n)) (inv (powNat a n)))
      (mul (powNat a m) (mul (powNat a n) (inv (powNat a n)))) :=
    mul_assoc_equiv _ _ _
  have h3 : equiv (mul (powNat a m) (mul (powNat a n) (inv (powNat a n))))
      (mul (powNat a m) one) :=
    mul_congr (equiv_refl _) (mul_inv_equiv (powNat a n))
  exact equiv_trans h1 (equiv_trans h2 (equiv_trans h3 (mul_one_equiv _)))

theorem powInt_add (a : PosRat) (z1 z2 : Int) :
    equiv (powInt a (z1 + z2)) (mul (powInt a z1) (powInt a z2)) := by
  cases z1 with
  | ofNat m =>
    cases z2 with
    | ofNat n =>
      exact powNat_add a m n
    | negSucc n =>
      by_cases h : n + 1 ≤ m
      · obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le h
        have hsum : Int.ofNat m + Int.negSucc n = Int.ofNat d := by
          change (m : Int) + (-(n + 1 : Int)) = (d : Int)
          omega
        rw [hsum]
        dsimp only [powInt]
        have hm : m = d + (n + 1) := by omega
        rw [hm]
        exact equiv_symm (mul_cancel_left_powNat_diff a d (n + 1))
      · have hlt : m < n + 1 := by omega
        obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le (Nat.succ_le_of_lt hlt)
        have hsum : Int.ofNat m + Int.negSucc n = Int.negSucc d := by
          change (m : Int) + (-(n + 1 : Int)) = (-(d + 1 : Int))
          omega
        rw [hsum]
        dsimp only [powInt]
        have hn : n + 1 = (d + 1) + m := by omega
        rw [hn]
        have hinv : equiv (inv (powNat a ((d + 1) + m)))
            (mul (inv (powNat a (d + 1))) (inv (powNat a m))) :=
          equiv_trans (inv_congr (powNat_add a (d + 1) m))
            (inv_mul_distrib (powNat a (d + 1)) (powNat a m))
        have hrhs : equiv (mul (powNat a m) (inv (powNat a ((d + 1) + m))))
            (mul (powNat a m) (mul (inv (powNat a (d + 1))) (inv (powNat a m)))) :=
          mul_congr (equiv_refl _) hinv
        have hswap : equiv (mul (powNat a m) (mul (inv (powNat a (d + 1))) (inv (powNat a m))))
            (mul (inv (powNat a (d + 1))) (mul (powNat a m) (inv (powNat a m)))) := by
          unfold equiv mul inv
          simp only
          ac_rfl
        have hcan : equiv (mul (inv (powNat a (d + 1))) (mul (powNat a m) (inv (powNat a m))))
            (inv (powNat a (d + 1))) :=
          equiv_trans (mul_congr (equiv_refl _) (mul_inv_equiv (powNat a m))) (mul_one_equiv _)
        exact equiv_symm (equiv_trans hrhs (equiv_trans hswap hcan))
  | negSucc m =>
    cases z2 with
    | ofNat n =>
      by_cases h : m + 1 ≤ n
      · obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le h
        have hsum : Int.negSucc m + Int.ofNat n = Int.ofNat d := by
          change (-(m + 1 : Int)) + (n : Int) = (d : Int)
          omega
        rw [hsum]
        dsimp only [powInt]
        have hn : n = d + (m + 1) := by omega
        rw [hn]
        exact equiv_trans (equiv_symm (mul_cancel_left_powNat_diff a d (m + 1)))
          (mul_comm_equiv (powNat a (d + (m + 1))) (inv (powNat a (m + 1))))
      · have hlt : n < m + 1 := by omega
        obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le (Nat.succ_le_of_lt hlt)
        have hsum : Int.negSucc m + Int.ofNat n = Int.negSucc d := by
          change (-(m + 1 : Int)) + (n : Int) = (-(d + 1 : Int))
          omega
        rw [hsum]
        dsimp only [powInt]
        have hm : m + 1 = (d + 1) + n := by omega
        rw [hm]
        have hinv : equiv (inv (powNat a ((d + 1) + n)))
            (mul (inv (powNat a (d + 1))) (inv (powNat a n))) :=
          equiv_trans (inv_congr (powNat_add a (d + 1) n))
            (inv_mul_distrib (powNat a (d + 1)) (powNat a n))
        have hrhs : equiv (mul (inv (powNat a ((d + 1) + n))) (powNat a n))
            (mul (mul (inv (powNat a (d + 1))) (inv (powNat a n))) (powNat a n)) :=
          mul_congr hinv (equiv_refl _)
        have hassoc : equiv (mul (mul (inv (powNat a (d + 1))) (inv (powNat a n))) (powNat a n))
            (mul (inv (powNat a (d + 1))) (mul (inv (powNat a n)) (powNat a n))) :=
          mul_assoc_equiv _ _ _
        have hcan : equiv (mul (inv (powNat a (d + 1))) (mul (inv (powNat a n)) (powNat a n)))
            (inv (powNat a (d + 1))) :=
          equiv_trans (mul_congr (equiv_refl _) (inv_mul_equiv (powNat a n))) (mul_one_equiv _)
        exact equiv_symm (equiv_trans hrhs (equiv_trans hassoc hcan))
    | negSucc n =>
      have hsum : Int.negSucc m + Int.negSucc n = Int.negSucc (m + n + 1) := by
        change (-(m + 1 : Int)) + (-(n + 1 : Int)) = (-(m + n + 2 : Int))
        omega
      rw [hsum]
      dsimp only [powInt]
      have hidx : m + n + 1 + 1 = (m + 1) + (n + 1) := by omega
      rw [hidx]
      exact equiv_trans (inv_congr (powNat_add a (m + 1) (n + 1)))
        (inv_mul_distrib (powNat a (m + 1)) (powNat a (n + 1)))

theorem powNat_powNat (a : PosRat) (m n : Nat) :
    equiv (powNat (powNat a m) n) (powNat a (m * n)) := by
  induction n with
  | zero =>
    rw [Nat.mul_zero]
    exact equiv_refl one
  | succ k ih =>
    rw [Nat.mul_succ]
    change equiv (mul (powNat a m) (powNat (powNat a m) k)) (powNat a (m * k + m))
    have h1 : equiv (mul (powNat a m) (powNat (powNat a m) k))
        (mul (powNat a m) (powNat a (m * k))) :=
      mul_congr (equiv_refl _) ih
    have h2 : equiv (mul (powNat a m) (powNat a (m * k))) (powNat a (m + m * k)) :=
      equiv_symm (powNat_add a m (m * k))
    have hcomm : m + m * k = m * k + m := Nat.add_comm m (m * k)
    rw [hcomm] at h2
    exact equiv_trans h1 h2

theorem powInt_mul_exp (a : PosRat) (z1 z2 : Int) :
    equiv (powInt (powInt a z1) z2) (powInt a (z2 * z1)) := by
  cases z1 with
  | ofNat m =>
    cases z2 with
    | ofNat n =>
      have hmul : Int.ofNat n * Int.ofNat m = Int.ofNat (m * n) := by
        rw [Nat.mul_comm]
        rfl
      rw [hmul]
      exact powNat_powNat a m n
    | negSucc n =>
      have hmul : Int.negSucc n * Int.ofNat m = -(Int.ofNat (m * (n + 1))) := by
        have h1 : Int.negSucc n = -(Int.ofNat (n + 1)) := rfl
        rw [h1, Int.neg_mul]
        congr 1
        rw [Nat.mul_comm]
        rfl
      rw [hmul]
      have hneg := powInt_neg a (Int.ofNat (m * (n + 1)))
      exact equiv_trans (inv_congr (powNat_powNat a m (n + 1))) (equiv_symm hneg)
  | negSucc m =>
    cases z2 with
    | ofNat n =>
      have hmul : Int.ofNat n * Int.negSucc m = -(Int.ofNat ((m + 1) * n)) := by
        have h1 : Int.negSucc m = -(Int.ofNat (m + 1)) := rfl
        rw [h1, Int.mul_neg]
        congr 1
        rw [Nat.mul_comm]
        rfl
      rw [hmul]
      unfold powInt
      have h1 : equiv (powNat (inv (powNat a (m + 1))) n) (inv (powNat (powNat a (m + 1)) n)) :=
        powNat_inv_equiv (powNat a (m + 1)) n
      have h2 : equiv (inv (powNat (powNat a (m + 1)) n)) (inv (powNat a ((m + 1) * n))) :=
        inv_congr (powNat_powNat a (m + 1) n)
      exact equiv_trans h1 (equiv_trans h2 (equiv_symm (powInt_neg a (Int.ofNat ((m + 1) * n)))))
    | negSucc n =>
      have hmul : Int.negSucc n * Int.negSucc m = Int.ofNat ((m + 1) * (n + 1)) := by
        have h1 : Int.negSucc n = -(Int.ofNat (n + 1)) := rfl
        have h2 : Int.negSucc m = -(Int.ofNat (m + 1)) := rfl
        rw [h1, h2, Int.neg_mul_neg]
        rw [Nat.mul_comm]
        rfl
      rw [hmul]
      unfold powInt
      have h1 : equiv (inv (powNat (inv (powNat a (m + 1))) (n + 1)))
          (inv (inv (powNat (powNat a (m + 1)) (n + 1)))) :=
        inv_congr (powNat_inv_equiv (powNat a (m + 1)) (n + 1))
      have h2 : equiv (inv (inv (powNat (powNat a (m + 1)) (n + 1))))
          (powNat (powNat a (m + 1)) (n + 1)) :=
        inv_inv_equiv _
      exact equiv_trans h1 (equiv_trans h2 (powNat_powNat a (m + 1) (n + 1)))

/-- Key strict-change lemma: `2^n` has numerator `2^n` and denominator `1`. -/
theorem two_powNat_fields (n : Nat) :
    (powNat two n).num = 2 ^ n ∧ (powNat two n).den = 1 := by
  induction n with
  | zero => exact ⟨rfl, rfl⟩
  | succ k ih =>
    change two.num * (powNat two k).num = 2 ^ (k + 1) ∧ two.den * (powNat two k).den = 1
    rw [ih.1, ih.2]
    change 2 * 2 ^ k = 2 ^ (k + 1) ∧ 1 * 1 = 1
    constructor
    · rw [Nat.pow_succ, Nat.mul_comm]
    · rfl

/-- For every nonzero integer exponent `w != 0`, `2^w` is strictly not equivalent to `1`. -/
theorem two_powInt_ne_one (w : Int) (hw : w ≠ 0) : ¬ equiv (powInt two w) one := by
  cases w with
  | ofNat n =>
    cases n with
    | zero => exact absurd rfl hw
    | succ k =>
      intro heq
      dsimp only [equiv, powInt, one] at heq
      have hf := two_powNat_fields (k + 1)
      rw [hf.1, hf.2] at heq
      simp only [Nat.mul_one] at heq
      have hge : 2 ≤ 2 ^ (k + 1) := by
        rw [Nat.pow_succ]
        have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
        omega
      omega
  | negSucc k =>
    intro heq
    dsimp only [equiv, powInt, inv, one] at heq
    have hf := two_powNat_fields (k + 1)
    rw [hf.1, hf.2] at heq
    simp only [Nat.mul_one, Nat.one_mul] at heq
    have hge : 2 ≤ 2 ^ (k + 1) := by
      rw [Nat.pow_succ]
      have hpos : 1 ≤ 2 ^ k := Nat.one_le_two_pow
      omega
    omega

/-- Left cancellation: `s * x ~ x` implies `s ~ 1`. -/
theorem scale_equiv_one_of_mul_equiv {s x : PosRat} (h : equiv (mul s x) x) :
    equiv s one := by
  unfold equiv at h ⊢
  simp only [mul, one, Nat.mul_one, Nat.one_mul] at h ⊢
  have h1 : (s.num * x.den) * x.num = (s.den * x.den) * x.num := by
    calc
      (s.num * x.den) * x.num = s.num * x.num * x.den := by ac_rfl
      _ = x.num * (s.den * x.den) := h
      _ = (s.den * x.den) * x.num := by ac_rfl
  have h2 : s.num * x.den = s.den * x.den := Nat.eq_of_mul_eq_mul_right x.num_pos h1
  exact Nat.eq_of_mul_eq_mul_right x.den_pos h2

end PosRat

/-! ## Section 2: Coordinate-Frame & Per-Layer Scaling-Weight Algebra -/

/-- Layer coordinate-frame identifier (`0, 1, 2, ...`). -/
abbrev FrameId := Nat

/-- Per-layer strictly positive coordinate rescaling assignment `c : FrameId -> Q_{>0}`. -/
abbrev ScaleEnv := FrameId → PosRat

/-- Identity coordinate rescaling (`c(f) = 1` for all frames). -/
def unitEnv : ScaleEnv := fun _ => PosRat.one

/-- Constructive leak-detection probe rescaling (`c(L) = 2`, all other frames `1`). -/
def bumpEnv (L : FrameId) : ScaleEnv :=
  fun f => if f = L then PosRat.two else PosRat.one

/-- Finite-support scaling-weight association list (`frame -> integer exponent`). -/
abbrev WeightMap := List (FrameId × Int)

/-- Total scaling exponent of weight map `w` in layer frame `f`. -/
def evalWeight : WeightMap → FrameId → Int
  | [], _ => 0
  | (f', k) :: rest, f => (if f' = f then k else 0) + evalWeight rest f

/-- Multiply-combine two weight maps (addition of exponents). -/
def addWeights (w1 w2 : WeightMap) : WeightMap := w1 ++ w2

/-- Negate all exponents in a weight map. -/
def negWeights (w : WeightMap) : WeightMap :=
  w.map (fun p => (p.1, -p.2))

/-- Divide-combine two weight maps (subtraction of exponents). -/
def subWeights (w1 w2 : WeightMap) : WeightMap := w1 ++ negWeights w2

/-- Scale all exponents in a weight map by integer power `k`. -/
def scaleWeights (k : Int) (w : WeightMap) : WeightMap :=
  w.map (fun p => (p.1, k * p.2))

/-- Remove all entries for frame `f` from weight map `w`. -/
def filterNot (f : FrameId) (w : WeightMap) : WeightMap :=
  w.filter (fun p => decide (p.1 ≠ f))

/-- Computable zero-weight test across all frames in the support of `w`. -/
def allWeightsZero (w : WeightMap) : Bool :=
  (w.map Prod.fst).all (fun f => decide (evalWeight w f = 0))

/-- Computable frame-by-frame weight equality test. -/
def weightsEquivBool (w1 w2 : WeightMap) : Bool :=
  allWeightsZero (subWeights w1 w2)

/-- Exact multiplicative coordinate-rescaling factor `Prod_{(f, k) in w} c(f)^k`. -/
def scaleFactorOf (c : ScaleEnv) : WeightMap → PosRat
  | [] => PosRat.one
  | (f, k) :: rest => PosRat.mul (PosRat.powInt (c f) k) (scaleFactorOf c rest)

theorem evalWeight_append (w1 w2 : WeightMap) (f : FrameId) :
    evalWeight (w1 ++ w2) f = evalWeight w1 f + evalWeight w2 f := by
  induction w1 with
  | nil => simp [evalWeight]
  | cons hd tl ih =>
    rcases hd with ⟨f', k⟩
    simp only [List.cons_append, evalWeight, ih]
    omega

theorem evalWeight_negWeights (w : WeightMap) (f : FrameId) :
    evalWeight (negWeights w) f = -(evalWeight w f) := by
  induction w with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨f', k⟩
    change evalWeight ((f', -k) :: negWeights tl) f = -((if f' = f then k else 0) + evalWeight tl f)
    simp only [evalWeight, ih]
    by_cases h : f' = f <;> simp [h] <;> omega

theorem evalWeight_subWeights (w1 w2 : WeightMap) (f : FrameId) :
    evalWeight (subWeights w1 w2) f = evalWeight w1 f - evalWeight w2 f := by
  unfold subWeights
  rw [evalWeight_append, evalWeight_negWeights]
  omega

theorem evalWeight_scaleWeights (k : Int) (w : WeightMap) (f : FrameId) :
    evalWeight (scaleWeights k w) f = k * evalWeight w f := by
  induction w with
  | nil => simp [scaleWeights, evalWeight]
  | cons hd tl ih =>
    rcases hd with ⟨f', v⟩
    change evalWeight ((f', k * v) :: scaleWeights k tl) f = k * ((if f' = f then v else 0) + evalWeight tl f)
    simp only [evalWeight, ih]
    by_cases h : f' = f
    · simp only [h, ↓reduceIte]
      rw [Int.mul_add]
    · simp only [h, ↓reduceIte, Int.zero_add]

theorem evalWeight_zero_of_not_mem (w : WeightMap) (f : FrameId)
    (hmem : f ∉ w.map Prod.fst) : evalWeight w f = 0 := by
  induction w with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨f', k⟩
    simp only [List.map_cons, List.mem_cons, not_or] at hmem
    have hne : f' ≠ f := fun heq => hmem.1 heq.symm
    simp only [evalWeight, hne, ↓reduceIte, Int.zero_add]
    exact ih hmem.2

/-- Soundness and completeness of the computable `allWeightsZero` predicate. -/
theorem allWeightsZero_iff (w : WeightMap) :
    allWeightsZero w = true ↔ ∀ f : FrameId, evalWeight w f = 0 := by
  unfold allWeightsZero
  rw [List.all_eq_true]
  constructor
  · intro hall f
    by_cases hmem : f ∈ w.map Prod.fst
    · exact of_decide_eq_true (hall f hmem)
    · exact evalWeight_zero_of_not_mem w f hmem
  · intro hz f _
    exact decide_eq_true (hz f)

/-- Soundness and completeness of the computable `weightsEquivBool` predicate. -/
theorem weightsEquivBool_iff (w1 w2 : WeightMap) :
    weightsEquivBool w1 w2 = true ↔ ∀ f : FrameId, evalWeight w1 f = evalWeight w2 f := by
  unfold weightsEquivBool
  rw [allWeightsZero_iff]
  constructor
  · intro h f
    have hf := h f
    rw [evalWeight_subWeights] at hf
    omega
  · intro h f
    rw [evalWeight_subWeights, h f]
    omega

theorem scaleFactorOf_append (c : ScaleEnv) (w1 w2 : WeightMap) :
    PosRat.equiv (scaleFactorOf c (w1 ++ w2))
      (PosRat.mul (scaleFactorOf c w1) (scaleFactorOf c w2)) := by
  induction w1 with
  | nil =>
    exact PosRat.equiv_symm (PosRat.one_mul_equiv _)
  | cons hd tl ih =>
    rcases hd with ⟨f, k⟩
    simp only [List.cons_append, scaleFactorOf]
    exact PosRat.equiv_trans (PosRat.mul_congr (PosRat.equiv_refl _) ih)
      (PosRat.equiv_symm (PosRat.mul_assoc_equiv _ _ _))

theorem scaleFactorOf_negWeights (c : ScaleEnv) (w : WeightMap) :
    PosRat.equiv (scaleFactorOf c (negWeights w)) (PosRat.inv (scaleFactorOf c w)) := by
  induction w with
  | nil =>
    exact PosRat.equiv_symm PosRat.inv_one_equiv
  | cons hd tl ih =>
    rcases hd with ⟨f, k⟩
    simp only [negWeights, List.map_cons, scaleFactorOf]
    exact PosRat.equiv_trans
      (PosRat.mul_congr (PosRat.powInt_neg (c f) k) ih)
      (PosRat.equiv_symm (PosRat.inv_mul_distrib _ _))

theorem scaleFactorOf_subWeights (c : ScaleEnv) (w1 w2 : WeightMap) :
    PosRat.equiv (scaleFactorOf c (subWeights w1 w2))
      (PosRat.div (scaleFactorOf c w1) (scaleFactorOf c w2)) := by
  unfold subWeights PosRat.div
  exact PosRat.equiv_trans (scaleFactorOf_append c w1 (negWeights w2))
    (PosRat.mul_congr (PosRat.equiv_refl _) (scaleFactorOf_negWeights c w2))

theorem scaleFactorOf_scaleWeights (c : ScaleEnv) (k : Int) (w : WeightMap) :
    PosRat.equiv (scaleFactorOf c (scaleWeights k w))
      (PosRat.powInt (scaleFactorOf c w) k) := by
  induction w with
  | nil =>
    exact PosRat.equiv_symm (PosRat.powInt_one_base k)
  | cons hd tl ih =>
    rcases hd with ⟨f, v⟩
    simp only [scaleWeights, List.map_cons, scaleFactorOf]
    have h1 : PosRat.equiv (PosRat.mul (PosRat.powInt (c f) (k * v)) (scaleFactorOf c (scaleWeights k tl)))
        (PosRat.mul (PosRat.powInt (PosRat.powInt (c f) v) k) (PosRat.powInt (scaleFactorOf c tl) k)) :=
      PosRat.mul_congr (PosRat.equiv_symm (PosRat.powInt_mul_exp (c f) v k)) ih
    exact PosRat.equiv_trans h1 (PosRat.equiv_symm (PosRat.powInt_mul_distrib _ _ k))

theorem scaleFactorOf_unitEnv (w : WeightMap) :
    PosRat.equiv (scaleFactorOf unitEnv w) PosRat.one := by
  induction w with
  | nil => exact PosRat.equiv_refl PosRat.one
  | cons hd tl ih =>
    rcases hd with ⟨f, k⟩
    simp only [scaleFactorOf, unitEnv]
    exact PosRat.equiv_trans (PosRat.mul_congr (PosRat.powInt_one_base k) ih)
      (PosRat.one_mul_equiv PosRat.one)

/-- Factor out all occurrences of frame `f` from `scaleFactorOf c w`. -/
theorem scaleFactorOf_extract_frame (c : ScaleEnv) (f : FrameId) (w : WeightMap) :
    PosRat.equiv (scaleFactorOf c w)
      (PosRat.mul (PosRat.powInt (c f) (evalWeight w f)) (scaleFactorOf c (filterNot f w))) := by
  induction w with
  | nil =>
    simp only [scaleFactorOf, evalWeight, filterNot, List.filter_nil]
    exact PosRat.equiv_symm (PosRat.one_mul_equiv PosRat.one)
  | cons hd tl ih =>
    rcases hd with ⟨f', k⟩
    by_cases h : f' = f
    · subst h
      simp only [scaleFactorOf, evalWeight, ↓reduceIte, filterNot, List.filter_cons,
                 ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true]
      have h1 : PosRat.equiv (PosRat.mul (PosRat.powInt (c f') k) (scaleFactorOf c tl))
          (PosRat.mul (PosRat.powInt (c f') k)
            (PosRat.mul (PosRat.powInt (c f') (evalWeight tl f'))
              (scaleFactorOf c (filterNot f' tl)))) :=
        PosRat.mul_congr (PosRat.equiv_refl _) ih
      have h2 := PosRat.equiv_symm (PosRat.mul_assoc_equiv
        (PosRat.powInt (c f') k)
        (PosRat.powInt (c f') (evalWeight tl f'))
        (scaleFactorOf c (filterNot f' tl)))
      have h3 : PosRat.equiv
          (PosRat.mul (PosRat.mul (PosRat.powInt (c f') k) (PosRat.powInt (c f') (evalWeight tl f')))
            (scaleFactorOf c (filterNot f' tl)))
          (PosRat.mul (PosRat.powInt (c f') (k + evalWeight tl f'))
            (scaleFactorOf c (filterNot f' tl))) :=
        PosRat.mul_congr (PosRat.equiv_symm (PosRat.powInt_add (c f') k (evalWeight tl f')))
          (PosRat.equiv_refl _)
      exact PosRat.equiv_trans h1 (PosRat.equiv_trans h2 h3)
    · simp only [scaleFactorOf, evalWeight, h, ↓reduceIte, Int.zero_add, filterNot,
                 List.filter_cons, ne_eq, not_false_eq_true, decide_true]
      have h1 : PosRat.equiv (PosRat.mul (PosRat.powInt (c f') k) (scaleFactorOf c tl))
          (PosRat.mul (PosRat.powInt (c f') k)
            (PosRat.mul (PosRat.powInt (c f) (evalWeight tl f))
              (scaleFactorOf c (filterNot f tl)))) :=
        PosRat.mul_congr (PosRat.equiv_refl _) ih
      have hswap : PosRat.equiv
          (PosRat.mul (PosRat.powInt (c f') k)
            (PosRat.mul (PosRat.powInt (c f) (evalWeight tl f))
              (scaleFactorOf c (filterNot f tl))))
          (PosRat.mul (PosRat.powInt (c f) (evalWeight tl f))
            (PosRat.mul (PosRat.powInt (c f') k)
              (scaleFactorOf c (filterNot f tl)))) := by
        unfold PosRat.equiv PosRat.mul
        simp only
        ac_rfl
      exact PosRat.equiv_trans h1 hswap

theorem evalWeight_filterNot (f g : FrameId) (w : WeightMap) :
    evalWeight (filterNot f w) g = if g = f then 0 else evalWeight w g := by
  induction w with
  | nil =>
    simp [filterNot, evalWeight]
  | cons hd tl ih =>
    rcases hd with ⟨f', k⟩
    by_cases hff : f' = f
    · subst hff
      have hstep : filterNot f' ((f', k) :: tl) = filterNot f' tl := by
        simp [filterNot]
      rw [hstep, ih]
      simp only [evalWeight]
      by_cases hgf : g = f'
      · simp [hgf]
      · have hfg : f' ≠ g := fun heq => hgf heq.symm
        simp [hgf, hfg]
    · have hstep : filterNot f ((f', k) :: tl) = (f', k) :: filterNot f tl := by
        simp [filterNot, hff]
      rw [hstep]
      simp only [evalWeight, ih]
      by_cases hgf : g = f
      · subst hgf
        simp [hff]
      · simp [hgf]

theorem filterNot_length_lt (f : FrameId) (k : Int) (tl : WeightMap) :
    (filterNot f ((f, k) :: tl)).length < ((f, k) :: tl).length := by
  have hstep : filterNot f ((f, k) :: tl) = filterNot f tl := by
    simp [filterNot]
  rw [hstep]
  have hle : (filterNot f tl).length ≤ tl.length :=
    List.length_filter_le _ tl
  simp only [List.length_cons]
  omega

/-- Helper proved by strong induction on list length: zero weights yield unit scale factor. -/
theorem scaleFactorOf_all_zero_aux :
    ∀ n : Nat, ∀ w : WeightMap, w.length ≤ n →
      (∀ f : FrameId, evalWeight w f = 0) →
      ∀ c : ScaleEnv, PosRat.equiv (scaleFactorOf c w) PosRat.one := by
  intro n
  induction n with
  | zero =>
    intro w hlen _ c
    cases w with
    | nil => exact PosRat.equiv_refl PosRat.one
    | cons _ _ => simp at hlen
  | succ m ih =>
    intro w hlen hz c
    cases w with
    | nil => exact PosRat.equiv_refl PosRat.one
    | cons hd tl =>
      rcases hd with ⟨f, k⟩
      have hsub_len : (filterNot f ((f, k) :: tl)).length ≤ m := by
        have hlt := filterNot_length_lt f k tl
        omega
      have hsub_zero : ∀ g : FrameId, evalWeight (filterNot f ((f, k) :: tl)) g = 0 := by
        intro g
        rw [evalWeight_filterNot]
        by_cases hgf : g = f
        · simp [hgf]
        · simp [hgf, hz g]
      have hrest := ih (filterNot f ((f, k) :: tl)) hsub_len hsub_zero c
      have hextr := scaleFactorOf_extract_frame c f ((f, k) :: tl)
      rw [hz f] at hextr
      have hpow0 : PosRat.powInt (c f) 0 = PosRat.one := rfl
      rw [hpow0] at hextr
      exact PosRat.equiv_trans hextr
        (PosRat.equiv_trans (PosRat.mul_congr (PosRat.equiv_refl PosRat.one) hrest)
          (PosRat.one_mul_equiv PosRat.one))

/-- If every frame has total scaling weight `0`, then `scaleFactorOf c w ~ 1` for all `c`. -/
theorem scaleFactorOf_all_zero (w : WeightMap) (hz : ∀ f : FrameId, evalWeight w f = 0)
    (c : ScaleEnv) : PosRat.equiv (scaleFactorOf c w) PosRat.one :=
  scaleFactorOf_all_zero_aux w.length w (Nat.le_refl _) hz c

/-- Equal per-frame weight maps induce equivalent scale factors for every `c`. -/
theorem scaleFactorOf_congr_weights (c : ScaleEnv) (w1 w2 : WeightMap)
    (heq : ∀ f : FrameId, evalWeight w1 f = evalWeight w2 f) :
    PosRat.equiv (scaleFactorOf c w1) (scaleFactorOf c w2) := by
  have hdiff_zero : ∀ f : FrameId, evalWeight (subWeights w1 w2) f = 0 := by
    intro f
    rw [evalWeight_subWeights, heq f]
    omega
  have hsub := scaleFactorOf_all_zero (subWeights w1 w2) hdiff_zero c
  have hdiv := PosRat.equiv_trans (PosRat.equiv_symm (scaleFactorOf_subWeights c w1 w2)) hsub
  -- div (s1) (s2) ~ 1 => s1 ~ s2
  have hmul : PosRat.equiv (PosRat.mul (PosRat.div (scaleFactorOf c w1) (scaleFactorOf c w2))
      (scaleFactorOf c w2)) (PosRat.mul PosRat.one (scaleFactorOf c w2)) :=
    PosRat.mul_congr hdiv (PosRat.equiv_refl _)
  have hcancel : PosRat.equiv (PosRat.mul (PosRat.div (scaleFactorOf c w1) (scaleFactorOf c w2))
      (scaleFactorOf c w2)) (scaleFactorOf c w1) := by
    unfold PosRat.div
    exact PosRat.equiv_trans (PosRat.mul_assoc_equiv _ _ _)
      (PosRat.equiv_trans (PosRat.mul_congr (PosRat.equiv_refl _) (PosRat.inv_mul_equiv _))
        (PosRat.mul_one_equiv _))
  exact PosRat.equiv_trans (PosRat.equiv_symm hcancel)
    (PosRat.equiv_trans hmul (PosRat.one_mul_equiv _))

/-- Under `bumpEnv L`, any weight list with no `L` entries evaluates to scale factor `1`. -/
theorem scaleFactorOf_bumpEnv_filterNot (L : FrameId) (w : WeightMap) :
    PosRat.equiv (scaleFactorOf (bumpEnv L) (filterNot L w)) PosRat.one := by
  induction w with
  | nil => exact PosRat.equiv_refl PosRat.one
  | cons hd tl ih =>
    rcases hd with ⟨f', k⟩
    by_cases h : f' = L
    · subst h
      simp only [filterNot, List.filter_cons, ne_eq, not_true_eq_false, decide_false,
                 Bool.false_eq_true]
      exact ih
    · simp only [filterNot, List.filter_cons, ne_eq, h, not_false_eq_true, decide_true,
                 scaleFactorOf, bumpEnv, ↓reduceIte]
      exact PosRat.equiv_trans (PosRat.mul_congr (PosRat.powInt_one_base k) ih)
        (PosRat.one_mul_equiv PosRat.one)

/-- Under `bumpEnv L`, `scaleFactorOf (bumpEnv L) w ~ 2^(evalWeight w L)`. -/
theorem scaleFactorOf_bumpEnv (L : FrameId) (w : WeightMap) :
    PosRat.equiv (scaleFactorOf (bumpEnv L) w) (PosRat.powInt PosRat.two (evalWeight w L)) := by
  have hextr := scaleFactorOf_extract_frame (bumpEnv L) L w
  have hbL : bumpEnv L L = PosRat.two := by simp [bumpEnv]
  rw [hbL] at hextr
  exact PosRat.equiv_trans hextr
    (PosRat.equiv_trans
      (PosRat.mul_congr (PosRat.equiv_refl _) (scaleFactorOf_bumpEnv_filterNot L w))
      (PosRat.mul_one_equiv _))

/-! ## Section 3: Full Observable Formula AST & Dimensional Typechecker -/

/-- Named physical-frame observables for neural networks. -/
inductive FrameKind where
  | residual (l : FrameId)
  | dualResidual (l : FrameId)
  | normedSphere (l : FrameId)
  | branchDelta (l : FrameId)
  | weight (l_in l_out : FrameId)
  | logitProb
deriving DecidableEq, Repr

/-- Exact scaling-weight map for each canonical physical tensor frame. -/
def frameWeights : FrameKind → WeightMap
  | FrameKind.residual l => [(l, 1)]
  | FrameKind.dualResidual l => [(l, -1)]
  | FrameKind.normedSphere _ => []
  | FrameKind.branchDelta l => [(l, 1)]
  | FrameKind.weight l_in l_out => [(l_out, 1), (l_in, -1)]
  | FrameKind.logitProb => []

/-- Neural dimensional-analysis expression AST. -/
inductive Expr where
  | const (v : PosRat)
  | atom (name : String) (weights : WeightMap)
  | mul (e1 e2 : Expr)
  | div (e1 e2 : Expr)
  | pow (e : Expr) (k : Int)
  | add (e1 e2 : Expr)
  | logRatio (e1 e2 : Expr)
  | inner (covec vec : Expr)
  | norm (e : Expr)
  | actSubspaceProj (grad act : Expr)
deriving Repr

/-- Convenience atom constructor from a canonical `FrameKind`. -/
def mkAtom (name : String) (kind : FrameKind) : Expr :=
  Expr.atom name (frameWeights kind)

/-- Finite sum of expressions via left-associated `Expr.add` (empty sum = constant `1`). -/
def sumExpr : List Expr → Expr
  | [] => Expr.const PosRat.one
  | [e] => e
  | e :: rest => Expr.add e (sumExpr rest)

/-- Typechecker inference: returns `some w` iff every internal `add`, `logRatio`,
    and `actSubspaceProj` obeys exact frame compatibility; otherwise `none`. -/
def inferWeights : Expr → Option WeightMap
  | Expr.const _ => some []
  | Expr.atom _ w => some w
  | Expr.mul e1 e2 =>
    match inferWeights e1 with
    | none => none
    | some w1 =>
      match inferWeights e2 with
      | none => none
      | some w2 => some (addWeights w1 w2)
  | Expr.div e1 e2 =>
    match inferWeights e1 with
    | none => none
    | some w1 =>
      match inferWeights e2 with
      | none => none
      | some w2 => some (subWeights w1 w2)
  | Expr.pow e k =>
    match inferWeights e with
    | none => none
    | some w => some (scaleWeights k w)
  | Expr.add e1 e2 =>
    match inferWeights e1 with
    | none => none
    | some w1 =>
      match inferWeights e2 with
      | none => none
      | some w2 =>
        match weightsEquivBool w1 w2 with
        | true => some w1
        | false => none
  | Expr.logRatio e1 e2 =>
    match inferWeights e1 with
    | none => none
    | some w1 =>
      match inferWeights e2 with
      | none => none
      | some w2 =>
        match weightsEquivBool w1 w2 with
        | true => some []
        | false => none
  | Expr.inner covec vec =>
    match inferWeights covec with
    | none => none
    | some wc =>
      match inferWeights vec with
      | none => none
      | some wv => some (addWeights wc wv)
  | Expr.norm e => inferWeights e
  | Expr.actSubspaceProj grad act =>
    match inferWeights grad with
    | none => none
    | some wg =>
      match inferWeights act with
      | none => none
      | some wa =>
        -- `P_act = (a a^T) / ||a||^2` is scale-invariant (weight 0), and projecting a
        -- covector `grad` onto `act`'s subspace requires dual frames: `w(grad) + w(act) = 0`.
        match allWeightsZero (addWeights wg wa) with
        | true => some wg
        | false => none

/-- Gauge-invariance decision procedure: `true` iff `expr` is frame-consistent and
    has total scaling weight `0` in every layer frame. -/
def checkGaugeInvariant (e : Expr) : Bool :=
  match inferWeights e with
  | none => false
  | some w => allWeightsZero w

/-! ## Section 4: Exact Scaled-Observable Semantics & Soundness / Completeness Theorems -/

/-- Exact positive-rational magnitude of observable `e` under per-layer rescaling `c`
    and strictly positive atom valuation `baseEnv`. -/
def evalScaled (c : ScaleEnv) (baseEnv : String → PosRat) : Expr → PosRat
  | Expr.const v => v
  | Expr.atom name w => PosRat.mul (scaleFactorOf c w) (baseEnv name)
  | Expr.mul e1 e2 => PosRat.mul (evalScaled c baseEnv e1) (evalScaled c baseEnv e2)
  | Expr.div e1 e2 => PosRat.div (evalScaled c baseEnv e1) (evalScaled c baseEnv e2)
  | Expr.pow e k => PosRat.powInt (evalScaled c baseEnv e) k
  | Expr.add e1 e2 => PosRat.add (evalScaled c baseEnv e1) (evalScaled c baseEnv e2)
  | Expr.logRatio e1 e2 => PosRat.div (evalScaled c baseEnv e1) (evalScaled c baseEnv e2)
  | Expr.inner covec vec => PosRat.mul (evalScaled c baseEnv covec) (evalScaled c baseEnv vec)
  | Expr.norm e => evalScaled c baseEnv e
  | Expr.actSubspaceProj grad act =>
    -- `g_l P_act` scales as `g_l * (act / act)`, preserving `g_l`'s exact dual weight.
    PosRat.mul (evalScaled c baseEnv grad)
      (PosRat.div (evalScaled c baseEnv act) (evalScaled c baseEnv act))

/-- Fundamental Covariance Theorem: every frame-consistent expression `e` with inferred
    weight map `w` transforms strictly covariantly as `scaleFactorOf c w * eval(unitEnv, e)`. -/
theorem evalScaled_covariant (e : Expr) (w : WeightMap) (h : inferWeights e = some w)
    (c : ScaleEnv) (baseEnv : String → PosRat) :
    PosRat.equiv (evalScaled c baseEnv e)
      (PosRat.mul (scaleFactorOf c w) (evalScaled unitEnv baseEnv e)) := by
  induction e generalizing w with
  | const v =>
    simp only [inferWeights, Option.some.injEq] at h
    subst h
    simp only [evalScaled, scaleFactorOf]
    exact PosRat.equiv_symm (PosRat.one_mul_equiv v)
  | atom name w0 =>
    simp only [inferWeights, Option.some.injEq] at h
    subst h
    simp only [evalScaled]
    have hunit : PosRat.equiv (PosRat.mul (scaleFactorOf unitEnv w0) (baseEnv name)) (baseEnv name) :=
      PosRat.equiv_trans (PosRat.mul_congr (scaleFactorOf_unitEnv w0) (PosRat.equiv_refl _))
        (PosRat.one_mul_equiv _)
    exact PosRat.mul_congr (PosRat.equiv_refl _) (PosRat.equiv_symm hunit)
  | mul e1 e2 ih1 ih2 =>
    simp only [inferWeights] at h
    cases h1 : inferWeights e1 with
    | none => rw [h1] at h; cases h
    | some w1 =>
      cases h2 : inferWeights e2 with
      | none => rw [h1, h2] at h; cases h
      | some w2 =>
        rw [h1, h2] at h
        simp only [Option.some.injEq] at h
        subst h
        simp only [evalScaled]
        have he1 := ih1 w1 h1
        have he2 := ih2 w2 h2
        have hstep1 := PosRat.mul_congr he1 he2
        have hstep2 := PosRat.mul_four_rearrange
          (scaleFactorOf c w1) (evalScaled unitEnv baseEnv e1)
          (scaleFactorOf c w2) (evalScaled unitEnv baseEnv e2)
        have hstep3 := PosRat.mul_congr
          (PosRat.equiv_symm (scaleFactorOf_append c w1 w2))
          (PosRat.equiv_refl (PosRat.mul (evalScaled unitEnv baseEnv e1) (evalScaled unitEnv baseEnv e2)))
        exact PosRat.equiv_trans hstep1 (PosRat.equiv_trans hstep2 hstep3)
  | div e1 e2 ih1 ih2 =>
    simp only [inferWeights] at h
    cases h1 : inferWeights e1 with
    | none => rw [h1] at h; cases h
    | some w1 =>
      cases h2 : inferWeights e2 with
      | none => rw [h1, h2] at h; cases h
      | some w2 =>
        rw [h1, h2] at h
        simp only [Option.some.injEq] at h
        subst h
        simp only [evalScaled]
        have he1 := ih1 w1 h1
        have he2 := ih2 w2 h2
        have hstep1 := PosRat.div_congr he1 he2
        have hstep2 := PosRat.div_mul_rearrange
          (scaleFactorOf c w1) (evalScaled unitEnv baseEnv e1)
          (scaleFactorOf c w2) (evalScaled unitEnv baseEnv e2)
        have hstep3 := PosRat.mul_congr
          (PosRat.equiv_symm (scaleFactorOf_subWeights c w1 w2))
          (PosRat.equiv_refl (PosRat.div (evalScaled unitEnv baseEnv e1) (evalScaled unitEnv baseEnv e2)))
        exact PosRat.equiv_trans hstep1 (PosRat.equiv_trans hstep2 hstep3)
  | pow e1 k ih1 =>
    simp only [inferWeights] at h
    cases h1 : inferWeights e1 with
    | none => rw [h1] at h; cases h
    | some w1 =>
      rw [h1] at h
      simp only [Option.some.injEq] at h
      subst h
      simp only [evalScaled]
      have he1 := ih1 w1 h1
      have hstep1 := PosRat.powInt_congr he1 k
      have hstep2 := PosRat.powInt_mul_distrib (scaleFactorOf c w1) (evalScaled unitEnv baseEnv e1) k
      have hstep3 := PosRat.mul_congr
        (PosRat.equiv_symm (scaleFactorOf_scaleWeights c k w1))
        (PosRat.equiv_refl (PosRat.powInt (evalScaled unitEnv baseEnv e1) k))
      exact PosRat.equiv_trans hstep1 (PosRat.equiv_trans hstep2 hstep3)
  | add e1 e2 ih1 ih2 =>
    simp only [inferWeights] at h
    cases h1 : inferWeights e1 with
    | none => rw [h1] at h; cases h
    | some w1 =>
      cases h2 : inferWeights e2 with
      | none => rw [h1, h2] at h; cases h
      | some w2 =>
        rw [h1, h2] at h
        by_cases heqw : weightsEquivBool w1 w2 = true
        · simp only [heqw, Option.some.injEq] at h
          subst h
          simp only [evalScaled]
          have he1 := ih1 w1 h1
          have he2 := ih2 w2 h2
          have hs_eq : PosRat.equiv (scaleFactorOf c w2) (scaleFactorOf c w1) :=
            PosRat.equiv_symm (scaleFactorOf_congr_weights c w1 w2
              ((weightsEquivBool_iff w1 w2).mp heqw))
          have he2' := PosRat.equiv_trans he2
            (PosRat.mul_congr hs_eq (PosRat.equiv_refl _))
          exact PosRat.equiv_trans (PosRat.add_congr he1 he2')
            (PosRat.mul_add_distrib (scaleFactorOf c w1)
              (evalScaled unitEnv baseEnv e1) (evalScaled unitEnv baseEnv e2))
        · have hf : weightsEquivBool w1 w2 = false := Bool.eq_false_iff.mpr heqw
          dsimp only at h
          rw [hf] at h
          cases h
  | logRatio e1 e2 ih1 ih2 =>
    simp only [inferWeights] at h
    cases h1 : inferWeights e1 with
    | none => rw [h1] at h; cases h
    | some w1 =>
      cases h2 : inferWeights e2 with
      | none => rw [h1, h2] at h; cases h
      | some w2 =>
        rw [h1, h2] at h
        by_cases heqw : weightsEquivBool w1 w2 = true
        · simp only [heqw, Option.some.injEq] at h
          subst h
          simp only [evalScaled, scaleFactorOf]
          have he1 := ih1 w1 h1
          have he2 := ih2 w2 h2
          have hs_eq : PosRat.equiv (scaleFactorOf c w1) (scaleFactorOf c w2) :=
            scaleFactorOf_congr_weights c w1 w2 ((weightsEquivBool_iff w1 w2).mp heqw)
          have hstep1 := PosRat.div_congr he1 he2
          have hstep2 := PosRat.div_mul_rearrange
            (scaleFactorOf c w1) (evalScaled unitEnv baseEnv e1)
            (scaleFactorOf c w2) (evalScaled unitEnv baseEnv e2)
          have hcancel : PosRat.equiv (PosRat.div (scaleFactorOf c w1) (scaleFactorOf c w2)) PosRat.one :=
            PosRat.equiv_trans
              (PosRat.div_congr hs_eq (PosRat.equiv_refl _))
              (PosRat.div_self_equiv (scaleFactorOf c w2))
          exact PosRat.equiv_trans hstep1
            (PosRat.equiv_trans hstep2 (PosRat.mul_congr hcancel (PosRat.equiv_refl _)))
        · have hf : weightsEquivBool w1 w2 = false := Bool.eq_false_iff.mpr heqw
          dsimp only at h
          rw [hf] at h
          cases h
  | inner covec vec ih1 ih2 =>
    simp only [inferWeights] at h
    cases h1 : inferWeights covec with
    | none => rw [h1] at h; cases h
    | some w1 =>
      cases h2 : inferWeights vec with
      | none => rw [h1, h2] at h; cases h
      | some w2 =>
        rw [h1, h2] at h
        simp only [Option.some.injEq] at h
        subst h
        simp only [evalScaled]
        have he1 := ih1 w1 h1
        have he2 := ih2 w2 h2
        have hstep1 := PosRat.mul_congr he1 he2
        have hstep2 := PosRat.mul_four_rearrange
          (scaleFactorOf c w1) (evalScaled unitEnv baseEnv covec)
          (scaleFactorOf c w2) (evalScaled unitEnv baseEnv vec)
        have hstep3 := PosRat.mul_congr
          (PosRat.equiv_symm (scaleFactorOf_append c w1 w2))
          (PosRat.equiv_refl (PosRat.mul (evalScaled unitEnv baseEnv covec) (evalScaled unitEnv baseEnv vec)))
        exact PosRat.equiv_trans hstep1 (PosRat.equiv_trans hstep2 hstep3)
  | norm e1 ih1 =>
    simp only [inferWeights] at h
    exact ih1 w h
  | actSubspaceProj grad act ih1 ih2 =>
    simp only [inferWeights] at h
    cases h1 : inferWeights grad with
    | none => rw [h1] at h; cases h
    | some wg =>
      cases h2 : inferWeights act with
      | none => rw [h1, h2] at h; cases h
      | some wa =>
        rw [h1, h2] at h
        by_cases hdual : allWeightsZero (addWeights wg wa) = true
        · simp only [hdual, Option.some.injEq] at h
          subst h
          simp only [evalScaled]
          have hg := ih1 wg h1
          have hdiv_c := PosRat.div_self_equiv (evalScaled c baseEnv act)
          have hdiv_u := PosRat.div_self_equiv (evalScaled unitEnv baseEnv act)
          have h_lhs : PosRat.equiv
              (PosRat.mul (evalScaled c baseEnv grad)
                (PosRat.div (evalScaled c baseEnv act) (evalScaled c baseEnv act)))
              (evalScaled c baseEnv grad) :=
            PosRat.equiv_trans (PosRat.mul_congr (PosRat.equiv_refl _) hdiv_c)
              (PosRat.mul_one_equiv _)
          have h_rhs : PosRat.equiv
              (PosRat.mul (evalScaled unitEnv baseEnv grad)
                (PosRat.div (evalScaled unitEnv baseEnv act) (evalScaled unitEnv baseEnv act)))
              (evalScaled unitEnv baseEnv grad) :=
            PosRat.equiv_trans (PosRat.mul_congr (PosRat.equiv_refl _) hdiv_u)
              (PosRat.mul_one_equiv _)
          exact PosRat.equiv_trans h_lhs
            (PosRat.equiv_trans hg
              (PosRat.mul_congr (PosRat.equiv_refl _) (PosRat.equiv_symm h_rhs)))
        · have hf : allWeightsZero (addWeights wg wa) = false := Bool.eq_false_iff.mpr hdual
          dsimp only at h
          rw [hf] at h
          cases h

/-- **Theorem 1 — Dimensional Soundness:**
    If `checkGaugeInvariant expr = true`, then for ALL strictly positive per-layer
    coordinate rescalings `c : FrameId -> PosRat` and ALL strictly positive valuations
    `baseEnv`, the scaled observable equals the unscaled observable identically. -/
theorem dimensional_soundness (e : Expr) (hchk : checkGaugeInvariant e = true)
    (c : ScaleEnv) (baseEnv : String → PosRat) :
    PosRat.equiv (evalScaled c baseEnv e) (evalScaled unitEnv baseEnv e) := by
  unfold checkGaugeInvariant at hchk
  cases hinf : inferWeights e with
  | none => rw [hinf] at hchk; cases hchk
  | some w =>
    rw [hinf] at hchk
    have hz := (allWeightsZero_iff w).mp hchk
    have hcov := evalScaled_covariant e w hinf c baseEnv
    have hsf := scaleFactorOf_all_zero w hz c
    exact PosRat.equiv_trans hcov
      (PosRat.equiv_trans (PosRat.mul_congr hsf (PosRat.equiv_refl _))
        (PosRat.one_mul_equiv _))

/-- **Theorem 2 — Dimensional Completeness / Leak Counterexample:**
    If `expr` is frame-consistent with weight map `w` and has nonzero scaling weight
    `evalWeight w L != 0` in some layer frame `L`, then under the explicit positive
    rescaling `bumpEnv L` (`c(L) = 2`, all other frames `1`), the observable changes
    strictly and therefore CANNOT be a coordinate-invariant ranking metric. -/
theorem dimensional_leak_counterexample (e : Expr) (w : WeightMap) (L : FrameId)
    (hinf : inferWeights e = some w) (hne : evalWeight w L ≠ 0)
    (baseEnv : String → PosRat) :
    ¬ PosRat.equiv (evalScaled (bumpEnv L) baseEnv e) (evalScaled unitEnv baseEnv e) := by
  intro heq
  have hcov := evalScaled_covariant e w hinf (bumpEnv L) baseEnv
  have hmul : PosRat.equiv
      (PosRat.mul (scaleFactorOf (bumpEnv L) w) (evalScaled unitEnv baseEnv e))
      (evalScaled unitEnv baseEnv e) :=
    PosRat.equiv_trans (PosRat.equiv_symm hcov) heq
  have hs_one := PosRat.scale_equiv_one_of_mul_equiv hmul
  have hpow := PosRat.equiv_trans (PosRat.equiv_symm (scaleFactorOf_bumpEnv L w)) hs_one
  exact PosRat.two_powInt_ne_one (evalWeight w L) hne hpow

/-! ## Section 5: Canonical Neural Observables & Ten Zero-Axiom (`[]`) Formula Verdicts -/

/-- Layer `0` and next layer `1` identifiers for canonical formula instances. -/
def layerL : FrameId := 0
def layerNext : FrameId := 1

/-- Canonical atoms at layer `L = 0` and `L_next = 1`. -/
def atomDeltaH : Expr := mkAtom "delta_h_b" (FrameKind.branchDelta layerL)
def atomHBlockOut : Expr := mkAtom "H_block_out" (FrameKind.residual layerL)
def atomHPostRmsNorm : Expr := mkAtom "h_post_rmsnorm" (FrameKind.normedSphere layerL)
def atomGradL : Expr := mkAtom "g_l" (FrameKind.dualResidual layerL)
def atomWeightL : Expr := mkAtom "W_l" (FrameKind.weight layerL layerNext)

/-! ### Five Valid Gauge-Invariant Formulas (ACCEPTED) -/

/-- 1. `branch_res_ratio = ||delta_h_b|| / ||H_block_out||` (weight `+1 - (+1) = 0`). -/
def exprBranchResRatio : Expr :=
  Expr.div (Expr.norm atomDeltaH) (Expr.norm atomHBlockOut)

/-- 2. `downstream_sens = ||g_l P_act|| * ||H_l||` (weight `-1 + 1 = 0`). -/
def exprDownstreamSens : Expr :=
  Expr.mul (Expr.norm (Expr.actSubspaceProj atomGradL atomHBlockOut)) (Expr.norm atomHBlockOut)

/-- 3. `coupled_product = downstream_sens * branch_res_ratio` (weight `0 + 0 = 0`). -/
def exprCoupledProduct : Expr :=
  Expr.mul exprDownstreamSens exprBranchResRatio

/-- 4. `op6b_kkt_scalar = ||g_l P_act||^2 * ||delta_h_u||^2` (weight `-2 + 2 = 0`). -/
def exprOp6bKktScalar : Expr :=
  Expr.mul
    (Expr.pow (Expr.norm (Expr.actSubspaceProj atomGradL atomHBlockOut)) 2)
    (Expr.pow (Expr.norm atomDeltaH) 2)

/-- 5. `op6b_exact_kl = <g_l, delta_h_u>^2` (weight `(-1 + 1) * 2 = 0`). -/
def exprOp6bExactKl : Expr :=
  Expr.pow (Expr.inner atomGradL atomDeltaH) 2

/-! ### Five Broken Historical Formulas (REJECTED) -/

/-- 1. `post_rmsnorm_ratio = ||delta_h_b|| / ||h_post_rmsnorm||` (leaks `+1` in frame `L`). -/
def exprPostRmsnormRatio : Expr :=
  Expr.div (Expr.norm atomDeltaH) (Expr.norm atomHPostRmsNorm)

/-- 2. `raw_weight_norm = ||W_l||` (leaks `+1` in `L_next` and `-1` in `L`). -/
def exprRawWeightNorm : Expr :=
  Expr.norm atomWeightL

/-- 3. `isotropic_grad_norm = ||g_l||` (leaks `-1` in frame `L`). -/
def exprIsotropicGradNorm : Expr :=
  Expr.norm atomGradL

/-- 4. `unscaled_branch_delta = ||delta_h_b||` (leaks `+1` in frame `L`). -/
def exprUnscaledBranchDelta : Expr :=
  Expr.norm atomDeltaH

/-- 5. `mixed_frame_sum = ||H_l|| + ||h_post_rmsnorm||` (mixes weight `+1` and weight `0`). -/
def exprMixedFrameSum : Expr :=
  Expr.add (Expr.norm atomHBlockOut) (Expr.norm atomHPostRmsNorm)

/-! ### Zero-Axiom (`[]`) Concrete Verdicts -/

theorem verdict_accept_branch_res_ratio : checkGaugeInvariant exprBranchResRatio = true := rfl

theorem verdict_accept_downstream_sens : checkGaugeInvariant exprDownstreamSens = true := rfl

theorem verdict_accept_coupled_product : checkGaugeInvariant exprCoupledProduct = true := rfl

theorem verdict_accept_op6b_kkt_scalar : checkGaugeInvariant exprOp6bKktScalar = true := rfl

theorem verdict_accept_op6b_exact_kl : checkGaugeInvariant exprOp6bExactKl = true := rfl

theorem verdict_reject_post_rmsnorm_ratio : checkGaugeInvariant exprPostRmsnormRatio = false := rfl

theorem verdict_reject_raw_weight_norm : checkGaugeInvariant exprRawWeightNorm = false := rfl

theorem verdict_reject_isotropic_grad_norm : checkGaugeInvariant exprIsotropicGradNorm = false := rfl

theorem verdict_reject_unscaled_branch_delta : checkGaugeInvariant exprUnscaledBranchDelta = false := rfl

theorem verdict_reject_mixed_frame_sum : checkGaugeInvariant exprMixedFrameSum = false := rfl

/-! ### Concrete Invariance & Counterexample Corollaries -/

theorem invariant_branch_res_ratio (c : ScaleEnv) (baseEnv : String → PosRat) :
    PosRat.equiv (evalScaled c baseEnv exprBranchResRatio)
      (evalScaled unitEnv baseEnv exprBranchResRatio) :=
  dimensional_soundness exprBranchResRatio verdict_accept_branch_res_ratio c baseEnv

theorem invariant_downstream_sens (c : ScaleEnv) (baseEnv : String → PosRat) :
    PosRat.equiv (evalScaled c baseEnv exprDownstreamSens)
      (evalScaled unitEnv baseEnv exprDownstreamSens) :=
  dimensional_soundness exprDownstreamSens verdict_accept_downstream_sens c baseEnv

theorem invariant_coupled_product (c : ScaleEnv) (baseEnv : String → PosRat) :
    PosRat.equiv (evalScaled c baseEnv exprCoupledProduct)
      (evalScaled unitEnv baseEnv exprCoupledProduct) :=
  dimensional_soundness exprCoupledProduct verdict_accept_coupled_product c baseEnv

theorem invariant_op6b_kkt_scalar (c : ScaleEnv) (baseEnv : String → PosRat) :
    PosRat.equiv (evalScaled c baseEnv exprOp6bKktScalar)
      (evalScaled unitEnv baseEnv exprOp6bKktScalar) :=
  dimensional_soundness exprOp6bKktScalar verdict_accept_op6b_kkt_scalar c baseEnv

theorem invariant_op6b_exact_kl (c : ScaleEnv) (baseEnv : String → PosRat) :
    PosRat.equiv (evalScaled c baseEnv exprOp6bExactKl)
      (evalScaled unitEnv baseEnv exprOp6bExactKl) :=
  dimensional_soundness exprOp6bExactKl verdict_accept_op6b_exact_kl c baseEnv

theorem leak_post_rmsnorm_ratio (baseEnv : String → PosRat) :
    ¬ PosRat.equiv (evalScaled (bumpEnv layerL) baseEnv exprPostRmsnormRatio)
      (evalScaled unitEnv baseEnv exprPostRmsnormRatio) :=
  dimensional_leak_counterexample exprPostRmsnormRatio [(layerL, 1)] layerL
    rfl (by decide) baseEnv

theorem leak_raw_weight_norm (baseEnv : String → PosRat) :
    ¬ PosRat.equiv (evalScaled (bumpEnv layerL) baseEnv exprRawWeightNorm)
      (evalScaled unitEnv baseEnv exprRawWeightNorm) :=
  dimensional_leak_counterexample exprRawWeightNorm [(layerNext, 1), (layerL, -1)] layerL
    rfl (by decide) baseEnv

theorem leak_isotropic_grad_norm (baseEnv : String → PosRat) :
    ¬ PosRat.equiv (evalScaled (bumpEnv layerL) baseEnv exprIsotropicGradNorm)
      (evalScaled unitEnv baseEnv exprIsotropicGradNorm) :=
  dimensional_leak_counterexample exprIsotropicGradNorm [(layerL, -1)] layerL
    rfl (by decide) baseEnv

theorem leak_unscaled_branch_delta (baseEnv : String → PosRat) :
    ¬ PosRat.equiv (evalScaled (bumpEnv layerL) baseEnv exprUnscaledBranchDelta)
      (evalScaled unitEnv baseEnv exprUnscaledBranchDelta) :=
  dimensional_leak_counterexample exprUnscaledBranchDelta [(layerL, 1)] layerL
    rfl (by decide) baseEnv

/-- Explicit counterexample showing `mixed_frame_sum = ||H_l|| + ||h_post_rmsnorm||`
    strictly changes under `bumpEnv layerL` (`2 + 1 = 3 != 1 + 1 = 2`). -/
theorem leak_mixed_frame_sum :
    ¬ PosRat.equiv (evalScaled (bumpEnv layerL) (fun _ => PosRat.one) exprMixedFrameSum)
      (evalScaled unitEnv (fun _ => PosRat.one) exprMixedFrameSum) := by
  intro heq
  unfold PosRat.equiv at heq
  simp [evalScaled, exprMixedFrameSum, atomHBlockOut, atomHPostRmsNorm, mkAtom,
        frameWeights, scaleFactorOf, bumpEnv, unitEnv, layerL,
        PosRat.add, PosRat.mul, PosRat.powInt, PosRat.powNat, PosRat.one, PosRat.two] at heq

/-! ## Section 6: Constructive Sub-Branch Rank-Inversion Witness -/

/-- Rescaling environment with `c(0) = 4` and `c(1) = 1` (relative layer scale ratio 4x). -/
def skewLayerEnv : ScaleEnv :=
  fun f => if f = 0 then PosRat.four else PosRat.one

/-- Two-layer valuation where Branch 0 (`delta = 1, H = 1, norm = 1`) has true
    `branch_res_ratio = 1`, while Branch 1 (`delta = 2, H = 1, norm = 1`) has true
    `branch_res_ratio = 2` (so Branch 0 < Branch 1 in unscaled coordinates). -/
def rankWitnessEnv : String → PosRat
  | "delta_0" => PosRat.one
  | "H_0" => PosRat.one
  | "norm_0" => PosRat.one
  | "delta_1" => PosRat.two
  | "H_1" => PosRat.one
  | "norm_1" => PosRat.one
  | _ => PosRat.one

def branchRatio0 : Expr :=
  Expr.div (Expr.norm (mkAtom "delta_0" (FrameKind.branchDelta 0)))
    (Expr.norm (mkAtom "H_0" (FrameKind.residual 0)))

def branchRatio1 : Expr :=
  Expr.div (Expr.norm (mkAtom "delta_1" (FrameKind.branchDelta 1)))
    (Expr.norm (mkAtom "H_1" (FrameKind.residual 1)))

def postNormRatio0 : Expr :=
  Expr.div (Expr.norm (mkAtom "delta_0" (FrameKind.branchDelta 0)))
    (Expr.norm (mkAtom "norm_0" (FrameKind.normedSphere 0)))

def postNormRatio1 : Expr :=
  Expr.div (Expr.norm (mkAtom "delta_1" (FrameKind.branchDelta 1)))
    (Expr.norm (mkAtom "norm_1" (FrameKind.normedSphere 1)))

/-- **Constructive Sub-Branch Rank Inversion Theorem:**
    In unscaled coordinates, both `branch_res_ratio` and `post_rmsnorm_ratio` rank
    Branch 0 strictly below Branch 1 (`1 < 2`). Under the valid coordinate rescaling
    `skewLayerEnv` (`c(0) = 4, c(1) = 1`), `branch_res_ratio` preserves the exact
    ranking (`1 < 2`) whereas `post_rmsnorm_ratio` strictly inverts it (`4 > 2`)! -/
theorem gauge_leak_inverts_branch_ranking :
    PosRat.lt (evalScaled unitEnv rankWitnessEnv branchRatio0)
      (evalScaled unitEnv rankWitnessEnv branchRatio1) ∧
    PosRat.lt (evalScaled skewLayerEnv rankWitnessEnv branchRatio0)
      (evalScaled skewLayerEnv rankWitnessEnv branchRatio1) ∧
    PosRat.lt (evalScaled unitEnv rankWitnessEnv postNormRatio0)
      (evalScaled unitEnv rankWitnessEnv postNormRatio1) ∧
    PosRat.lt (evalScaled skewLayerEnv rankWitnessEnv postNormRatio1)
      (evalScaled skewLayerEnv rankWitnessEnv postNormRatio0) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
  · unfold PosRat.lt
    simp [evalScaled, branchRatio0, branchRatio1, postNormRatio0, postNormRatio1,
          mkAtom, frameWeights, scaleFactorOf, unitEnv, skewLayerEnv, rankWitnessEnv,
          PosRat.div, PosRat.mul, PosRat.inv, PosRat.powInt, PosRat.powNat,
          PosRat.one, PosRat.two, PosRat.four]

end GaugeUnitVerifier
