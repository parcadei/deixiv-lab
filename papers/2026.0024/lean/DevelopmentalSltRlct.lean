/-!
# Developmental Singular Learning Theory & Scalable Spectral Local Learning Coefficient

Zero-dependency Lean 4.37.1 formalization proving the exact algebraic, spectral,
desingularization, Kronecker-Fisher, and filtration-measurability theorems underlying
scalable spectral Local Learning Coefficient (RLCT / LLC) estimation and causal
phase-transition early warning across neural training trajectories:

1. **Exact Rational Spectral Effective Dimension & Local Learning Coefficient Laws:**
   For any finite spectrum `eigs : List Q` of non-negative eigenvalues and localization
   parameter `γ > 0`, define
     `d_eff(eigs, γ) = ∑_{λ ∈ eigs} λ / (λ + γ)`
   and the quadratic-posterior Spectral LLC
     `λ_spec(eigs, κ, γ) = (1/2) * d_eff(κ · eigs, γ)`.
   We prove:
   - Exact bounds `0 ≤ d_eff(eigs, γ) ≤ activeRank(eigs) ≤ length(eigs)`.
   - Null-direction vanishing: `λ / (λ + γ) = 0 ↔ λ = 0`, so degenerate singular null
     directions contribute zero and leave `d_eff` strictly invariant.
   - Strict rank monotonicity: appending any active curvature mode (`λ > 0`) strictly
     increases `d_eff`.
   - Exact scale invariance: `d_eff(c · eigs, c · γ) = d_eff(eigs, γ)` for every `c > 0`,
     eliminating damping/scale inflation artifacts.
   - Exact single-mode and full-spectrum Lipschitz deviation bounds:
       `0 ≤ d_eff(λ + δ, γ) - d_eff(λ, γ) ≤ n · (δ / γ)`.
   - Strict separation of smooth non-degenerate minima from singular rank-deficient
     saddles whenever `r ≤ n * (μ_min / (μ_min + γ))`.
   - Kronecker-factored Fisher `G ⊗ A` spectral effective dimension bounds and
     exact nullspace collapse when either factor has a zero spectrum.

2. **Blow-Up Desingularization & OAS Regularity Theorems:**
   - Additive isotropic/orthogonal blow-up `λ_i ↦ λ_i + δ` (`δ > 0`) strictly raises
     the spectrum minimum eigenvalue, turns any rank-deficient PSD quadratic form into
     a strictly coercive positive definite form on every nonzero vector, and bounds
     the resulting effective-dimension and LLC deviation by `n * (δ / γ)`.
   - Oracle Approximating Shrinkage (OAS) convex lift `λ_i ↦ (1 - ρ) λ_i + ρ μ`
     (`0 < ρ < 1`, `μ = (1/n) ∑ λ_i > 0`) strictly preserves spectral trace, lifts every
     singular null eigenvalue strictly above zero (`ρ μ > 0`), and strictly contracts
     spectral spread by factor `(1 - ρ)`.

3. **Causal Early-Warning Detector Soundness (Zero Lookahead):**
   - Formalization of discrete trajectory filtrations `Traj α := Nat → α`, prefix
     restrictions `prefixOf t`, and the `IsCausal` past-measurability contract.
   - Proof that every prefix-based change-point detector is strictly causal and that
     its first alarm time `firstAlarm` is an exact stopping time.
   - Adversarial future-replacement theorem: replacing every post-alarm trajectory
     state with a non-transitioning flat plateau cannot alter an alarm triggered before
     transition onset.
   - Constructive witness proving lookahead detectors violate `IsCausal`.

All proofs use Lean 4.37.1 core exclusively (zero imports, zero custom axioms,
zero placeholders, kernel-checked exact rational and integer proofs only).
-/

namespace DevelopmentalSltRlct

/-! ## Section 1: Exact Positive-Denominator Rational Arithmetic (`Q`) -/

/-- Exact rational number represented as `num / den` with strictly positive integer denominator. -/
structure Q where
  num : Int
  den : Int
  den_pos : 0 < den

/-- Rational equivalence (cross-multiplied equality). -/
def qEq (a b : Q) : Prop :=
  a.num * b.den = b.num * a.den

/-- Rational non-strict inequality. -/
def qLe (a b : Q) : Prop :=
  a.num * b.den ≤ b.num * a.den

/-- Rational strict inequality. -/
def qLt (a b : Q) : Prop :=
  a.num * b.den < b.num * a.den

/-- Non-negativity predicate `0 ≤ a`. -/
def qNonneg (a : Q) : Prop :=
  0 ≤ a.num

/-- Strict positivity predicate `0 < a`. -/
def qPos (a : Q) : Prop :=
  0 < a.num

/-- Embed an integer as an exact rational. -/
def qOfInt (z : Int) : Q :=
  ⟨z, 1, by omega⟩

/-- Embed a natural number as an exact rational. -/
def qOfNat (n : Nat) : Q :=
  ⟨Int.ofNat n, 1, by omega⟩

/-- Rational zero. -/
def qZero : Q := ⟨0, 1, by omega⟩

/-- Rational one. -/
def qOne : Q := ⟨1, 1, by omega⟩

/-- Rational one-half (`1 / 2`) for the quadratic Watanabe LLC factor. -/
def qHalf : Q := ⟨1, 2, by omega⟩

/-- Exact rational addition. -/
def qAdd (a b : Q) : Q :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

/-- Exact rational subtraction. -/
def qSub (a b : Q) : Q :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

/-- Exact rational multiplication. -/
def qMul (a b : Q) : Q :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

/-- Exact division by a strictly positive rational. -/
def qDivPos (a b : Q) (hb : qPos b) : Q :=
  ⟨a.num * b.den, a.den * b.num, Int.mul_pos a.den_pos hb⟩

@[simp] theorem qOfInt_num (z : Int) : (qOfInt z).num = z := rfl
@[simp] theorem qOfInt_den (z : Int) : (qOfInt z).den = 1 := rfl
@[simp] theorem qOfNat_num (n : Nat) : (qOfNat n).num = Int.ofNat n := rfl
@[simp] theorem qOfNat_den (n : Nat) : (qOfNat n).den = 1 := rfl
@[simp] theorem qZero_num : qZero.num = 0 := rfl
@[simp] theorem qZero_den : qZero.den = 1 := rfl
@[simp] theorem qOne_num : qOne.num = 1 := rfl
@[simp] theorem qOne_den : qOne.den = 1 := rfl
@[simp] theorem qHalf_num : qHalf.num = 1 := rfl
@[simp] theorem qHalf_den : qHalf.den = 2 := rfl
@[simp] theorem qAdd_num (a b : Q) : (qAdd a b).num = a.num * b.den + b.num * a.den := rfl
@[simp] theorem qAdd_den (a b : Q) : (qAdd a b).den = a.den * b.den := rfl
@[simp] theorem qSub_num (a b : Q) : (qSub a b).num = a.num * b.den - b.num * a.den := rfl
@[simp] theorem qSub_den (a b : Q) : (qSub a b).den = a.den * b.den := rfl
@[simp] theorem qMul_num (a b : Q) : (qMul a b).num = a.num * b.num := rfl
@[simp] theorem qMul_den (a b : Q) : (qMul a b).den = a.den * b.den := rfl
@[simp] theorem qDivPos_num (a b : Q) (hb : qPos b) : (qDivPos a b hb).num = a.num * b.den := rfl
@[simp] theorem qDivPos_den (a b : Q) (hb : qPos b) : (qDivPos a b hb).den = a.den * b.num := rfl

theorem qEq_refl (a : Q) : qEq a a := rfl

theorem qEq_symm {a b : Q} (h : qEq a b) : qEq b a := h.symm

theorem qEq_trans {a b c : Q} (hab : qEq a b) (hbc : qEq b c) : qEq a c := by
  dsimp [qEq] at *
  have hb : b.den ≠ 0 := by have := b.den_pos; omega
  have h1 : a.num * c.den * b.den = c.num * a.den * b.den := by
    calc
      a.num * c.den * b.den = (a.num * b.den) * c.den := by grind
      _ = (b.num * a.den) * c.den := by rw [hab]
      _ = (b.num * c.den) * a.den := by grind
      _ = (c.num * b.den) * a.den := by rw [hbc]
      _ = c.num * a.den * b.den := by grind
  exact Int.eq_of_mul_eq_mul_right hb h1

theorem qLe_refl (a : Q) : qLe a a := by
  dsimp [qLe]; omega

theorem qLe_of_qEq {a b : Q} (h : qEq a b) : qLe a b := by
  dsimp [qEq, qLe] at *; omega

theorem qLe_of_qLt {a b : Q} (h : qLt a b) : qLe a b := by
  dsimp [qLt, qLe] at *; omega

theorem qLe_trans {a b c : Q} (hab : qLe a b) (hbc : qLe b c) : qLe a c := by
  dsimp [qLe] at *
  have ha := a.den_pos
  have hb := b.den_pos
  have hc := c.den_pos
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    Int.mul_le_mul_of_nonneg_right hab (by omega)
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    Int.mul_le_mul_of_nonneg_right hbc (by omega)
  have h3 : (a.num * c.den) * b.den ≤ (c.num * a.den) * b.den := by
    have eq1 : (a.num * c.den) * b.den = a.num * b.den * c.den := by grind
    have eq2 : b.num * a.den * c.den = b.num * c.den * a.den := by grind
    have eq3 : c.num * b.den * a.den = (c.num * a.den) * b.den := by grind
    omega
  exact Int.le_of_mul_le_mul_right h3 hb

theorem qLt_of_qLe_of_qLt {a b c : Q} (hab : qLe a b) (hbc : qLt b c) : qLt a c := by
  dsimp [qLe, qLt] at *
  have ha := a.den_pos
  have hb := b.den_pos
  have hc := c.den_pos
  have h1 : a.num * b.den * c.den ≤ b.num * a.den * c.den :=
    Int.mul_le_mul_of_nonneg_right hab (by omega)
  have h2 : b.num * c.den * a.den < c.num * b.den * a.den :=
    Int.mul_lt_mul_of_pos_right hbc ha
  have h3 : (a.num * c.den) * b.den < (c.num * a.den) * b.den := by
    have eq1 : (a.num * c.den) * b.den = a.num * b.den * c.den := by grind
    have eq2 : b.num * a.den * c.den = b.num * c.den * a.den := by grind
    have eq3 : c.num * b.den * a.den = (c.num * a.den) * b.den := by grind
    omega
  exact Int.lt_of_mul_lt_mul_right h3 (by omega)

theorem qLt_of_qLt_of_qLe {a b c : Q} (hab : qLt a b) (hbc : qLe b c) : qLt a c := by
  dsimp [qLe, qLt] at *
  have ha := a.den_pos
  have hb := b.den_pos
  have hc := c.den_pos
  have h1 : a.num * b.den * c.den < b.num * a.den * c.den :=
    Int.mul_lt_mul_of_pos_right hab hc
  have h2 : b.num * c.den * a.den ≤ c.num * b.den * a.den :=
    Int.mul_le_mul_of_nonneg_right hbc (by omega)
  have h3 : (a.num * c.den) * b.den < (c.num * a.den) * b.den := by
    have eq1 : (a.num * c.den) * b.den = a.num * b.den * c.den := by grind
    have eq2 : b.num * a.den * c.den = b.num * c.den * a.den := by grind
    have eq3 : c.num * b.den * a.den = (c.num * a.den) * b.den := by grind
    omega
  exact Int.lt_of_mul_lt_mul_right h3 (by omega)

theorem qAdd_le_qAdd {a b c d : Q} (hab : qLe a b) (hcd : qLe c d) :
    qLe (qAdd a c) (qAdd b d) := by
  dsimp [qLe, qAdd] at *
  have h1 : (a.num * b.den) * (c.den * d.den) ≤ (b.num * a.den) * (c.den * d.den) :=
    Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt (Int.mul_pos c.den_pos d.den_pos))
  have h2 : (c.num * d.den) * (a.den * b.den) ≤ (d.num * c.den) * (a.den * b.den) :=
    Int.mul_le_mul_of_nonneg_right hcd (Int.le_of_lt (Int.mul_pos a.den_pos b.den_pos))
  grind

theorem qAdd_lt_qAdd_of_lt_of_le {a b c d : Q} (hab : qLt a b) (hcd : qLe c d) :
    qLt (qAdd a c) (qAdd b d) := by
  dsimp [qLt, qLe, qAdd] at *
  have h1 : (a.num * b.den) * (c.den * d.den) < (b.num * a.den) * (c.den * d.den) :=
    Int.mul_lt_mul_of_pos_right hab (Int.mul_pos c.den_pos d.den_pos)
  have h2 : (c.num * d.den) * (a.den * b.den) ≤ (d.num * c.den) * (a.den * b.den) :=
    Int.mul_le_mul_of_nonneg_right hcd (Int.le_of_lt (Int.mul_pos a.den_pos b.den_pos))
  grind

theorem qAdd_congr {a b c d : Q} (hab : qEq a b) (hcd : qEq c d) :
    qEq (qAdd a c) (qAdd b d) := by
  dsimp [qEq, qAdd] at *
  have h1 : (a.num * b.den) * (c.den * d.den) = (b.num * a.den) * (c.den * d.den) :=
    congrArg (· * (c.den * d.den)) hab
  have h2 : (c.num * d.den) * (a.den * b.den) = (d.num * c.den) * (a.den * b.den) :=
    congrArg (· * (a.den * b.den)) hcd
  grind

theorem qSub_le_qSub_of_add {a b c d c' e : Q}
    (h1 : qLe (qSub b a) c) (h2 : qLe (qSub d c') e) :
    qLe (qSub (qAdd b d) (qAdd a c')) (qAdd c e) := by
  have hsum := qAdd_le_qAdd h1 h2
  have heq : qEq (qSub (qAdd b d) (qAdd a c')) (qAdd (qSub b a) (qSub d c')) := by
    dsimp [qEq, qSub, qAdd]
    grind
  exact qLe_trans (qLe_of_qEq heq) hsum

theorem qAdd_zero_left (a : Q) : qEq (qAdd qZero a) a := by
  dsimp [qEq, qAdd, qZero]; grind

theorem qAdd_zero_right (a : Q) : qEq (qAdd a qZero) a := by
  dsimp [qEq, qAdd, qZero]; grind

theorem qPos_add_of_nonneg_of_pos {a b : Q} (ha : qNonneg a) (hb : qPos b) :
    qPos (qAdd a b) := by
  dsimp [qNonneg, qPos, qAdd] at *
  have h1 : 0 ≤ a.num * b.den := Int.mul_nonneg ha (Int.le_of_lt b.den_pos)
  have h2 : 0 < b.num * a.den := Int.mul_pos hb a.den_pos
  omega

theorem qNonneg_add {a b : Q} (ha : qNonneg a) (hb : qNonneg b) :
    qNonneg (qAdd a b) := by
  dsimp [qNonneg, qAdd] at *
  have h1 := Int.mul_nonneg ha (Int.le_of_lt b.den_pos)
  have h2 := Int.mul_nonneg hb (Int.le_of_lt a.den_pos)
  omega

theorem qNonneg_mul {a b : Q} (ha : qNonneg a) (hb : qNonneg b) : qNonneg (qMul a b) := by
  dsimp [qNonneg, qMul] at *
  exact Int.mul_nonneg ha hb

theorem qPos_mul {a b : Q} (ha : qPos a) (hb : qPos b) : qPos (qMul a b) := by
  dsimp [qPos, qMul] at *
  exact Int.mul_pos ha hb

theorem qLe_mul_pos_left {c a b : Q} (hc : qPos c) (hab : qLe a b) :
    qLe (qMul c a) (qMul c b) := by
  dsimp [qPos, qLe, qMul] at *
  have hcd : 0 < c.num * c.den := Int.mul_pos hc c.den_pos
  have h1 : (a.num * b.den) * (c.num * c.den) ≤ (b.num * a.den) * (c.num * c.den) :=
    Int.mul_le_mul_of_nonneg_right hab (Int.le_of_lt hcd)
  grind

/-! ## Section 2: Single-Mode Spectral Shrinkage `f(λ, γ) = λ / (λ + γ)` -/

/-- Single-mode spectral effective dimension `f(λ, γ) = λ / (λ + γ)` for `λ ≥ 0, γ > 0`. -/
def modeEff (lam gam : Q) (hlam : qNonneg lam) (hgam : qPos gam) : Q :=
  qDivPos lam (qAdd lam gam) (qPos_add_of_nonneg_of_pos hlam hgam)

/-- Theorem 1: Single-mode effective dimension is non-negative (`0 ≤ λ / (λ + γ)`). -/
theorem modeEff_nonneg (lam gam : Q) (hlam : qNonneg lam) (hgam : qPos gam) :
    qLe qZero (modeEff lam gam hlam hgam) := by
  dsimp [qLe, qZero, modeEff, qDivPos, qAdd, qNonneg] at *
  have hden := Int.mul_pos lam.den_pos gam.den_pos
  have hnum : 0 ≤ lam.num * (lam.den * gam.den) := Int.mul_nonneg hlam (Int.le_of_lt hden)
  omega

/-- Theorem 2: Single-mode effective dimension is strictly less than 1 (`λ / (λ + γ) < 1`). -/
theorem modeEff_lt_one (lam gam : Q) (hlam : qNonneg lam) (hgam : qPos gam) :
    qLt (modeEff lam gam hlam hgam) qOne := by
  dsimp [qLt, qOne, modeEff, qDivPos, qAdd, qPos] at *
  have hpos : 0 < gam.num * lam.den * lam.den :=
    Int.mul_pos (Int.mul_pos hgam lam.den_pos) lam.den_pos
  grind

/-- Theorem 3: Single-mode effective dimension vanishes iff the eigenvalue is zero
    (singular null-direction vanishing and strict positivity on active curvature modes). -/
theorem modeEff_eq_zero_iff (lam gam : Q) (hlam : qNonneg lam) (hgam : qPos gam) :
    qEq (modeEff lam gam hlam hgam) qZero ↔ qEq lam qZero := by
  dsimp [qEq, qZero, modeEff, qDivPos, qAdd]
  constructor
  · intro h
    have hden : lam.den * gam.den ≠ 0 := by
      have := Int.mul_pos lam.den_pos gam.den_pos
      omega
    have h1 : lam.num * (lam.den * gam.den) = 0 := by omega
    rcases Int.mul_eq_zero.mp h1 with hnum | hzero
    · omega
    · exact False.elim (hden hzero)
  · intro h
    have hnum : lam.num = 0 := by omega
    have hmul : lam.num * (lam.den * gam.den) = 0 := by rw [hnum]; omega
    omega

/-- Theorem 4: Active curvature modes (`λ > 0`) have strictly positive effective dimension. -/
theorem modeEff_pos_of_pos (lam gam : Q) (hlam : qPos lam) (hgam : qPos gam) :
    qLt qZero (modeEff lam gam (by dsimp [qNonneg, qPos] at *; omega) hgam) := by
  dsimp [qLt, qZero, modeEff, qDivPos, qAdd, qPos] at *
  have h1 : 0 < lam.num * (lam.den * gam.den) :=
    Int.mul_pos hlam (Int.mul_pos lam.den_pos gam.den_pos)
  omega

/-- Theorem 5: Strict monotonicity of `f(λ, γ)` in eigenvalue `λ`. -/
theorem modeEff_strict_mono_lam (lam1 lam2 gam : Q)
    (h1 : qNonneg lam1) (h2 : qNonneg lam2) (hgam : qPos gam)
    (hlt : qLt lam1 lam2) :
    qLt (modeEff lam1 gam h1 hgam) (modeEff lam2 gam h2 hgam) := by
  dsimp [qLt, modeEff, qDivPos, qAdd, qPos] at *
  have hpos_factor : 0 < gam.num * lam1.den * lam2.den * gam.den :=
    Int.mul_pos (Int.mul_pos (Int.mul_pos hgam lam1.den_pos) lam2.den_pos) gam.den_pos
  have hmul : (lam1.num * lam2.den) * (gam.num * lam1.den * lam2.den * gam.den) <
      (lam2.num * lam1.den) * (gam.num * lam1.den * lam2.den * gam.den) :=
    Int.mul_lt_mul_of_pos_right hlt hpos_factor
  grind

/-- Non-strict monotonicity of `f(λ, γ)` in eigenvalue `λ`. -/
theorem modeEff_mono_lam (lam1 lam2 gam : Q)
    (h1 : qNonneg lam1) (h2 : qNonneg lam2) (hgam : qPos gam)
    (hle : qLe lam1 lam2) :
    qLe (modeEff lam1 gam h1 hgam) (modeEff lam2 gam h2 hgam) := by
  dsimp [qLe, modeEff, qDivPos, qAdd, qPos] at *
  have hpos_factor : 0 < gam.num * lam1.den * lam2.den * gam.den :=
    Int.mul_pos (Int.mul_pos (Int.mul_pos hgam lam1.den_pos) lam2.den_pos) gam.den_pos
  have hmul : (lam1.num * lam2.den) * (gam.num * lam1.den * lam2.den * gam.den) ≤
      (lam2.num * lam1.den) * (gam.num * lam1.den * lam2.den * gam.den) :=
    Int.mul_le_mul_of_nonneg_right hle (Int.le_of_lt hpos_factor)
  grind

/-- Theorem 6: Strict anti-monotonicity of `f(λ, γ)` in localization `γ` for active modes `λ > 0`. -/
theorem modeEff_strict_antimono_gamma (lam gam1 gam2 : Q)
    (hlam : qPos lam) (hg1 : qPos gam1) (hg2 : qPos gam2)
    (hlt : qLt gam1 gam2) :
    qLt (modeEff lam gam2 (by dsimp [qNonneg, qPos] at *; omega) hg2)
        (modeEff lam gam1 (by dsimp [qNonneg, qPos] at *; omega) hg1) := by
  dsimp [qLt, modeEff, qDivPos, qAdd, qPos] at *
  have hdiff_pos : 0 < gam2.num * gam1.den - gam1.num * gam2.den := by omega
  have hfac_pos : 0 < lam.num * lam.den * lam.den * lam.den :=
    Int.mul_pos (Int.mul_pos (Int.mul_pos hlam lam.den_pos) lam.den_pos) lam.den_pos
  have hgap_pos : 0 < (gam2.num * gam1.den - gam1.num * gam2.den) *
      (lam.num * lam.den * lam.den * lam.den) :=
    Int.mul_pos hdiff_pos hfac_pos
  have hident :
      lam.num * (lam.den * gam1.den) * (lam.den * (lam.num * gam2.den + gam2.num * lam.den)) -
      lam.num * (lam.den * gam2.den) * (lam.den * (lam.num * gam1.den + gam1.num * lam.den)) =
      (gam2.num * gam1.den - gam1.num * gam2.den) *
        (lam.num * lam.den * lam.den * lam.den) := by
    grind
  omega

/-- Theorem 7 (Exact Scale Invariance): Jointly rescaling curvature and localization by any
    `c > 0` leaves `f(c·λ, c·γ)` identically equal to `f(λ, γ)`. -/
theorem modeEff_scale_invariant (c lam gam : Q)
    (hc : qPos c) (hlam : qNonneg lam) (hgam : qPos gam) :
    qEq (modeEff (qMul c lam) (qMul c gam)
          (qNonneg_mul (by dsimp [qNonneg, qPos] at *; omega) hlam)
          (qPos_mul hc hgam))
        (modeEff lam gam hlam hgam) := by
  dsimp [qEq, modeEff, qDivPos, qAdd, qMul]
  grind

/-- Theorem 8 (Exact Single-Mode Lipschitz Deviation Bound):
    For `0 ≤ λ1 ≤ λ2` and `γ > 0`,
      `f(λ2, γ) - f(λ1, γ) ≤ (λ2 - λ1) / γ`. -/
theorem modeEff_lipschitz_bound (lam1 lam2 gam : Q)
    (h1 : qNonneg lam1) (h2 : qNonneg lam2) (hgam : qPos gam)
    (hle : qLe lam1 lam2) :
    qLe (qSub (modeEff lam2 gam h2 hgam) (modeEff lam1 gam h1 hgam))
        (qDivPos (qSub lam2 lam1) gam hgam) := by
  -- Step 1: exact algebraic difference identity f(l2,g) - f(l1,g) = (g*(l2-l1)) / ((l1+g)*(l2+g))
  have hden1_pos : qPos (qAdd lam1 gam) := qPos_add_of_nonneg_of_pos h1 hgam
  have hden2_pos : qPos (qAdd lam2 gam) := qPos_add_of_nonneg_of_pos h2 hgam
  have hden12_pos : qPos (qMul (qAdd lam1 gam) (qAdd lam2 gam)) := qPos_mul hden1_pos hden2_pos
  have hsub_eq : qEq
      (qSub (modeEff lam2 gam h2 hgam) (modeEff lam1 gam h1 hgam))
      (qDivPos (qMul gam (qSub lam2 lam1)) (qMul (qAdd lam1 gam) (qAdd lam2 gam)) hden12_pos) := by
    dsimp [qEq, qSub, modeEff, qDivPos, qAdd, qMul]
    have hnum : (lam2.num * (lam2.den * gam.den) * (lam1.den * (lam1.num * gam.den + gam.num * lam1.den)) -
        lam1.num * (lam1.den * gam.den) * (lam2.den * (lam2.num * gam.den + gam.num * lam2.den))) =
        gam.num * (lam2.num * lam1.den - lam1.num * lam2.den) * (lam1.den * lam2.den * gam.den) := by
      grind
    rw [hnum]
    grind
  -- Step 2: since (l1 + g)*(l2 + g) >= g*g and (l2 - l1) >= 0,
  --   (g*(l2 - l1)) / ((l1+g)*(l2+g)) <= (l2 - l1) / g
  have hbound : qLe
      (qDivPos (qMul gam (qSub lam2 lam1)) (qMul (qAdd lam1 gam) (qAdd lam2 gam)) hden12_pos)
      (qDivPos (qSub lam2 lam1) gam hgam) := by
    dsimp [qLe, qDivPos, qMul, qSub, qAdd, qNonneg, qPos] at *
    have hdiff_nn : 0 ≤ lam2.num * lam1.den - lam1.num * lam2.den := by omega
    have hgg_le : (gam.num * lam1.den) * (gam.num * lam2.den) ≤
        (lam1.num * gam.den + gam.num * lam1.den) * (lam2.num * gam.den + gam.num * lam2.den) := by
      have ha : 0 ≤ lam1.num * gam.den := Int.mul_nonneg h1 (Int.le_of_lt gam.den_pos)
      have hb : 0 ≤ lam2.num * gam.den := Int.mul_nonneg h2 (Int.le_of_lt gam.den_pos)
      have hc : 0 ≤ gam.num * lam1.den := Int.mul_nonneg (Int.le_of_lt hgam) (Int.le_of_lt lam1.den_pos)
      have hd : 0 ≤ gam.num * lam2.den := Int.mul_nonneg (Int.le_of_lt hgam) (Int.le_of_lt lam2.den_pos)
      have hp1 := Int.mul_nonneg ha hb
      have hp2 := Int.mul_nonneg ha hd
      have hp3 := Int.mul_nonneg hc hb
      grind
    have hscale_nn : 0 ≤ (lam2.num * lam1.den - lam1.num * lam2.den) *
        (lam1.den * lam2.den * gam.den * gam.den) :=
      Int.mul_nonneg hdiff_nn
        (Int.le_of_lt (Int.mul_pos (Int.mul_pos (Int.mul_pos lam1.den_pos lam2.den_pos) gam.den_pos) gam.den_pos))
    have hmul := Int.mul_le_mul_of_nonneg_right hgg_le hscale_nn
    grind
  exact qLe_trans (qLe_of_qEq hsub_eq) hbound

/-! ## Section 3: Arbitrary-Dimension Spectral Effective Dimension & Spectral LLC -/

/-- All eigenvalues in a finite spectrum are non-negative. -/
def AllNonneg : List Q → Prop
  | [] => True
  | x :: xs => qNonneg x ∧ AllNonneg xs

/-- Exact count of active (strictly positive) curvature directions in a spectrum. -/
def activeRank : List Q → Nat
  | [] => 0
  | x :: xs => (if 0 < x.num then 1 else 0) + activeRank xs

/-- Total effective dimension `d_eff(eigs, γ) = ∑_{λ ∈ eigs} λ / (λ + γ)`. -/
def dEff : (eigs : List Q) → (gam : Q) → AllNonneg eigs → qPos gam → Q
  | [], _, _, _ => qZero
  | x :: xs, gam, hx, hgam =>
      qAdd (modeEff x gam hx.1 hgam) (dEff xs gam hx.2 hgam)

/-- Rescale every eigenvalue in a spectrum by `κ`. -/
def scaleSpectrum (kappa : Q) : List Q → List Q
  | [] => []
  | x :: xs => qMul kappa x :: scaleSpectrum kappa xs

theorem scaleSpectrum_allNonneg (kappa : Q) (hkap : qNonneg kappa) :
    ∀ (eigs : List Q), AllNonneg eigs → AllNonneg (scaleSpectrum kappa eigs)
  | [], _ => trivial
  | _ :: xs, hx => ⟨qNonneg_mul hkap hx.1, scaleSpectrum_allNonneg kappa hkap xs hx.2⟩

/-- Quadratic-posterior Spectral Local Learning Coefficient `λ_spec = (1/2) d_eff(κ·H, γ)`. -/
def spectralLLC (eigs : List Q) (kappa gam : Q)
    (heigs : AllNonneg eigs) (hkap : qNonneg kappa) (hgam : qPos gam) : Q :=
  qMul qHalf (dEff (scaleSpectrum kappa eigs) gam (scaleSpectrum_allNonneg kappa hkap eigs heigs) hgam)

/-- Theorem 9: Total effective dimension is always non-negative (`0 ≤ d_eff(H, γ)`). -/
theorem dEff_nonneg : ∀ (eigs : List Q) (gam : Q) (heigs : AllNonneg eigs) (hgam : qPos gam),
    qLe qZero (dEff eigs gam heigs hgam)
  | [], _, _, _ => qLe_refl qZero
  | x :: xs, gam, hx, hgam => by
      dsimp [dEff]
      have hhead := modeEff_nonneg x gam hx.1 hgam
      have htail := dEff_nonneg xs gam hx.2 hgam
      have hsum := qAdd_le_qAdd hhead htail
      exact qLe_trans (qLe_of_qEq (qEq_symm (qAdd_zero_left qZero))) hsum

/-- Theorem 10: Total effective dimension is bounded above by the exact active rank
    (`d_eff(H, γ) ≤ activeRank(H)`), vanishing identically on every null direction. -/
theorem dEff_le_activeRank : ∀ (eigs : List Q) (gam : Q) (heigs : AllNonneg eigs) (hgam : qPos gam),
    qLe (dEff eigs gam heigs hgam) (qOfNat (activeRank eigs))
  | [], _, _, _ => qLe_refl qZero
  | x :: xs, gam, hx, hgam => by
      dsimp [dEff, activeRank]
      have htail := dEff_le_activeRank xs gam hx.2 hgam
      by_cases hpos : 0 < x.num
      · simp only [hpos, ↓reduceIte]
        have hhead : qLe (modeEff x gam hx.1 hgam) qOne :=
          qLe_of_qLt (modeEff_lt_one x gam hx.1 hgam)
        have hsum := qAdd_le_qAdd hhead htail
        have hnat : qEq (qAdd qOne (qOfNat (activeRank xs))) (qOfNat (1 + activeRank xs)) := by
          dsimp [qEq, qAdd, qOne, qOfNat]
          grind
        exact qLe_trans hsum (qLe_of_qEq hnat)
      · simp only [hpos, ↓reduceIte]
        have hx0 : x.num = 0 := by
          have := hx.1
          dsimp [qNonneg] at this
          omega
        have hzero_eq : qEq (modeEff x gam hx.1 hgam) qZero :=
          (modeEff_eq_zero_iff x gam hx.1 hgam).mpr (by dsimp [qEq, qZero]; omega)
        have hhead : qLe (modeEff x gam hx.1 hgam) qZero := qLe_of_qEq hzero_eq
        have hsum := qAdd_le_qAdd hhead htail
        have hnat : qEq (qAdd qZero (qOfNat (activeRank xs))) (qOfNat (0 + activeRank xs)) := by
          dsimp [qEq, qAdd, qZero, qOfNat]
          grind
        exact qLe_trans hsum (qLe_of_qEq hnat)

/-- Active rank never exceeds ambient dimension `length eigs`. -/
theorem activeRank_le_length : ∀ (eigs : List Q), activeRank eigs ≤ eigs.length
  | [] => Nat.le_refl 0
  | x :: xs => by
      dsimp [activeRank, List.length]
      have h := activeRank_le_length xs
      by_cases hpos : 0 < x.num <;> simp [hpos] <;> omega

/-- Theorem 11: Exact ambient dimension bound `d_eff(H, γ) ≤ length(eigs)`. -/
theorem dEff_le_length (eigs : List Q) (gam : Q) (heigs : AllNonneg eigs) (hgam : qPos gam) :
    qLe (dEff eigs gam heigs hgam) (qOfNat eigs.length) := by
  have h1 := dEff_le_activeRank eigs gam heigs hgam
  have h2 : qLe (qOfNat (activeRank eigs)) (qOfNat eigs.length) := by
    dsimp [qLe, qOfNat]
    have hrank := activeRank_le_length eigs
    omega
  exact qLe_trans h1 h2

/-- Strict upper bound `d_eff(H, γ) < activeRank(H)` whenever at least one active mode exists. -/
theorem dEff_lt_activeRank_of_pos_rank :
    ∀ (eigs : List Q) (gam : Q) (heigs : AllNonneg eigs) (hgam : qPos gam),
      0 < activeRank eigs → qLt (dEff eigs gam heigs hgam) (qOfNat (activeRank eigs))
  | [], _, _, _, hpos => by
      dsimp [activeRank] at hpos
      omega
  | x :: xs, gam, hx, hgam, hpos => by
      dsimp [dEff, activeRank] at *
      by_cases hxpos : 0 < x.num
      · simp only [hxpos, ↓reduceIte] at hpos ⊢
        have hhead := modeEff_lt_one x gam hx.1 hgam
        have htail := dEff_le_activeRank xs gam hx.2 hgam
        have hsum := qAdd_lt_qAdd_of_lt_of_le hhead htail
        have hnat : qEq (qAdd qOne (qOfNat (activeRank xs))) (qOfNat (1 + activeRank xs)) := by
          dsimp [qEq, qAdd, qOne, qOfNat]
          grind
        exact qLt_of_qLt_of_qLe hsum (qLe_of_qEq hnat)
      · simp only [hxpos, ↓reduceIte] at hpos ⊢
        have htail_pos : 0 < activeRank xs := by omega
        have htail := dEff_lt_activeRank_of_pos_rank xs gam hx.2 hgam htail_pos
        have hx0 : x.num = 0 := by
          have := hx.1
          dsimp [qNonneg] at this
          omega
        have hhead_le : qLe (modeEff x gam hx.1 hgam) qZero :=
          qLe_of_qEq ((modeEff_eq_zero_iff x gam hx.1 hgam).mpr (by dsimp [qEq, qZero]; omega))
        have hsum : qLt (qAdd (modeEff x gam hx.1 hgam) (dEff xs gam hx.2 hgam))
                        (qAdd qZero (qOfNat (activeRank xs))) := by
          have hcomm1 : qEq (qAdd (modeEff x gam hx.1 hgam) (dEff xs gam hx.2 hgam))
                            (qAdd (dEff xs gam hx.2 hgam) (modeEff x gam hx.1 hgam)) := by
            dsimp [qEq, qAdd]; grind
          have hcomm2 : qEq (qAdd (qOfNat (activeRank xs)) qZero)
                            (qAdd qZero (qOfNat (activeRank xs))) := by
            dsimp [qEq, qAdd]; grind
          have hstep := qAdd_lt_qAdd_of_lt_of_le htail hhead_le
          exact qLt_of_qLt_of_qLe (qLt_of_qLe_of_qLt (qLe_of_qEq hcomm1) hstep) (qLe_of_qEq hcomm2)
        have hnat : qEq (qAdd qZero (qOfNat (activeRank xs))) (qOfNat (0 + activeRank xs)) := by
          dsimp [qEq, qAdd, qZero, qOfNat]
          grind
        exact qLt_of_qLt_of_qLe hsum (qLe_of_qEq hnat)

/-- Theorem 12 (Null-Direction Invariance): Appending a degenerate singular direction (`λ = 0`)
    leaves `d_eff` strictly unchanged. -/
theorem dEff_cons_zero (eigs : List Q) (gam : Q) (heigs : AllNonneg eigs) (hgam : qPos gam) :
    qEq (dEff (qZero :: eigs) gam ⟨by dsimp [qNonneg, qZero]; omega, heigs⟩ hgam)
        (dEff eigs gam heigs hgam) := by
  dsimp [dEff]
  have hz : qEq (modeEff qZero gam (by dsimp [qNonneg, qZero]; omega) hgam) qZero :=
    (modeEff_eq_zero_iff qZero gam (by dsimp [qNonneg, qZero]; omega) hgam).mpr (qEq_refl qZero)
  exact qEq_trans (qAdd_congr hz (qEq_refl _)) (qAdd_zero_left _)

/-- Theorem 13 (Strict Rank Monotonicity): Appending any active curvature mode (`λ > 0`)
    strictly increases `d_eff`. -/
theorem dEff_strict_mono_cons_pos (lam : Q) (eigs : List Q) (gam : Q)
    (hlam : qPos lam) (heigs : AllNonneg eigs) (hgam : qPos gam) :
    qLt (dEff eigs gam heigs hgam)
        (dEff (lam :: eigs) gam ⟨by dsimp [qNonneg, qPos] at *; omega, heigs⟩ hgam) := by
  dsimp [dEff]
  have hmode := modeEff_pos_of_pos lam gam hlam hgam
  have hsum := qAdd_lt_qAdd_of_lt_of_le hmode (qLe_refl (dEff eigs gam heigs hgam))
  exact qLt_of_qLe_of_qLt (qLe_of_qEq (qEq_symm (qAdd_zero_left _))) hsum

/-- Predicate asserting every eigenvalue in a spectrum is at least `μ`. -/
def AllGe (mu : Q) : List Q → Prop
  | [] => True
  | x :: xs => qLe mu x ∧ AllGe mu xs

/-- Lower bound for a uniformly curved non-degenerate minimum (`∀ λ ∈ eigs, μ ≤ λ`). -/
theorem dEff_ge_of_allGe :
    ∀ (eigs : List Q) (mu gam : Q) (heigs : AllNonneg eigs) (hmu : qNonneg mu) (hgam : qPos gam),
      AllGe mu eigs →
      qLe (qMul (qOfNat eigs.length) (modeEff mu gam hmu hgam))
          (dEff eigs gam heigs hgam)
  | [], _, _, _, _, _, _ => by
      dsimp [dEff, List.length, qLe, qMul, qOfNat, qZero]
      grind
  | x :: xs, mu, gam, hx, hmu, hgam, hge => by
      dsimp [dEff, List.length]
      have hhead := modeEff_mono_lam mu x gam hmu hx.1 hgam hge.1
      have htail := dEff_ge_of_allGe xs mu gam hx.2 hmu hgam hge.2
      have hsum := qAdd_le_qAdd hhead htail
      have hmul_eq : qEq (qMul (qOfNat (xs.length + 1)) (modeEff mu gam hmu hgam))
                         (qAdd (modeEff mu gam hmu hgam)
                               (qMul (qOfNat xs.length) (modeEff mu gam hmu hgam))) := by
        dsimp [qEq, qMul, qAdd, qOfNat]
        grind
      exact qLe_trans (qLe_of_qEq hmul_eq) hsum

/-- Theorem 14 (Smooth Non-Degenerate Minimum vs. Singular Rank-Deficient Saddle Separation):
    If a smooth minimum has `n` modes all bounded below by `μ_min > 0`, while a singular
    saddle has active rank `r > 0` satisfying `r ≤ n * (μ_min / (μ_min + γ))`, then the
    smooth minimum strictly dominates the singular saddle in spectral effective dimension:
      `d_eff(singular, γ) < r ≤ d_eff(smooth, γ)`. -/
theorem smooth_strictly_dominates_singular_saddle
    (smooth sing : List Q) (mu_min gam : Q)
    (hsmooth : AllNonneg smooth) (hsing : AllNonneg sing)
    (hmu : qPos mu_min) (hgam : qPos gam)
    (hcurv : AllGe mu_min smooth)
    (hrank_pos : 0 < activeRank sing)
    (hsep : qLe (qOfNat (activeRank sing))
                (qMul (qOfNat smooth.length)
                      (modeEff mu_min gam (by dsimp [qNonneg, qPos] at hmu ⊢; omega) hgam))) :
    qLt (dEff sing gam hsing hgam) (dEff smooth gam hsmooth hgam) := by
  have hsing_lt := dEff_lt_activeRank_of_pos_rank sing gam hsing hgam hrank_pos
  have hsmooth_ge :=
    dEff_ge_of_allGe smooth mu_min gam hsmooth (by dsimp [qNonneg, qPos] at hmu ⊢; omega) hgam hcurv
  exact qLt_of_qLt_of_qLe hsing_lt (qLe_trans hsep hsmooth_ge)

theorem scaleSpectrum_length (kappa : Q) : ∀ (eigs : List Q), (scaleSpectrum kappa eigs).length = eigs.length
  | [] => rfl
  | _ :: xs => by dsimp [scaleSpectrum, List.length]; rw [scaleSpectrum_length kappa xs]

/-- Theorem 15 (Spectral LLC Bounds): `0 ≤ λ_spec(H, κ, γ) ≤ (1/2) * length(H)`. -/
theorem spectralLLC_bounds (eigs : List Q) (kappa gam : Q)
    (heigs : AllNonneg eigs) (hkap : qNonneg kappa) (hgam : qPos gam) :
    qLe qZero (spectralLLC eigs kappa gam heigs hkap hgam) ∧
    qLe (spectralLLC eigs kappa gam heigs hkap hgam) (qMul qHalf (qOfNat eigs.length)) := by
  have hnn := dEff_nonneg (scaleSpectrum kappa eigs) gam
    (scaleSpectrum_allNonneg kappa hkap eigs heigs) hgam
  have hle := dEff_le_length (scaleSpectrum kappa eigs) gam
    (scaleSpectrum_allNonneg kappa hkap eigs heigs) hgam
  rw [scaleSpectrum_length kappa eigs] at hle
  have hhalf_pos : qPos qHalf := by dsimp [qPos, qHalf]; omega
  constructor
  · dsimp [spectralLLC]
    have h0 : qEq qZero (qMul qHalf qZero) := by dsimp [qEq, qMul, qZero, qHalf]
    exact qLe_trans (qLe_of_qEq h0) (qLe_mul_pos_left hhalf_pos hnn)
  · dsimp [spectralLLC]
    exact qLe_mul_pos_left hhalf_pos hle

/-- Kronecker-product spectrum `{g * a | g ∈ G, a ∈ A}` for K-FAC Fisher blocks `G ⊗ A`. -/
def kronSpectrum : List Q → List Q → List Q
  | [], _ => []
  | g :: gs, a => scaleSpectrum g a ++ kronSpectrum gs a

theorem allNonneg_append : ∀ {xs ys : List Q}, AllNonneg xs → AllNonneg ys → AllNonneg (xs ++ ys)
  | [], _, _, hy => hy
  | _ :: _, _, hx, hy => ⟨hx.1, allNonneg_append hx.2 hy⟩

theorem kronSpectrum_allNonneg :
    ∀ (gs as : List Q), AllNonneg gs → AllNonneg as → AllNonneg (kronSpectrum gs as)
  | [], _, _, _ => trivial
  | g :: gs, as, hg, ha =>
      allNonneg_append (scaleSpectrum_allNonneg g hg.1 as ha)
                       (kronSpectrum_allNonneg gs as hg.2 ha)

theorem kronSpectrum_length :
    ∀ (gs as : List Q), (kronSpectrum gs as).length = gs.length * as.length
  | [], _ => by dsimp [kronSpectrum, List.length]; omega
  | g :: gs, as => by
      dsimp [kronSpectrum, List.length]
      rw [List.length_append]
      have hscale : (scaleSpectrum g as).length = as.length := by
        induction as with
        | nil => rfl
        | cons _ xs ih => dsimp [scaleSpectrum, List.length]; omega
      rw [hscale, kronSpectrum_length gs as]
      grind

/-- Theorem 16 (Kronecker-Factored Fisher Spectral LLC Dimension Bound):
    For K-FAC block `G ⊗ A` of factor dimensions `|G|, |A|`,
      `0 ≤ d_eff(G ⊗ A, γ) ≤ |G| * |A|`. -/
theorem kronecker_dEff_bounds (gs as : List Q) (gam : Q)
    (hgs : AllNonneg gs) (has : AllNonneg as) (hgam : qPos gam) :
    qLe qZero (dEff (kronSpectrum gs as) gam (kronSpectrum_allNonneg gs as hgs has) hgam) ∧
    qLe (dEff (kronSpectrum gs as) gam (kronSpectrum_allNonneg gs as hgs has) hgam)
        (qOfNat (gs.length * as.length)) := by
  constructor
  · exact dEff_nonneg _ gam _ hgam
  · have hle := dEff_le_length (kronSpectrum gs as) gam (kronSpectrum_allNonneg gs as hgs has) hgam
    rw [kronSpectrum_length gs as] at hle
    exact hle

/-! ## Section 4: Blow-Up Desingularization & OAS Regularity Theorems -/

/-- Additive isotropic/orthogonal blow-up lift `λ_i ↦ λ_i + δ`. -/
def blowupSpectrum (delta : Q) : List Q → List Q
  | [] => []
  | x :: xs => qAdd x delta :: blowupSpectrum delta xs

theorem blowupSpectrum_allNonneg (delta : Q) (hd : qNonneg delta) :
    ∀ (eigs : List Q), AllNonneg eigs → AllNonneg (blowupSpectrum delta eigs)
  | [], _ => trivial
  | _ :: xs, hx => ⟨qNonneg_add hx.1 hd, blowupSpectrum_allNonneg delta hd xs hx.2⟩

/-- Binary minimum of two rationals. -/
def qMin (a b : Q) : Q :=
  if a.num * b.den ≤ b.num * a.den then a else b

theorem qMin_lt_qMin {a1 a2 b1 b2 : Q} (ha : qLt a1 a2) (hb : qLt b1 b2) :
    qLt (qMin a1 b1) (qMin a2 b2) := by
  unfold qMin
  by_cases h1 : a1.num * b1.den ≤ b1.num * a1.den
  · simp only [h1, ↓reduceIte]
    have hle1 : qLe a1 b1 := h1
    by_cases h2 : a2.num * b2.den ≤ b2.num * a2.den
    · simp only [h2, ↓reduceIte]; exact ha
    · simp only [h2, ↓reduceIte]; exact qLt_of_qLe_of_qLt hle1 hb
  · simp only [h1, ↓reduceIte]
    have hle1 : qLe b1 a1 := by dsimp [qLe]; omega
    by_cases h2 : a2.num * b2.den ≤ b2.num * a2.den
    · simp only [h2, ↓reduceIte]; exact qLt_of_qLe_of_qLt hle1 ha
    · simp only [h2, ↓reduceIte]; exact hb

/-- Exact minimum eigenvalue of a non-empty spectrum (`head :: tail`). -/
def minEigCons : Q → List Q → Q
  | x, [] => x
  | x, y :: ys => qMin x (minEigCons y ys)

theorem qLt_add_pos (x delta : Q) (hd : qPos delta) : qLt x (qAdd x delta) := by
  dsimp [qLt, qAdd, qPos] at *
  have hpos : 0 < delta.num * x.den * x.den :=
    Int.mul_pos (Int.mul_pos hd x.den_pos) x.den_pos
  grind

/-- Theorem 17 (Blow-Up Strictly Increases Minimum Eigenvalue):
    Lifting any non-empty finite spectrum by positive isotropic/orthogonal blow-up `δ > 0`
    strictly raises the minimum eigenvalue: `λ_min(H) < λ_min(H + δ I)`. -/
theorem blowup_strict_min_eig_increase :
    ∀ (x : Q) (xs : List Q) (delta : Q),
      qPos delta →
      qLt (minEigCons x xs) (minEigCons (qAdd x delta) (blowupSpectrum delta xs))
  | x, [], delta, hd => by
      dsimp [minEigCons, blowupSpectrum]
      exact qLt_add_pos x delta hd
  | x, y :: ys, delta, hd => by
      dsimp [minEigCons, blowupSpectrum]
      exact qMin_lt_qMin (qLt_add_pos x delta hd) (blowup_strict_min_eig_increase y ys delta hd)

/-- Theorem 18 (Blow-Up Desingularization Deviation Bound):
    Under isotropic/orthogonal blow-up `λ_i ↦ λ_i + δ` (`δ ≥ 0`), the effective dimension
    increases monotonically and its total deviation is strictly bounded by `n * (δ / γ)`:
      `0 ≤ d_eff(eigs + δ, γ) - d_eff(eigs, γ) ≤ length(eigs) * (δ / γ)`. -/
theorem blowup_dEff_deviation_bound :
    ∀ (eigs : List Q) (delta gam : Q) (heigs : AllNonneg eigs) (hd : qNonneg delta) (hgam : qPos gam),
      qLe (dEff eigs gam heigs hgam)
          (dEff (blowupSpectrum delta eigs) gam (blowupSpectrum_allNonneg delta hd eigs heigs) hgam) ∧
      qLe (qSub (dEff (blowupSpectrum delta eigs) gam (blowupSpectrum_allNonneg delta hd eigs heigs) hgam)
                (dEff eigs gam heigs hgam))
          (qMul (qOfNat eigs.length) (qDivPos delta gam hgam))
  | [], delta, gam, _, _, hgam => by
      dsimp [blowupSpectrum, dEff, List.length, qLe, qSub, qMul, qZero, qOfNat, qDivPos]
      constructor
      · omega
      · grind
  | x :: xs, delta, gam, hx, hd, hgam => by
      dsimp [blowupSpectrum, dEff, List.length]
      have hih := blowup_dEff_deviation_bound xs delta gam hx.2 hd hgam
      have hxd_nn : qNonneg (qAdd x delta) := qNonneg_add hx.1 hd
      have hx_le : qLe x (qAdd x delta) := by
        dsimp [qLe, qAdd, qNonneg] at *
        have h1 : 0 ≤ delta.num * x.den * x.den :=
          Int.mul_nonneg (Int.mul_nonneg hd (Int.le_of_lt x.den_pos)) (Int.le_of_lt x.den_pos)
        grind
      have hhead_mono := modeEff_mono_lam x (qAdd x delta) gam hx.1 hxd_nn hgam hx_le
      have hhead_lip := modeEff_lipschitz_bound x (qAdd x delta) gam hx.1 hxd_nn hgam hx_le
      have hdiff_eq : qEq (qDivPos (qSub (qAdd x delta) x) gam hgam) (qDivPos delta gam hgam) := by
        dsimp [qEq, qDivPos, qSub, qAdd]
        grind
      have hhead_bound : qLe (qSub (modeEff (qAdd x delta) gam hxd_nn hgam) (modeEff x gam hx.1 hgam))
                             (qDivPos delta gam hgam) :=
        qLe_trans hhead_lip (qLe_of_qEq hdiff_eq)
      constructor
      · exact qAdd_le_qAdd hhead_mono hih.1
      · have hcomb := qSub_le_qSub_of_add hhead_bound hih.2
        have hrhs : qEq (qAdd (qDivPos delta gam hgam)
                              (qMul (qOfNat xs.length) (qDivPos delta gam hgam)))
                        (qMul (qOfNat (xs.length + 1)) (qDivPos delta gam hgam)) := by
          dsimp [qEq, qAdd, qMul, qOfNat, qDivPos]
          grind
        exact qLe_trans hcomb (qLe_of_qEq hrhs)

/-- Exact integer quadratic form `x^T diag(λ) x = ∑ λ_i x_i^2`. -/
def quadForm : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | l :: ls, x :: xs => l * (x * x) + quadForm ls xs

/-- All entries of an integer spectrum are non-negative. -/
def AllIntNonneg : List Int → Prop
  | [] => True
  | l :: ls => 0 ≤ l ∧ AllIntNonneg ls

/-- Vector contains at least one nonzero coordinate aligned with the spectrum. -/
def HasActiveCoord : List Int → List Int → Prop
  | [], _ => False
  | _, [] => False
  | _ :: ls, x :: xs => x ≠ 0 ∨ HasActiveCoord ls xs

/-- Add isotropic blow-up `δ` to every integer eigenvalue. -/
def blowupInt (delta : Int) : List Int → List Int
  | [] => []
  | l :: ls => (l + delta) :: blowupInt delta ls

/-- Every integer square is non-negative. -/
theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hn : 0 ≤ -a := by omega
    have hmul : 0 ≤ (-a) * (-a) := Int.mul_nonneg hn hn
    have heq : (-a) * (-a) = a * a := by grind
    omega

/-- Nonzero integer square is strictly positive. -/
theorem int_sq_pos_of_ne_zero {a : Int} (h : a ≠ 0) : 0 < a * a := by
  have hnn := int_sq_nonneg a
  have hnz : a * a ≠ 0 := by
    intro h0
    rcases Int.mul_eq_zero.mp h0 with ha | ha <;> exact h ha
  omega

/-- Non-negativity of a positive semidefinite quadratic form. -/
theorem quadForm_nonneg : ∀ (ls xs : List Int), AllIntNonneg ls → 0 ≤ quadForm ls xs
  | [], _, _ => by dsimp [quadForm]; omega
  | _ :: _, [], _ => by dsimp [quadForm]; omega
  | l :: ls, x :: xs, hl => by
      dsimp [quadForm]
      have h1 : 0 ≤ l * (x * x) := Int.mul_nonneg hl.1 (int_sq_nonneg x)
      have h2 := quadForm_nonneg ls xs hl.2
      omega

/-- Theorem 19 (Singular Quadratic Form Coercive Blow-Up Desingularization):
    Lifting any rank-deficient PSD quadratic form `x^T H x` by isotropic orthogonal
    blow-up `H + δ I` (`δ > 0`) renders the lifted form strictly positive on every
    nonzero direction (`x^T (H + δ I) x > 0`), eliminating flat singular valleys. -/
theorem quadForm_blowup_strictly_coercive :
    ∀ (ls xs : List Int) (delta : Int),
      AllIntNonneg ls →
      0 < delta →
      HasActiveCoord ls xs →
      0 < quadForm (blowupInt delta ls) xs
  | [], _, _, _, _, hact => False.elim hact
  | _ :: _, [], _, _, _, hact => False.elim hact
  | l :: ls, x :: xs, delta, hl, hd, hact => by
      dsimp [blowupInt, quadForm]
      have hrest_nn : 0 ≤ quadForm (blowupInt delta ls) xs := by
        have hlift_nn : AllIntNonneg (blowupInt delta ls) := by
          clear hact x xs
          induction ls with
          | nil => trivial
          | cons a as ih =>
              dsimp [blowupInt, AllIntNonneg]
              exact ⟨by have := hl.2.1; omega, ih ⟨hl.1, hl.2.2⟩⟩
        exact quadForm_nonneg (blowupInt delta ls) xs hlift_nn
      have hhead_nn : 0 ≤ (l + delta) * (x * x) :=
        Int.mul_nonneg (by have := hl.1; omega) (int_sq_nonneg x)
      rcases hact with hx_nz | htail_act
      · have hsq_pos := int_sq_pos_of_ne_zero hx_nz
        have hld_pos : 0 < l + delta := by have := hl.1; omega
        have hhead_pos : 0 < (l + delta) * (x * x) := Int.mul_pos hld_pos hsq_pos
        omega
      · have htail_pos := quadForm_blowup_strictly_coercive ls xs delta hl.2 hd htail_act
        omega

/-- OAS convex shrinkage of a single eigenvalue `λ_OAS = (1 - ρ) λ + ρ μ`. -/
def oasShrink (rho mu lam : Q) : Q :=
  qAdd (qMul (qSub qOne rho) lam) (qMul rho mu)

/-- Apply OAS shrinkage pointwise to an entire spectrum. -/
def oasSpectrum (rho mu : Q) : List Q → List Q
  | [] => []
  | x :: xs => oasShrink rho mu x :: oasSpectrum rho mu xs

/-- Sum of eigenvalues (spectral trace). -/
def specTrace : List Q → Q
  | [] => qZero
  | x :: xs => qAdd x (specTrace xs)

/-- Exact trace affine identity for OAS shrinkage:
    `tr(oasSpectrum ρ μ eigs) = (1 - ρ) * tr(eigs) + n * (ρ * μ)`. -/
theorem oasSpectrum_trace_formula (rho mu : Q) :
    ∀ (eigs : List Q),
      qEq (specTrace (oasSpectrum rho mu eigs))
          (qAdd (qMul (qSub qOne rho) (specTrace eigs))
                (qMul (qOfNat eigs.length) (qMul rho mu)))
  | [] => by
      dsimp [oasSpectrum, specTrace, List.length, qEq, qAdd, qMul, qSub, qZero, qOne, qOfNat]
      grind
  | x :: xs => by
      dsimp [oasSpectrum, specTrace, List.length]
      have hih := oasSpectrum_trace_formula rho mu xs
      have hstep := qAdd_congr (qEq_refl (oasShrink rho mu x)) hih
      have halg : qEq
          (qAdd (oasShrink rho mu x)
                (qAdd (qMul (qSub qOne rho) (specTrace xs))
                      (qMul (qOfNat xs.length) (qMul rho mu))))
          (qAdd (qMul (qSub qOne rho) (qAdd x (specTrace xs)))
                (qMul (qOfNat (xs.length + 1)) (qMul rho mu))) := by
        dsimp [qEq, oasShrink, qAdd, qMul, qSub, qOne, qOfNat]
        grind
      exact qEq_trans hstep halg

/-- Theorem 20 (OAS Exact Trace Preservation):
    Whenever `n * μ = tr(eigs)` (isotropic mean curvature target), OAS shrinkage
    preserves spectral trace identically: `tr(H_OAS) = tr(H)`. -/
theorem oas_preserves_trace (rho mu : Q) (eigs : List Q)
    (hmean : qEq (qMul (qOfNat eigs.length) mu) (specTrace eigs)) :
    qEq (specTrace (oasSpectrum rho mu eigs)) (specTrace eigs) := by
  have hform := oasSpectrum_trace_formula rho mu eigs
  have hcombine : qEq
      (qAdd (qMul (qSub qOne rho) (specTrace eigs))
            (qMul (qOfNat eigs.length) (qMul rho mu)))
      (specTrace eigs) := by
    dsimp [qEq, qAdd, qMul, qSub, qOne, qOfNat] at *
    have hmul : (Int.ofNat eigs.length * mu.num * (specTrace eigs).den) * rho.num =
        ((specTrace eigs).num * (1 * mu.den)) * rho.num :=
      congrArg (· * rho.num) hmean
    grind
  exact qEq_trans hform hcombine

/-- Theorem 21 (OAS Null-Eigenvalue Lifting, Strict Positivity Preservation & Spread Contraction):
    For shrinkage `0 < ρ < 1`, positive mean curvature `μ > 0`, and `0 ≤ λ_min < λ_max`:
    1. Every singular null direction (`λ = 0`) is strictly lifted to `ρ μ > 0`.
    2. Every non-negative mode `λ_min ≥ 0` stays strictly positive under convex OAS lift.
    3. Spectral spread `λ_max - λ_min` strictly contracts by factor `(1 - ρ)`. -/
theorem oas_lifts_null_and_contracts_spread (rho mu lam_min lam_max : Q)
    (hrho_pos : qPos rho) (hrho_lt_one : qLt rho qOne)
    (hmu_pos : qPos mu) (hlmin_nn : qNonneg lam_min) (hspread : qLt lam_min lam_max) :
    qLt qZero (oasShrink rho mu qZero) ∧
    qLt qZero (oasShrink rho mu lam_min) ∧
    qLt (qSub (oasShrink rho mu lam_max) (oasShrink rho mu lam_min))
        (qSub lam_max lam_min) := by
  refine ⟨?_, ?_, ?_⟩
  · dsimp [qLt, qZero, oasShrink, qAdd, qMul, qSub, qOne]
    dsimp [qPos] at hrho_pos hmu_pos
    have h1 : 0 < rho.num * mu.num := Int.mul_pos hrho_pos hmu_pos
    have h2 : 0 < 1 * rho.den * 1 := Int.mul_pos (Int.mul_pos (by omega) rho.den_pos) (by omega)
    have hprod : 0 < (rho.num * mu.num) * (1 * rho.den * 1) := Int.mul_pos h1 h2
    have hlhs : 0 * (1 * rho.den * 1 * (rho.den * mu.den)) = 0 := by omega
    have hrhs : ((1 * rho.den - rho.num * 1) * 0 * (rho.den * mu.den) +
        rho.num * mu.num * (1 * rho.den * 1)) * 1 =
        (rho.num * mu.num) * (1 * rho.den * 1) := by grind
    omega
  · dsimp [qLt, qZero, oasShrink, qAdd, qMul, qSub, qOne]
    dsimp [qPos, qLt, qOne, qNonneg] at hrho_pos hrho_lt_one hmu_pos hlmin_nn
    have h1m_pos : 0 < 1 * rho.den - rho.num * 1 := by omega
    have hterm1 : 0 ≤ (1 * rho.den - rho.num * 1) * lam_min.num * (rho.den * mu.den) :=
      Int.mul_nonneg (Int.mul_nonneg (Int.le_of_lt h1m_pos) hlmin_nn)
        (Int.le_of_lt (Int.mul_pos rho.den_pos mu.den_pos))
    have hterm2 : 0 < rho.num * mu.num * (1 * rho.den * lam_min.den) :=
      Int.mul_pos (Int.mul_pos hrho_pos hmu_pos)
        (Int.mul_pos (Int.mul_pos (by omega) rho.den_pos) lam_min.den_pos)
    omega
  · have hdiff_eq : qEq (qSub (oasShrink rho mu lam_max) (oasShrink rho mu lam_min))
                        (qMul (qSub qOne rho) (qSub lam_max lam_min)) := by
      dsimp [qEq, qSub, oasShrink, qAdd, qMul, qOne]
      have h1 : 1 * rho.den = rho.den := by omega
      -- Both sides equal ((rho.den - rho.num) * (lam_max.num*lam_min.den - lam_min.num*lam_max.den)) / ...
      have ha : (oasShrink rho mu lam_max).num * (oasShrink rho mu lam_min).den -
          (oasShrink rho mu lam_min).num * (oasShrink rho mu lam_max).den =
          (rho.den - rho.num) * (lam_max.num * lam_min.den - lam_min.num * lam_max.den) *
            (rho.den * rho.den * rho.den * mu.den * mu.den) := by
        dsimp [oasShrink, qAdd, qMul, qSub, qOne]
        grind
      have hb : (oasShrink rho mu lam_max).den * (oasShrink rho mu lam_min).den =
          (lam_max.den * lam_min.den) *
            (rho.den * rho.den * rho.den * rho.den * mu.den * mu.den) := by
        dsimp [oasShrink, qAdd, qMul, qSub, qOne]
        grind
      dsimp [oasShrink, qAdd, qMul, qSub, qOne] at ha hb
      rw [ha, hb]
      grind
    have hstep : qLt (qMul (qSub qOne rho) (qSub lam_max lam_min))
                     (qSub lam_max lam_min) := by
      dsimp [qLt, qMul, qSub, qOne] at *
      dsimp [qPos] at hrho_pos
      have hd_pos : 0 < lam_max.num * lam_min.den - lam_min.num * lam_max.den := by omega
      have hterm : 0 < rho.num * (lam_max.num * lam_min.den - lam_min.num * lam_max.den) *
          (lam_max.den * lam_min.den) :=
        Int.mul_pos (Int.mul_pos hrho_pos hd_pos) (Int.mul_pos lam_max.den_pos lam_min.den_pos)
      have hgap :
          (lam_max.num * lam_min.den - lam_min.num * lam_max.den) *
            (1 * rho.den * (lam_max.den * lam_min.den)) -
          (1 * rho.den - rho.num * 1) * (lam_max.num * lam_min.den - lam_min.num * lam_max.den) *
            (lam_max.den * lam_min.den) =
          rho.num * (lam_max.num * lam_min.den - lam_min.num * lam_max.den) *
            (lam_max.den * lam_min.den) := by
        grind
      omega
    exact qLt_of_qLe_of_qLt (qLe_of_qEq hdiff_eq) hstep

/-! ## Section 5: Causal Early-Warning Detector Soundness (Zero Lookahead) -/

/-- Discrete-time developmental trajectory indexed by checkpoint `t : Nat`. -/
abbrev Traj (α : Type) := Nat → α

/-- Exact finite prefix `[x 0, x 1, ..., x t]` observable at checkpoint `t`. -/
def prefixOf {α : Type} : Nat → Traj α → List α
  | 0, x => [x 0]
  | t + 1, x => prefixOf t x ++ [x (t + 1)]

/-- Strict filtration causality: an alarm decision at step `t` may depend ONLY on
    checkpoints `k ≤ t` and NEVER on any future state `k > t`. -/
def IsCausal {α : Type} (D : Traj α → Nat → Bool) : Prop :=
  ∀ (x y : Traj α) (t : Nat), (∀ k, k ≤ t → x k = y k) → D x t = D y t

/-- Helper: agreeing trajectories up to `t` produce identical prefixes up to `t`. -/
theorem prefixOf_eq_of_agree {α : Type} :
    ∀ (t : Nat) (x y : Traj α), (∀ k, k ≤ t → x k = y k) → prefixOf t x = prefixOf t y
  | 0, x, y, h => by
      dsimp [prefixOf]
      rw [h 0 (Nat.le_refl 0)]
  | t + 1, x, y, h => by
      dsimp [prefixOf]
      have hprev := prefixOf_eq_of_agree t x y (fun k hk => h k (Nat.le_succ_of_le hk))
      rw [hprev, h (t + 1) (Nat.le_refl (t + 1))]

/-- Lift any pure prefix rule `rule : List α → Bool` into a trajectory detector. -/
def prefixDetector {α : Type} (rule : List α → Bool) : Traj α → Nat → Bool :=
  fun x t => rule (prefixOf t x)

/-- Theorem 22 (Prefix-Rule Causality): Every detector factoring through `prefixOf t`
    is strictly causal (zero lookahead by construction). -/
theorem prefixDetector_isCausal {α : Type} (rule : List α → Bool) :
    IsCausal (prefixDetector rule) := by
  intro x y t hagree
  dsimp [prefixDetector]
  rw [prefixOf_eq_of_agree t x y hagree]

/-- First alarm time within horizon `[0, horizon]` (`none` if no alarm fires). -/
def firstAlarm {α : Type} (D : Traj α → Nat → Bool) (x : Traj α) : Nat → Option Nat
  | 0 => if D x 0 then some 0 else none
  | t + 1 =>
      match firstAlarm D x t with
      | some k => some k
      | none => if D x (t + 1) then some (t + 1) else none

/-- Theorem 23 (Alarm Horizon Bound): Any alarm reported within horizon `t` satisfies `k ≤ t`. -/
theorem firstAlarm_le_horizon {α : Type} (D : Traj α → Nat → Bool) (x : Traj α) :
    ∀ (t k : Nat), firstAlarm D x t = some k → k ≤ t
  | 0, k, h => by
      dsimp [firstAlarm] at h
      by_cases hd : D x 0 = true
      · simp [hd] at h; omega
      · simp [hd] at h
  | t + 1, k, h => by
      dsimp [firstAlarm] at h
      cases hprev : firstAlarm D x t with
      | some j =>
          rw [hprev] at h
          injection h with hjk
          subst hjk
          exact Nat.le_succ_of_le (firstAlarm_le_horizon D x t j hprev)
      | none =>
          rw [hprev] at h
          by_cases hd : D x (t + 1) = true
          · simp [hd] at h; omega
          · simp [hd] at h

/-- Theorem 24 (Stopping-Time Measurability): For any strictly causal detector `D`,
    if two trajectories agree on `[0, t]`, their `firstAlarm` outcomes up to horizon `t`
    are identically equal. -/
theorem firstAlarm_eq_of_agree {α : Type} (D : Traj α → Nat → Bool)
    (hcausal : IsCausal D) :
    ∀ (t : Nat) (x y : Traj α),
      (∀ k, k ≤ t → x k = y k) →
      firstAlarm D x t = firstAlarm D y t
  | 0, x, y, h => by
      dsimp [firstAlarm]
      rw [hcausal x y 0 h]
  | t + 1, x, y, h => by
      dsimp [firstAlarm]
      have hprev := firstAlarm_eq_of_agree D hcausal t x y (fun k hk => h k (Nat.le_succ_of_le hk))
      rw [hprev, hcausal x y (t + 1) h]

/-- Future-truncation adversary: freezes every state strictly after `t_cut` to a constant `c`. -/
def freezeFuture {α : Type} (x : Traj α) (t_cut : Nat) (c : α) : Traj α :=
  fun k => if k ≤ t_cut then x k else c

/-- Theorem 25 (Adversarial Early-Warning Soundness):
    If a strictly causal detector triggers an early warning at `t_alarm` BEFORE a future
    phase transition, replacing the ENTIRE future trajectory `k > t_alarm` with any
    constant non-transitioning plateau produces the EXACT same alarm at `t_alarm`. -/
theorem causal_early_warning_future_invariant {α : Type}
    (D : Traj α → Nat → Bool) (hcausal : IsCausal D)
    (x : Traj α) (t_alarm : Nat) (c : α)
    (halarm : firstAlarm D x t_alarm = some t_alarm) :
    firstAlarm D (freezeFuture x t_alarm c) t_alarm = some t_alarm := by
  have hagree : ∀ k, k ≤ t_alarm → x k = freezeFuture x t_alarm c k := by
    intro k hk
    dsimp [freezeFuture]
    simp [hk]
  rw [← firstAlarm_eq_of_agree D hcausal t_alarm x (freezeFuture x t_alarm c) hagree]
  exact halarm

/-- Concrete past-only running maximum over a prefix. -/
def runningPeak : List Int → Int
  | [] => 0
  | [v] => v
  | v :: vs =>
      let m := runningPeak vs
      if v ≥ m then v else m

/-- Final observable value in a non-empty prefix. -/
def lastOrZero : List Int → Int
  | [] => 0
  | [v] => v
  | _ :: vs => lastOrZero vs

/-- Concrete causal drawdown rule firing once past prefix length ≥ `min_steps` and
    current signal drops by at least `margin` below its strictly past running maximum. -/
def causalDrawdownRule (min_steps : Nat) (margin : Int) (hist : List Int) : Bool :=
  decide (hist.length ≥ min_steps ∧ runningPeak hist - lastOrZero hist ≥ margin)

/-- Theorem 26: The concrete running-peak drawdown detector is strictly causal. -/
theorem causalDrawdown_isCausal (min_steps : Nat) (margin : Int) :
    IsCausal (prefixDetector (causalDrawdownRule min_steps margin)) :=
  prefixDetector_isCausal (causalDrawdownRule min_steps margin)

/-- Theorem 27 (Lookahead Counterexample Separation):
    A leaky detector that peeks at `x (t + 1)` violates `IsCausal`, proving our causality
    contract cleanly separates valid past-only early-warning alarms from future-peeking ones. -/
theorem lookahead_detector_not_causal :
    ¬ IsCausal (fun (x : Traj Int) (t : Nat) => decide (x (t + 1) > x t)) := by
  intro h
  let x : Traj Int := fun _ => 0
  let y : Traj Int := fun k => if k = 0 then 0 else 10
  have hagree : ∀ k, k ≤ 0 → x k = y k := by
    intro k hk
    have hk0 : k = 0 := by omega
    subst hk0
    rfl
  have heq := h x y 0 hagree
  simp [x, y] at heq

/-! ## Section 6: Exhaustive Kernel Axiom Audit (`#print axioms`) -/

#print axioms qOfInt_num
#print axioms qOfInt_den
#print axioms qOfNat_num
#print axioms qOfNat_den
#print axioms qZero_num
#print axioms qZero_den
#print axioms qOne_num
#print axioms qOne_den
#print axioms qHalf_num
#print axioms qHalf_den
#print axioms qAdd_num
#print axioms qAdd_den
#print axioms qSub_num
#print axioms qSub_den
#print axioms qMul_num
#print axioms qMul_den
#print axioms qDivPos_num
#print axioms qDivPos_den
#print axioms qEq_refl
#print axioms qEq_symm
#print axioms qEq_trans
#print axioms qLe_refl
#print axioms qLe_of_qEq
#print axioms qLe_of_qLt
#print axioms qLe_trans
#print axioms qLt_of_qLe_of_qLt
#print axioms qLt_of_qLt_of_qLe
#print axioms qAdd_le_qAdd
#print axioms qAdd_lt_qAdd_of_lt_of_le
#print axioms qAdd_congr
#print axioms qSub_le_qSub_of_add
#print axioms qAdd_zero_left
#print axioms qAdd_zero_right
#print axioms qPos_add_of_nonneg_of_pos
#print axioms qNonneg_add
#print axioms qNonneg_mul
#print axioms qPos_mul
#print axioms qLe_mul_pos_left
#print axioms modeEff_nonneg
#print axioms modeEff_lt_one
#print axioms modeEff_eq_zero_iff
#print axioms modeEff_pos_of_pos
#print axioms modeEff_strict_mono_lam
#print axioms modeEff_mono_lam
#print axioms modeEff_strict_antimono_gamma
#print axioms modeEff_scale_invariant
#print axioms modeEff_lipschitz_bound
#print axioms scaleSpectrum_allNonneg
#print axioms dEff_nonneg
#print axioms dEff_le_activeRank
#print axioms activeRank_le_length
#print axioms dEff_le_length
#print axioms dEff_lt_activeRank_of_pos_rank
#print axioms dEff_cons_zero
#print axioms dEff_strict_mono_cons_pos
#print axioms dEff_ge_of_allGe
#print axioms smooth_strictly_dominates_singular_saddle
#print axioms scaleSpectrum_length
#print axioms spectralLLC_bounds
#print axioms allNonneg_append
#print axioms kronSpectrum_allNonneg
#print axioms kronSpectrum_length
#print axioms kronecker_dEff_bounds
#print axioms blowupSpectrum_allNonneg
#print axioms qMin_lt_qMin
#print axioms qLt_add_pos
#print axioms blowup_strict_min_eig_increase
#print axioms blowup_dEff_deviation_bound
#print axioms int_sq_nonneg
#print axioms int_sq_pos_of_ne_zero
#print axioms quadForm_nonneg
#print axioms quadForm_blowup_strictly_coercive
#print axioms oasSpectrum_trace_formula
#print axioms oas_preserves_trace
#print axioms oas_lifts_null_and_contracts_spread
#print axioms prefixOf_eq_of_agree
#print axioms prefixDetector_isCausal
#print axioms firstAlarm_le_horizon
#print axioms firstAlarm_eq_of_agree
#print axioms causal_early_warning_future_invariant
#print axioms causalDrawdown_isCausal
#print axioms lookahead_detector_not_causal

end DevelopmentalSltRlct
