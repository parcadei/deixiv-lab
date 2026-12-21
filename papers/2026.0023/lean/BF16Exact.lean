import Std

/-!
# Exact IEEE-754 BFloat16 Bit Semantics and Dyadic Arithmetic

Zero-`Float` formalization of IEEE-754 bfloat16 (`1` sign bit, `8` exponent bits,
`7` significand bits) mapping every finite 16-bit pattern losslessly into exact
dyadic integers `z * 2^(-133)` and exact rationals `Rat`.
-/

namespace BF16Exact

/-- Exact 16-bit IEEE-754 bfloat16 representation split into sign, exponent, and mantissa. -/
structure BF16 where
  sign : Bool
  exp  : Fin 256
  mant : Fin 128
  deriving DecidableEq, Repr

/-- Exact universal BF16 quantum denominator: every finite BF16 value is an integer
multiple of `2^(-133)` (the smallest positive subnormal BF16 value). -/
def bf16QuantumDen : Nat := 2 ^ 133

/-- Decode a raw 16-bit unsigned integer (`0 ≤ u < 65536`) into its exact `BF16` fields. -/
def BF16.ofRaw16 (u : Nat) : BF16 where
  sign := (u / 32768) % 2 == 1
  exp  := ⟨(u / 128) % 256, Nat.mod_lt _ (by decide)⟩
  mant := ⟨u % 128, Nat.mod_lt _ (by decide)⟩

/-- Encode a `BF16` value back into its raw 16-bit unsigned integer bit pattern. -/
def BF16.toRaw16 (x : BF16) : Nat :=
  (if x.sign then 32768 else 0) + x.exp.val * 128 + x.mant.val

/-- IEEE-754 BF16 classification predicates. -/
def BF16.isFinite (x : BF16) : Bool := x.exp.val < 255
def BF16.isZero (x : BF16) : Bool := x.exp.val == 0 && x.mant.val == 0
def BF16.isSubnormal (x : BF16) : Bool := x.exp.val == 0 && x.mant.val != 0
def BF16.isNormal (x : BF16) : Bool := 0 < x.exp.val && x.exp.val < 255
def BF16.isInf (x : BF16) : Bool := x.exp.val == 255 && x.mant.val == 0
def BF16.isNaN (x : BF16) : Bool := x.exp.val == 255 && x.mant.val != 0

/-- Exact bit-level negation (flips bit 15). -/
def BF16.neg (x : BF16) : BF16 :=
  { x with sign := !x.sign }

/-- Exact bit-level absolute value (clears bit 15). -/
def BF16.abs (x : BF16) : BF16 :=
  { x with sign := false }

/-- Exact nonnegative integer magnitude in units of `2^(-133)` (returns `0` for non-finite). -/
def BF16.absScaledInt (x : BF16) : Nat :=
  if x.exp.val == 0 then
    x.mant.val
  else if x.exp.val < 255 then
    (128 + x.mant.val) * (2 ^ (x.exp.val - 1))
  else
    0

/-- Exact signed integer value in units of `2^(-133)` for finite BF16 values. -/
def BF16.scaledInt (x : BF16) : Int :=
  if x.sign then -(x.absScaledInt : Int) else (x.absScaledInt : Int)

/-- Fail-closed exact decoder: returns `none` iff `x` is `±Inf` or `NaN` (`exp = 255`). -/
def BF16.toOptionScaledInt (x : BF16) : Option Int :=
  if x.isFinite then some x.scaledInt else none

/-- Exact rational value of a finite `BF16` number (zero floating-point approximation). -/
def BF16.toRat (x : BF16) : Rat :=
  (x.scaledInt : Rat) / (bf16QuantumDen : Rat)

/-- Local-exponent-shifted exact magnitude for tensors whose nonzero exponents are `≥ eBase`. -/
def BF16.localAbsInt (eBase : Nat) (x : BF16) : Nat :=
  if x.exp.val == 0 then
    0
  else if x.exp.val < 255 then
    (128 + x.mant.val) * (2 ^ (x.exp.val - eBase))
  else
    0

/-- Local-exponent-shifted exact signed integer value for tensors with exponent floor `eBase`. -/
def BF16.localSignedInt (eBase : Nat) (x : BF16) : Int :=
  if x.sign then -(x.localAbsInt eBase : Int) else (x.localAbsInt eBase : Int)

/-- Raw 16-bit local magnitude decoder operating directly on `u : Nat` (`< 65536`). -/
def rawLocalAbs (eBase u : Nat) : Nat :=
  let e := (u / 128) % 256
  let m := u % 128
  if e == 0 then 0 else if e < 255 then (128 + m) * (2 ^ (e - eBase)) else 0

/-- Raw 16-bit finiteness predicate (`exp < 255`). -/
def rawIsFinite (u : Nat) : Bool :=
  (u / 128) % 256 < 255

/-- Raw 16-bit exponent-floor compatibility predicate: either exact BF16 zero (`±0.0`)
or finite normal with `eBase ≤ exp < 255`. -/
def rawFitsFloor (eBase u : Nat) : Bool :=
  let e := (u / 128) % 256
  let m := u % 128
  (e == 0 && m == 0) || (eBase ≤ e && e < 255)

-- ============================================================================
-- Section 1: Exact 16-bit Bijection & Classification Theorems
-- ============================================================================

theorem toRaw16_lt (x : BF16) : x.toRaw16 < 65536 := by
  rcases x with ⟨s, ⟨e, he⟩, ⟨m, hm⟩⟩
  unfold BF16.toRaw16
  cases s <;> dsimp <;> omega

theorem ofRaw16_toRaw16 (x : BF16) : BF16.ofRaw16 x.toRaw16 = x := by
  rcases x with ⟨s, ⟨e, he⟩, ⟨m, hm⟩⟩
  unfold BF16.ofRaw16 BF16.toRaw16
  cases s
  · dsimp
    congr 1
    · simp only [beq_eq_false_iff_ne]; omega
    · apply Fin.ext; dsimp; omega
    · apply Fin.ext; dsimp; omega
  · dsimp
    congr 1
    · simp only [beq_iff_eq]; omega
    · apply Fin.ext; dsimp; omega
    · apply Fin.ext; dsimp; omega

theorem toRaw16_ofRaw16 (u : Nat) (hu : u < 65536) : (BF16.ofRaw16 u).toRaw16 = u := by
  unfold BF16.ofRaw16 BF16.toRaw16
  dsimp
  by_cases h : (u / 32768) % 2 = 1
  · simp only [h, beq_self_eq_true, ↓reduceIte]; omega
  · simp only [beq_iff_eq, h, ↓reduceIte]; omega

theorem isFinite_iff_not_inf_nan (x : BF16) :
    x.isFinite = true ↔ x.isInf = false ∧ x.isNaN = false := by
  rcases x with ⟨s, ⟨e, he⟩, ⟨m, hm⟩⟩
  unfold BF16.isFinite BF16.isInf BF16.isNaN
  simp only [Bool.and_eq_false_iff, decide_eq_true_eq, beq_eq_false_iff_ne, bne_eq_false_iff_eq]
  omega

theorem toOptionScaledInt_isSome_iff (x : BF16) :
    x.toOptionScaledInt.isSome = true ↔ x.isFinite = true := by
  unfold BF16.toOptionScaledInt
  cases x.isFinite <;> simp

theorem rawIsFinite_iff (u : Nat) :
    rawIsFinite u = true ↔ (BF16.ofRaw16 u).isFinite = true := by
  unfold rawIsFinite BF16.isFinite BF16.ofRaw16
  rfl

-- ============================================================================
-- Section 2: Exact Zero, Sign, Magnitude & Bit-Mask Equivalence
-- ============================================================================

theorem absScaledInt_zero_iff (x : BF16) (hf : x.isFinite = true) :
    x.absScaledInt = 0 ↔ x.isZero = true := by
  rcases x with ⟨s, ⟨e, he⟩, ⟨m, hm⟩⟩
  unfold BF16.isFinite at hf
  unfold BF16.absScaledInt BF16.isZero
  simp only [decide_eq_true_eq] at hf
  by_cases he0 : e = 0
  · subst he0; simp
  · have hpos : 0 < 2 ^ (e - 1) := Nat.pow_pos (by decide)
    have hmul : 0 < (128 + m) * 2 ^ (e - 1) := Nat.mul_pos (by omega) hpos
    simp [he0, hf]
    omega

theorem scaledInt_zero_iff (x : BF16) (hf : x.isFinite = true) :
    x.scaledInt = 0 ↔ x.isZero = true := by
  unfold BF16.scaledInt
  rw [← absScaledInt_zero_iff x hf]
  cases x.sign <;> simp

theorem raw_zero_mask_iff (u : Nat) (_hu : u < 65536) :
    u % 32768 = 0 ↔ (BF16.ofRaw16 u).isZero = true ∧ (BF16.ofRaw16 u).isFinite = true := by
  unfold BF16.ofRaw16 BF16.isZero BF16.isFinite
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
  omega

theorem scaledInt_neg_exact (x : BF16) :
    x.neg.scaledInt = -x.scaledInt := by
  rcases x with ⟨s, e, m⟩
  unfold BF16.neg BF16.scaledInt BF16.absScaledInt
  cases s <;> simp

theorem natAbs_scaledInt_eq_absScaledInt (x : BF16) :
    x.scaledInt.natAbs = x.absScaledInt := by
  unfold BF16.scaledInt
  cases x.sign <;> simp

theorem abs_scaledInt_eq (x : BF16) :
    x.abs.scaledInt = (x.absScaledInt : Int) := by
  rcases x with ⟨s, e, m⟩
  unfold BF16.abs BF16.scaledInt BF16.absScaledInt
  simp

theorem toRat_zero_of_isZero (x : BF16) (hz : x.isZero = true) : x.toRat = 0 := by
  have hf : x.isFinite = true := by
    rcases x with ⟨s, ⟨e, he⟩, ⟨m, hm⟩⟩
    unfold BF16.isZero at hz
    unfold BF16.isFinite
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hz ⊢
    omega
  have hs : x.scaledInt = 0 := (scaledInt_zero_iff x hf).mpr hz
  unfold BF16.toRat
  rw [hs]
  change (0 : Rat) / (bf16QuantumDen : Rat) = 0
  rw [Rat.div_def]
  exact Rat.zero_mul _

-- ============================================================================
-- Section 3: Exact Local Exponent-Floor Scaling (Zero Loss of Precision)
-- ============================================================================

theorem localAbsInt_scale_exact (eBase : Nat) (heBase : 1 ≤ eBase) (x : BF16)
    (hfit : x.isZero = true ∨ (x.isFinite = true ∧ eBase ≤ x.exp.val)) :
    x.absScaledInt = x.localAbsInt eBase * (2 ^ (eBase - 1)) := by
  rcases x with ⟨s, ⟨e, he⟩, ⟨m, hm⟩⟩
  unfold BF16.absScaledInt BF16.localAbsInt
  dsimp at hfit ⊢
  rcases hfit with hz | ⟨hf, hge⟩
  · unfold BF16.isZero at hz
    simp only [Bool.and_eq_true, beq_iff_eq] at hz
    rcases hz with ⟨he0, hm0⟩
    simp [he0, hm0]
  · unfold BF16.isFinite at hf
    simp only [decide_eq_true_eq] at hf
    have hne : e ≠ 0 := by omega
    simp only [beq_iff_eq, hne, ↓reduceIte, hf]
    rw [Nat.mul_assoc, ← Nat.pow_add]
    have hexp : (e - eBase) + (eBase - 1) = e - 1 := by omega
    rw [hexp]

theorem localSignedInt_scale_exact (eBase : Nat) (heBase : 1 ≤ eBase) (x : BF16)
    (hfit : x.isZero = true ∨ (x.isFinite = true ∧ eBase ≤ x.exp.val)) :
    x.scaledInt = x.localSignedInt eBase * ((2 ^ (eBase - 1) : Nat) : Int) := by
  have habs := localAbsInt_scale_exact eBase heBase x hfit
  unfold BF16.scaledInt BF16.localSignedInt
  cases x.sign
  · simp [habs]
  · simp [habs, Int.neg_mul]

theorem rawLocalAbs_eq_ofRaw16 (eBase u : Nat) :
    rawLocalAbs eBase u = (BF16.ofRaw16 u).localAbsInt eBase := by
  unfold rawLocalAbs BF16.localAbsInt BF16.ofRaw16
  rfl

theorem rawFitsFloor_implies (eBase u : Nat) (h : rawFitsFloor eBase u = true) :
    (BF16.ofRaw16 u).isZero = true ∨
      ((BF16.ofRaw16 u).isFinite = true ∧ eBase ≤ (BF16.ofRaw16 u).exp.val) := by
  unfold rawFitsFloor at h
  unfold BF16.ofRaw16 BF16.isZero BF16.isFinite
  simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h ⊢
  exact h.imp id And.symm

theorem toRat_local_scale_exact (eBase : Nat) (heBase : 1 ≤ eBase) (x : BF16)
    (hfit : x.isZero = true ∨ (x.isFinite = true ∧ eBase ≤ x.exp.val)) :
    x.toRat = ((x.localSignedInt eBase : Rat) * ((2 ^ (eBase - 1) : Nat) : Rat)) /
      (bf16QuantumDen : Rat) := by
  have hs := localSignedInt_scale_exact eBase heBase x hfit
  unfold BF16.toRat
  rw [hs]
  rw [Rat.intCast_mul]
  rfl

-- ============================================================================
-- Section 4: IEEE-754 Order Preservation, Exact 1-ULP Spacing, Sterbenz & Rounding
-- ============================================================================

private theorem pow2_le_of_le {a b : Nat} (h : a ≤ b) : 2 ^ a ≤ 2 ^ b :=
  Nat.pow_le_pow_right (by decide) h

theorem bf16_abs_monotone (u v : Nat) (hu : u ≤ 0x7F7F) (hv : v ≤ 0x7F7F) (huv : u ≤ v) :
    (BF16.ofRaw16 u).absScaledInt ≤ (BF16.ofRaw16 v).absScaledInt := by
  unfold BF16.ofRaw16 BF16.absScaledInt
  dsimp
  have heu : (u / 128) % 256 < 255 := by omega
  have hev : (v / 128) % 256 < 255 := by omega
  have hle_e : (u / 128) % 256 ≤ (v / 128) % 256 := by omega
  by_cases heu0 : (u / 128) % 256 = 0
  · by_cases hev0 : (v / 128) % 256 = 0
    · simp only [heu0, hev0, beq_self_eq_true, ↓reduceIte]
      omega
    · simp only [heu0, hev0, beq_self_eq_true, beq_iff_eq, ↓reduceIte, hev]
      have h1 : 1 ≤ 2 ^ ((v / 128) % 256 - 1) := Nat.pow_pos (by decide)
      have h2 : u % 128 < 128 := Nat.mod_lt _ (by decide)
      calc u % 128 ≤ 128 + v % 128 := by omega
        _ = (128 + v % 128) * 1 := (Nat.mul_one _).symm
        _ ≤ (128 + v % 128) * 2 ^ ((v / 128) % 256 - 1) := Nat.mul_le_mul_left _ h1
  · have hev0 : (v / 128) % 256 ≠ 0 := by omega
    simp only [heu0, hev0, beq_iff_eq, ↓reduceIte, heu, hev]
    by_cases heq : (u / 128) % 256 = (v / 128) % 256
    · rw [heq]
      have hmu_le : u % 128 ≤ v % 128 := by omega
      exact Nat.mul_le_mul_right _ (by omega)
    · have hstep : 2 ^ ((u / 128) % 256 - 1) * 2 = 2 ^ ((u / 128) % 256) := by
        rw [← Nat.pow_succ]
        congr 1; omega
      have hpow : 2 ^ ((u / 128) % 256) ≤ 2 ^ ((v / 128) % 256 - 1) :=
        pow2_le_of_le (by omega)
      have hmu_lt : u % 128 < 128 := Nat.mod_lt _ (by decide)
      calc (128 + u % 128) * 2 ^ ((u / 128) % 256 - 1)
          ≤ 256 * 2 ^ ((u / 128) % 256 - 1) := Nat.mul_le_mul_right _ (by omega)
        _ = 128 * (2 ^ ((u / 128) % 256 - 1) * 2) := by
            rw [Nat.mul_comm (2 ^ _) 2, ← Nat.mul_assoc]
        _ = 128 * 2 ^ ((u / 128) % 256) := by rw [hstep]
        _ ≤ 128 * 2 ^ ((v / 128) % 256 - 1) := Nat.mul_le_mul_left _ hpow
        _ ≤ (128 + v % 128) * 2 ^ ((v / 128) % 256 - 1) := Nat.mul_le_mul_right _ (by omega)

/-- Exact 1-ULP spacing between adjacent normal BF16 mantissas in the same exponent binade. -/
theorem bf16_ulp_normal_exact (e : Fin 256) (he1 : 1 ≤ e.val) (he2 : e.val < 255)
    (m : Fin 128) (hm : m.val + 1 < 128) :
    let x : BF16 := ⟨false, e, m⟩
    let y : BF16 := ⟨false, e, ⟨m.val + 1, hm⟩⟩
    y.absScaledInt - x.absScaledInt = 2 ^ (e.val - 1) := by
  intro x y
  dsimp [x, y, BF16.absScaledInt]
  have hne : e.val ≠ 0 := by omega
  simp only [beq_iff_eq, hne, ↓reduceIte, he2]
  have hadd : (128 + (m.val + 1)) * 2 ^ (e.val - 1) =
      (128 + m.val) * 2 ^ (e.val - 1) + 2 ^ (e.val - 1) := by
    have : 128 + (m.val + 1) = (128 + m.val) + 1 := by omega
    rw [this, Nat.add_mul, Nat.one_mul]
  rw [hadd, Nat.add_sub_cancel_left]

/-- Helper: every multiple `k * 2^(e - 1)` with `0 ≤ k < 256` and `1 ≤ e < 255` is
exactly representable as a finite non-negative BF16 value. -/
private theorem exists_bf16_of_scaled_mul :
    ∀ (e : Nat), 1 ≤ e → e < 255 → ∀ (k : Nat), k < 256 →
      ∃ z : BF16, z.sign = false ∧ z.isFinite = true ∧
        z.absScaledInt = k * (2 ^ (e - 1)) := by
  intro e
  induction e with
  | zero => intro h; omega
  | succ e' ih =>
    intro _ hlt k hk
    by_cases hk128 : 128 ≤ k
    · refine ⟨⟨false, ⟨e' + 1, by omega⟩, ⟨k - 128, by omega⟩⟩, rfl, ?_, ?_⟩
      · unfold BF16.isFinite; dsimp; simp [hlt]
      · unfold BF16.absScaledInt; dsimp
        simp only [↓reduceIte, hlt]
        have : 128 + (k - 128) = k := by omega
        rw [this]
    · by_cases he' : e' = 0
      · subst he'
        refine ⟨⟨false, ⟨0, by decide⟩, ⟨k, by omega⟩⟩, rfl, ?_, ?_⟩
        · unfold BF16.isFinite; simp
        · unfold BF16.absScaledInt; simp
      · have h2k : 2 * k < 256 := by omega
        rcases ih (by omega) (by omega) (2 * k) h2k with ⟨z, hzs, hzf, hzv⟩
        refine ⟨z, hzs, hzf, ?_⟩
        rw [hzv]
        have hstep : 2 ^ e' = 2 * 2 ^ (e' - 1) := by
          have h1 : e' = (e' - 1) + 1 := by omega
          calc 2 ^ e' = 2 ^ ((e' - 1) + 1) := by rw [← h1]
            _ = 2 ^ (e' - 1) * 2 := Nat.pow_succ _ _
            _ = 2 * 2 ^ (e' - 1) := Nat.mul_comm _ _
        simp only [Nat.add_sub_cancel]
        rw [hstep, Nat.mul_assoc, ← Nat.mul_assoc k 2 _, Nat.mul_comm k 2, Nat.mul_assoc]

/-- Sterbenz's Lemma for IEEE-754 BF16: for any two finite non-negative BF16 values
with `y ≤ x ≤ 2 * y`, their exact difference `x - y` is representable with ZERO rounding
error as a finite non-negative BF16 number. -/
theorem bf16_sterbenz_exact (x y : BF16)
    (hxs : x.sign = false) (hys : y.sign = false)
    (hxf : x.isFinite = true) (hyf : y.isFinite = true)
    (hle1 : y.absScaledInt ≤ x.absScaledInt)
    (hle2 : x.absScaledInt ≤ 2 * y.absScaledInt) :
    ∃ z : BF16, z.sign = false ∧ z.isFinite = true ∧
      z.scaledInt = x.scaledInt - y.scaledInt := by
  have hgoal :
      ∃ z : BF16, z.sign = false ∧ z.isFinite = true ∧
        z.absScaledInt = x.absScaledInt - y.absScaledInt := by
    rcases x with ⟨sx, ⟨ex, hex⟩, ⟨mx, hmx⟩⟩
    rcases y with ⟨sy, ⟨ey, hey⟩, ⟨my, hmy⟩⟩
    simp only at hxs hys
    subst hxs; subst hys
    unfold BF16.isFinite at hxf hyf
    simp only [decide_eq_true_eq] at hxf hyf
    by_cases hey0 : ey = 0
    · subst hey0
      have hxv : (BF16.mk false ⟨ex, hex⟩ ⟨mx, hmx⟩).absScaledInt ≤ 2 * my := by
        simpa [BF16.absScaledInt] using hle2
      have hdiff : (BF16.mk false ⟨ex, hex⟩ ⟨mx, hmx⟩).absScaledInt - my < 128 := by omega
      refine ⟨⟨false, ⟨0, by decide⟩,
        ⟨(BF16.mk false ⟨ex, hex⟩ ⟨mx, hmx⟩).absScaledInt - my, hdiff⟩⟩,
        rfl, by unfold BF16.isFinite; simp, ?_⟩
      simp [BF16.absScaledInt]
    · have hex0 : ex ≠ 0 := by
        intro h0
        subst h0
        have h2 : 128 ≤ (128 + my) * 2 ^ (ey - 1) := by
          have hp : 1 ≤ 2 ^ (ey - 1) := Nat.pow_pos (by decide)
          calc 128 ≤ 128 + my := by omega
            _ = (128 + my) * 1 := (Nat.mul_one _).symm
            _ ≤ (128 + my) * 2 ^ (ey - 1) := Nat.mul_le_mul_left _ hp
        simp [BF16.absScaledInt, hey0, hyf] at hle1
        omega
      simp only [BF16.absScaledInt, beq_iff_eq, hex0, hey0, ↓reduceIte, hxf, hyf] at hle1 hle2 ⊢
      have hex_ge : ey ≤ ex := by
        apply Nat.le_of_not_lt
        intro hlt
        have hpow : 2 ^ ex ≤ 2 ^ (ey - 1) := pow2_le_of_le (by omega)
        have hstep : 2 ^ (ex - 1) * 2 = 2 ^ ex := by
          rw [← Nat.pow_succ]; congr 1; omega
        have hbad : (128 + mx) * 2 ^ (ex - 1) < (128 + my) * 2 ^ (ey - 1) := by
          calc (128 + mx) * 2 ^ (ex - 1)
              < 256 * 2 ^ (ex - 1) :=
                Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
            _ = 128 * (2 ^ (ex - 1) * 2) := by
                rw [Nat.mul_comm (2 ^ _) 2, ← Nat.mul_assoc]
            _ = 128 * 2 ^ ex := by rw [hstep]
            _ ≤ 128 * 2 ^ (ey - 1) := Nat.mul_le_mul_left _ hpow
            _ ≤ (128 + my) * 2 ^ (ey - 1) := Nat.mul_le_mul_right _ (by omega)
        omega
      have hex_le : ex ≤ ey + 1 := by
        apply Nat.le_of_not_lt
        intro hgt
        have hpow : 2 ^ (ey + 1) ≤ 2 ^ (ex - 1) := pow2_le_of_le (by omega)
        have hstep : 2 ^ (ey - 1) * 4 = 2 ^ (ey + 1) := by
          have heq4 : ey + 1 = (ey - 1) + 2 := by omega
          rw [heq4, Nat.pow_add]
        have hbad : 2 * ((128 + my) * 2 ^ (ey - 1)) < (128 + mx) * 2 ^ (ex - 1) := by
          have hlt256 : (128 + my) * 2 ^ (ey - 1) < 256 * 2 ^ (ey - 1) :=
            Nat.mul_lt_mul_of_pos_right (by omega) (Nat.pow_pos (by decide))
          calc 2 * ((128 + my) * 2 ^ (ey - 1))
              < 2 * (256 * 2 ^ (ey - 1)) := by omega
            _ = 128 * (2 ^ (ey - 1) * 4) := by
                rw [Nat.mul_comm (2 ^ _) 4, ← Nat.mul_assoc, ← Nat.mul_assoc]
            _ = 128 * 2 ^ (ey + 1) := by rw [hstep]
            _ ≤ 128 * 2 ^ (ex - 1) := Nat.mul_le_mul_left _ hpow
            _ ≤ (128 + mx) * 2 ^ (ex - 1) := Nat.mul_le_mul_right _ (by omega)
        omega
      by_cases heq : ex = ey
      · subst heq
        have hdiff : (128 + mx) * 2 ^ (ex - 1) - (128 + my) * 2 ^ (ex - 1) =
            (mx - my) * 2 ^ (ex - 1) := by
          rw [← Nat.sub_mul]
          congr 1; omega
        rw [hdiff]
        simpa [BF16.absScaledInt] using
          exists_bf16_of_scaled_mul ex (by omega) hxf (mx - my) (by omega)
      · have hex1 : ex = ey + 1 := by omega
        subst hex1
        have hstep : 2 ^ ey = 2 * 2 ^ (ey - 1) := by
          have h1 : ey = (ey - 1) + 1 := by omega
          calc 2 ^ ey = 2 ^ ((ey - 1) + 1) := by rw [← h1]
            _ = 2 ^ (ey - 1) * 2 := Nat.pow_succ _ _
            _ = 2 * 2 ^ (ey - 1) := Nat.mul_comm _ _
        simp only [Nat.add_sub_cancel] at hle1 hle2 ⊢
        rw [hstep] at hle1 hle2 ⊢
        have h2mul : (128 + mx) * (2 * 2 ^ (ey - 1)) = (256 + 2 * mx) * 2 ^ (ey - 1) := by
          rw [← Nat.mul_assoc]; congr 1; omega
        rw [h2mul] at hle1 hle2 ⊢
        have hbound : 256 + 2 * mx ≤ 2 * (128 + my) := by
          have hp : 0 < 2 ^ (ey - 1) := Nat.pow_pos (by decide)
          have hmul : (256 + 2 * mx) * 2 ^ (ey - 1) ≤ (2 * (128 + my)) * 2 ^ (ey - 1) := by
            simpa [Nat.mul_assoc] using hle2
          exact Nat.le_of_mul_le_mul_right hmul hp
        have hdiff : (256 + 2 * mx) * 2 ^ (ey - 1) - (128 + my) * 2 ^ (ey - 1) =
            (128 + 2 * mx - my) * 2 ^ (ey - 1) := by
          rw [← Nat.sub_mul]
          congr 1; omega
        rw [hdiff]
        simpa [BF16.absScaledInt] using
          exists_bf16_of_scaled_mul ey (by omega) hyf (128 + 2 * mx - my) (by omega)
  rcases hgoal with ⟨z, hzs, hzf, hzv⟩
  refine ⟨z, hzs, hzf, ?_⟩
  unfold BF16.scaledInt
  simp only [hzs, hxs, hys, Bool.false_eq_true, ↓reduceIte]
  rw [hzv]
  omega

/-- Dyadic Rounding Error Bound for IEEE-754 BF16 (`u = 2^(-8) = 1/256`):
any integer scaled value `v` in the normal binade `[128 * 2^(e-1), 255 * 2^(e-1)]`
is approximated by a finite non-negative BF16 value `r` within exact `½ ULP`,
yielding relative error `|v - r| / v ≤ 1/256 = 2^(-8)`. -/
theorem bf16_dyadic_round_bound (e : Nat) (he1 : 1 ≤ e) (he2 : e < 255) (v : Nat)
    (hlo : 128 * 2 ^ (e - 1) ≤ v) (hhi : v ≤ 255 * 2 ^ (e - 1)) :
    ∃ r : BF16, r.sign = false ∧ r.isFinite = true ∧
      ((v - r.absScaledInt) * 2 ≤ 2 ^ (e - 1) ∧
       (r.absScaledInt - v) * 2 ≤ 2 ^ (e - 1)) ∧
      ((v - r.absScaledInt) * 256 ≤ v ∧
       (r.absScaledInt - v) * 256 ≤ v) := by
  let step := 2 ^ (e - 1)
  have hstep_pos : 0 < step := Nat.pow_pos (by decide)
  let q := v / step
  let rem := v % step
  have hdiv : v = q * step + rem := by
    have h1 := Nat.div_add_mod v step
    rw [Nat.mul_comm] at h1
    exact h1.symm
  have hrem_lt : rem < step := Nat.mod_lt v hstep_pos
  have hq_lo : 128 ≤ q := by
    apply Nat.le_of_not_lt
    intro hlt
    have h1 : (q + 1) * step ≤ 128 * step := Nat.mul_le_mul_right step (by omega)
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hq_hi : q ≤ 255 := by
    apply Nat.le_of_not_lt
    intro hgt
    have h1 : 256 * step ≤ q * step := Nat.mul_le_mul_right step (by omega)
    have h2 : 255 * step < 256 * step := Nat.mul_lt_mul_of_pos_right (by decide) hstep_pos
    omega
  by_cases hround_up : 2 * rem > step ∧ q < 255
  · rcases hround_up with ⟨hrem_big, hq_lt⟩
    refine ⟨⟨false, ⟨e, by omega⟩, ⟨q + 1 - 128, by omega⟩⟩, rfl, ?_, ?_, ?_⟩
    · unfold BF16.isFinite; dsimp; simp [he2]
    · unfold BF16.absScaledInt; dsimp
      have hne : e ≠ 0 := by omega
      simp only [beq_iff_eq, hne, ↓reduceIte, he2]
      have hval : (128 + (q + 1 - 128)) * step = q * step + step := by
        have : 128 + (q + 1 - 128) = q + 1 := by omega
        rw [this, Nat.add_mul, Nat.one_mul]
      change (v - (128 + (q + 1 - 128)) * step) * 2 ≤ step ∧
             ((128 + (q + 1 - 128)) * step - v) * 2 ≤ step
      rw [hval]
      constructor <;> omega
    · unfold BF16.absScaledInt; dsimp
      have hne : e ≠ 0 := by omega
      simp only [beq_iff_eq, hne, ↓reduceIte, he2]
      have hval : (128 + (q + 1 - 128)) * step = q * step + step := by
        have : 128 + (q + 1 - 128) = q + 1 := by omega
        rw [this, Nat.add_mul, Nat.one_mul]
      change (v - (128 + (q + 1 - 128)) * step) * 256 ≤ v ∧
             ((128 + (q + 1 - 128)) * step - v) * 256 ≤ v
      rw [hval]
      have hlo' : 128 * step ≤ v := hlo
      have hd1 : v - (q * step + step) = 0 := by omega
      have hd2 : (q * step + step) - v = step - rem := by omega
      have h256 : (step - rem) * 256 ≤ 128 * step := by omega
      constructor
      · rw [hd1]; exact Nat.zero_le _
      · rw [hd2]; exact Nat.le_trans h256 hlo'
  · have hq_case : 2 * rem ≤ step ∨ q = 255 := by omega
    have hrem_small : 2 * rem ≤ step := by
      rcases hq_case with h1 | h2
      · exact h1
      · have hzero : rem = 0 := by
          have : q * step = 255 * step := by rw [h2]
          omega
        omega
    refine ⟨⟨false, ⟨e, by omega⟩, ⟨q - 128, by omega⟩⟩, rfl, ?_, ?_, ?_⟩
    · unfold BF16.isFinite; dsimp; simp [he2]
    · unfold BF16.absScaledInt; dsimp
      have hne : e ≠ 0 := by omega
      simp only [beq_iff_eq, hne, ↓reduceIte, he2]
      have hval : (128 + (q - 128)) * step = q * step := by
        have : 128 + (q - 128) = q := by omega
        rw [this]
      change (v - (128 + (q - 128)) * step) * 2 ≤ step ∧
             ((128 + (q - 128)) * step - v) * 2 ≤ step
      rw [hval]
      constructor <;> omega
    · unfold BF16.absScaledInt; dsimp
      have hne : e ≠ 0 := by omega
      simp only [beq_iff_eq, hne, ↓reduceIte, he2]
      have hval : (128 + (q - 128)) * step = q * step := by
        have : 128 + (q - 128) = q := by omega
        rw [this]
      change (v - (128 + (q - 128)) * step) * 256 ≤ v ∧
             ((128 + (q - 128)) * step - v) * 256 ≤ v
      rw [hval]
      have hlo' : 128 * step ≤ v := hlo
      have hd1 : v - q * step = rem := by omega
      have hd2 : q * step - v = 0 := by omega
      have h256 : rem * 256 ≤ 128 * step := by omega
      constructor
      · rw [hd1]; exact Nat.le_trans h256 hlo'
      · rw [hd2]; exact Nat.zero_le _

end BF16Exact
