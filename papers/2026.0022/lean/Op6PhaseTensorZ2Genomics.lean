/-!
# Open Problem #6: Cross-Architecture Phase-Fragility Tensor & Exact Z_2-Equivariant Genomics

Zero-dependency Lean 4.37.1 formalization proving two core algebraic foundations:
1. Exact Z_2 reverse-complement involution equivariance (J^2 = I, J^T = J, W J = J W)
   guarantees identically zero cross-strand readout shear and identically zero
   cross-strand Wilson loop holonomy curvature, contrasted against constructive
   non-equivariant counterexamples.
2. Finite-dimensional multi-axis phase separation lower bounds: neither any single
   scalar axis nor any single linear functional over k >= 2 independent fragility
   axes can universally separate orthogonal or sign-inverted phase regimes, whereas
   the full multi-axis tensor and its quadratic/bilinear invariants strictly separate them.

All proofs use only Lean 4 core (zero external dependencies, zero custom axioms,
zero placeholders, kernel-checked proofs only).
-/

namespace Op6PhaseTensorZ2Genomics

/-! ## Section 1: Abstract Involutive Algebra & Exact Z_2 Wilson Loop Vanishing -/

/-- Associative unital algebra with transpose and symmetric involution `J` (`J^2 = 1`). -/
structure InvolutiveAlgebra (R : Type) where
  zero : R
  one : R
  add : R -> R -> R
  mul : R -> R -> R
  trans : R -> R
  invJ : R
  mul_assoc : ∀ a b c : R, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a : R, mul one a = a
  mul_one : ∀ a : R, mul a one = a
  left_distrib : ∀ a b c : R, mul a (add b c) = add (mul a b) (mul a c)
  right_distrib : ∀ a b c : R, mul (add a b) c = add (mul a c) (mul b c)
  trans_mul : ∀ a b : R, trans (mul a b) = mul (trans b) (trans a)
  trans_one : trans one = one
  invJ_sq : mul invJ invJ = one
  invJ_symm : trans invJ = invJ

/-- Natural-number power of an element in an `InvolutiveAlgebra`. -/
def algPow {R : Type} (A : InvolutiveAlgebra R) (w : R) : Nat -> R
  | 0 => A.one
  | n + 1 => A.mul (algPow A w n) w

/-- Theorem 1: Product of two Z_2-equivariant operators is Z_2-equivariant. -/
theorem equivariant_mul {R : Type} (A : InvolutiveAlgebra R) (w1 w2 : R)
    (h1 : A.mul w1 A.invJ = A.mul A.invJ w1)
    (h2 : A.mul w2 A.invJ = A.mul A.invJ w2) :
    A.mul (A.mul w1 w2) A.invJ = A.mul A.invJ (A.mul w1 w2) := by
  calc
    A.mul (A.mul w1 w2) A.invJ
        = A.mul w1 (A.mul w2 A.invJ) := A.mul_assoc w1 w2 A.invJ
    _ = A.mul w1 (A.mul A.invJ w2) := by rw [h2]
    _ = A.mul (A.mul w1 A.invJ) w2 := (A.mul_assoc w1 A.invJ w2).symm
    _ = A.mul (A.mul A.invJ w1) w2 := by rw [h1]
    _ = A.mul A.invJ (A.mul w1 w2) := A.mul_assoc A.invJ w1 w2

/-- Theorem 2: Sum of two Z_2-equivariant operators is Z_2-equivariant. -/
theorem equivariant_add {R : Type} (A : InvolutiveAlgebra R) (w1 w2 : R)
    (h1 : A.mul w1 A.invJ = A.mul A.invJ w1)
    (h2 : A.mul w2 A.invJ = A.mul A.invJ w2) :
    A.mul (A.add w1 w2) A.invJ = A.mul A.invJ (A.add w1 w2) := by
  calc
    A.mul (A.add w1 w2) A.invJ
        = A.add (A.mul w1 A.invJ) (A.mul w2 A.invJ) := A.right_distrib w1 w2 A.invJ
    _ = A.add (A.mul A.invJ w1) (A.mul A.invJ w2) := by rw [h1, h2]
    _ = A.mul A.invJ (A.add w1 w2) := (A.left_distrib A.invJ w1 w2).symm

/-- Theorem 3: Residual block `I + W` preserves exact Z_2 equivariance. -/
theorem equivariant_residual {R : Type} (A : InvolutiveAlgebra R) (w : R)
    (hw : A.mul w A.invJ = A.mul A.invJ w) :
    A.mul (A.add A.one w) A.invJ = A.mul A.invJ (A.add A.one w) := by
  apply equivariant_add A A.one w
  · rw [A.one_mul, A.mul_one]
  · exact hw

/-- Theorem 4: Arbitrary-depth composition `W^n` preserves exact Z_2 equivariance. -/
theorem equivariant_pow {R : Type} (A : InvolutiveAlgebra R) (w : R)
    (hw : A.mul w A.invJ = A.mul A.invJ w) (n : Nat) :
    A.mul (algPow A w n) A.invJ = A.mul A.invJ (algPow A w n) := by
  induction n with
  | zero =>
      simp only [algPow]
      rw [A.one_mul, A.mul_one]
  | succ k ih =>
      simp only [algPow]
      exact equivariant_mul A (algPow A w k) w ih hw

/-- Theorem 5: Conjugation by `J` fixes every Z_2-equivariant operator (`J W J = W`). -/
theorem equivariant_conj_id {R : Type} (A : InvolutiveAlgebra R) (w : R)
    (hw : A.mul w A.invJ = A.mul A.invJ w) :
    A.mul (A.mul A.invJ w) A.invJ = w := by
  calc
    A.mul (A.mul A.invJ w) A.invJ
        = A.mul A.invJ (A.mul w A.invJ) := A.mul_assoc A.invJ w A.invJ
    _ = A.mul A.invJ (A.mul A.invJ w) := by rw [hw]
    _ = A.mul (A.mul A.invJ A.invJ) w := (A.mul_assoc A.invJ A.invJ w).symm
    _ = A.mul A.one w := by rw [A.invJ_sq]
    _ = w := A.one_mul w

/-- Theorem 6: Transpose preserves Z_2 equivariance when `J^T = J`. -/
theorem equivariant_trans {R : Type} (A : InvolutiveAlgebra R) (w : R)
    (hw : A.mul w A.invJ = A.mul A.invJ w) :
    A.mul (A.trans w) A.invJ = A.mul A.invJ (A.trans w) := by
  have hT := congrArg A.trans hw
  rw [A.trans_mul, A.trans_mul, A.invJ_symm] at hT
  exact hT.symm

/-- Theorem 7 (Abstract Cross-Strand Wilson Loop Holonomy Vanishing):
For any orthogonal depth transport `Q_F` (`Q_F Q_F^T = 1`) and exact Z_2 involution `J`
(`J^2 = 1`), the equivariant conjugate reverse-strand transport `Q_R = J Q_F J` has
reverse transport `Q_R^T = J Q_F^T J`, and the 4-leg cross-strand Wilson loop
`W_cross = Q_F * J * (J * Q_F^T * J) * J` reduces identically to the identity `1`. -/
theorem wilson_cross_strand_holonomy_identity {R : Type} (A : InvolutiveAlgebra R) (qF : R)
    (hOrth : A.mul qF (A.trans qF) = A.one) :
    A.mul (A.mul (A.mul qF A.invJ) (A.mul (A.mul A.invJ (A.trans qF)) A.invJ)) A.invJ = A.one := by
  have hstep1 :
      A.mul (A.mul qF A.invJ) (A.mul (A.mul A.invJ (A.trans qF)) A.invJ) =
        A.mul (A.mul qF (A.trans qF)) A.invJ := by
    calc
      A.mul (A.mul qF A.invJ) (A.mul (A.mul A.invJ (A.trans qF)) A.invJ)
          = A.mul (A.mul (A.mul qF A.invJ) (A.mul A.invJ (A.trans qF))) A.invJ :=
            (A.mul_assoc _ _ _).symm
      _ = A.mul (A.mul qF (A.mul A.invJ (A.mul A.invJ (A.trans qF)))) A.invJ := by
            rw [A.mul_assoc qF A.invJ (A.mul A.invJ (A.trans qF))]
      _ = A.mul (A.mul qF (A.mul (A.mul A.invJ A.invJ) (A.trans qF))) A.invJ := by
            rw [← A.mul_assoc A.invJ A.invJ (A.trans qF)]
      _ = A.mul (A.mul qF (A.mul A.one (A.trans qF))) A.invJ := by
            rw [A.invJ_sq]
      _ = A.mul (A.mul qF (A.trans qF)) A.invJ := by
            rw [A.one_mul]
  calc
    A.mul (A.mul (A.mul qF A.invJ) (A.mul (A.mul A.invJ (A.trans qF)) A.invJ)) A.invJ
        = A.mul (A.mul (A.mul qF (A.trans qF)) A.invJ) A.invJ := by rw [hstep1]
    _ = A.mul (A.mul A.one A.invJ) A.invJ := by rw [hOrth]
    _ = A.mul A.invJ A.invJ := by rw [A.one_mul]
    _ = A.one := A.invJ_sq

/-- Theorem 8: When `Q_F` is both orthogonal and Z_2-equivariant (`Q_F J = J Q_F`),
the direct cross-strand Wilson loop `Q_F * J * Q_F^T * J` equals `1`. -/
theorem wilson_equivariant_transport_flat {R : Type} (A : InvolutiveAlgebra R) (qF : R)
    (hOrth : A.mul qF (A.trans qF) = A.one)
    (hEq : A.mul qF A.invJ = A.mul A.invJ qF) :
    A.mul (A.mul (A.mul qF A.invJ) (A.trans qF)) A.invJ = A.one := by
  have hEqT : A.mul (A.trans qF) A.invJ = A.mul A.invJ (A.trans qF) :=
    equivariant_trans A qF hEq
  have hConj : A.mul (A.mul A.invJ (A.trans qF)) A.invJ = A.trans qF :=
    equivariant_conj_id A (A.trans qF) hEqT
  have hMain := wilson_cross_strand_holonomy_identity A qF hOrth
  rw [hConj] at hMain
  exact hMain

/-! ## Section 2: Concrete 2D Swap-Involution Geometry (`Vec2`, `Mat2`) -/

/-- Exact 2D integer vector representing forward/reverse paired strand channels `(h_F, h_R)`. -/
@[ext]
structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq, Repr

namespace Vec2

def dot (u v : Vec2) : Int :=
  u.x * v.x + u.y * v.y

def normSq (u : Vec2) : Int :=
  dot u u

/-- Exact squared Cauchy-Schwarz angular shear defect `||u||^2 ||v||^2 - <u, v>^2 = ||u||^2 ||v||^2 sin^2(theta)`. -/
def shearDefect (u v : Vec2) : Int :=
  normSq u * normSq v - dot u v * dot u v

def swap (u : Vec2) : Vec2 :=
  ⟨u.y, u.x⟩

/-- Twice the Z_2-invariant pooled projection `2 * Pi_+ u = (I + J) u`. -/
def invPool2 (u : Vec2) : Vec2 :=
  ⟨u.x + u.y, u.x + u.y⟩

/-- Theorem 9 (Lagrange Identity): Squared angular shear defect is an exact square, hence non-negative. -/
theorem shearDefect_eq_det_sq (u v : Vec2) :
    shearDefect u v = (u.x * v.y - u.y * v.x) * (u.x * v.y - u.y * v.x) := by
  cases u; cases v
  simp [shearDefect, normSq, dot]
  grind

private theorem int_sq_nonneg (z : Int) : 0 ≤ z * z := by
  cases z with
  | ofNat n =>
      exact Int.mul_nonneg (Int.natCast_nonneg n) (Int.natCast_nonneg n)
  | negSucc n =>
      have hneg : Int.negSucc n ≤ 0 := Int.le_of_lt (Int.negSucc_lt_zero n)
      exact Int.mul_nonneg_of_nonpos_of_nonpos hneg hneg

private theorem int_sq_pos_of_ne_zero (z : Int) (hz : z ≠ 0) : 1 ≤ z * z := by
  cases z with
  | ofNat n =>
      cases n with
      | zero => exact False.elim (hz rfl)
      | succ k =>
          have h1 : (1 : Int) ≤ Int.ofNat (k + 1) :=
            Int.ofNat_le.mpr (Nat.succ_le_succ (Nat.zero_le k))
          have h2 : (1 : Int) * 1 ≤ Int.ofNat (k + 1) * Int.ofNat (k + 1) :=
            Int.mul_le_mul h1 h1 (by decide) (Int.natCast_nonneg (k + 1))
          omega
  | negSucc n =>
      have h1 : (1 : Int) ≤ -(Int.negSucc n) := by
        change (1 : Int) ≤ Int.ofNat (n + 1)
        exact Int.ofNat_le.mpr (Nat.succ_le_succ (Nat.zero_le n))
      have h2 : (1 : Int) * 1 ≤ (-(Int.negSucc n)) * (-(Int.negSucc n)) :=
        Int.mul_le_mul h1 h1 (by decide) (by omega)
      have heq : (-(Int.negSucc n)) * (-(Int.negSucc n)) = Int.negSucc n * Int.negSucc n := by
        grind
      omega

theorem shearDefect_nonneg (u v : Vec2) : 0 <= shearDefect u v := by
  rw [shearDefect_eq_det_sq]
  exact int_sq_nonneg _

/-- Theorem 10: Equal readouts have identically zero angular shear defect. -/
theorem shearDefect_zero_of_eq (u v : Vec2) (h : u = v) : shearDefect u v = 0 := by
  subst h
  rw [shearDefect_eq_det_sq]
  have hzero : u.x * u.y - u.y * u.x = 0 := by grind
  rw [hzero]
  simp

theorem swap_involutive (u : Vec2) : swap (swap u) = u := by
  cases u
  rfl

theorem invPool2_invariant (u : Vec2) : invPool2 (swap u) = invPool2 u := by
  cases u
  simp [invPool2, swap]
  grind

end Vec2

/-- Exact 2x2 integer matrix acting on paired strand channels. -/
@[ext]
structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
deriving DecidableEq, Repr

namespace Mat2

def zero : Mat2 := ⟨0, 0, 0, 0⟩
def id : Mat2 := ⟨1, 0, 0, 1⟩
def swapJ : Mat2 := ⟨0, 1, 1, 0⟩

def add (A B : Mat2) : Mat2 :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩

def sub (A B : Mat2) : Mat2 :=
  ⟨A.a11 - B.a11, A.a12 - B.a12, A.a21 - B.a21, A.a22 - B.a22⟩

def mul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21,
   A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21,
   A.a21 * B.a12 + A.a22 * B.a22⟩

def trans (A : Mat2) : Mat2 :=
  ⟨A.a11, A.a21, A.a12, A.a22⟩

def apply (A : Mat2) (v : Vec2) : Vec2 :=
  ⟨A.a11 * v.x + A.a12 * v.y, A.a21 * v.x + A.a22 * v.y⟩

def frobSq (A : Mat2) : Int :=
  A.a11 * A.a11 + A.a12 * A.a12 + A.a21 * A.a21 + A.a22 * A.a22

/-- Twice the Z_2-invariant projector `P_2 = I + J`. -/
def invProj2 : Mat2 := add id swapJ

theorem swapJ_sq : mul swapJ swapJ = id := by
  decide

theorem swapJ_symm : trans swapJ = swapJ := by
  decide

/-- Concrete instantiation of `InvolutiveAlgebra Mat2`, proving non-vacuity of Section 1. -/
def involutiveAlgebra : InvolutiveAlgebra Mat2 where
  zero := zero
  one := id
  add := add
  mul := mul
  trans := trans
  invJ := swapJ
  mul_assoc := by
    intro A B C; cases A; cases B; cases C
    simp [mul]; refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  one_mul := by
    intro A; cases A; simp [mul, id]
  mul_one := by
    intro A; cases A; simp [mul, id]
  left_distrib := by
    intro A B C; cases A; cases B; cases C
    simp [mul, add]; refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  right_distrib := by
    intro A B C; cases A; cases B; cases C
    simp [mul, add]; refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  trans_mul := by
    intro A B; cases A; cases B
    simp [trans, mul]; refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  trans_one := by decide
  invJ_sq := swapJ_sq
  invJ_symm := swapJ_symm

/-- Theorem 11 (Block-Circulant Equivariance Characterization):
A 2x2 operator commutes with `swapJ` if and only if it has equal diagonal entries
(`W_same`) and equal off-diagonal entries (`W_cross`). -/
theorem swapJ_equivariant_iff (W : Mat2) :
    mul W swapJ = mul swapJ W ↔ (W.a11 = W.a22 ∧ W.a12 = W.a21) := by
  cases W with
  | mk a11 a12 a21 a22 =>
      constructor
      · intro h
        have h1 := congrArg Mat2.a11 h
        have h2 := congrArg Mat2.a12 h
        simp [mul, swapJ] at h1 h2
        exact ⟨h2, h1⟩
      · intro ⟨hdiag, hoff⟩
        dsimp at hdiag hoff
        simp [mul, swapJ, hdiag, hoff]

/-- Theorem 12: Invariant projector `P_2 = I + J` absorbs `swapJ` on both sides. -/
theorem invProj2_absorbs_swapJ :
    mul invProj2 swapJ = invProj2 ∧ mul swapJ invProj2 = invProj2 := by
  decide

theorem apply_mul (A B : Mat2) (v : Vec2) :
    apply (mul A B) v = apply A (apply B v) := by
  cases A; cases B; cases v
  simp [apply, mul]
  refine ⟨?_, ?_⟩ <;> grind

theorem apply_swapJ (v : Vec2) : apply swapJ v = Vec2.swap v := by
  cases v
  simp [apply, swapJ, Vec2.swap]

theorem apply_invProj2 (v : Vec2) : apply invProj2 v = Vec2.invPool2 v := by
  cases v
  simp [apply, invProj2, add, id, swapJ, Vec2.invPool2]

/-- Theorem 13 (Exact Zero Reverse-Complement Readout Defect):
If layer `W` is Z_2-equivariant (`W J = J W`) and readout `w` is Z_2-invariant (`J w = w`),
then forward and reverse-complement inputs produce identical scalar logits. -/
theorem equivariant_invariant_readout_zero_defect (W : Mat2) (w x : Vec2)
    (hEq : mul W swapJ = mul swapJ W)
    (hInv : apply swapJ w = w) :
    Vec2.dot w (apply W (apply swapJ x)) = Vec2.dot w (apply W x) := by
  have hW : apply W (apply swapJ x) = apply swapJ (apply W x) := by
    rw [← apply_mul, hEq, apply_mul]
  rw [hW]
  have hwEq : w.x = w.y := by
    have h1 := congrArg Vec2.x hInv
    simp [apply, swapJ] at h1
    exact h1.symm
  cases h : apply W x with
  | mk u1 u2 =>
      simp [apply, swapJ, Vec2.dot, hwEq]
      grind

/-- Theorem 14 (Exact Zero Cross-Strand Pooled Representation Gap):
Applying invariant pooling `P_2 = I + J` after any Z_2-equivariant layer `W` makes
forward and reverse-complement representations identically equal. -/
theorem equivariant_pooled_zero_gap (W : Mat2) (x : Vec2)
    (hEq : mul W swapJ = mul swapJ W) :
    apply invProj2 (apply W (apply swapJ x)) = apply invProj2 (apply W x) := by
  have hW : apply W (apply swapJ x) = apply swapJ (apply W x) := by
    rw [← apply_mul W swapJ x, hEq, apply_mul swapJ W x]
  rw [hW, apply_invProj2, apply_swapJ, Vec2.invPool2_invariant, ← apply_invProj2]

/-- Theorem 15 (Identically Zero Cross-Strand Readout Shear):
For any Z_2-equivariant readout transformation `w_rc = J w_fwd`:
(a) the transported RC readout `J w_rc` has exact zero shear against `w_fwd`, and
(b) if `w_fwd` lies in the Z_2-invariant readout space (`J w_fwd = w_fwd`), then
    even raw un-transported `w_rc` has exact zero shear against `w_fwd`. -/
theorem covariant_rc_readout_zero_shear (wFwd : Vec2) :
    Vec2.shearDefect wFwd (apply swapJ (apply swapJ wFwd)) = 0 := by
  have hId : apply swapJ (apply swapJ wFwd) = wFwd := by
    rw [← apply_mul, swapJ_sq]
    cases wFwd
    simp [apply, id]
  exact Vec2.shearDefect_zero_of_eq wFwd _ hId.symm

theorem invariant_rc_readout_zero_shear (wFwd : Vec2) (hInv : apply swapJ wFwd = wFwd) :
    Vec2.shearDefect wFwd (apply swapJ wFwd) = 0 := by
  exact Vec2.shearDefect_zero_of_eq wFwd _ hInv.symm

/-- Theorem 16 (Exact Zero Cross-Strand Wilson Loop Curvature on `Mat2`):
For any orthogonal depth transport `Q_F`, the 4-leg cross-strand Wilson loop
has exact Frobenius curvature `||W_cross - I||_F^2 = 0`. -/
theorem mat2_wilson_cross_strand_zero_curvature (qF : Mat2)
    (hOrth : mul qF (trans qF) = id) :
    frobSq (sub (mul (mul (mul qF swapJ) (mul (mul swapJ (trans qF)) swapJ)) swapJ) id) = 0 := by
  have hLoop := wilson_cross_strand_holonomy_identity involutiveAlgebra qF hOrth
  change mul (mul (mul qF swapJ) (mul (mul swapJ (trans qF)) swapJ)) swapJ = id at hLoop
  rw [hLoop]
  decide

/-- Theorem 17 (Constructive Non-Equivariant Counterexample — Readout Defect & Shear):
Explicit non-equivariant layer `W_bad` (`W_bad J != J W_bad`) produces strictly nonzero
reverse-complement readout defect and strictly positive angular shear between strand readouts. -/
theorem witness_non_equivariant_nonzero_shear_and_defect :
    ∃ (wBad : Mat2) (w x : Vec2),
      mul wBad swapJ ≠ mul swapJ wBad ∧
      apply swapJ w = w ∧
      Vec2.dot w (apply wBad (apply swapJ x)) ≠ Vec2.dot w (apply wBad x) ∧
      0 < Vec2.shearDefect (apply (trans wBad) w) (apply (trans (mul wBad swapJ)) w) := by
  refine ⟨⟨2, 0, 0, 1⟩, ⟨1, 1⟩, ⟨1, 0⟩, ?_, ?_, ?_, ?_⟩ <;> decide

/-- Theorem 18 (Constructive Non-Equivariant Counterexample — Wilson Holonomy Curvature):
Breaking cross-strand equivariance (`Q_R != J Q_F J`) yields strictly positive
cross-strand Wilson loop holonomy curvature `||W_cross - I||_F^2 > 0`. -/
theorem witness_non_equivariant_nonzero_wilson_curvature :
    ∃ (qF qRRev : Mat2),
      mul qF (trans qF) = id ∧
      mul qRRev (trans qRRev) = id ∧
      0 < frobSq (sub (mul (mul (mul qF swapJ) qRRev) swapJ) id) := by
  refine ⟨id, ⟨0, -1, 1, 0⟩, ?_, ?_, ?_⟩ <;> decide

end Mat2

/-! ## Section 3: Exact 4x4 Block-Swap Equivariance (`BlockMat2`) -/

/-- Exact 4x4 matrix represented as a 2x2 block matrix of `Mat2` blocks, directly
modeling multi-channel paired forward/reverse streams `R^m (+) R^m`. -/
@[ext]
structure BlockMat2 where
  b11 : Mat2
  b12 : Mat2
  b21 : Mat2
  b22 : Mat2
deriving DecidableEq, Repr

namespace BlockMat2

def id : BlockMat2 := ⟨Mat2.id, Mat2.zero, Mat2.zero, Mat2.id⟩
def blockSwapJ : BlockMat2 := ⟨Mat2.zero, Mat2.id, Mat2.id, Mat2.zero⟩

def add (A B : BlockMat2) : BlockMat2 :=
  ⟨Mat2.add A.b11 B.b11, Mat2.add A.b12 B.b12, Mat2.add A.b21 B.b21, Mat2.add A.b22 B.b22⟩

def sub (A B : BlockMat2) : BlockMat2 :=
  ⟨Mat2.sub A.b11 B.b11, Mat2.sub A.b12 B.b12, Mat2.sub A.b21 B.b21, Mat2.sub A.b22 B.b22⟩

def mul (A B : BlockMat2) : BlockMat2 :=
  ⟨Mat2.add (Mat2.mul A.b11 B.b11) (Mat2.mul A.b12 B.b21),
   Mat2.add (Mat2.mul A.b11 B.b12) (Mat2.mul A.b12 B.b22),
   Mat2.add (Mat2.mul A.b21 B.b11) (Mat2.mul A.b22 B.b21),
   Mat2.add (Mat2.mul A.b21 B.b12) (Mat2.mul A.b22 B.b22)⟩

def trans (A : BlockMat2) : BlockMat2 :=
  ⟨Mat2.trans A.b11, Mat2.trans A.b21, Mat2.trans A.b12, Mat2.trans A.b22⟩

def frobSq (A : BlockMat2) : Int :=
  Mat2.frobSq A.b11 + Mat2.frobSq A.b12 + Mat2.frobSq A.b21 + Mat2.frobSq A.b22

def blockCirculant (wSame wCross : Mat2) : BlockMat2 :=
  ⟨wSame, wCross, wCross, wSame⟩

private theorem mat2_mul_zero (A : Mat2) : Mat2.mul A Mat2.zero = Mat2.zero := by
  cases A; simp [Mat2.mul, Mat2.zero]

private theorem mat2_zero_mul (A : Mat2) : Mat2.mul Mat2.zero A = Mat2.zero := by
  cases A; simp [Mat2.mul, Mat2.zero]

private theorem mat2_add_zero (A : Mat2) : Mat2.add A Mat2.zero = A := by
  cases A; simp [Mat2.add, Mat2.zero]

private theorem mat2_zero_add (A : Mat2) : Mat2.add Mat2.zero A = A := by
  cases A; simp [Mat2.add, Mat2.zero]

private theorem mat2_mul_id (A : Mat2) : Mat2.mul A Mat2.id = A := by
  cases A; simp [Mat2.mul, Mat2.id]

private theorem mat2_id_mul (A : Mat2) : Mat2.mul Mat2.id A = A := by
  cases A; simp [Mat2.mul, Mat2.id]

private theorem mat2_add_comm (A B : Mat2) : Mat2.add A B = Mat2.add B A := by
  cases A; cases B; simp [Mat2.add]; refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Theorem 19: The 4x4 block-swap matrix `J_4` is a symmetric involution. -/
theorem blockSwapJ_sq : mul blockSwapJ blockSwapJ = id := by
  decide

theorem blockSwapJ_symm : trans blockSwapJ = blockSwapJ := by
  decide

/-- Theorem 20 (Multi-Channel Block-Circulant Characterization):
A 4x4 block linear layer commutes with `J_4` iff it has exact block-circulant form
`[[W_same, W_cross], [W_cross, W_same]]`. -/
theorem block_circulant_equivariant_iff (W : BlockMat2) :
    mul W blockSwapJ = mul blockSwapJ W ↔ (W.b11 = W.b22 ∧ W.b12 = W.b21) := by
  cases W with
  | mk b11 b12 b21 b22 =>
      simp only [mul, blockSwapJ, mat2_mul_zero, mat2_zero_mul, mat2_add_zero,
        mat2_zero_add, mat2_mul_id, mat2_id_mul]
      constructor
      · intro h
        have h1 := congrArg BlockMat2.b11 h
        have h2 := congrArg BlockMat2.b12 h
        dsimp at h1 h2
        exact ⟨h2, h1⟩
      · intro ⟨hd, ho⟩
        rw [hd, ho]

/-- Theorem 21: Product of two block-circulant equivariant layers remains block-circulant. -/
theorem block_circulant_mul_closed (aSame aCross bSame bCross : Mat2) :
    mul (blockCirculant aSame aCross) (blockCirculant bSame bCross) =
      blockCirculant
        (Mat2.add (Mat2.mul aSame bSame) (Mat2.mul aCross bCross))
        (Mat2.add (Mat2.mul aSame bCross) (Mat2.mul aCross bSame)) := by
  simp only [blockCirculant, mul]
  rw [mat2_add_comm (Mat2.mul aCross bSame) (Mat2.mul aSame bCross)]
  rw [mat2_add_comm (Mat2.mul aCross bCross) (Mat2.mul aSame bSame)]

/-- Theorem 22: Concrete 4x4 block cross-strand Wilson loop vanishes identically. -/
theorem block4_wilson_cross_strand_zero_curvature (qF : BlockMat2)
    (hOrth : mul qF (trans qF) = id) :
    frobSq (sub (mul (mul (mul qF blockSwapJ) (mul (mul blockSwapJ (trans qF)) blockSwapJ)) blockSwapJ) id) = 0 := by
  have hstep1 :
      mul (mul qF blockSwapJ) (mul (mul blockSwapJ (trans qF)) blockSwapJ) =
        mul (mul qF (trans qF)) blockSwapJ := by
    cases qF with
    | mk a b c d =>
        simp only [mul, trans, blockSwapJ, mat2_mul_zero, mat2_zero_mul, mat2_add_zero,
          mat2_zero_add, mat2_mul_id, mat2_id_mul]
        rw [mat2_add_comm (b.mul d.trans) (a.mul c.trans)]
        rw [mat2_add_comm (b.mul b.trans) (a.mul a.trans)]
        rw [mat2_add_comm (d.mul d.trans) (c.mul c.trans)]
        rw [mat2_add_comm (d.mul b.trans) (c.mul a.trans)]
  rw [hstep1, hOrth]
  decide

end BlockMat2

/-! ## Section 4: Multi-Axis Phase-Fragility Tensor Separation Lower Bounds -/

/-- Four-axis phase-fragility tensor coordinates `(eta_spec, eta_nn, F_plaq, delta_L_therm)`. -/
@[ext]
structure PhaseVec4 where
  c0 : Int
  c1 : Int
  c2 : Int
  c3 : Int
deriving DecidableEq, Repr

namespace PhaseVec4

def zero : PhaseVec4 := ⟨0, 0, 0, 0⟩
def e0 : PhaseVec4 := ⟨1, 0, 0, 0⟩
def e1 : PhaseVec4 := ⟨0, 1, 0, 0⟩
def e2 : PhaseVec4 := ⟨0, 0, 1, 0⟩
def e3 : PhaseVec4 := ⟨0, 0, 0, 1⟩

def neg (p : PhaseVec4) : PhaseVec4 :=
  ⟨-p.c0, -p.c1, -p.c2, -p.c3⟩

def add (p q : PhaseVec4) : PhaseVec4 :=
  ⟨p.c0 + q.c0, p.c1 + q.c1, p.c2 + q.c2, p.c3 + q.c3⟩

def dot (w p : PhaseVec4) : Int :=
  w.c0 * p.c0 + w.c1 * p.c1 + w.c2 * p.c2 + w.c3 * p.c3

def normSq (p : PhaseVec4) : Int :=
  dot p p

def coord (j : Fin 4) (p : PhaseVec4) : Int :=
  match j with
  | ⟨0, _⟩ => p.c0
  | ⟨1, _⟩ => p.c1
  | ⟨2, _⟩ => p.c2
  | ⟨3, _⟩ => p.c3

/-- Theorem 23 (Single-Axis Blind-Spot Lower Bound):
For EVERY single scalar axis `j : Fin 4`, there exists an orthogonal fragile phase
regime `p != 0` with `normSq p = 1` that projects to the exact same scalar value
as the flat normal origin `zero` (`coord j p = coord j zero`). -/
theorem single_axis_cannot_separate_orthogonal_regimes (j : Fin 4) :
    ∃ p : PhaseVec4, p ≠ zero ∧ normSq p = 1 ∧ coord j p = coord j zero := by
  match j with
  | ⟨0, _⟩ => exact ⟨e1, by decide, by decide, rfl⟩
  | ⟨1, _⟩ => exact ⟨e0, by decide, by decide, rfl⟩
  | ⟨2, _⟩ => exact ⟨e0, by decide, by decide, rfl⟩
  | ⟨3, _⟩ => exact ⟨e0, by decide, by decide, rfl⟩

/-- Theorem 24 (Universal Linear Projection Kernel Blind Spot):
For EVERY linear scalar functional `w : PhaseVec4`, there exists a nonzero phase
displacement `v != 0` in `ker(w)` (`dot w v = 0`) such that `w` assigns identical
scalar fragility score to `x` and `x + v` for every phase state `x`. -/
theorem linear_functional_has_nonzero_kernel_blind_spot (w : PhaseVec4) :
    ∃ v : PhaseVec4, v ≠ zero ∧ dot w v = 0 ∧ ∀ x : PhaseVec4, dot w (add x v) = dot w x := by
  by_cases h0 : w.c0 = 0
  · refine ⟨e0, by decide, ?_, ?_⟩
    · simp [dot, e0, h0]
    · intro x; simp [dot, add, e0, h0]
  · by_cases h1 : w.c1 = 0
    · refine ⟨e1, by decide, ?_, ?_⟩
      · simp [dot, e1, h1]
      · intro x; simp [dot, add, e1, h1]
    · refine ⟨⟨-w.c1, w.c0, 0, 0⟩, ?_, ?_, ?_⟩
      · intro hEq
        have hc1 := congrArg PhaseVec4.c1 hEq
        simp [zero] at hc1
        exact h0 hc1
      · simp [dot]; grind
      · intro x; simp [dot, add]; grind

/-- Theorem 25 (Orthogonal Fragile Shell Impossibility for Any Linear Functional):
No single linear scalar projection `w . x > t` can separate the orthogonal fragile
shell `{+e0, -e0, +e1, -e1}` from the safe origin `0` (`w . 0 <= t`). -/
theorem no_linear_functional_separates_orthogonal_fragile_shell (w : PhaseVec4) (t : Int) :
    ¬ (dot w e0 > t ∧ dot w (neg e0) > t ∧ dot w e1 > t ∧ dot w (neg e1) > t ∧ dot w zero ≤ t) := by
  intro ⟨hpos0, hneg0, _, _, hzero⟩
  simp [dot, e0, neg, zero] at hpos0 hneg0 hzero
  omega

/-- Theorem 26 (Cross-Architecture Sign-Inversion Lower Bound):
When architecture regime A (`c1 = +1`) has fragility increasing with `c0` while
architecture regime B (`c1 = -1`) has fragility decreasing with `c0`, NO additive
linear projection `w . x` with threshold `t` can separate the fragile states
`{(+1,+1,0,0), (-1,-1,0,0)}` (`> t`) from the safe states `{(+1,-1,0,0), (-1,+1,0,0)}` (`<= t`). -/
theorem no_additive_linear_separates_sign_flipped_regimes (w : PhaseVec4) (t : Int) :
    ¬ (dot w ⟨1, 1, 0, 0⟩ > t ∧
       dot w ⟨-1, -1, 0, 0⟩ > t ∧
       dot w ⟨1, -1, 0, 0⟩ ≤ t ∧
       dot w ⟨-1, 1, 0, 0⟩ ≤ t) := by
  intro ⟨h1, h2, h3, h4⟩
  simp [dot] at h1 h2 h3 h4
  omega

/-- Theorem 27 (Quadratic Tensor Norm Strictly Separates All Nonzero Phase Departures):
The full 4-axis quadratic phase radius `normSq p = c0^2 + c1^2 + c2^2 + c3^2`
vanishes at `zero` and is strictly >= 1 on EVERY nonzero phase regime `p != zero`. -/
theorem quadratic_tensor_separates_all_nonzero_regimes (p : PhaseVec4) :
    (p = zero -> normSq p = 0) ∧ (p ≠ zero -> 1 ≤ normSq p) := by
  constructor
  · intro hp; subst hp; decide
  · intro hne
    cases p with
    | mk a b c d =>
        simp only [normSq, dot]
        have ha0 := Vec2.int_sq_nonneg a
        have hb0 := Vec2.int_sq_nonneg b
        have hc0 := Vec2.int_sq_nonneg c
        have hd0 := Vec2.int_sq_nonneg d
        by_cases ha : a ≠ 0
        · have := Vec2.int_sq_pos_of_ne_zero a ha; omega
        · by_cases hb : b ≠ 0
          · have := Vec2.int_sq_pos_of_ne_zero b hb; omega
          · by_cases hc : c ≠ 0
            · have := Vec2.int_sq_pos_of_ne_zero c hc; omega
            · by_cases hd : d ≠ 0
              · have := Vec2.int_sq_pos_of_ne_zero d hd; omega
              · exfalso
                apply hne
                have ha' : a = 0 := Classical.byContradiction ha
                have hb' : b = 0 := Classical.byContradiction hb
                have hc' : c = 0 := Classical.byContradiction hc
                have hd' : d = 0 := Classical.byContradiction hd
                simp [zero, ha', hb', hc', hd']

/-- Theorem 28 (Bilinear Tensor Interaction Strictly Separates Sign-Flipped Regimes):
The degree-2 tensor interaction coordinate `tau(p) = p.c0 * p.c1` strictly separates
fragile states `{(+1,+1,0,0), (-1,-1,0,0)}` (`> 0`) from safe states
`{(+1,-1,0,0), (-1,+1,0,0)}` (`<= 0`). -/
theorem bilinear_tensor_separates_sign_flipped_regimes :
    let tau : PhaseVec4 -> Int := fun p => p.c0 * p.c1
    tau ⟨1, 1, 0, 0⟩ > 0 ∧
    tau ⟨-1, -1, 0, 0⟩ > 0 ∧
    tau ⟨1, -1, 0, 0⟩ ≤ 0 ∧
    tau ⟨-1, 1, 0, 0⟩ ≤ 0 := by
  decide

/-- Theorem 29 (Full 4-Axis Tensor Completeness / Injectivity):
Two phase regimes agree across all 4 tensor axes if and only if they are identical. -/
theorem full_tensor_injective (p q : PhaseVec4) :
    (∀ j : Fin 4, coord j p = coord j q) ↔ p = q := by
  constructor
  · intro h
    have h0 := h ⟨0, by decide⟩
    have h1 := h ⟨1, by decide⟩
    have h2 := h ⟨2, by decide⟩
    have h3 := h ⟨3, by decide⟩
    cases p; cases q
    simp [coord] at h0 h1 h2 h3
    simp [h0, h1, h2, h3]
  · intro h j
    subst h
    rfl

end PhaseVec4

end Op6PhaseTensorZ2Genomics
