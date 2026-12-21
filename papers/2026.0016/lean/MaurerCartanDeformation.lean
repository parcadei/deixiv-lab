/-!
Maurer-Cartan Deformation Complex of Neural Networks.

Formalizes from first principles (pure Lean 4 core, zero external dependencies,
zero custom axioms) the finite-dimensional differential graded Lie algebra
(DGLA) underlying neural edits, additive model merging, Kuranishi 2nd-order
obstruction compensation, gauge orbit invariance, orthogonal blow-up
desingularization, tropical wall 1-cocycles, non-normal commutator departure,
and Sylvester Sum-of-Squares PSD certification.
-/

namespace MaurerCartanDeformation

/-- Exact 2x2 integer matrix for constructive DGLA and bundle algebra. -/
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

def add (A B : Mat2) : Mat2 :=
  ⟨A.a11 + B.a11, A.a12 + B.a12, A.a21 + B.a21, A.a22 + B.a22⟩

def sub (A B : Mat2) : Mat2 :=
  ⟨A.a11 - B.a11, A.a12 - B.a12, A.a21 - B.a21, A.a22 - B.a22⟩

def neg (A : Mat2) : Mat2 :=
  ⟨-A.a11, -A.a12, -A.a21, -A.a22⟩

def smul (c : Int) (A : Mat2) : Mat2 :=
  ⟨c * A.a11, c * A.a12, c * A.a21, c * A.a22⟩

def mul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21,
   A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21,
   A.a21 * B.a12 + A.a22 * B.a22⟩

def transpose (A : Mat2) : Mat2 :=
  ⟨A.a11, A.a21, A.a12, A.a22⟩

def frobSq (A : Mat2) : Int :=
  A.a11 * A.a11 + A.a12 * A.a12 + A.a21 * A.a21 + A.a22 * A.a22

/-- Lie commutator bracket `[A, B] = A B - B A`. -/
def comm (A B : Mat2) : Mat2 :=
  sub (mul A B) (mul B A)

/-- Graded symmetric bracket (anticommutator) `{A, B} = A B + B A` on degree-1 elements. -/
def sbracket (A B : Mat2) : Mat2 :=
  add (mul A B) (mul B A)

/-- Even-to-odd inner differential `d_0(X) = [Q, X] = Q X - X Q`. -/
def d0 (Q X : Mat2) : Mat2 :=
  comm Q X

/-- Odd-to-even inner differential `d_1(alpha) = {Q, alpha} = Q alpha + alpha Q`. -/
def d1 (Q alpha : Mat2) : Mat2 :=
  sbracket Q alpha

/-- Maurer-Cartan curvature operator `MC_Q(alpha) = d_1(alpha) + alpha^2`.
    Equivalently `2 * MC_Q(alpha) = 2 * d_1(alpha) + {alpha, alpha}`. -/
def mc (Q alpha : Mat2) : Mat2 :=
  add (d1 Q alpha) (mul alpha alpha)

/-- Fixed-differential Maurer-Cartan gauge action `alpha^G = G (Q + alpha) G^{-1} - Q`. -/
def gaugeAct (Q G Ginv alpha : Mat2) : Mat2 :=
  sub (mul (mul G (add Q alpha)) Ginv) Q

/-- Non-normal departure commutator `[A, A^T]`. -/
def nonNormalComm (A : Mat2) : Mat2 :=
  comm A (transpose A)

theorem mul_assoc (A B C : Mat2) : mul (mul A B) C = mul A (mul B C) := by
  cases A; cases B; cases C
  simp [mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem mul_id_left (A : Mat2) : mul id A = A := by
  cases A
  simp [mul, id]

theorem mul_id_right (A : Mat2) : mul A id = A := by
  cases A
  simp [mul, id]

theorem add_zero_left (A : Mat2) : add zero A = A := by
  cases A
  simp [add, zero]

theorem add_zero_right (A : Mat2) : add A zero = A := by
  cases A
  simp [add, zero]

theorem comm_antisymm (A B : Mat2) : comm A B = neg (comm B A) := by
  cases A; cases B
  simp [comm, sub, neg, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem comm_self (A : Mat2) : comm A A = zero := by
  cases A
  simp [comm, sub, zero, mul]

theorem sbracket_symm (A B : Mat2) : sbracket A B = sbracket B A := by
  cases A; cases B
  simp [sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem comm_jacobi (A B C : Mat2) :
    add (add (comm A (comm B C)) (comm B (comm C A))) (comm C (comm A B)) = zero := by
  cases A; cases B; cases C
  simp [comm, add, sub, mul, zero]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem comm_leibniz (A B C : Mat2) :
    comm A (mul B C) = add (mul (comm A B) C) (mul B (comm A C)) := by
  cases A; cases B; cases C
  simp [comm, add, sub, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem graded_leibniz_odd (Q A B : Mat2) :
    d0 Q (mul A B) = sub (mul (d1 Q A) B) (mul A (d1 Q B)) := by
  cases Q; cases A; cases B
  simp [d0, d1, comm, sbracket, add, sub, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem graded_jacobi_odd (A B C : Mat2) :
    add (add (comm (sbracket A B) C) (comm (sbracket B C) A))
        (comm (sbracket C A) B) = zero := by
  cases A; cases B; cases C
  simp [comm, sbracket, add, sub, mul, zero]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

theorem d1_d0_eq_zero (Q X : Mat2) (hQ : mul Q Q = zero) :
    d1 Q (d0 Q X) = zero := by
  have h1 : d1 Q (d0 Q X) = sub (mul (mul Q Q) X) (mul X (mul Q Q)) := by
    cases Q; cases X
    simp [d1, d0, sbracket, comm, add, sub, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  rw [h1, hQ]
  cases X
  simp [mul, sub, zero]

theorem d0_d1_eq_zero (Q alpha : Mat2) (hQ : mul Q Q = zero) :
    d0 Q (d1 Q alpha) = zero := by
  have h1 : d0 Q (d1 Q alpha) = sub (mul (mul Q Q) alpha) (mul alpha (mul Q Q)) := by
    cases Q; cases alpha
    simp [d0, d1, comm, sbracket, add, sub, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  rw [h1, hQ]
  cases alpha
  simp [mul, sub, zero]

theorem mc_twice_eq (Q alpha : Mat2) :
    smul 2 (mc Q alpha) = add (smul 2 (d1 Q alpha)) (sbracket alpha alpha) := by
  cases Q; cases alpha
  simp [smul, mc, d1, sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

theorem mc_add_exact (Q alpha beta : Mat2) :
    mc Q (add alpha beta) = add (add (mc Q alpha) (mc Q beta)) (sbracket alpha beta) := by
  cases Q; cases alpha; cases beta
  simp [mc, d1, sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Maurer-Cartan Sum / Model-Merge Gluing Theorem:
    the curvature of merging two individually flat deformations equals their
    exact cross-bracket `{alpha, beta}`. -/
theorem mc_merge_gluing (Q alpha beta : Mat2)
    (ha : mc Q alpha = zero) (hb : mc Q beta = zero) :
    mc Q (add alpha beta) = sbracket alpha beta := by
  rw [mc_add_exact, ha, hb, add_zero_left, add_zero_left]

/-- Exact gluing equivalence: two flat edits glue flatly iff their cross-bracket vanishes. -/
theorem mc_merge_iff_bracket_zero (Q alpha beta : Mat2)
    (ha : mc Q alpha = zero) (hb : mc Q beta = zero) :
    mc Q (add alpha beta) = zero ↔ sbracket alpha beta = zero := by
  rw [mc_merge_gluing Q alpha beta ha hb]

theorem mul_decomp_brackets (A B : Mat2) :
    smul 2 (mul A B) = add (sbracket A B) (comm A B) := by
  cases A; cases B
  simp [smul, mul, add, sub, sbracket, comm]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

/-- 2nd-Order Kuranishi Compensation Lemma:
    adding `gamma` solving `d_1(gamma) + {alpha, beta} = 0` completely
    annihilates the quadratic gluing obstruction, leaving only higher-order terms
    `{alpha + beta, gamma} + gamma^2`. -/
theorem kuranishi_second_order_compensation (Q alpha beta gamma : Mat2)
    (ha : mc Q alpha = zero)
    (hb : mc Q beta = zero)
    (hg : add (d1 Q gamma) (sbracket alpha beta) = zero) :
    mc Q (add (add alpha beta) gamma) = add (sbracket (add alpha beta) gamma) (mul gamma gamma) := by
  have hExpand :
      mc Q (add (add alpha beta) gamma) =
        add (add (mc Q (add alpha beta)) (mc Q gamma)) (sbracket (add alpha beta) gamma) :=
    mc_add_exact Q (add alpha beta) gamma
  rw [hExpand, mc_merge_gluing Q alpha beta ha hb]
  have hAssoc :
      add (add (sbracket alpha beta) (mc Q gamma)) (sbracket (add alpha beta) gamma) =
        add (add (add (d1 Q gamma) (sbracket alpha beta)) (mul gamma gamma))
            (sbracket (add alpha beta) gamma) := by
    cases Q; cases alpha; cases beta; cases gamma
    simp [mc, d1, sbracket, add, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> omega
  rw [hAssoc, hg, add_zero_left]
  cases alpha; cases beta; cases gamma
  simp [sbracket, add, mul]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> omega

/-- Exact Kuranishi annihilation when the compensating term is mutually orthogonal and square-zero. -/
theorem kuranishi_exact_annihilation (Q alpha beta gamma : Mat2)
    (ha : mc Q alpha = zero)
    (hb : mc Q beta = zero)
    (hg : add (d1 Q gamma) (sbracket alpha beta) = zero)
    (horth : sbracket (add alpha beta) gamma = zero)
    (hsq : mul gamma gamma = zero) :
    mc Q (add (add alpha beta) gamma) = zero := by
  rw [kuranishi_second_order_compensation Q alpha beta gamma ha hb hg, horth, hsq, add_zero_left]

/-- Exact shifted-square representation of Maurer-Cartan curvature when `Q^2 = 0`. -/
theorem mc_eq_shifted_sq (Q alpha : Mat2) (hQ : mul Q Q = zero) :
    mc Q alpha = mul (add Q alpha) (add Q alpha) := by
  have h1 : mul (add Q alpha) (add Q alpha) = add (mul Q Q) (mc Q alpha) := by
    cases Q; cases alpha
    simp [mc, d1, sbracket, add, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> grind
  rw [h1, hQ, add_zero_left]

/-- Fixed-differential gauge covariance of the Maurer-Cartan operator. -/
theorem gauge_action_covariant (Q G Ginv alpha : Mat2)
    (hQ : mul Q Q = zero) (hInv : mul Ginv G = id) :
    mc Q (gaugeAct Q G Ginv alpha) = mul (mul G (mc Q alpha)) Ginv := by
  rw [mc_eq_shifted_sq Q (gaugeAct Q G Ginv alpha) hQ]
  have hShift : add Q (gaugeAct Q G Ginv alpha) = mul (mul G (add Q alpha)) Ginv := by
    cases Q; cases G; cases Ginv; cases alpha
    simp [gaugeAct, add, sub, mul]
    refine ⟨?_, ?_, ?_, ?_⟩ <;> omega
  rw [hShift]
  have hStep :
      mul (mul (mul G (add Q alpha)) Ginv) (mul (mul G (add Q alpha)) Ginv) =
        mul (mul G (mul (add Q alpha) (mul (mul Ginv G) (add Q alpha)))) Ginv := by
    rw [mul_assoc, mul_assoc, mul_assoc, mul_assoc, mul_assoc]
    have hInner :
        mul Ginv (mul G (mul (add Q alpha) Ginv)) =
          mul (mul Ginv G) (mul (add Q alpha) Ginv) := by
      rw [mul_assoc]
    rw [hInner, ← mul_assoc (mul Ginv G) (add Q alpha) Ginv, ← mul_assoc (add Q alpha)]
  rw [hStep, hInv, mul_id_left, ← mc_eq_shifted_sq Q alpha hQ]

/-- Gauge Orbit Preservation of the Maurer-Cartan Locus:
    any fixed-differential gauge transform of a flat deformation stays flat. -/
theorem gauge_orbit_preserves_mc_locus (Q G Ginv alpha : Mat2)
    (hQ : mul Q Q = zero) (hInv : mul Ginv G = id) (ha : mc Q alpha = zero) :
    mc Q (gaugeAct Q G Ginv alpha) = zero := by
  rw [gauge_action_covariant Q G Ginv alpha hQ hInv, ha]
  cases G; cases Ginv
  simp [mul, zero]

/-- Constructive nilpotent differential witness `Q_wit`. -/
def Q_wit : Mat2 := ⟨0, 1, 0, 0⟩
/-- Constructive flat deformation witness `alpha_wit`. -/
def alpha_wit : Mat2 := ⟨0, 1, 0, 0⟩
/-- Constructive flat deformation witness `beta_wit`. -/
def beta_wit : Mat2 := ⟨0, -1, 1, 0⟩
/-- Constructive 2nd-order Kuranishi compensation witness `gamma_wit`. -/
def gamma_wit : Mat2 := ⟨0, 0, -1, 0⟩

theorem witness_Q_nilpotent : mul Q_wit Q_wit = zero := by decide

theorem witness_alpha_flat : mc Q_wit alpha_wit = zero := by decide

theorem witness_beta_flat : mc Q_wit beta_wit = zero := by decide

/-- Constructive Non-Zero Merge Obstruction Witness (zero axioms):
    both `alpha_wit` and `beta_wit` satisfy `MC = 0`, yet their additive merge
    violates `MC = 0` with nonzero graded bracket and nonzero commutator. -/
theorem witness_merge_obstruction_nonzero :
    mc Q_wit alpha_wit = zero ∧
    mc Q_wit beta_wit = zero ∧
    sbracket alpha_wit beta_wit ≠ zero ∧
    comm alpha_wit beta_wit ≠ zero ∧
    mc Q_wit (add alpha_wit beta_wit) ≠ zero := by
  refine ⟨by decide, by decide, by decide, by decide, by decide⟩

/-- Constructive witness showing `gamma_wit` cancels the quadratic obstruction. -/
theorem witness_kuranishi_cancels :
    add (d1 Q_wit gamma_wit) (sbracket alpha_wit beta_wit) = zero ∧
    mul gamma_wit gamma_wit = zero := by
  exact ⟨by decide, by decide⟩

/-- Symmetric matrices are normal (`[A, A^T] = 0`). -/
theorem symmetric_nonnormal_zero (A : Mat2) (hsym : transpose A = A) :
    nonNormalComm A = zero := by
  rw [nonNormalComm, hsym, comm_self]

/-- Skew-symmetric matrices are normal (`[A, A^T] = 0`). -/
theorem skew_nonnormal_zero (A : Mat2) (hskew : transpose A = neg A) :
    nonNormalComm A = zero := by
  rw [nonNormalComm, hskew]
  cases A
  simp [comm, sub, neg, mul, zero]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Constructive Jordan shear witness has strictly positive non-normal departure. -/
def jordan_shear : Mat2 := ⟨1, 1, 0, 1⟩

theorem jordan_shear_nonnormal_pos :
    nonNormalComm jordan_shear ≠ zero ∧ frobSq (nonNormalComm jordan_shear) = 2 := by
  exact ⟨by decide, by decide⟩

end Mat2

/-- 4x4 block-diagonal fiber operator representing an orthogonal blow-up chart `V (+) V`. -/
@[ext]
structure BlockDiag4 where
  top : Mat2
  bot : Mat2
deriving DecidableEq, Repr

namespace BlockDiag4

def zero : BlockDiag4 := ⟨Mat2.zero, Mat2.zero⟩
def add (X Y : BlockDiag4) : BlockDiag4 := ⟨Mat2.add X.top Y.top, Mat2.add X.bot Y.bot⟩
def sub (X Y : BlockDiag4) : BlockDiag4 := ⟨Mat2.sub X.top Y.top, Mat2.sub X.bot Y.bot⟩
def mul (X Y : BlockDiag4) : BlockDiag4 := ⟨Mat2.mul X.top Y.top, Mat2.mul X.bot Y.bot⟩

def comm (X Y : BlockDiag4) : BlockDiag4 := sub (mul X Y) (mul Y X)
def sbracket (X Y : BlockDiag4) : BlockDiag4 := add (mul X Y) (mul Y X)
def d1 (Q X : BlockDiag4) : BlockDiag4 := sbracket Q X
def mc (Q X : BlockDiag4) : BlockDiag4 := add (d1 Q X) (mul X X)

/-- Orthogonal blow-up lift into the first resolved fiber. -/
def liftA (alpha : Mat2) : BlockDiag4 := ⟨alpha, Mat2.zero⟩

/-- Orthogonal blow-up lift into the second resolved fiber. -/
def liftB (beta : Mat2) : BlockDiag4 := ⟨Mat2.zero, beta⟩

/-- Resolved block differential `(Q, Q)`. -/
def liftQ (Q : Mat2) : BlockDiag4 := ⟨Q, Q⟩

theorem blowup_sbracket_zero (alpha beta : Mat2) :
    sbracket (liftA alpha) (liftB beta) = zero := by
  cases alpha; cases beta
  unfold sbracket liftA liftB add mul zero Mat2.add Mat2.mul Mat2.zero
  dsimp only
  simp only [Int.mul_zero, Int.zero_mul, Int.add_zero]

theorem blowup_comm_zero (alpha beta : Mat2) :
    comm (liftA alpha) (liftB beta) = zero := by
  cases alpha; cases beta
  unfold comm liftA liftB sub mul zero Mat2.sub Mat2.mul Mat2.zero
  dsimp only
  simp only [Int.mul_zero, Int.zero_mul, Int.add_zero, Int.sub_zero]

/-- Certified Blow-Up / Desingularization Theorem:
    lifting any two individually flat deformations into orthogonal resolved
    fibers forces both brackets to vanish and guarantees exact additive
    Maurer-Cartan merge gluing. -/
theorem blowup_exact_additive_gluing (Q alpha beta : Mat2)
    (ha : Mat2.mc Q alpha = Mat2.zero)
    (hb : Mat2.mc Q beta = Mat2.zero) :
    mc (liftQ Q) (add (liftA alpha) (liftB beta)) = zero := by
  have hTop : Mat2.add alpha Mat2.zero = alpha := by
    cases alpha
    unfold Mat2.add Mat2.zero
    dsimp only
    simp only [Int.add_zero]
  have hBot : Mat2.add Mat2.zero beta = beta := by
    cases beta
    unfold Mat2.add Mat2.zero
    dsimp only
    simp only [Int.zero_add]
  unfold mc d1 sbracket liftQ liftA liftB add mul zero
  dsimp only
  rw [hTop, hBot]
  change (⟨Mat2.mc Q alpha, Mat2.mc Q beta⟩ : BlockDiag4) = ⟨Mat2.zero, Mat2.zero⟩
  rw [ha, hb]

/-- Constructive resolution of the colliding singular witness `(alpha_wit, beta_wit)`. -/
theorem blowup_resolves_singular_witness :
    mc (liftQ Mat2.Q_wit) (add (liftA Mat2.alpha_wit) (liftB Mat2.beta_wit)) = zero ∧
    sbracket (liftA Mat2.alpha_wit) (liftB Mat2.beta_wit) = zero ∧
    comm (liftA Mat2.alpha_wit) (liftB Mat2.beta_wit) = zero := by
  refine ⟨blowup_exact_additive_gluing Mat2.Q_wit Mat2.alpha_wit Mat2.beta_wit
            Mat2.witness_alpha_flat Mat2.witness_beta_flat,
          blowup_sbracket_zero Mat2.alpha_wit Mat2.beta_wit,
          blowup_comm_zero Mat2.alpha_wit Mat2.beta_wit⟩

end BlockDiag4

/-! ### Tropical Wall 1-Cocycle Jump Formalization -/

/-- Local piecewise-linear slope chart for a two-chamber tropical wall at `x = 0`. -/
def tropicalSlope (sPos sNeg x : Int) : Int :=
  if 0 < x then sPos else sNeg

/-- Discrete 1-cocycle jump across the directed edge `(x1, x2)`. -/
def wallCocycle (sPos sNeg x1 x2 : Int) : Int :=
  tropicalSlope sPos sNeg x2 - tropicalSlope sPos sNeg x1

/-- Unsigned total wall-crossing variation around a closed triangle `(x1, x2, x3, x1)`. -/
def triangleWallVariation (sPos sNeg x1 x2 x3 : Int) : Nat :=
  (wallCocycle sPos sNeg x1 x2).natAbs +
  (wallCocycle sPos sNeg x2 x3).natAbs +
  (wallCocycle sPos sNeg x3 x1).natAbs

theorem tropical_chamber_zero_cocycle (sPos sNeg x1 x2 : Int)
    (h1 : 0 < x1) (h2 : 0 < x2) :
    wallCocycle sPos sNeg x1 x2 = 0 := by
  simp [wallCocycle, tropicalSlope, h1, h2]

theorem tropical_chamber_triangle_zero_variation (sPos sNeg x1 x2 x3 : Int)
    (h1 : 0 < x1) (h2 : 0 < x2) (h3 : 0 < x3) :
    triangleWallVariation sPos sNeg x1 x2 x3 = 0 := by
  simp [triangleWallVariation, wallCocycle, tropicalSlope, h1, h2, h3]

theorem tropical_wall_nonzero_cocycle (sPos sNeg x1 x2 : Int)
    (h1 : 0 < x1) (h2 : x2 ≤ 0) (hne : sPos ≠ sNeg) :
    wallCocycle sPos sNeg x1 x2 ≠ 0 := by
  have hnot : ¬ (0 < x2) := by omega
  simp [wallCocycle, tropicalSlope, h1, hnot]
  omega

theorem tropical_wall_cocycle_antisymm (sPos sNeg x1 x2 : Int) :
    wallCocycle sPos sNeg x1 x2 = - wallCocycle sPos sNeg x2 x1 := by
  simp [wallCocycle]
  omega

theorem tropical_loop_cocycle_sum_zero (sPos sNeg x1 x2 x3 : Int) :
    wallCocycle sPos sNeg x1 x2 + wallCocycle sPos sNeg x2 x3 + wallCocycle sPos sNeg x3 x1 = 0 := by
  simp [wallCocycle]
  omega

theorem tropical_wall_triangle_pos_variation (sPos sNeg x1 x2 x3 : Int)
    (h1 : 0 < x1) (h2 : x2 ≤ 0) (h3 : 0 < x3) (hne : sPos ≠ sNeg) :
    0 < triangleWallVariation sPos sNeg x1 x2 x3 := by
  have hnot2 : ¬ (0 < x2) := by omega
  simp [triangleWallVariation, wallCocycle, tropicalSlope, h1, hnot2, h3]
  omega

/-! ### Sylvester Sum-of-Squares PSD Desingularization Certificate -/

/-- Exact algebraic Sum-of-Squares factorization for a 2x2 symmetric Gram matrix. -/
theorem sylvester_sos_identity (g11 g12 g22 u v : Int) :
    g11 * (g11 * u * u + 2 * g12 * u * v + g22 * v * v) =
      (g11 * u + g12 * v) * (g11 * u + g12 * v) + (g11 * g22 - g12 * g12) * v * v := by
  grind

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hNeg : 0 ≤ -x := by omega
    have hEq : x * x = (-x) * (-x) := by grind
    rw [hEq]
    exact Int.mul_nonneg hNeg hNeg

private theorem int_sq_pos_of_ne_zero (x : Int) (hx : x ≠ 0) : 0 < x * x := by
  have hGe : 0 ≤ x * x := int_sq_nonneg x
  have hNe : x * x ≠ 0 := Int.mul_ne_zero hx hx
  omega

/-- If `g11 > 0` and `det = g11 * g22 - g12^2 > 0`, the quadratic form is strictly
    positive for every nonzero vector `(u, v)`. -/
theorem psd_sos_strictly_positive (g11 g12 g22 u v : Int)
    (hg11 : 0 < g11) (hdet : 0 < g11 * g22 - g12 * g12)
    (hnz : u ≠ 0 ∨ v ≠ 0) :
    0 < g11 * u * u + 2 * g12 * u * v + g22 * v * v := by
  have hId := sylvester_sos_identity g11 g12 g22 u v
  have hSq1 : 0 ≤ (g11 * u + g12 * v) * (g11 * u + g12 * v) := int_sq_nonneg _
  have hProdPos : 0 < g11 * (g11 * u * u + 2 * g12 * u * v + g22 * v * v) := by
    by_cases hv : v = 0
    · subst hv
      have hu : u ≠ 0 := by
        cases hnz with
        | inl h => exact h
        | inr h => exact absurd rfl h
      have hgu : g11 * u ≠ 0 := Int.mul_ne_zero (by omega) hu
      have hPosSq : 0 < (g11 * u) * (g11 * u) := int_sq_pos_of_ne_zero (g11 * u) hgu
      rw [hId]
      simpa using hPosSq
    · have hvSq : 0 < v * v := int_sq_pos_of_ne_zero v hv
      have hTerm2 : 0 < (g11 * g22 - g12 * g12) * (v * v) := Int.mul_pos hdet hvSq
      have hAssoc : (g11 * g22 - g12 * g12) * v * v = (g11 * g22 - g12 * g12) * (v * v) := by
        grind
      rw [hId, hAssoc]
      omega
  by_cases hPos : 0 < g11 * u * u + 2 * g12 * u * v + g22 * v * v
  · exact hPos
  · have hLe : g11 * u * u + 2 * g12 * u * v + g22 * v * v ≤ 0 := by omega
    have hProdLe : g11 * (g11 * u * u + 2 * g12 * u * v + g22 * v * v) ≤ 0 :=
      Int.mul_nonpos_of_nonneg_of_nonpos (by omega) hLe
    omega

/-- Singular pinched negative control: when `g11 * g22 = g12^2` and `g11 > 0`,
    there exists a nonzero vector `(-g12, g11)` in the null cone of the metric. -/
theorem singular_pinch_null_vector (g11 g12 g22 : Int)
    (hg11 : 0 < g11) (hpinch : g11 * g22 = g12 * g12) :
    ∃ u v : Int, (u ≠ 0 ∨ v ≠ 0) ∧ g11 * u * u + 2 * g12 * u * v + g22 * v * v = 0 := by
  refine ⟨-g12, g11, Or.inr (by omega), ?_⟩
  have hCalc :
      g11 * (-g12) * (-g12) + 2 * g12 * (-g12) * g11 + g22 * g11 * g11 =
        g11 * (g11 * g22 - g12 * g12) := by
    grind
  rw [hCalc, hpinch]
  simp

end MaurerCartanDeformation
