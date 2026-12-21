/-!
Stratified Fiber Bundle Formalization for the Four-Shadow Unification Theorem.

Models a finite-dimensional neural network as a stratified fiber bundle with:
  * discrete connection operators `u1, u2, u3, u4` (2x2 integer matrices for exact
    constructive witnesses alongside general associative algebra theorems),
  * observability and controllability metric tensors `Wo, Wc`,
  * rank/slot edit operators `eA, eB` transported along a gauge connection, and
  * linear chamber boundary functionals `margin_k` separating routing regions.

Every theorem is proved from first principles using only Lean 4 core axioms.
-/

namespace StratifiedBundle

/-- 2x2 matrix over the integers for exact constructive bundle algebra. -/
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

def mul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21,
   A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21,
   A.a21 * B.a12 + A.a22 * B.a22⟩

def transpose (A : Mat2) : Mat2 :=
  ⟨A.a11, A.a21, A.a12, A.a22⟩

def det (A : Mat2) : Int :=
  A.a11 * A.a22 - A.a12 * A.a21

def trace (A : Mat2) : Int :=
  A.a11 + A.a22

/-- Lie bracket / commutator `[A, B] = A * B - B * A`. -/
def comm (A B : Mat2) : Mat2 :=
  sub (mul A B) (mul B A)

instance : Add Mat2 := ⟨add⟩
instance : Sub Mat2 := ⟨sub⟩
instance : Neg Mat2 := ⟨neg⟩
instance : Mul Mat2 := ⟨mul⟩
instance : Zero Mat2 := ⟨zero⟩
instance : One Mat2 := ⟨id⟩

/-- Exact subtraction-zero equivalence. -/
theorem sub_eq_zero_iff (A B : Mat2) : sub A B = zero ↔ A = B := by
  cases A; cases B
  simp only [sub, zero, Mat2.mk.injEq]
  omega

/-- Left identity law. -/
theorem id_mul (A : Mat2) : mul id A = A := by
  cases A
  simp [mul, id]

/-- Right identity law. -/
theorem mul_id (A : Mat2) : mul A id = A := by
  cases A
  simp [mul, id]

/-- Associativity of matrix multiplication. -/
theorem mul_assoc (A B C : Mat2) : mul (mul A B) C = mul A (mul B C) := by
  cases A; cases B; cases C
  simp only [mul, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Left distributivity over addition. -/
theorem mul_add (A B C : Mat2) : mul A (add B C) = add (mul A B) (mul A C) := by
  cases A; cases B; cases C
  simp only [mul, add, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Right distributivity over addition. -/
theorem add_mul (A B C : Mat2) : mul (add A B) C = add (mul A C) (mul B C) := by
  cases A; cases B; cases C
  simp only [mul, add, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Left distributivity over subtraction. -/
theorem mul_sub (A B C : Mat2) : mul A (sub B C) = sub (mul A B) (mul A C) := by
  cases A; cases B; cases C
  simp only [mul, sub, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Right distributivity over subtraction. -/
theorem sub_mul (A B C : Mat2) : mul (sub A B) C = sub (mul A C) (mul B C) := by
  cases A; cases B; cases C
  simp only [mul, sub, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Commutator vanishes iff operators commute. -/
theorem comm_eq_zero_iff (A B : Mat2) : comm A B = zero ↔ mul A B = mul B A :=
  sub_eq_zero_iff (mul A B) (mul B A)

/-- Self-commutator is zero. -/
theorem comm_self (A : Mat2) : comm A A = zero := by
  rw [comm_eq_zero_iff]

/-- Symmetry of the transpose involution. -/
theorem transpose_transpose (A : Mat2) : transpose (transpose A) = A := by
  cases A; rfl

/-- Symmetric matrix predicate. -/
def isSymmetric (A : Mat2) : Prop := transpose A = A

/-- Diagonal matrix constructor. -/
def diag (d1 d2 : Int) : Mat2 := ⟨d1, 0, 0, d2⟩

/-- Every diagonal matrix is symmetric. -/
theorem diag_symmetric (d1 d2 : Int) : isSymmetric (diag d1 d2) := by
  simp [isSymmetric, transpose, diag]

/-- Any two diagonal matrices commute. -/
theorem diag_comm_zero (d1 d2 e1 e2 : Int) :
    comm (diag d1 d2) (diag e1 e2) = zero := by
  rw [comm_eq_zero_iff]
  simp only [mul, diag, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

end Mat2

/-- Discrete Wilson plaquette curvature tensor around a 4-edge loop:
    `F = u1 * u2 * u3Inv * u4Inv - I`. -/
def wilsonPlaquette (u1 u2 u3Inv u4Inv : Mat2) : Mat2 :=
  Mat2.sub (Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) u4Inv) Mat2.id

/-- Shadow 1 (Forward & Converse): Zero Wilson plaquette curvature holds
    if and only if parallel transport along the two paths agrees (zero holonomy). -/
theorem wilson_flat_iff_path_independent
    (u1 u2 u3 u4 u3Inv u4Inv : Mat2)
    (h3R : Mat2.mul u3Inv u3 = Mat2.id)
    (h3L : Mat2.mul u3 u3Inv = Mat2.id)
    (h4R : Mat2.mul u4Inv u4 = Mat2.id)
    (h4L : Mat2.mul u4 u4Inv = Mat2.id) :
    wilsonPlaquette u1 u2 u3Inv u4Inv = Mat2.zero ↔
      Mat2.mul u1 u2 = Mat2.mul u4 u3 := by
  unfold wilsonPlaquette
  rw [Mat2.sub_eq_zero_iff]
  constructor
  · intro h
    calc
      Mat2.mul u1 u2
          = Mat2.mul (Mat2.mul u1 u2) Mat2.id := (Mat2.mul_id _).symm
      _ = Mat2.mul (Mat2.mul u1 u2) (Mat2.mul u3Inv u3) := by rw [h3R]
      _ = Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) u3 := (Mat2.mul_assoc _ _ _).symm
      _ = Mat2.mul (Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) Mat2.id) u3 := by
            rw [Mat2.mul_id]
      _ = Mat2.mul (Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) (Mat2.mul u4Inv u4)) u3 := by
            rw [h4R]
      _ = Mat2.mul (Mat2.mul (Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) u4Inv) u4) u3 := by
            simp only [Mat2.mul_assoc]
      _ = Mat2.mul (Mat2.mul Mat2.id u4) u3 := by rw [h]
      _ = Mat2.mul u4 u3 := by rw [Mat2.id_mul]
  · intro h
    calc
      Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) u4Inv
          = Mat2.mul (Mat2.mul (Mat2.mul u4 u3) u3Inv) u4Inv := by rw [h]
      _ = Mat2.mul (Mat2.mul u4 (Mat2.mul u3 u3Inv)) u4Inv := by
            rw [Mat2.mul_assoc u4 u3 u3Inv]
      _ = Mat2.mul (Mat2.mul u4 Mat2.id) u4Inv := by rw [h3L]
      _ = Mat2.mul u4 u4Inv := by rw [Mat2.mul_id]
      _ = Mat2.id := h4L

/-- Exact holonomy drift identity: the difference between the two paths equals
    the Wilson plaquette curvature acting on the reference path `u4 * u3`. -/
theorem holonomy_drift_eq_plaquette_mul_ref
    (u1 u2 u3 u4 u3Inv u4Inv : Mat2)
    (h3R : Mat2.mul u3Inv u3 = Mat2.id)
    (h4R : Mat2.mul u4Inv u4 = Mat2.id) :
    Mat2.sub (Mat2.mul u1 u2) (Mat2.mul u4 u3) =
      Mat2.mul (wilsonPlaquette u1 u2 u3Inv u4Inv) (Mat2.mul u4 u3) := by
  unfold wilsonPlaquette
  rw [Mat2.sub_mul, Mat2.id_mul]
  congr 1
  calc
    Mat2.mul u1 u2
        = Mat2.mul (Mat2.mul u1 u2) Mat2.id := (Mat2.mul_id _).symm
    _ = Mat2.mul (Mat2.mul u1 u2) (Mat2.mul u3Inv u3) := by rw [h3R]
    _ = Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) u3 := (Mat2.mul_assoc _ _ _).symm
    _ = Mat2.mul (Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) Mat2.id) u3 := by
          rw [Mat2.mul_id]
    _ = Mat2.mul (Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) (Mat2.mul u4Inv u4)) u3 := by
          rw [h4R]
    _ = Mat2.mul (Mat2.mul (Mat2.mul (Mat2.mul u1 u2) u3Inv) u4Inv) (Mat2.mul u4 u3) := by
          simp only [Mat2.mul_assoc]

/-- Obstruction 1: Nonzero Wilson plaquette curvature implies distinct transport paths. -/
theorem nonzero_plaquette_implies_holonomy_drift
    (u1 u2 u3 u4 u3Inv u4Inv : Mat2)
    (h3R : Mat2.mul u3Inv u3 = Mat2.id)
    (h3L : Mat2.mul u3 u3Inv = Mat2.id)
    (h4R : Mat2.mul u4Inv u4 = Mat2.id)
    (h4L : Mat2.mul u4 u4Inv = Mat2.id)
    (hCurv : wilsonPlaquette u1 u2 u3Inv u4Inv ≠ Mat2.zero) :
    Mat2.mul u1 u2 ≠ Mat2.mul u4 u3 := by
  intro hEq
  apply hCurv
  exact (wilson_flat_iff_path_independent u1 u2 u3 u4 u3Inv u4Inv h3R h3L h4R h4L).mpr hEq

/-- Gauge covariance of the Lie commutator under an invertible connection `u`. -/
theorem gauge_covariant_commutator
    (u uInv pA pB : Mat2)
    (hInv : Mat2.mul uInv u = Mat2.id) :
    Mat2.comm (Mat2.mul (Mat2.mul u pA) uInv) (Mat2.mul (Mat2.mul u pB) uInv) =
      Mat2.mul (Mat2.mul u (Mat2.comm pA pB)) uInv := by
  unfold Mat2.comm
  have hAB :
      Mat2.mul (Mat2.mul (Mat2.mul u pA) uInv) (Mat2.mul (Mat2.mul u pB) uInv) =
        Mat2.mul (Mat2.mul u (Mat2.mul pA pB)) uInv := by
    calc
      Mat2.mul (Mat2.mul (Mat2.mul u pA) uInv) (Mat2.mul (Mat2.mul u pB) uInv)
          = Mat2.mul (Mat2.mul u pA) (Mat2.mul (Mat2.mul uInv u) (Mat2.mul pB uInv)) := by
              simp only [Mat2.mul_assoc]
      _ = Mat2.mul (Mat2.mul u pA) (Mat2.mul Mat2.id (Mat2.mul pB uInv)) := by rw [hInv]
      _ = Mat2.mul (Mat2.mul u pA) (Mat2.mul pB uInv) := by rw [Mat2.id_mul]
      _ = Mat2.mul (Mat2.mul u (Mat2.mul pA pB)) uInv := by simp only [Mat2.mul_assoc]
  have hBA :
      Mat2.mul (Mat2.mul (Mat2.mul u pB) uInv) (Mat2.mul (Mat2.mul u pA) uInv) =
        Mat2.mul (Mat2.mul u (Mat2.mul pB pA)) uInv := by
    calc
      Mat2.mul (Mat2.mul (Mat2.mul u pB) uInv) (Mat2.mul (Mat2.mul u pA) uInv)
          = Mat2.mul (Mat2.mul u pB) (Mat2.mul (Mat2.mul uInv u) (Mat2.mul pA uInv)) := by
              simp only [Mat2.mul_assoc]
      _ = Mat2.mul (Mat2.mul u pB) (Mat2.mul Mat2.id (Mat2.mul pA uInv)) := by rw [hInv]
      _ = Mat2.mul (Mat2.mul u pB) (Mat2.mul pA uInv) := by rw [Mat2.id_mul]
      _ = Mat2.mul (Mat2.mul u (Mat2.mul pB pA)) uInv := by simp only [Mat2.mul_assoc]
  rw [hAB, hBA, ← Mat2.sub_mul, ← Mat2.mul_sub]

/-- Shadow 2a: Gauge-transported orthogonal fiber-slot edits commute identically. -/
theorem flat_orthogonal_edits_commute
    (u uInv pA pB : Mat2)
    (hInv : Mat2.mul uInv u = Mat2.id)
    (hAB : Mat2.mul pA pB = Mat2.zero)
    (hBA : Mat2.mul pB pA = Mat2.zero) :
    Mat2.comm (Mat2.mul (Mat2.mul u pA) uInv) (Mat2.mul (Mat2.mul u pB) uInv) = Mat2.zero := by
  rw [gauge_covariant_commutator u uInv pA pB hInv]
  have hp : Mat2.comm pA pB = Mat2.zero := by
    rw [Mat2.comm_eq_zero_iff, hAB, hBA]
  rw [hp]
  simp [Mat2.mul, Mat2.zero]

/-- Exact sequential-edit commutator identity: `(I + E_A)(I + E_B) - (I + E_B)(I + E_A) = [E_A, E_B]`. -/
theorem sequential_edit_diff_eq_comm (eA eB : Mat2) :
    Mat2.sub
      (Mat2.mul (Mat2.add Mat2.id eA) (Mat2.add Mat2.id eB))
      (Mat2.mul (Mat2.add Mat2.id eB) (Mat2.add Mat2.id eA)) =
      Mat2.comm eA eB := by
  cases eA; cases eB
  simp only [Mat2.sub, Mat2.mul, Mat2.add, Mat2.id, Mat2.comm, Mat2.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> grind

/-- Shadow 2b: Commuting edits give strictly order-independent sequential updates. -/
theorem sequential_edits_order_independent (eA eB : Mat2)
    (hComm : Mat2.comm eA eB = Mat2.zero) :
    Mat2.mul (Mat2.add Mat2.id eA) (Mat2.add Mat2.id eB) =
      Mat2.mul (Mat2.add Mat2.id eB) (Mat2.add Mat2.id eA) := by
  rw [← Mat2.sub_eq_zero_iff, sequential_edit_diff_eq_comm]
  exact hComm

/-- Obstruction 2: Concrete gauge-rotated edit witness where non-commutativity yields
    strictly order-dependent sequential edits. -/
theorem non_commuting_slot_obstruction :
    ∃ (u uInv pA pB : Mat2),
      Mat2.mul uInv u = Mat2.id ∧
      Mat2.mul pA pB = Mat2.zero ∧
      Mat2.mul pB pA = Mat2.zero ∧
      Mat2.comm (Mat2.mul (Mat2.mul u pA) uInv) pB ≠ Mat2.zero ∧
      Mat2.mul (Mat2.add Mat2.id (Mat2.mul (Mat2.mul u pA) uInv)) (Mat2.add Mat2.id pB) ≠
        Mat2.mul (Mat2.add Mat2.id pB) (Mat2.add Mat2.id (Mat2.mul (Mat2.mul u pA) uInv)) := by
  let u : Mat2 := ⟨1, 1, 0, 1⟩
  let uInv : Mat2 := ⟨1, -1, 0, 1⟩
  let pA : Mat2 := ⟨1, 0, 0, 0⟩
  let pB : Mat2 := ⟨0, 0, 0, 1⟩
  refine ⟨u, uInv, pA, pB, ?_, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · decide
  · decide

/-- Concrete nonzero-curvature Wilson plaquette witness (shear vs rotation). -/
theorem curved_plaquette_obstruction :
    ∃ (u1 u2 u3 u4 u3Inv u4Inv : Mat2),
      Mat2.mul u3Inv u3 = Mat2.id ∧
      Mat2.mul u3 u3Inv = Mat2.id ∧
      Mat2.mul u4Inv u4 = Mat2.id ∧
      Mat2.mul u4 u4Inv = Mat2.id ∧
      wilsonPlaquette u1 u2 u3Inv u4Inv ≠ Mat2.zero ∧
      Mat2.mul u1 u2 ≠ Mat2.mul u4 u3 := by
  let u1 : Mat2 := ⟨0, -1, 1, 0⟩   -- 90-degree rotation
  let u2 : Mat2 := ⟨1, 1, 0, 1⟩    -- horizontal shear
  let u3 : Mat2 := ⟨0, -1, 1, 0⟩
  let u4 : Mat2 := ⟨1, 1, 0, 1⟩
  let u3Inv : Mat2 := ⟨0, 1, -1, 0⟩
  let u4Inv : Mat2 := ⟨1, -1, 0, 1⟩
  refine ⟨u1, u2, u3, u4, u3Inv, u4Inv, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · decide
  · decide
  · decide

/-- Algebraic read-vs-control metric shear defect `Wo - Wc`. -/
def shearDefect (Wo Wc : Mat2) : Mat2 := Mat2.sub Wo Wc

/-- Shadow 3: Balanced metric (`Wo = Wc = sigma`) implies zero shear defect
    and exact commutation `[Wo, Wc] = 0`. -/
theorem balanced_metric_zero_shear (Wo Wc sigma : Mat2)
    (hO : Wo = sigma) (hC : Wc = sigma) :
    shearDefect Wo Wc = Mat2.zero ∧ Mat2.comm Wo Wc = Mat2.zero := by
  subst hO
  subst hC
  exact ⟨(Mat2.sub_eq_zero_iff _ _).mpr rfl, Mat2.comm_self _⟩

/-- Exact equivalence: shear defect vanishes if and only if observability and
    controllability Gramians agree. -/
theorem shear_vanishes_iff_balanced (Wo Wc : Mat2) :
    shearDefect Wo Wc = Mat2.zero ↔ Wo = Wc :=
  Mat2.sub_eq_zero_iff Wo Wc

/-- Similarity-balance congruence preserves zero shear defect and yields a commuting
    Hankel square `sigma * sigma`. -/
theorem lyapunov_balanced_commutes (t tInv Wo Wc sigma : Mat2)
    (hBalO : Mat2.mul (Mat2.mul (Mat2.transpose t) Wo) t = sigma)
    (hBalC : Mat2.mul (Mat2.mul tInv Wc) (Mat2.transpose tInv) = sigma) :
    shearDefect
      (Mat2.mul (Mat2.mul (Mat2.transpose t) Wo) t)
      (Mat2.mul (Mat2.mul tInv Wc) (Mat2.transpose tInv)) = Mat2.zero ∧
    Mat2.comm
      (Mat2.mul (Mat2.mul (Mat2.transpose t) Wo) t)
      (Mat2.mul (Mat2.mul tInv Wc) (Mat2.transpose tInv)) = Mat2.zero := by
  exact balanced_metric_zero_shear _ _ sigma hBalO hBalC

/-- Obstruction 3: Unbalanced Gramians yield nonzero shear defect and a concrete
    non-commuting witness where eigenbases are misaligned. -/
theorem unbalanced_metric_nonzero_shear :
    ∃ (Wo Wc : Mat2),
      Mat2.isSymmetric Wo ∧
      Mat2.isSymmetric Wc ∧
      shearDefect Wo Wc ≠ Mat2.zero ∧
      Mat2.comm Wo Wc ≠ Mat2.zero := by
  let Wo : Mat2 := ⟨2, 0, 0, 1⟩
  let Wc : Mat2 := ⟨2, 1, 1, 2⟩
  refine ⟨Wo, Wc, ?_, ?_, ?_, ?_⟩
  · rfl
  · rfl
  · decide
  · decide

/-- Shadow 4a: Strictly positive chamber margin prevents sign flip under any
    perturbation whose magnitude is bounded below `margin`. -/
theorem margin_blocks_sign_flip (margin deltaM pertBound : Int)
    (hThick : margin > pertBound)
    (hBound : -pertBound ≤ deltaM ∧ deltaM ≤ pertBound) :
    margin + deltaM > 0 := by
  omega

/-- Shadow 4b: Multi-wall stratified chamber invariance: if every wall margin
    strictly dominates its perturbation bound, no boundary wall is crossed. -/
theorem multi_wall_margin_invariant {n : Nat}
    (margin deltaM pertBound : Fin n → Int)
    (hThick : ∀ k, margin k > pertBound k)
    (hBound : ∀ k, -pertBound k ≤ deltaM k ∧ deltaM k ≤ pertBound k) :
    ∀ k, margin k + deltaM k > 0 := by
  intro k
  exact margin_blocks_sign_flip (margin k) (deltaM k) (pertBound k) (hThick k) (hBound k)

/-- Obstruction 4: Crossing a chamber boundary (`deltaM < -margin`) flips the
    routing sign from strictly positive to strictly negative. -/
theorem boundary_crossing_flips_sign (margin deltaM : Int)
    (hPos : margin > 0)
    (hCross : deltaM < -margin) :
    margin + deltaM < 0 ∧ margin * (margin + deltaM) < 0 := by
  constructor
  · omega
  · have hNeg : margin + deltaM < 0 := by omega
    exact Int.mul_neg_of_pos_of_neg hPos hNeg

/-- Stratified Fiber Bundle bundling all four geometric invariants over a single
    layer-transition state. -/
structure Bundle (nWalls : Nat) where
  u1 : Mat2
  u2 : Mat2
  u3 : Mat2
  u4 : Mat2
  u3Inv : Mat2
  u4Inv : Mat2
  h3R : Mat2.mul u3Inv u3 = Mat2.id
  h3L : Mat2.mul u3 u3Inv = Mat2.id
  h4R : Mat2.mul u4Inv u4 = Mat2.id
  h4L : Mat2.mul u4 u4Inv = Mat2.id
  connU : Mat2
  connUInv : Mat2
  hConnInv : Mat2.mul connUInv connU = Mat2.id
  slotA : Mat2
  slotB : Mat2
  Wo : Mat2
  Wc : Mat2
  sigma : Mat2
  margin : Fin nWalls → Int
  deltaM : Fin nWalls → Int
  pertBound : Fin nWalls → Int

/-- Master Four-Shadow Unification Theorem:
    A flat, orthogonally slotted, metric-balanced, thick-margin stratified bundle
    simultaneously exhibits:
      (1) zero holonomy (path-independent parallel transport),
      (2) exact edit commutativity and order independence,
      (3) zero read-vs-control shear defect and commuting Gramians, and
      (4) zero chamber-crossing sign flips across every routing wall. -/
theorem four_shadow_unification {nWalls : Nat} (B : Bundle nWalls)
    (hFlat : wilsonPlaquette B.u1 B.u2 B.u3Inv B.u4Inv = Mat2.zero)
    (hOrthAB : Mat2.mul B.slotA B.slotB = Mat2.zero)
    (hOrthBA : Mat2.mul B.slotB B.slotA = Mat2.zero)
    (hBalO : B.Wo = B.sigma)
    (hBalC : B.Wc = B.sigma)
    (hThick : ∀ k, B.margin k > B.pertBound k)
    (hBound : ∀ k, -B.pertBound k ≤ B.deltaM k ∧ B.deltaM k ≤ B.pertBound k) :
    let eA := Mat2.mul (Mat2.mul B.connU B.slotA) B.connUInv
    let eB := Mat2.mul (Mat2.mul B.connU B.slotB) B.connUInv
    (Mat2.mul B.u1 B.u2 = Mat2.mul B.u4 B.u3) ∧
    (Mat2.comm eA eB = Mat2.zero ∧
      Mat2.mul (Mat2.add Mat2.id eA) (Mat2.add Mat2.id eB) =
        Mat2.mul (Mat2.add Mat2.id eB) (Mat2.add Mat2.id eA)) ∧
    (shearDefect B.Wo B.Wc = Mat2.zero ∧ Mat2.comm B.Wo B.Wc = Mat2.zero) ∧
    (∀ k, B.margin k + B.deltaM k > 0) := by
  intro eA eB
  have hHol : Mat2.mul B.u1 B.u2 = Mat2.mul B.u4 B.u3 :=
    (wilson_flat_iff_path_independent B.u1 B.u2 B.u3 B.u4 B.u3Inv B.u4Inv
      B.h3R B.h3L B.h4R B.h4L).mp hFlat
  have hComm : Mat2.comm eA eB = Mat2.zero :=
    flat_orthogonal_edits_commute B.connU B.connUInv B.slotA B.slotB
      B.hConnInv hOrthAB hOrthBA
  have hOrder :
      Mat2.mul (Mat2.add Mat2.id eA) (Mat2.add Mat2.id eB) =
        Mat2.mul (Mat2.add Mat2.id eB) (Mat2.add Mat2.id eA) :=
    sequential_edits_order_independent eA eB hComm
  have hShear : shearDefect B.Wo B.Wc = Mat2.zero ∧ Mat2.comm B.Wo B.Wc = Mat2.zero :=
    balanced_metric_zero_shear B.Wo B.Wc B.sigma hBalO hBalC
  have hChamb : ∀ k, B.margin k + B.deltaM k > 0 :=
    multi_wall_margin_invariant B.margin B.deltaM B.pertBound hThick hBound
  exact ⟨hHol, ⟨hComm, hOrder⟩, hShear, hChamb⟩

/-- Master Obstruction Theorem:
    Violating any one of flatness, slot orthogonality, metric balance, or thick
    chamber margin admits an explicit constructive failure of its corresponding shadow. -/
theorem four_shadow_obstruction :
    (∃ (u1 u2 u3 u4 u3Inv u4Inv : Mat2),
      wilsonPlaquette u1 u2 u3Inv u4Inv ≠ Mat2.zero ∧
      Mat2.mul u1 u2 ≠ Mat2.mul u4 u3) ∧
    (∃ (eA eB : Mat2),
      Mat2.comm eA eB ≠ Mat2.zero ∧
      Mat2.mul (Mat2.add Mat2.id eA) (Mat2.add Mat2.id eB) ≠
        Mat2.mul (Mat2.add Mat2.id eB) (Mat2.add Mat2.id eA)) ∧
    (∃ (Wo Wc : Mat2),
      shearDefect Wo Wc ≠ Mat2.zero ∧ Mat2.comm Wo Wc ≠ Mat2.zero) ∧
    (∃ (m dm : Int), m > 0 ∧ m + dm < 0) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · obtain ⟨u1, u2, u3, u4, u3Inv, u4Inv, _, _, _, _, hCurv, hNe⟩ :=
      curved_plaquette_obstruction
    exact ⟨u1, u2, u3, u4, u3Inv, u4Inv, hCurv, hNe⟩
  · obtain ⟨u, uInv, pA, pB, _, _, _, hC, hO⟩ := non_commuting_slot_obstruction
    exact ⟨Mat2.mul (Mat2.mul u pA) uInv, pB, hC, hO⟩
  · obtain ⟨Wo, Wc, _, _, hD, hC⟩ := unbalanced_metric_nonzero_shear
    exact ⟨Wo, Wc, hD, hC⟩
  · exact ⟨1, -2, by omega, by omega⟩

/-- Block-diagonal stratified connection `diag(fact, reason)` separating a flat
    fact/memory/safety fiber from an isolated non-Abelian reasoning fiber with
    zero cross-block coupling. -/
@[ext]
structure BlockDiag4 where
  fact : Mat2
  reason : Mat2
deriving DecidableEq, Repr

namespace BlockDiag4

def zero : BlockDiag4 := ⟨Mat2.zero, Mat2.zero⟩
def id : BlockDiag4 := ⟨Mat2.id, Mat2.id⟩

def mul (A B : BlockDiag4) : BlockDiag4 :=
  ⟨Mat2.mul A.fact B.fact, Mat2.mul A.reason B.reason⟩

def add (A B : BlockDiag4) : BlockDiag4 :=
  ⟨Mat2.add A.fact B.fact, Mat2.add A.reason B.reason⟩

def sub (A B : BlockDiag4) : BlockDiag4 :=
  ⟨Mat2.sub A.fact B.fact, Mat2.sub A.reason B.reason⟩

def comm (A B : BlockDiag4) : BlockDiag4 :=
  sub (mul A B) (mul B A)

def plaquette (u1 u2 u3Inv u4Inv : BlockDiag4) : BlockDiag4 :=
  ⟨wilsonPlaquette u1.fact u2.fact u3Inv.fact u4Inv.fact,
   wilsonPlaquette u1.reason u2.reason u3Inv.reason u4Inv.reason⟩

/-- Pure fact-fiber edit operator (vanishes on the reasoning block). -/
def factEdit (e : Mat2) : BlockDiag4 := ⟨e, Mat2.zero⟩

end BlockDiag4

/-- Block-diagonal Holonomy Isolation (Curvature):
    The fact-fiber Wilson plaquette and edit commutator depend solely on the
    fact block, completely isolated from arbitrary non-Abelian curvature in the
    reasoning block. -/
theorem block_holonomy_isolation
    (u1 u2 u3 u4 u3Inv u4Inv : BlockDiag4)
    (eA eB : Mat2)
    (h3R : Mat2.mul u3Inv.fact u3.fact = Mat2.id)
    (h3L : Mat2.mul u3.fact u3Inv.fact = Mat2.id)
    (h4R : Mat2.mul u4Inv.fact u4.fact = Mat2.id)
    (h4L : Mat2.mul u4.fact u4Inv.fact = Mat2.id)
    (hFlatFact : wilsonPlaquette u1.fact u2.fact u3Inv.fact u4Inv.fact = Mat2.zero)
    (hCommFact : Mat2.comm eA eB = Mat2.zero) :
    (BlockDiag4.plaquette u1 u2 u3Inv u4Inv).fact = Mat2.zero ∧
    Mat2.mul u1.fact u2.fact = Mat2.mul u4.fact u3.fact ∧
    BlockDiag4.comm (BlockDiag4.factEdit eA) (BlockDiag4.factEdit eB) = BlockDiag4.zero ∧
    BlockDiag4.mul (BlockDiag4.add BlockDiag4.id (BlockDiag4.factEdit eA))
      (BlockDiag4.add BlockDiag4.id (BlockDiag4.factEdit eB)) =
      BlockDiag4.mul (BlockDiag4.add BlockDiag4.id (BlockDiag4.factEdit eB))
        (BlockDiag4.add BlockDiag4.id (BlockDiag4.factEdit eA)) := by
  have hHol : Mat2.mul u1.fact u2.fact = Mat2.mul u4.fact u3.fact :=
    (wilson_flat_iff_path_independent
      u1.fact u2.fact u3.fact u4.fact u3Inv.fact u4Inv.fact
      h3R h3L h4R h4L).mp hFlatFact
  have hOrder :
      Mat2.mul (Mat2.add Mat2.id eA) (Mat2.add Mat2.id eB) =
        Mat2.mul (Mat2.add Mat2.id eB) (Mat2.add Mat2.id eA) :=
    sequential_edits_order_independent eA eB hCommFact
  refine ⟨hFlatFact, hHol, ?_, ?_⟩
  · unfold BlockDiag4.comm BlockDiag4.sub BlockDiag4.mul BlockDiag4.factEdit BlockDiag4.zero
    refine BlockDiag4.ext ?_ ?_
    · exact hCommFact
    · rfl
  · refine BlockDiag4.ext ?_ ?_
    · exact hOrder
    · simp [BlockDiag4.mul, BlockDiag4.add, BlockDiag4.id, BlockDiag4.factEdit, Mat2.mul, Mat2.add, Mat2.zero, Mat2.id]

/-- Constructive coexistence witness for Block-Diagonal Holonomy Isolation:
    A single block-diagonal connection `diag(U_flat, U_nonabelian)` keeps the
    fact/memory/safety fiber strictly flat with commuting edits while preserving
    strictly nonzero non-Abelian holonomy on the isolated reasoning fiber. -/
theorem block_holonomy_isolation_witness :
    ∃ (u1 u2 u3 u4 u3Inv u4Inv : BlockDiag4) (eA eB : Mat2),
      (BlockDiag4.plaquette u1 u2 u3Inv u4Inv).fact = Mat2.zero ∧
      Mat2.mul u1.fact u2.fact = Mat2.mul u4.fact u3.fact ∧
      BlockDiag4.comm (BlockDiag4.factEdit eA) (BlockDiag4.factEdit eB) = BlockDiag4.zero ∧
      (BlockDiag4.plaquette u1 u2 u3Inv u4Inv).reason ≠ Mat2.zero ∧
      Mat2.mul u1.reason u2.reason ≠ Mat2.mul u4.reason u3.reason := by
  let rot : Mat2 := ⟨0, -1, 1, 0⟩
  let rotInv : Mat2 := ⟨0, 1, -1, 0⟩
  let shear : Mat2 := ⟨1, 1, 0, 1⟩
  let shearInv : Mat2 := ⟨1, -1, 0, 1⟩
  let u1 : BlockDiag4 := ⟨Mat2.id, rot⟩
  let u2 : BlockDiag4 := ⟨Mat2.id, shear⟩
  let u3 : BlockDiag4 := ⟨Mat2.id, rot⟩
  let u4 : BlockDiag4 := ⟨Mat2.id, shear⟩
  let u3Inv : BlockDiag4 := ⟨Mat2.id, rotInv⟩
  let u4Inv : BlockDiag4 := ⟨Mat2.id, shearInv⟩
  let eA : Mat2 := ⟨1, 0, 0, 0⟩
  let eB : Mat2 := ⟨0, 0, 0, 1⟩
  refine ⟨u1, u2, u3, u4, u3Inv, u4Inv, eA, eB, ?_, ?_, ?_, ?_, ?_⟩
  · decide
  · decide
  · decide
  · decide
  · decide

end StratifiedBundle
