/-
  FrontierSciAuditProofs.lean
  Formal Lean 4.37.1 proofs supporting Track V3-11C:
    1. O(3) equivariance, scalar energy invariance, and H^1 = 0 closed-loop work conservation
       (plus explicit nonzero curl/work counterexample for non-conservative force fields).
    2. SMILES graph-isomorphism gauge invariance criterion & permutation-invariant pooling
       (plus explicit string-order sensitivity counterexample witness).
    3. OP-6B Fisher pullback orthogonal-frame invariance, zero-blind-spot positivity,
       and orthogonal active-site vs scaffold steering separation (plus shear bleed witness).

  Zero external library dependency (`import Init` only), integer arithmetic only,
  no proof escapes, no custom axioms.
-/

import Init

namespace FrontierSciAudit

/-- Exact 3-vector over `Int` (no floating-point rounding drift). -/
structure Vec3 where
  x : Int
  y : Int
  z : Int
deriving DecidableEq, Repr

/-- Exact 3x3 matrix over `Int` stored row-major. -/
structure Mat3 where
  r0 : Vec3
  r1 : Vec3
  r2 : Vec3
deriving DecidableEq, Repr

def Vec3.dot (u v : Vec3) : Int :=
  u.x * v.x + u.y * v.y + u.z * v.z

def Vec3.normSq (u : Vec3) : Int :=
  u.dot u

def Vec3.add (u v : Vec3) : Vec3 :=
  ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩

def Vec3.sub (u v : Vec3) : Vec3 :=
  ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩

def Vec3.scale (s : Int) (u : Vec3) : Vec3 :=
  ⟨s * u.x, s * u.y, s * u.z⟩

def Mat3.mulVec (m : Mat3) (v : Vec3) : Vec3 :=
  ⟨m.r0.dot v, m.r1.dot v, m.r2.dot v⟩

def Mat3.transpose (m : Mat3) : Mat3 :=
  ⟨⟨m.r0.x, m.r1.x, m.r2.x⟩,
   ⟨m.r0.y, m.r1.y, m.r2.y⟩,
   ⟨m.r0.z, m.r1.z, m.r2.z⟩⟩

def Mat3.mul (a b : Mat3) : Mat3 :=
  let bt := b.transpose
  ⟨⟨a.r0.dot bt.r0, a.r0.dot bt.r1, a.r0.dot bt.r2⟩,
   ⟨a.r1.dot bt.r0, a.r1.dot bt.r1, a.r1.dot bt.r2⟩,
   ⟨a.r2.dot bt.r0, a.r2.dot bt.r1, a.r2.dot bt.r2⟩⟩

def Mat3.id : Mat3 :=
  ⟨⟨1, 0, 0⟩, ⟨0, 1, 0⟩, ⟨0, 0, 1⟩⟩

/-- Exact orthogonality over `Int`: `q^T * q = I` (covers both `det = +1` and `det = -1`). -/
def IsOrthogonal (q : Mat3) : Prop :=
  q.transpose.mul q = Mat3.id

/-- Exact matrix-vector associativity: `(a * b) v = a (b v)`. -/
private theorem mat3_mul_mulVec (a b : Mat3) (v : Vec3) :
    (a.mul b).mulVec v = a.mulVec (b.mulVec v) := by
  cases a with | mk ar0 ar1 ar2 =>
  cases ar0; cases ar1; cases ar2
  cases b with | mk br0 br1 br2 =>
  cases br0; cases br1; cases br2
  cases v
  simp only [Mat3.mul, Mat3.mulVec, Mat3.transpose, Vec3.dot]
  congr 1 <;>
    simp only [Int.mul_add, Int.mul_comm, Int.mul_left_comm] <;>
    omega

/-- Exact identity action: `I v = v`. -/
private theorem mat3_id_mulVec (v : Vec3) : Mat3.id.mulVec v = v := by
  cases v
  simp only [Mat3.id, Mat3.mulVec, Vec3.dot]
  congr 1 <;> omega

/-- Exact adjoint identity: `⟨q u, v⟩ = ⟨u, q^T v⟩`. -/
private theorem dot_mulVec_adjoint (q : Mat3) (u v : Vec3) :
    (q.mulVec u).dot v = u.dot (q.transpose.mulVec v) := by
  cases q with | mk r0 r1 r2 =>
  cases r0; cases r1; cases r2
  cases u; cases v
  simp only [Vec3.dot, Mat3.mulVec, Mat3.transpose, Int.mul_add,
             Int.mul_comm, Int.mul_left_comm]
  omega

-- ============================================================================
-- Group A: O(3) Equivariance & H^1 = 0 Conservative Work Conservation
-- ============================================================================

/-- Theorem 1: Orthogonal transformations preserve the Euclidean inner product. -/
theorem dot3_orthogonal_invariant (q : Mat3) (hq : IsOrthogonal q) (u v : Vec3) :
    (q.mulVec u).dot (q.mulVec v) = u.dot v := by
  rw [dot_mulVec_adjoint, ← mat3_mul_mulVec, hq, mat3_id_mulVec]

/-- Theorem 2: Orthogonal transformations (rotations and reflections) preserve squared norm. -/
theorem normSq3_orthogonal_invariant (q : Mat3) (hq : IsOrthogonal q) (u : Vec3) :
    (q.mulVec u).normSq = u.normSq :=
  dot3_orthogonal_invariant q hq u u

/-- Pairwise harmonic potential `k * ||r_i - r_j||^2`. -/
def harmonicPairEnergy (k : Int) (ri rj : Vec3) : Int :=
  k * (ri.sub rj).normSq

/-- Linearity of `Mat3.mulVec` under subtraction. -/
private theorem mat3_mulVec_sub (q : Mat3) (u v : Vec3) :
    q.mulVec (u.sub v) = (q.mulVec u).sub (q.mulVec v) := by
  cases q with | mk r0 r1 r2 =>
  cases r0; cases r1; cases r2
  cases u; cases v
  simp only [Mat3.mulVec, Vec3.sub, Vec3.dot, Int.mul_sub]
  congr 1 <;> omega

/-- Linearity of `Mat3.mulVec` under scalar multiplication. -/
private theorem mat3_mulVec_scale (q : Mat3) (s : Int) (u : Vec3) :
    q.mulVec (u.scale s) = (q.mulVec u).scale s := by
  cases q with | mk r0 r1 r2 =>
  cases r0; cases r1; cases r2
  cases u
  simp only [Mat3.mulVec, Vec3.scale, Vec3.dot, Int.mul_add, Int.mul_left_comm]

/-- Theorem 3: Scalar pairwise harmonic energy is strictly `O(3)`-invariant. -/
theorem quadratic_energy_o3_invariant (q : Mat3) (hq : IsOrthogonal q)
    (k : Int) (ri rj : Vec3) :
    harmonicPairEnergy k (q.mulVec ri) (q.mulVec rj) = harmonicPairEnergy k ri rj := by
  simp only [harmonicPairEnergy, ← mat3_mulVec_sub, normSq3_orthogonal_invariant q hq]

/-- Exact negative gradient force of `harmonicPairEnergy`: `-2k * (r_i - r_j)`. -/
def harmonicPairForce (k : Int) (ri rj : Vec3) : Vec3 :=
  (ri.sub rj).scale (-2 * k)

/-- Theorem 4: Conservative pairwise force transforms equivariantly under all `q` in `O(3)`. -/
theorem conservative_force_o3_equivariant (q : Mat3) (k : Int) (ri rj : Vec3) :
    harmonicPairForce k (q.mulVec ri) (q.mulVec rj) =
      q.mulVec (harmonicPairForce k ri rj) := by
  simp only [harmonicPairForce, mat3_mulVec_scale, mat3_mulVec_sub]

/-- Discrete work along a sequence of positions under exact potential differences. -/
def discreteConservativeWork (E : Vec3 -> Int) : Vec3 -> List Vec3 -> Int
  | _, [] => 0
  | r0, r1 :: rest => -(E r1 - E r0) + discreteConservativeWork E r1 rest

/-- Theorem 5: Discrete conservative work telescopes to `E(start) - E(end)` (path-independent). -/
theorem discrete_path_work_telescopes (E : Vec3 -> Int) (start : Vec3) (path : List Vec3) :
    discreteConservativeWork E start path = E start - E (path.getLastD start) := by
  induction path generalizing start with
  | nil =>
      simp only [discreteConservativeWork, List.getLastD_nil]
      omega
  | cons r1 rest ih =>
      simp only [discreteConservativeWork, List.getLastD_cons]
      have h := ih r1
      omega

/-- Theorem 6: Closed-loop work of any conservative potential vanishes identically (`H^1 = 0`). -/
theorem closed_loop_conservative_work_zero (E : Vec3 -> Int) (start : Vec3)
    (loop : List Vec3) (hclosed : loop.getLastD start = start) :
    discreteConservativeWork E start loop = 0 := by
  rw [discrete_path_work_telescopes, hclosed]
  omega

/-- Non-conservative rotational field `F(x, y, z) = (-y, x, 0)` with constant curl `2`. -/
def rotationalField (r : Vec3) : Vec3 :=
  ⟨-r.y, r.x, 0⟩

/-- Midpoint-rule line-integral work along a list of directed edges. -/
def discreteSegmentWork (F : Vec3 -> Vec3) : Vec3 -> List Vec3 -> Int
  | _, [] => 0
  | r0, r1 :: rest => (F r0).dot (r1.sub r0) + discreteSegmentWork F r1 rest

/-- Theorem 7: Explicit non-conservative force witness yields nonzero closed-loop work `W = 1 != 0`. -/
theorem nonconservative_curl_nonzero_loop_witness :
    let p0 : Vec3 := ⟨0, 0, 0⟩
    let loop : List Vec3 := [⟨1, 0, 0⟩, ⟨1, 1, 0⟩, ⟨0, 1, 0⟩, p0]
    loop.getLastD p0 = p0 ∧ discreteSegmentWork rotationalField p0 loop ≠ 0 := by
  decide

-- ============================================================================
-- Group B: SMILES Graph-Isomorphism Gauge Invariance vs Order Sensitivity
-- ============================================================================

/-- Theorem 8: Any encoder factoring through a canonical graph invariant has zero gauge drift. -/
theorem invariant_encoder_zero_gauge_drift {S G : Type}
    (parse : S -> G) (phi : G -> Int) (s1 s2 : S)
    (hiso : parse s1 = parse s2) :
    phi (parse s1) - phi (parse s2) = 0 := by
  rw [hiso]
  omega

/-- Multiset sum-pool encoder over token feature lists. -/
def sumPool : List Int -> Int
  | [] => 0
  | x :: xs => x + sumPool xs

/-- Theorem 9: Sum-pooling is invariant under swapping any two adjacent atoms/tokens. -/
theorem permutation_sum_pool_gauge_invariant (prefixTokens : List Int) (a b : Int)
    (suffixTokens : List Int) :
    sumPool (prefixTokens ++ a :: b :: suffixTokens) =
      sumPool (prefixTokens ++ b :: a :: suffixTokens) := by
  induction prefixTokens with
  | nil =>
      simp only [List.nil_append, sumPool]
      omega
  | cons h t ih =>
      simp only [List.cons_append, sumPool, ih]

/-- Ordered-string linear encoder `f([a, b]) = 2a + b`, sensitive to atom enumeration order. -/
def orderedSmilesEncoder : List Int -> Int
  | [] => 0
  | [a] => a
  | a :: b :: _ => 2 * a + b

/-- Theorem 10: Explicit order-sensitive encoder breaks gauge invariance on `[1, 2]` vs `[2, 1]`. -/
theorem smiles_order_sensitive_counterexample :
    orderedSmilesEncoder [1, 2] ≠ orderedSmilesEncoder [2, 1] ∧
      sumPool [1, 2] = sumPool [2, 1] := by
  decide

/-- Equivalence relation witness for graph-isomorphism gauge classes defined by `parse s1 = parse s2`. -/
def GaugeEquiv {S G : Type} (parse : S -> G) (s1 s2 : S) : Prop :=
  parse s1 = parse s2

/-- Theorem 11: Gauge equivalence is reflexive, symmetric, and transitive. -/
theorem isomorphic_equivalence_reflexive_symmetric_transitive {S G : Type} (parse : S -> G) :
    (∀ s, GaugeEquiv parse s s) ∧
    (∀ s1 s2, GaugeEquiv parse s1 s2 -> GaugeEquiv parse s2 s1) ∧
    (∀ s1 s2 s3, GaugeEquiv parse s1 s2 -> GaugeEquiv parse s2 s3 -> GaugeEquiv parse s1 s3) :=
  ⟨fun _ => rfl, fun _ _ h => h.symm, fun _ _ _ h1 h2 => h1.trans h2⟩

-- ============================================================================
-- Group C: OP-6B Pullback Invariance & Orthogonal Steering Separation
-- ============================================================================

/-- Discrete weighted Fisher quadratic form `sum_i w_i * d_i^2`. -/
def fisherQuad : List (Int × Int) -> Int
  | [] => 0
  | (w, d) :: rest => w * (d * d) + fisherQuad rest

/-- Helper: integer squares are always non-negative. -/
private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.le_total 0 x with
  | inl hx => exact Int.mul_nonneg hx hx
  | inr hx =>
      have hneg : 0 ≤ -x := by omega
      have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
      have heq : (-x) * (-x) = x * x := by
        rw [Int.neg_mul_neg]
      omega

/-- Theorem 12: Discrete Fisher pullback quadratic form is non-negative when all weights >= 0. -/
theorem op6b_fisher_quad_nonneg (pairs : List (Int × Int))
    (hw : ∀ p, p ∈ pairs -> 0 ≤ p.1) :
    0 ≤ fisherQuad pairs := by
  induction pairs with
  | nil => simp only [fisherQuad]; omega
  | cons hd tl ih =>
      have hhead : 0 ≤ hd.1 := hw hd (List.mem_cons_self ..)
      have htail : 0 ≤ fisherQuad tl := ih (fun p hp => hw p (List.mem_cons_of_mem hd hp))
      have hsq : 0 ≤ hd.2 * hd.2 := int_sq_nonneg hd.2
      have hterm : 0 ≤ hd.1 * (hd.2 * hd.2) := Int.mul_nonneg hhead hsq
      simp only [fisherQuad]
      omega

/-- Theorem 13: Exact 3D OP-6B pullback invariance `(q d)^T (q F q^T) (q d) = d^T F d`. -/
theorem op6b_orthogonal_frame_invariant_3d (q f : Mat3) (hq : IsOrthogonal q) (d : Vec3) :
    let qd := q.mulVec d
    let qfqt := (q.mul f).mul q.transpose
    qd.dot (qfqt.mulVec qd) = d.dot (f.mulVec d) := by
  intro qd qfqt
  show (q.mulVec d).dot (((q.mul f).mul q.transpose).mulVec (q.mulVec d)) = d.dot (f.mulVec d)
  rw [mat3_mul_mulVec, mat3_mul_mulVec, dot_mulVec_adjoint]
  have hcancel : ∀ x : Vec3, q.transpose.mulVec (q.mulVec x) = x := by
    intro x
    rw [← mat3_mul_mulVec, hq, mat3_id_mulVec]
  rw [hcancel, hcancel]

/-- Helper: positive integer times zero-or-pos square equals zero iff the value is zero. -/
private theorem int_sq_eq_zero_iff (x : Int) : x * x = 0 ↔ x = 0 := by
  constructor
  · intro h
    cases Int.mul_eq_zero.mp h with
    | inl hx => exact hx
    | inr hx => exact hx
  · intro h
    rw [h]
    omega

/-- Theorem 14: On strictly positive Fisher support (`w_i > 0`), zero pullback iff all `d_i = 0`. -/
theorem op6b_zero_pullback_iff_zero_sensitivity (pairs : List (Int × Int))
    (hw : ∀ p, p ∈ pairs -> 0 < p.1) :
    fisherQuad pairs = 0 ↔ ∀ p, p ∈ pairs -> p.2 = 0 := by
  induction pairs with
  | nil =>
      constructor
      · intro _ p hp; cases hp
      · intro _; rfl
  | cons hd tl ih =>
      have hw_hd : 0 < hd.1 := hw hd (List.mem_cons_self ..)
      have hw_tl : ∀ p, p ∈ tl -> 0 < p.1 := fun p hp => hw p (List.mem_cons_of_mem hd hp)
      have hsq_nonneg : 0 ≤ hd.2 * hd.2 := int_sq_nonneg hd.2
      have hterm_nonneg : 0 ≤ hd.1 * (hd.2 * hd.2) := Int.mul_nonneg (by omega) hsq_nonneg
      have hrest_nonneg : 0 ≤ fisherQuad tl :=
        op6b_fisher_quad_nonneg tl (fun p hp => by have := hw_tl p hp; omega)
      simp only [fisherQuad]
      constructor
      · intro hzero p hp
        have h1 : hd.1 * (hd.2 * hd.2) = 0 := by omega
        have h2 : fisherQuad tl = 0 := by omega
        cases List.mem_cons.mp hp with
        | inl heq =>
            rw [heq]
            cases Int.mul_eq_zero.mp h1 with
            | inl hbad => omega
            | inr hsq0 => exact (int_sq_eq_zero_iff hd.2).mp hsq0
        | inr hmem =>
            exact (ih hw_tl).mp h2 p hmem
      · intro hall
        have hd0 : hd.2 = 0 := hall hd (List.mem_cons_self ..)
        have htl0 : fisherQuad tl = 0 :=
          (ih hw_tl).mpr (fun p hp => hall p (List.mem_cons_of_mem hd hp))
        rw [hd0, htl0]
        simp only [Int.mul_zero, Int.add_zero]

/-- Linearity of dot product over `h + alpha * u`. -/
private theorem dot_add_scale (v h u : Vec3) (alpha : Int) :
    v.dot (h.add (u.scale alpha)) = v.dot h + alpha * (v.dot u) := by
  cases v; cases h; cases u
  simp only [Vec3.dot, Vec3.add, Vec3.scale, Int.mul_add, Int.mul_left_comm]
  omega

/-- Theorem 15: Orthogonal active-site and scaffold control directions have zero cross-fiber bleed. -/
theorem orthogonal_steering_zero_bleed (h uActive vScaffold : Vec3) (alpha : Int)
    (horth : vScaffold.dot uActive = 0) :
    vScaffold.dot (h.add (uActive.scale alpha)) = vScaffold.dot h := by
  rw [dot_add_scale, horth]
  omega

/-- Theorem 16: Explicit non-orthogonal shear witness causes nonzero cross-fiber bleed. -/
theorem nonorthogonal_shear_causes_bleed_witness :
    let h : Vec3 := ⟨2, 3, 5⟩
    let uActive : Vec3 := ⟨1, 1, 0⟩
    let vScaffold : Vec3 := ⟨1, 0, 0⟩
    vScaffold.dot (h.add (uActive.scale 1)) - vScaffold.dot h = 1 := by
  decide

end FrontierSciAudit
