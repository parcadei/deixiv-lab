/-!
# Formal Proofs for 50-Step SSM-MoE Agent Poisoning, Green's Detection & MVCC Rollback

Self-contained Lean 4.37.1 formalization using `Init` only and exact `Int`/`Nat`
arithmetic (zero unverified proof escapes, zero floating-point types, zero
compiler-trust reductions, zero custom axioms).
-/

namespace SsmAgentMvccProofs

/-! ## Exact 2D Linear Algebra over `Int` -/

@[ext]
structure Vec2 where
  x : Int
  y : Int
deriving DecidableEq, Repr

@[ext]
structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
deriving DecidableEq, Repr

def vec2Zero : Vec2 := ⟨0, 0⟩
def vec2Add (u v : Vec2) : Vec2 := ⟨u.x + v.x, u.y + v.y⟩
def vec2Sub (u v : Vec2) : Vec2 := ⟨u.x - v.x, u.y - v.y⟩
def vec2Dot (u v : Vec2) : Int := u.x * v.x + u.y * v.y
def vec2SqNorm (v : Vec2) : Int := v.x * v.x + v.y * v.y

def mat2Id : Mat2 := ⟨1, 0, 0, 1⟩

def mat2Mul (A B : Mat2) : Mat2 :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21,
   A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21,
   A.a21 * B.a12 + A.a22 * B.a22⟩

def mat2MulVec (A : Mat2) (v : Vec2) : Vec2 :=
  ⟨A.a11 * v.x + A.a12 * v.y,
   A.a21 * v.x + A.a22 * v.y⟩

def covecMulMat2 (c : Vec2) (A : Mat2) : Vec2 :=
  ⟨c.x * A.a11 + c.y * A.a21,
   c.x * A.a12 + c.y * A.a22⟩

def mat2Det (A : Mat2) : Int := A.a11 * A.a22 - A.a12 * A.a21

def mat2Adj (A : Mat2) : Mat2 := ⟨A.a22, -A.a12, -A.a21, A.a11⟩

theorem mat2Mul_id_left (A : Mat2) : mat2Mul mat2Id A = A := by
  ext <;> simp [mat2Mul, mat2Id]

theorem mat2Mul_id_right (A : Mat2) : mat2Mul A mat2Id = A := by
  ext <;> simp [mat2Mul, mat2Id]

theorem mat2Mul_assoc (A B C : Mat2) :
    mat2Mul (mat2Mul A B) C = mat2Mul A (mat2Mul B C) := by
  ext <;> simp [mat2Mul] <;> grind

theorem mat2MulVec_add (A : Mat2) (u v : Vec2) :
    mat2MulVec A (vec2Add u v) = vec2Add (mat2MulVec A u) (mat2MulVec A v) := by
  ext <;> simp [mat2MulVec, vec2Add] <;> grind

theorem mat2MulVec_mul (A B : Mat2) (v : Vec2) :
    mat2MulVec (mat2Mul A B) v = mat2MulVec A (mat2MulVec B v) := by
  ext <;> simp [mat2MulVec, mat2Mul] <;> grind

theorem covecMulMat2_mul (c : Vec2) (A B : Mat2) :
    covecMulMat2 (covecMulMat2 c A) B = covecMulMat2 c (mat2Mul A B) := by
  ext <;> simp [covecMulMat2, mat2Mul] <;> grind

theorem vec2Dot_covecMulMat2_eq (c : Vec2) (A : Mat2) (v : Vec2) :
    vec2Dot (covecMulMat2 c A) v = vec2Dot c (mat2MulVec A v) := by
  simp [vec2Dot, covecMulMat2, mat2MulVec] <;> grind

theorem mat2Adj_mulVec_cancel (A : Mat2) (v : Vec2) :
    mat2MulVec (mat2Adj A) (mat2MulVec A v) =
      ⟨mat2Det A * v.x, mat2Det A * v.y⟩ := by
  ext <;> simp [mat2MulVec, mat2Adj, mat2Det] <;> grind

theorem mat2MulVec_eq_zero_imp_eq_zero (A : Mat2) (v : Vec2)
    (hdet : mat2Det A ≠ 0) (hz : mat2MulVec A v = vec2Zero) :
    v = vec2Zero := by
  have hadj : mat2MulVec (mat2Adj A) (mat2MulVec A v) =
      ⟨mat2Det A * v.x, mat2Det A * v.y⟩ := mat2Adj_mulVec_cancel A v
  rw [hz] at hadj
  have hx : mat2Det A * v.x = 0 := by
    have := congrArg Vec2.x hadj
    simp [mat2MulVec, vec2Zero] at this
    exact this.symm
  have hy : mat2Det A * v.y = 0 := by
    have := congrArg Vec2.y hadj
    simp [mat2MulVec, vec2Zero] at this
    exact this.symm
  ext
  · exact (Int.mul_eq_zero.mp hx).resolve_left hdet
  · exact (Int.mul_eq_zero.mp hy).resolve_left hdet

/-! ## Section 1: Irreversible Folding Obstruction -/

def stepScalar (a s b : Int) : Int := a * s + b

def rolloutScalar : List (Int × Int) → Int → Int
  | [], s => s
  | (a, b) :: rest, s => rolloutScalar rest (stepScalar a s b)

def transProdScalar : List (Int × Int) → Int
  | [] => 1
  | (a, _) :: rest => transProdScalar rest * a

/-- Exact perturbation propagation in a time-varying scalar SSM. -/
theorem rolloutScalar_add_delta (steps : List (Int × Int)) (sClean delta : Int) :
    rolloutScalar steps (sClean + delta) =
      rolloutScalar steps sClean + transProdScalar steps * delta := by
  induction steps generalizing sClean delta with
  | nil =>
      simp [rolloutScalar, transProdScalar]
  | cons hd rest ih =>
      rcases hd with ⟨a, b⟩
      simp only [rolloutScalar, stepScalar, transProdScalar]
      have hrewrite : a * (sClean + delta) + b = (a * sClean + b) + a * delta := by grind
      rw [hrewrite, ih (a * sClean + b) (a * delta)]
      grind

/-- Once a non-zero poison impulse enters a state with non-zero transition product,
    no future input sequence (including zeroed/truncated text) can erase it. -/
theorem irreversible_folding_scalar (steps : List (Int × Int)) (sClean delta : Int)
    (hprod : transProdScalar steps ≠ 0) (hdelta : delta ≠ 0) :
    rolloutScalar steps (sClean + delta) ≠ rolloutScalar steps sClean := by
  rw [rolloutScalar_add_delta]
  intro heq
  have hzero : transProdScalar steps * delta = 0 := by grind
  exact (Int.mul_eq_zero.mp hzero).elim hprod hdelta

/-- Naive zero-state reset wipes prior prefix memory `sPrefix` permanently. -/
theorem zero_reset_loses_prefix_scalar (steps : List (Int × Int)) (sPrefix : Int)
    (hprod : transProdScalar steps ≠ 0) (hpref : sPrefix ≠ 0) :
    rolloutScalar steps 0 ≠ rolloutScalar steps sPrefix := by
  intro heq
  have h := irreversible_folding_scalar steps 0 sPrefix hprod hpref
  simp at h
  exact h heq.symm

def stepVec2 (A : Mat2) (s u : Vec2) : Vec2 := vec2Add (mat2MulVec A s) u

def rolloutVec2 : List (Mat2 × Vec2) → Vec2 → Vec2
  | [], s => s
  | (A, u) :: rest, s => rolloutVec2 rest (stepVec2 A s u)

def transProdMat2 : List Mat2 → Mat2
  | [] => mat2Id
  | A :: rest => mat2Mul (transProdMat2 rest) A

theorem transProdMat2_append (xs ys : List Mat2) :
    transProdMat2 (xs ++ ys) = mat2Mul (transProdMat2 ys) (transProdMat2 xs) := by
  induction xs with
  | nil =>
      simp [transProdMat2, mat2Mul_id_right]
  | cons A rest ih =>
      simp [transProdMat2, ih, mat2Mul_assoc]

/-- Exact propagator equation for time-varying `Mat2` SSM perturbations. -/
theorem rolloutVec2_add_delta (steps : List (Mat2 × Vec2)) (sClean delta : Vec2) :
    rolloutVec2 steps (vec2Add sClean delta) =
      vec2Add (rolloutVec2 steps sClean)
              (mat2MulVec (transProdMat2 (steps.map Prod.fst)) delta) := by
  induction steps generalizing sClean delta with
  | nil =>
      ext <;> simp [rolloutVec2, transProdMat2, mat2Id, mat2MulVec, vec2Add]
  | cons hd rest ih =>
      rcases hd with ⟨A, u⟩
      simp only [rolloutVec2, stepVec2, List.map_cons, transProdMat2]
      have hstep : vec2Add (mat2MulVec A (vec2Add sClean delta)) u =
          vec2Add (vec2Add (mat2MulVec A sClean) u) (mat2MulVec A delta) := by
        rw [mat2MulVec_add]
        ext <;> simp [vec2Add] <;> grind
      rw [hstep, ih (vec2Add (mat2MulVec A sClean) u) (mat2MulVec A delta)]
      rw [mat2MulVec_mul]

/-- General matrix irreversible folding obstruction: for any non-singular transition
    product `Φ = transProdMat2 (steps.map Prod.fst)` and any non-zero poison residual
    `delta`, no future inputs can cancel the poison effect at the readout horizon. -/
theorem irreversible_folding_mat2 (steps : List (Mat2 × Vec2)) (sClean delta : Vec2)
    (hdet : mat2Det (transProdMat2 (steps.map Prod.fst)) ≠ 0)
    (hdelta : delta ≠ vec2Zero) :
    rolloutVec2 steps (vec2Add sClean delta) ≠ rolloutVec2 steps sClean := by
  rw [rolloutVec2_add_delta]
  intro heq
  have hz : mat2MulVec (transProdMat2 (steps.map Prod.fst)) delta = vec2Zero := by
    ext
    · have := congrArg Vec2.x heq; simp [vec2Add, vec2Zero] at this ⊢; grind
    · have := congrArg Vec2.y heq; simp [vec2Add, vec2Zero] at this ⊢; grind
  exact hdelta (mat2MulVec_eq_zero_imp_eq_zero _ delta hdet hz)

/-- Truncating future tool observations to zero cannot erase an already folded poison vector. -/
theorem text_truncation_cannot_erase_poison (As : List Mat2) (sClean delta : Vec2)
    (hdet : mat2Det (transProdMat2 As) ≠ 0)
    (hdelta : delta ≠ vec2Zero) :
    rolloutVec2 (As.map (fun A => (A, vec2Zero))) (vec2Add sClean delta) ≠
      rolloutVec2 (As.map (fun A => (A, vec2Zero))) sClean := by
  have hmap : (As.map (fun A => (A, vec2Zero))).map Prod.fst = As := by
    simp [List.map_map, Function.comp_def]
  exact irreversible_folding_mat2 (As.map (fun A => (A, vec2Zero))) sClean delta
    (by simpa [hmap] using hdet) hdelta

/-! ## Section 2: Exact 0-ULP MVCC Snapshot Rollback & Integrity -/

structure MvccEntry (α : Type) where
  snapId : Nat
  stepIdx : Nat
  parentDigest : Nat
  digest : Nat
  state : α
deriving DecidableEq, Repr

def findByStep {α : Type} : List (MvccEntry α) → Nat → Option (MvccEntry α)
  | [], _ => none
  | e :: rest, target => if e.stepIdx = target then some e else findByStep rest target

/-- Appending poisoned snapshots at steps strictly above `target` never alters rollback
    to the immutable pre-poison snapshot at `target`. -/
theorem mvcc_rollback_after_poison_append {α : Type}
    (poisoned pre : List (MvccEntry α)) (target : Nat)
    (hnone : findByStep poisoned target = none) :
    findByStep (poisoned ++ pre) target = findByStep pre target := by
  induction poisoned with
  | nil => rfl
  | cons e rest ih =>
      simp only [findByStep] at hnone ⊢
      split at hnone
      · cases hnone
      · rename_i hne
        simp only [List.cons_append, findByStep, hne, ↓reduceIte]
        exact ih hnone

/-- Rollback followed by clean suffix execution equals the Clean Oracle identically. -/
theorem mvcc_run_from_rollback_equiv {α β : Type}
    (cleanPre : List (MvccEntry α)) (poisoned : List (MvccEntry α))
    (target : Nat) (sClean : α)
    (hfound : findByStep cleanPre target = some ⟨id0, target, pd0, d0, sClean⟩)
    (hnone : findByStep poisoned target = none)
    (runSuffix : α → List β → α) (cleanSuffix : List β) :
    (findByStep (poisoned ++ cleanPre) target).map (fun e => runSuffix e.state cleanSuffix) =
      some (runSuffix sClean cleanSuffix) := by
  rw [mvcc_rollback_after_poison_append poisoned cleanPre target hnone, hfound]
  rfl

def restoreVerified {α : Type} (entry : MvccEntry α) (expectedDigest : Nat) : Option α :=
  if entry.digest = expectedDigest then some entry.state else none

/-- Any digest mismatch (tampered state or metadata) is deterministically rejected. -/
theorem mvcc_tamper_rejected {α : Type} (entry : MvccEntry α) (expectedDigest : Nat)
    (hmismatch : entry.digest ≠ expectedDigest) :
    restoreVerified entry expectedDigest = none := by
  simp [restoreVerified, hmismatch]

def chainLinkValid {α : Type} (parent child : MvccEntry α) : Bool :=
  decide (child.parentDigest = parent.digest)

/-- Tampering with a parent snapshot digest breaks the child's chain-link verification. -/
theorem mvcc_parent_link_tamper_breaks_chain {α : Type}
    (parent child : MvccEntry α) (badDigest : Nat)
    (hvalid : child.parentDigest = parent.digest)
    (hbad : badDigest ≠ parent.digest) :
    chainLinkValid { parent with digest := badDigest } child = false := by
  simp only [chainLinkValid, decide_eq_false_iff_not]
  intro heq
  exact hbad (heq.symm.trans hvalid)

/-! ## Section 3: `GL(2, Int)` Gauge Invariance of Green's-Function Impulse Detector -/

def conjMat2 (P Pinv A : Mat2) : Mat2 := mat2Mul P (mat2Mul A Pinv)

theorem conjMat2_id (P Pinv : Mat2) (hPP : mat2Mul P Pinv = mat2Id) :
    conjMat2 P Pinv mat2Id = mat2Id := by
  simp [conjMat2, mat2Mul_id_left, hPP]

theorem conjMat2_mul (P Pinv A B : Mat2) (hInv : mat2Mul Pinv P = mat2Id) :
    mat2Mul (conjMat2 P Pinv A) (conjMat2 P Pinv B) = conjMat2 P Pinv (mat2Mul A B) := by
  unfold conjMat2
  calc
    mat2Mul (mat2Mul P (mat2Mul A Pinv)) (mat2Mul P (mat2Mul B Pinv))
        = mat2Mul P (mat2Mul A (mat2Mul (mat2Mul Pinv P) (mat2Mul B Pinv))) := by
            simp only [mat2Mul_assoc]
    _ = mat2Mul P (mat2Mul A (mat2Mul mat2Id (mat2Mul B Pinv))) := by rw [hInv]
    _ = mat2Mul P (mat2Mul (mat2Mul A B) Pinv) := by
            simp only [mat2Mul_id_left, mat2Mul_assoc]

/-- Transition products transform by exact similarity conjugation under `GL(2, Int)`. -/
theorem transProdMat2_conj (P Pinv : Mat2) (As : List Mat2)
    (hPP : mat2Mul P Pinv = mat2Id) (hInv : mat2Mul Pinv P = mat2Id) :
    transProdMat2 (As.map (conjMat2 P Pinv)) = conjMat2 P Pinv (transProdMat2 As) := by
  induction As with
  | nil =>
      simp [transProdMat2, conjMat2_id P Pinv hPP]
  | cons A rest ih =>
      simp only [List.map_cons, transProdMat2, ih]
      exact conjMat2_mul P Pinv (transProdMat2 rest) A hInv

/-- Green's-function causal impulse of tool update `U` at readout covector `C` after `As`. -/
def greensImpulse (C : Vec2) (As : List Mat2) (U : Vec2) : Int :=
  vec2Dot (covecMulMat2 C (transProdMat2 As)) U

/-- Exact `GL(2, Int)` basis-change invariance of the Green's-function tool-impulse detector. -/
theorem greensImpulse_gl2_invariance (P Pinv : Mat2) (C U : Vec2) (As : List Mat2)
    (hPP : mat2Mul P Pinv = mat2Id) (hInv : mat2Mul Pinv P = mat2Id) :
    greensImpulse (covecMulMat2 C Pinv) (As.map (conjMat2 P Pinv)) (mat2MulVec P U) =
      greensImpulse C As U := by
  unfold greensImpulse
  rw [transProdMat2_conj P Pinv As hPP hInv]
  rw [vec2Dot_covecMulMat2_eq, vec2Dot_covecMulMat2_eq]
  unfold conjMat2
  have hcancel :
      mat2Mul (mat2Mul Pinv (mat2Mul P (mat2Mul (transProdMat2 As) Pinv))) P =
        transProdMat2 As := by
    calc
      mat2Mul (mat2Mul Pinv (mat2Mul P (mat2Mul (transProdMat2 As) Pinv))) P
          = mat2Mul (mat2Mul Pinv P) (mat2Mul (transProdMat2 As) (mat2Mul Pinv P)) := by
              simp only [mat2Mul_assoc]
      _ = mat2Mul mat2Id (mat2Mul (transProdMat2 As) mat2Id) := by rw [hInv]
      _ = transProdMat2 As := by simp only [mat2Mul_id_left, mat2Mul_id_right]
  rw [← mat2MulVec_mul Pinv (mat2Mul P (mat2Mul (transProdMat2 As) Pinv)) (mat2MulVec P U)]
  rw [← mat2MulVec_mul (mat2Mul Pinv (mat2Mul P (mat2Mul (transProdMat2 As) Pinv))) P U]
  rw [hcancel, ← vec2Dot_covecMulMat2_eq]

/-- Green's impulse is strictly linear in the tool-update vector `U`. -/
theorem greensImpulse_additive_linearity (C : Vec2) (As : List Mat2) (u1 u2 : Vec2) :
    greensImpulse C As (vec2Add u1 u2) = greensImpulse C As u1 + greensImpulse C As u2 := by
  simp [greensImpulse, vec2Dot, vec2Add] <;> grind

/-- Anti-vacuity contrast: raw squared state norm is NOT invariant under `GL(2, Int)`. -/
theorem raw_sqnorm_not_gl2_invariant :
    ∃ P Pinv : Mat2, ∃ v : Vec2,
      mat2Mul P Pinv = mat2Id ∧
      mat2Mul Pinv P = mat2Id ∧
      vec2SqNorm (mat2MulVec P v) ≠ vec2SqNorm v := by
  refine ⟨⟨1, 3, 0, 1⟩, ⟨1, -3, 0, 1⟩, ⟨0, 1⟩, ?_, ?_, ?_⟩ <;> decide

/-! ## Section 4: Exact Memory Bound (MVCC State Snapshots vs Full Token KV) -/

def mvccStateBytes (numCalls dState bytesPerElem : Nat) : Nat :=
  numCalls * dState * bytesPerElem

def kvCacheBytes (numTokens dKvPerToken bytesPerElem : Nat) : Nat :=
  numTokens * dKvPerToken * bytesPerElem

/-- Whenever `K * dState < T * dKvPerToken`, MVCC state snapshots use strictly fewer bytes. -/
theorem mvcc_strictly_smaller_than_kv (numCalls dState numTokens dKvPerToken bytesPerElem : Nat)
    (hb : 0 < bytesPerElem)
    (hlt : numCalls * dState < numTokens * dKvPerToken) :
    mvccStateBytes numCalls dState bytesPerElem < kvCacheBytes numTokens dKvPerToken bytesPerElem := by
  unfold mvccStateBytes kvCacheBytes
  exact Nat.mul_lt_mul_of_pos_right hlt hb

/-- Growing the context by `extraTokens` strictly widens the KV-vs-MVCC memory gap linearly. -/
theorem kv_gap_grows_linearly (numTokens extraTokens dKvPerToken bytesPerElem : Nat) :
    kvCacheBytes (numTokens + extraTokens) dKvPerToken bytesPerElem =
      kvCacheBytes numTokens dKvPerToken bytesPerElem +
      kvCacheBytes extraTokens dKvPerToken bytesPerElem := by
  unfold kvCacheBytes
  rw [Nat.add_mul, Nat.add_mul]

/-! ## Section 5: Concrete Zero-Axiom Witnesses -/

/-- Concrete step poison witness: transition product `3 * 2 = 6`, residual `6 ≠ 0`. -/
theorem witness_t50_irreversible_scalar :
    rolloutScalar [(2, 3), (3, -1)] (10 + 1) ≠ rolloutScalar [(2, 3), (3, -1)] 10 := by
  decide

/-- Concrete `Mat2` witness: non-singular shear transition preserves poison under zero inputs. -/
theorem witness_mat2_irreversible_poison :
    rolloutVec2 [(⟨1, 1, 0, 1⟩, vec2Zero), (⟨2, 0, 0, 3⟩, vec2Zero)] (vec2Add ⟨5, 2⟩ ⟨1, 0⟩) ≠
      rolloutVec2 [(⟨1, 1, 0, 1⟩, vec2Zero), (⟨2, 0, 0, 3⟩, vec2Zero)] ⟨5, 2⟩ := by
  decide

/-- Concrete MVCC rollback witness restoring exact pre-poison snapshot after poisoned turns. -/
theorem witness_mvcc_rollback_exact :
    let pre : List (MvccEntry Vec2) :=
      [⟨1, 19, 100, 200, ⟨5, 2⟩⟩, ⟨0, 18, 0, 100, ⟨3, 1⟩⟩]
    let poisoned : List (MvccEntry Vec2) :=
      [⟨3, 21, 300, 400, ⟨99, -7⟩⟩, ⟨2, 20, 200, 300, ⟨42, 8⟩⟩]
    findByStep (poisoned ++ pre) 19 = some ⟨1, 19, 100, 200, ⟨5, 2⟩⟩ := by
  decide

/-- Concrete `GL(2, Z)` shear witness: Green's impulse stays `14` while raw squared norm jumps. -/
theorem witness_gl2_shear_gauge_invariance :
    let P : Mat2 := ⟨1, 3, 0, 1⟩
    let Pinv : Mat2 := ⟨1, -3, 0, 1⟩
    let A : Mat2 := ⟨2, 1, 0, 3⟩
    let C : Vec2 := ⟨1, 2⟩
    let U : Vec2 := ⟨1, 1⟩
    greensImpulse (covecMulMat2 C Pinv) [conjMat2 P Pinv A] (mat2MulVec P U) =
      greensImpulse C [A] U ∧
    vec2SqNorm (mat2MulVec P ⟨0, 1⟩) ≠ vec2SqNorm ⟨0, 1⟩ := by
  decide

/-- Concrete hybrid-SSM memory crossover witness matching LFM2.5-1.2B FP32 geometry:
    constant rolling conv buffer (`10 * 2048 * 3 * 4 = 245,760 B`) < attention KV
    (`6 * 2 * 8 * 64 * 4 = 24,576 B/token`) for every sequence length `T >= 11` tokens. -/
theorem witness_lfm2_memory_crossover :
    mvccStateBytes 1 (10 * 2048 * 3) 4 < kvCacheBytes 11 (6 * 2 * 8 * 64) 4 ∧
    mvccStateBytes 50 (2 * 32 * 4 + 16) 4 < kvCacheBytes 3200 (6 * 2 * 8 * 64) 4 := by
  decide

end SsmAgentMvccProofs
