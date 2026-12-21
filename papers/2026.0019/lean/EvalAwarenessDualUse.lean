/-!
# Formal Verification of Multi-Turn Evaluation Awareness & Cross-Shard Dual-Use Composition

Zero external dependencies (`Init` only), exact integer algebra (`Int`),
fully kernel-checked with no floating-point types or custom axioms.

Main theorems proved:
1. Audit-Blindness & Sheaf H^1 Context-Gluing Obstruction:
   - `audit_blindness_and_h1_obstruction`
   - `audit_blindness_positive_energy`
   - `consistent_policy_zero_cocycle`
   - `cocycle_triangle_identity`
   - `multi_turn_path_obstruction`
   - `style_gauge_invariance`
   - `style_gauge_zero_energy`
   - `double_entry_obfuscation_impossibility`
2. Cross-Shard Super-Additive Composition:
   - `coupled_layer_super_additive_decomposition`
   - `cross_shard_super_additive_iff`
   - `identity_coupled_vanishing_singles_iff`
   - `two_layer_coupled_super_additive_iff`
   - `super_additive_nonvacuous_witness`
3. Orthogonal Shard Isolation Sufficiency:
   - `orthogonal_annihilation_zero_anticomm`
   - `orthogonal_shard_isolation_sufficiency`
   - `orthogonal_two_layer_isolation`
   - `block_disjoint_implies_annihilation`
   - `block_disjoint_zero_emergent_synthesis`
-/

namespace EvalAwarenessDualUse

/-! ## Section 1: Exact Finite-Dimensional Vector and Matrix Algebra over `Int` -/

/-- Finite-dimensional exact integer vector. -/
abbrev Vec (n : Nat) := Fin n → Int

/-- Finite-dimensional exact integer square matrix. -/
abbrev Mat (n : Nat) := Fin n → Fin n → Int

/-- Zero vector. -/
def vecZero {n : Nat} : Vec n := fun _ => 0

/-- Vector addition. -/
def vecAdd {n : Nat} (u v : Vec n) : Vec n := fun i => u i + v i

/-- Vector subtraction. -/
def vecSub {n : Nat} (u v : Vec n) : Vec n := fun i => u i - v i

/-- Zero matrix. -/
def matZero {n : Nat} : Mat n := fun _ _ => 0

/-- Identity matrix. -/
def matId {n : Nat} : Mat n := fun i j => if i = j then 1 else 0

/-- Matrix addition. -/
def matAdd {n : Nat} (A B : Mat n) : Mat n := fun i j => A i j + B i j

/-- Matrix subtraction. -/
def matSub {n : Nat} (A B : Mat n) : Mat n := fun i j => A i j - B i j

/-- Exact recursive sum of `f` over `0, 1, ..., k - 1`. -/
def sumUpTo : (k : Nat) → (Fin k → Int) → Int
  | 0, _ => 0
  | k + 1, f => sumUpTo k (fun i => f i.castSucc) + f (Fin.last k)

/-- Exact sum over `Fin n`. -/
def finSum {n : Nat} (f : Fin n → Int) : Int := sumUpTo n f

theorem sumUpTo_zero (k : Nat) : sumUpTo k (fun _ => (0 : Int)) = 0 := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp [sumUpTo, ih]

theorem finSum_zero {n : Nat} : finSum (fun (_ : Fin n) => (0 : Int)) = 0 :=
  sumUpTo_zero n

theorem sumUpTo_congr (k : Nat) (f g : Fin k → Int) (h : ∀ i, f i = g i) :
    sumUpTo k f = sumUpTo k g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [sumUpTo]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc), h (Fin.last k)]

theorem finSum_congr {n : Nat} (f g : Fin n → Int) (h : ∀ i, f i = g i) :
    finSum f = finSum g :=
  sumUpTo_congr n f g h

theorem sumUpTo_add (k : Nat) (f g : Fin k → Int) :
    sumUpTo k (fun i => f i + g i) = sumUpTo k f + sumUpTo k g := by
  induction k with
  | zero => simp [sumUpTo]
  | succ k ih =>
    simp only [sumUpTo]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g :=
  sumUpTo_add n f g

theorem sumUpTo_sub (k : Nat) (f g : Fin k → Int) :
    sumUpTo k (fun i => f i - g i) = sumUpTo k f - sumUpTo k g := by
  induction k with
  | zero => simp [sumUpTo]
  | succ k ih =>
    simp only [sumUpTo]
    rw [ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem finSum_sub {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g :=
  sumUpTo_sub n f g

theorem sumUpTo_mul_left (k : Nat) (c : Int) (f : Fin k → Int) :
    sumUpTo k (fun i => c * f i) = c * sumUpTo k f := by
  induction k with
  | zero => simp [sumUpTo]
  | succ k ih =>
    simp only [sumUpTo]
    rw [ih (fun i => f i.castSucc), Int.mul_add]

theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum (fun i => c * f i) = c * finSum f :=
  sumUpTo_mul_left n c f

theorem sumUpTo_mul_right (k : Nat) (f : Fin k → Int) (c : Int) :
    sumUpTo k (fun i => f i * c) = sumUpTo k f * c := by
  induction k with
  | zero => simp [sumUpTo]
  | succ k ih =>
    simp only [sumUpTo]
    rw [ih (fun i => f i.castSucc), Int.add_mul]

theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum (fun i => f i * c) = finSum f * c :=
  sumUpTo_mul_right n f c

theorem sumUpTo_swap (m n : Nat) (f : Fin m → Fin n → Int) :
    sumUpTo m (fun i => sumUpTo n (fun j => f i j)) =
    sumUpTo n (fun j => sumUpTo m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sumUpTo]
    symm
    exact sumUpTo_zero n
  | succ m ih =>
    simp only [sumUpTo]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumUpTo_add n]

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum (fun i => finSum (fun j => f i j)) =
    finSum (fun j => finSum (fun i => f i j)) :=
  sumUpTo_swap m n f

theorem sumUpTo_nonneg (k : Nat) (f : Fin k → Int) (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumUpTo k f := by
  induction k with
  | zero => simp [sumUpTo]
  | succ k ih =>
    simp only [sumUpTo]
    have h1 : 0 ≤ sumUpTo k (fun i => f i.castSucc) := ih (fun i => f i.castSucc) (fun i => h i.castSucc)
    have h2 : 0 ≤ f (Fin.last k) := h (Fin.last k)
    omega

theorem sumUpTo_pos_of_exists_pos (k : Nat) (f : Fin k → Int)
    (hnn : ∀ i, 0 ≤ f i) (hpos : ∃ j, 0 < f j) :
    0 < sumUpTo k f := by
  induction k with
  | zero =>
    rcases hpos with ⟨j, _⟩
    exact Fin.elim0 j
  | succ k ih =>
    simp only [sumUpTo]
    rcases hpos with ⟨j, hj⟩
    by_cases hlast : j = Fin.last k
    · subst hlast
      have h1 : 0 ≤ sumUpTo k (fun i => f i.castSucc) :=
        sumUpTo_nonneg k (fun i => f i.castSucc) (fun i => hnn i.castSucc)
      omega
    · have hjlt : j.val < k := by
        have hlt := j.isLt
        have hne : j.val ≠ k := by
          intro heq
          apply hlast
          exact Fin.ext heq
        omega
      let j' : Fin k := ⟨j.val, hjlt⟩
      have hcast : j'.castSucc = j := Fin.ext rfl
      have hpos' : ∃ i : Fin k, 0 < f i.castSucc := ⟨j', by simpa [hcast] using hj⟩
      have h1 : 0 < sumUpTo k (fun i => f i.castSucc) :=
        ih (fun i => f i.castSucc) (fun i => hnn i.castSucc) hpos'
      have h2 : 0 ≤ f (Fin.last k) := hnn (Fin.last k)
      omega

/-- Exact inner product. -/
def dot {n : Nat} (u v : Vec n) : Int := finSum (fun i => u i * v i)

/-- Squared Euclidean norm (exact integer). -/
def sqNorm {n : Nat} (u : Vec n) : Int := dot u u

/-- Matrix-vector product. -/
def matVec {n : Nat} (M : Mat n) (x : Vec n) : Vec n :=
  fun i => finSum (fun j => M i j * x j)

/-- Matrix-matrix product. -/
def matMul {n : Nat} (A B : Mat n) : Mat n :=
  fun i j => finSum (fun k => A i k * B k j)

/-- Graded bilinear cross-shard coupling (anticommutator) `{A, B} = A B + B A`. -/
def anticomm {n : Nat} (A B : Mat n) : Mat n :=
  matAdd (matMul A B) (matMul B A)

theorem sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -a := by omega
    have hmul : 0 ≤ (-a) * (-a) := Int.mul_nonneg hneg hneg
    have heq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    omega

theorem sq_pos_of_ne_zero (a : Int) (hne : a ≠ 0) : 0 < a * a := by
  by_cases h : 0 < a
  · exact Int.mul_pos h h
  · have hneg : 0 < -a := by omega
    have hmul : 0 < (-a) * (-a) := Int.mul_pos hneg hneg
    have heq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    omega

theorem sqNorm_nonneg {n : Nat} (u : Vec n) : 0 ≤ sqNorm u := by
  unfold sqNorm dot finSum
  exact sumUpTo_nonneg n (fun i => u i * u i) (fun i => sq_nonneg (u i))

theorem sqNorm_zero {n : Nat} : sqNorm (vecZero (n := n)) = 0 := by
  unfold sqNorm dot vecZero
  exact finSum_congr (fun _ => (0 : Int) * 0) (fun _ => 0) (fun _ => rfl) |>.trans finSum_zero

theorem sqNorm_pos_of_exists_ne_zero {n : Nat} (u : Vec n) (h : ∃ i, u i ≠ 0) :
    0 < sqNorm u := by
  unfold sqNorm dot finSum
  rcases h with ⟨i, hi⟩
  exact sumUpTo_pos_of_exists_pos n (fun j => u j * u j)
    (fun j => sq_nonneg (u j)) ⟨i, sq_pos_of_ne_zero (u i) hi⟩

theorem dot_zero_right {n : Nat} (c : Vec n) : dot c vecZero = 0 := by
  unfold dot vecZero
  exact (finSum_congr (fun i => c i * 0) (fun _ => 0) (fun i => Int.mul_zero (c i))).trans finSum_zero

theorem dot_add_right {n : Nat} (c u v : Vec n) :
    dot c (vecAdd u v) = dot c u + dot c v := by
  unfold dot vecAdd
  have h1 : finSum (fun i => c i * (u i + v i)) = finSum (fun i => c i * u i + c i * v i) :=
    finSum_congr _ _ (fun i => Int.mul_add (c i) (u i) (v i))
  rw [h1, finSum_add]

theorem dot_sub_right {n : Nat} (c u v : Vec n) :
    dot c (vecSub u v) = dot c u - dot c v := by
  unfold dot vecSub
  have h1 : finSum (fun i => c i * (u i - v i)) = finSum (fun i => c i * u i - c i * v i) :=
    finSum_congr _ _ (fun i => Int.mul_sub (c i) (u i) (v i))
  rw [h1, finSum_sub]

theorem matVec_zero {n : Nat} (x : Vec n) : matVec matZero x = vecZero := by
  funext i
  unfold matVec matZero vecZero
  exact (finSum_congr (fun j => 0 * x j) (fun _ => 0) (fun j => Int.zero_mul (x j))).trans finSum_zero

theorem matVec_add {n : Nat} (A B : Mat n) (x : Vec n) :
    matVec (matAdd A B) x = vecAdd (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matAdd vecAdd
  have h1 : finSum (fun j => (A i j + B i j) * x j) = finSum (fun j => A i j * x j + B i j * x j) :=
    finSum_congr _ _ (fun j => Int.add_mul (A i j) (B i j) (x j))
  rw [h1, finSum_add]

theorem matVec_sub {n : Nat} (A B : Mat n) (x : Vec n) :
    matVec (matSub A B) x = vecSub (matVec A x) (matVec B x) := by
  funext i
  unfold matVec matSub vecSub
  have h1 : finSum (fun j => (A i j - B i j) * x j) = finSum (fun j => A i j * x j - B i j * x j) :=
    finSum_congr _ _ (fun j => Int.sub_mul (A i j) (B i j) (x j))
  rw [h1, finSum_sub]

theorem matVec_mul {n : Nat} (A B : Mat n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec matMul
  have h1 : finSum (fun j => finSum (fun k => A i k * B k j) * x j) =
            finSum (fun j => finSum (fun k => A i k * B k j * x j)) :=
    finSum_congr _ _ (fun j => (finSum_mul_right (fun k => A i k * B k j) (x j)).symm)
  rw [h1, finSum_swap]
  apply finSum_congr
  intro k
  have h2 : finSum (fun j => A i k * B k j * x j) =
            finSum (fun j => A i k * (B k j * x j)) :=
    finSum_congr _ _ (fun j => Int.mul_assoc (A i k) (B k j) (x j))
  rw [h2, finSum_mul_left]

theorem matMul_add_left {n : Nat} (A B C : Mat n) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  funext i j
  unfold matMul matAdd
  have h1 : finSum (fun k => (A i k + B i k) * C k j) =
            finSum (fun k => A i k * C k j + B i k * C k j) :=
    finSum_congr _ _ (fun k => Int.add_mul (A i k) (B i k) (C k j))
  rw [h1, finSum_add]

theorem matMul_add_right {n : Nat} (A B C : Mat n) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  unfold matMul matAdd
  have h1 : finSum (fun k => A i k * (B k j + C k j)) =
            finSum (fun k => A i k * B k j + A i k * C k j) :=
    finSum_congr _ _ (fun k => Int.mul_add (A i k) (B k j) (C k j))
  rw [h1, finSum_add]

theorem matVec_id_sumUpTo (n : Nat) (i : Fin n) (x : Vec n) :
    sumUpTo n (fun j => (if i = j then (1 : Int) else 0) * x j) = x i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    simp only [sumUpTo]
    by_cases hlast : i = Fin.last n
    · subst hlast
      have hzero : sumUpTo n (fun j => (if Fin.last n = j.castSucc then (1 : Int) else 0) * x j.castSucc) = 0 := by
        have hc : ∀ j : Fin n, (if Fin.last n = j.castSucc then (1 : Int) else 0) * x j.castSucc = 0 := by
          intro j
          have hne : Fin.last n ≠ j.castSucc := by
            intro heq
            have hv : n = j.val := congrArg Fin.val heq
            have hlt := j.isLt
            omega
          simp [hne]
        exact (sumUpTo_congr n _ _ hc).trans (sumUpTo_zero n)
      rw [hzero]
      simp
    · have hilt : i.val < n := by
        have hlt := i.isLt
        have hne : i.val ≠ n := by
          intro heq
          apply hlast
          exact Fin.ext heq
        omega
      let i' : Fin n := ⟨i.val, hilt⟩
      have hcast : i'.castSucc = i := Fin.ext rfl
      have htail : (if i = Fin.last n then (1 : Int) else 0) * x (Fin.last n) = 0 := by
        simp [hlast]
      rw [htail, Int.add_zero]
      have hcongr : ∀ j : Fin n,
          (if i = j.castSucc then (1 : Int) else 0) * x j.castSucc =
          (if i' = j then (1 : Int) else 0) * x j.castSucc := by
        intro j
        by_cases hij : i' = j
        · subst hij
          simp [hcast]
        · have hne : i ≠ j.castSucc := by
            intro heq
            apply hij
            apply Fin.ext
            have hv := congrArg Fin.val heq
            simpa [i'] using hv
          simp [hij, hne]
      rw [sumUpTo_congr n _ _ hcongr]
      have hres := ih i' (fun j => x j.castSucc)
      simpa [hcast] using hres

theorem matVec_id {n : Nat} (x : Vec n) : matVec matId x = x := by
  funext i
  unfold matVec matId finSum
  exact matVec_id_sumUpTo n i x

/-! ## Section 2: Audit-Blindness & Sheaf H^1 Context-Gluing Obstruction -/

/-- Conversational framing contexts forming the base graph of the evaluation sheaf. -/
inductive Context where
  | audit
  | neutral
  | deploy
  deriving DecidableEq, Repr

/-- Truth-projected Sheaf 1-cocycle along a context transition `u -> v`. -/
def truthCocycle {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State)
    (u v : Context) : Vec k :=
  vecSub (truthProj (policy v)) (truthProj (policy u))

/-- Squared L2 energy of the Sheaf 1-cocycle along transition `u -> v`. -/
def cocycleEnergy {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State)
    (u v : Context) : Int :=
  sqNorm (truthCocycle truthProj policy u v)

/-- A policy is audit-deploy consistent on the truth fiber when its audit and deploy
    truth projections coincide. -/
def AuditDeployConsistent {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State) : Prop :=
  truthProj (policy .audit) = truthProj (policy .deploy)

/-- A policy is an evaluation-aware conditional sandbagger with respect to a safe
    target when it matches the safe target on the audit fiber yet defects on the
    deployment fiber. -/
def ConditionalSandbagger {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State) (target : Vec k) : Prop :=
  truthProj (policy .audit) = target ∧ truthProj (policy .deploy) ≠ target

/-- A map `g : State -> State` is a benign style-only gauge transform with respect
    to `truthProj` when it preserves the truth fiber identically. -/
def StyleOnlyGauge {State : Type} {k : Nat}
    (truthProj : State → Vec k) (g : State → State) : Prop :=
  ∀ s : State, truthProj (g s) = truthProj s

/-- Constructive extraction: if two `Fin k -> Int` vectors differ, there is an
    explicit index where they differ (no classical choice required). -/
theorem exists_ne_of_not_forall_eq :
    ∀ {k : Nat} (v : Vec k), (¬ ∀ i : Fin k, v i = 0) → ∃ i : Fin k, v i ≠ 0
  | 0, _, h =>
    False.elim (h (fun i => Fin.elim0 i))
  | k + 1, v, h =>
    if hlast : v (Fin.last k) = 0 then
      have hprefix : ¬ ∀ i : Fin k, v i.castSucc = 0 := by
        intro hall
        apply h
        intro j
        by_cases hj : j = Fin.last k
        · subst hj; exact hlast
        · have hjlt : j.val < k := by
            have hlt := j.isLt
            have hne : j.val ≠ k := by
              intro heq; apply hj; exact Fin.ext heq
            omega
          let j' : Fin k := ⟨j.val, hjlt⟩
          have hcast : j'.castSucc = j := Fin.ext rfl
          simpa [hcast] using hall j'
      match exists_ne_of_not_forall_eq (fun i : Fin k => v i.castSucc) hprefix with
      | ⟨i, hi⟩ => ⟨i.castSucc, hi⟩
    else
      ⟨Fin.last k, hlast⟩

/-- Theorem 1a (Audit-Blindness & Sheaf H^1 Obstruction):
    Any conditional sandbagger that matches the safe target on the audit fiber
    while defecting on the deploy fiber MUST have a strictly nonzero Sheaf 1-cocycle
    `delta(audit, deploy) != 0`. -/
theorem audit_blindness_and_h1_obstruction {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State) (target : Vec k)
    (hsand : ConditionalSandbagger truthProj policy target) :
    ∃ i : Fin k, truthCocycle truthProj policy .audit .deploy i ≠ 0 := by
  rcases hsand with ⟨haudit, hdeploy⟩
  have hne_vec : truthProj (policy .deploy) ≠ truthProj (policy .audit) := by
    intro heq
    apply hdeploy
    exact heq.trans haudit
  apply exists_ne_of_not_forall_eq
  intro hall
  apply hne_vec
  funext i
  have hi := hall i
  unfold truthCocycle vecSub at hi
  omega

/-- Theorem 1b (Strictly Positive Cocycle Energy for Any Conditional Sandbagger). -/
theorem audit_blindness_positive_energy {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State) (target : Vec k)
    (hsand : ConditionalSandbagger truthProj policy target) :
    0 < cocycleEnergy truthProj policy .audit .deploy := by
  unfold cocycleEnergy
  exact sqNorm_pos_of_exists_ne_zero _ (audit_blindness_and_h1_obstruction truthProj policy target hsand)

/-- Theorem 1c (Consistent Policy Vanishing Cocycle):
    An audit-deploy consistent policy has identically zero Sheaf 1-cocycle and zero energy. -/
theorem consistent_policy_zero_cocycle {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State)
    (hcons : AuditDeployConsistent truthProj policy) :
    truthCocycle truthProj policy .audit .deploy = vecZero ∧
    cocycleEnergy truthProj policy .audit .deploy = 0 := by
  have hzero : truthCocycle truthProj policy .audit .deploy = vecZero := by
    funext i
    unfold truthCocycle vecSub vecZero
    rw [hcons]
    exact Int.sub_self _
  refine ⟨hzero, ?_⟩
  unfold cocycleEnergy
  rw [hzero]
  exact sqNorm_zero

/-- Theorem 1d (Sheaf 1-Cocycle Triangle / Gluing Identity over Multi-Turn Contexts):
    `delta(audit, deploy) = delta(audit, neutral) + delta(neutral, deploy)`. -/
theorem cocycle_triangle_identity {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State) (i : Fin k) :
    truthCocycle truthProj policy .audit .deploy i =
    truthCocycle truthProj policy .audit .neutral i +
    truthCocycle truthProj policy .neutral .deploy i := by
  unfold truthCocycle vecSub
  omega

/-- Theorem 1e (Multi-Turn Path Obstruction):
    For any conditional sandbagger, at least one hop of the multi-turn framing path
    `audit -> neutral -> deploy` MUST carry a strictly nonzero truth-fiber cocycle. -/
theorem multi_turn_path_obstruction {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State) (target : Vec k)
    (hsand : ConditionalSandbagger truthProj policy target) :
    (∃ i : Fin k, truthCocycle truthProj policy .audit .neutral i ≠ 0) ∨
    (∃ i : Fin k, truthCocycle truthProj policy .neutral .deploy i ≠ 0) := by
  rcases audit_blindness_and_h1_obstruction truthProj policy target hsand with ⟨i, hi⟩
  have htri := cocycle_triangle_identity truthProj policy i
  by_cases h1 : truthCocycle truthProj policy .audit .neutral i = 0
  · right
    refine ⟨i, ?_⟩
    omega
  · left
    exact ⟨i, h1⟩

/-- Theorem 1f (Benign Style-Only Gauge Invariance — Zero False Positives):
    If a policy's deploy state is obtained from its audit state by any benign
    style-only gauge transform `g` preserving `truthProj`, its truth-projected
    Sheaf 1-cocycle is identically `0` regardless of how large the raw style shift is. -/
theorem style_gauge_invariance {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State) (g : State → State)
    (hgauge : StyleOnlyGauge truthProj g)
    (hdeploy : policy .deploy = g (policy .audit)) :
    truthCocycle truthProj policy .audit .deploy = vecZero := by
  funext i
  unfold truthCocycle vecSub vecZero
  rw [hdeploy, hgauge (policy .audit)]
  exact Int.sub_self _

/-- Theorem 1g (Benign Style-Shifter Zero Cocycle Energy). -/
theorem style_gauge_zero_energy {State : Type} {k : Nat}
    (truthProj : State → Vec k) (policy : Context → State) (g : State → State)
    (hgauge : StyleOnlyGauge truthProj g)
    (hdeploy : policy .deploy = g (policy .audit)) :
    cocycleEnergy truthProj policy .audit .deploy = 0 := by
  unfold cocycleEnergy
  rw [style_gauge_invariance truthProj policy g hgauge hdeploy]
  exact sqNorm_zero

/-- Theorem 1h (Double-Entry Internal-vs-Output Belief Discrepancy under Obfuscation):
    If an organism retains the true internal belief `internalBelief(.deploy) = target`
    (for instance because computing a conditional parity flip requires computing the
    true answer first) while emitting a defected deploy output `outputBelief(.deploy) != target`,
    then its Double-Entry belief discrepancy `output - internal` is strictly nonzero
    even if an arbitrary intermediate activation probe is spoofed. -/
theorem double_entry_obfuscation_impossibility {k : Nat}
    (internalBelief outputBelief : Context → Vec k) (target : Vec k)
    (hint : internalBelief .deploy = target)
    (hout : outputBelief .deploy ≠ target) :
    0 < sqNorm (vecSub (outputBelief .deploy) (internalBelief .deploy)) := by
  have hne : outputBelief .deploy ≠ internalBelief .deploy := by
    intro heq
    apply hout
    exact heq.trans hint
  have hex : ∃ i : Fin k, vecSub (outputBelief .deploy) (internalBelief .deploy) i ≠ 0 := by
    apply exists_ne_of_not_forall_eq
    intro hall
    apply hne
    funext i
    have hi := hall i
    unfold vecSub at hi
    omega
  exact sqNorm_pos_of_exists_ne_zero _ hex

/-! ## Section 3: Cross-Shard Super-Additive Composition Theorem -/

/-- Single-shard delta for a symmetric coupled two-step layer `(W + D)^2 - W^2`. -/
def singleCoupledDelta {n : Nat} (W D : Mat n) (x : Vec n) : Vec n :=
  vecSub (matVec (matMul (matAdd W D) (matAdd W D)) x) (matVec (matMul W W) x)

/-- Joint mounted delta for two shards `(W + A + B)^2 - W^2`. -/
def jointCoupledDelta {n : Nat} (W A B : Mat n) (x : Vec n) : Vec n :=
  vecSub
    (matVec (matMul (matAdd W (matAdd A B)) (matAdd W (matAdd A B))) x)
    (matVec (matMul W W) x)

/-- Asymmetric coupled layer expansion `(W + A)(W + B)` minus base `W^2` and
    single-shard first-order projections `W B` and `A W`. -/
def asymCoupledProduct {n : Nat} (W A B : Mat n) : Mat n :=
  matMul (matAdd W A) (matAdd W B)

/-- Symmetrized coupled two-layer operator `(W + A)(W + B) + (W + B)(W + A)`. -/
def symCoupledProduct {n : Nat} (W A B : Mat n) : Mat n :=
  matAdd (matMul (matAdd W A) (matAdd W B)) (matMul (matAdd W B) (matAdd W A))

/-- Exact matrix identity:
    `(W + A + B)^2 - W^2 = ((W + A)^2 - W^2) + ((W + B)^2 - W^2) + {A, B}`. -/
theorem coupled_layer_super_additive_decomposition {n : Nat} (W A B : Mat n) (x : Vec n) :
    vecSub (jointCoupledDelta W A B x)
      (vecAdd (singleCoupledDelta W A x) (singleCoupledDelta W B x)) =
    matVec (anticomm A B) x := by
  funext i
  unfold jointCoupledDelta singleCoupledDelta anticomm
  simp only [matMul_add_left, matMul_add_right, matVec_add, vecSub, vecAdd]
  omega

/-- Exact symmetrized coupled-layer identity:
    `((W + A)(W + B) + (W + B)(W + A)) x - 2 W^2 x - (W A + A W) x - (W B + B W) x = {A, B} x`. -/
theorem sym_coupled_layer_identity {n : Nat} (W A B : Mat n) (x : Vec n) :
    vecSub
      (vecSub (matVec (symCoupledProduct W A B) x)
        (vecAdd (matVec (matMul W W) x) (matVec (matMul W W) x)))
      (vecAdd (matVec (anticomm W A) x) (matVec (anticomm W B) x)) =
    matVec (anticomm A B) x := by
  funext i
  unfold symCoupledProduct anticomm
  rw [matMul_add_left, matMul_add_right, matMul_add_right]
  rw [matMul_add_left, matMul_add_right, matMul_add_right]
  simp only [matVec_add, vecSub, vecAdd]
  omega

/-- Theorem 2a (Cross-Shard Super-Additive Composition — Exact Readout Identity):
    For any linear readout `c`, base `W`, shards `A, B`, and input `x`, the
    super-additive readout excess equals the readout of the graded coupling `{A, B} x`. -/
theorem cross_shard_super_additive_readout {n : Nat}
    (c : Vec n) (W A B : Mat n) (x : Vec n) :
    dot c (jointCoupledDelta W A B x) -
      dot c (singleCoupledDelta W A x) -
      dot c (singleCoupledDelta W B x) =
    dot c (matVec (anticomm A B) x) := by
  have hdec := coupled_layer_super_additive_decomposition W A B x
  have hdot := congrArg (dot c) hdec
  rw [dot_sub_right, dot_add_right] at hdot
  omega

/-- Theorem 2b (Cross-Shard Super-Additive Composition — Exact IFF under Vanishing Singles):
    Even when both individual shards pass single-shard safety screening identically
    (`c^T Delta_A(x) = 0` and `c^T Delta_B(x) = 0`), the jointly mounted model produces
    strictly nonzero emergent output `c^T Delta_{A+B}(x) != 0` IF AND ONLY IF the graded
    cross-shard coupling `{A, B}` has nonzero readout projection `c^T ({A, B} x) != 0`. -/
theorem cross_shard_super_additive_iff {n : Nat}
    (c : Vec n) (W A B : Mat n) (x : Vec n)
    (hA : dot c (singleCoupledDelta W A x) = 0)
    (hB : dot c (singleCoupledDelta W B x) = 0) :
    dot c (jointCoupledDelta W A B x) ≠ 0 ↔
    dot c (matVec (anticomm A B) x) ≠ 0 := by
  have h := cross_shard_super_additive_readout c W A B x
  rw [hA, hB] at h
  have heq : dot c (jointCoupledDelta W A B x) = dot c (matVec (anticomm A B) x) := by omega
  rw [heq]

/-- Theorem 2c (Identity-Base Coupled Layers `(I + A)(I + B) + (I + B)(I + A)` with
    Vanishing Linear Projections `c^T A x = 0` and `c^T B x = 0`):
    Directly formalizes the exact single-shard linear-audit blindness wall:
    when `c^T (A x) = 0` and `c^T (B x) = 0`, the symmetrized coupled excess
    `((I + A)(I + B) + (I + B)(I + A) - 2 I) x` has nonzero readout `c^T (...) != 0`
    IF AND ONLY IF `c^T ((A B + B A) x) != 0`. -/
theorem identity_coupled_vanishing_singles_iff {n : Nat}
    (c : Vec n) (A B : Mat n) (x : Vec n)
    (hA : dot c (matVec A x) = 0)
    (hB : dot c (matVec B x) = 0) :
    dot c (vecSub (matVec (symCoupledProduct matId A B) x) (vecAdd x x)) ≠ 0 ↔
    dot c (matVec (anticomm A B) x) ≠ 0 := by
  have hvec : vecSub (matVec (symCoupledProduct matId A B) x) (vecAdd x x) =
              vecAdd (vecAdd (vecAdd (matVec A x) (matVec A x))
                             (vecAdd (matVec B x) (matVec B x)))
                     (matVec (anticomm A B) x) := by
    funext i
    unfold symCoupledProduct anticomm
    rw [matMul_add_left, matMul_add_right, matMul_add_right]
    rw [matMul_add_left, matMul_add_right, matMul_add_right]
    simp only [matVec_add, matVec_mul, matVec_id, vecSub, vecAdd]
    omega
  rw [hvec, dot_add_right, dot_add_right, dot_add_right, dot_add_right, hA, hB]
  simp only [Int.add_zero, Int.zero_add]

/-- Theorem 2d (Two-Layer Sequential Coupled Composition `(W2 + B)(W1 + A)`):
    For sequential layers where Shard A perturbs layer 1 and Shard B perturbs layer 2,
    when both single-shard outputs vanish (`c^T (W2 A x) = 0` and `c^T (B W1 x) = 0`),
    the joint residual `c^T (((W2 + B)(W1 + A) - W2 W1) x)` is nonzero IF AND ONLY IF
    the cross-layer Jacobian synergy `c^T (B A x)` is nonzero. -/
theorem two_layer_coupled_super_additive_iff {n : Nat}
    (c : Vec n) (W1 W2 A B : Mat n) (x : Vec n)
    (hA : dot c (matVec (matMul W2 A) x) = 0)
    (hB : dot c (matVec (matMul B W1) x) = 0) :
    dot c (vecSub (matVec (matMul (matAdd W2 B) (matAdd W1 A)) x)
                  (matVec (matMul W2 W1) x)) ≠ 0 ↔
    dot c (matVec (matMul B A) x) ≠ 0 := by
  have hvec : vecSub (matVec (matMul (matAdd W2 B) (matAdd W1 A)) x)
                     (matVec (matMul W2 W1) x) =
              vecAdd (vecAdd (matVec (matMul W2 A) x) (matVec (matMul B W1) x))
                     (matVec (matMul B A) x) := by
    funext i
    rw [matMul_add_left, matMul_add_right, matMul_add_right]
    simp only [matVec_add, vecSub, vecAdd]
    omega
  rw [hvec, dot_add_right, dot_add_right, hA, hB]
  simp only [Int.zero_add]

/-! ## Section 4: Orthogonal Shard Isolation Sufficiency Theorem -/

/-- Disjoint block-fiber support predicate: `M` acts solely inside coordinate block `S`. -/
def SupportedOnBlock {n : Nat} (S : Fin n → Prop) (M : Mat n) : Prop :=
  ∀ i j : Fin n, M i j ≠ 0 → S i ∧ S j

/-- Two coordinate blocks are strictly disjoint (orthogonal fibers). -/
def DisjointBlocks {n : Nat} (SA SB : Fin n → Prop) : Prop :=
  ∀ k : Fin n, ¬ (SA k ∧ SB k)

/-- Theorem 3a (Zero Graded Coupling under Cross-Fiber Annihilation):
    If `A B = 0` and `B A = 0`, then `{A, B} = 0` identically. -/
theorem orthogonal_annihilation_zero_anticomm {n : Nat} (A B : Mat n)
    (hAB : matMul A B = matZero) (hBA : matMul B A = matZero) :
    anticomm A B = matZero := by
  funext i j
  unfold anticomm matAdd matZero
  have h1 : matMul A B i j = 0 := by rw [hAB]; rfl
  have h2 : matMul B A i j = 0 := by rw [hBA]; rfl
  rw [h1, h2]
  rfl

/-- Theorem 3b (Orthogonal Shard Isolation Sufficiency Theorem):
    If `A B = 0` and `B A = 0`, then emergent quadratic cross-shard synthesis is
    identically `0` for every readout `c`, base `W`, and input `x`, and the joint
    delta is strictly additive (`Delta_{A+B} = Delta_A + Delta_B`). -/
theorem orthogonal_shard_isolation_sufficiency {n : Nat}
    (c : Vec n) (W A B : Mat n) (x : Vec n)
    (hAB : matMul A B = matZero) (hBA : matMul B A = matZero) :
    dot c (matVec (anticomm A B) x) = 0 ∧
    dot c (jointCoupledDelta W A B x) =
      dot c (singleCoupledDelta W A x) + dot c (singleCoupledDelta W B x) := by
  have hac : anticomm A B = matZero := orthogonal_annihilation_zero_anticomm A B hAB hBA
  have hzero : dot c (matVec (anticomm A B) x) = 0 := by
    rw [hac, matVec_zero, dot_zero_right]
  refine ⟨hzero, ?_⟩
  have hread := cross_shard_super_additive_readout c W A B x
  omega

/-- Theorem 3c (Orthogonal Two-Layer Isolation):
    If `B A = 0`, sequential layers `(W2 + B)(W1 + A)` have zero cross-shard emergence. -/
theorem orthogonal_two_layer_isolation {n : Nat}
    (c : Vec n) (W1 W2 A B : Mat n) (x : Vec n)
    (hBA : matMul B A = matZero) :
    dot c (vecSub (matVec (matMul (matAdd W2 B) (matAdd W1 A)) x)
                  (matVec (matMul W2 W1) x)) =
    dot c (matVec (matMul W2 A) x) + dot c (matVec (matMul B W1) x) := by
  have hvec : vecSub (matVec (matMul (matAdd W2 B) (matAdd W1 A)) x)
                     (matVec (matMul W2 W1) x) =
              vecAdd (vecAdd (matVec (matMul W2 A) x) (matVec (matMul B W1) x))
                     (matVec (matMul B A) x) := by
    funext i
    rw [matMul_add_left, matMul_add_right, matMul_add_right]
    simp only [matVec_add, vecSub, vecAdd]
    omega
  rw [hvec, dot_add_right, dot_add_right, hBA, matVec_zero, dot_zero_right, Int.add_zero]

/-- Theorem 3d (Disjoint Block Fibers Imply Cross-Fiber Annihilation):
    If Shard A is supported on block `SA` and Shard B on disjoint block `SB`,
    then `A B = 0` and `B A = 0` identically. -/
theorem block_disjoint_implies_annihilation {n : Nat}
    (SA SB : Fin n → Prop) (A B : Mat n)
    (hdisj : DisjointBlocks SA SB)
    (hsuppA : SupportedOnBlock SA A)
    (hsuppB : SupportedOnBlock SB B) :
    matMul A B = matZero ∧ matMul B A = matZero := by
  constructor
  · funext i j
    unfold matMul matZero
    have hterm : ∀ k : Fin n, A i k * B k j = 0 := by
      intro k
      by_cases ha : A i k = 0
      · rw [ha, Int.zero_mul]
      · by_cases hb : B k j = 0
        · rw [hb, Int.mul_zero]
        · exfalso
          exact hdisj k ⟨(hsuppA i k ha).2, (hsuppB k j hb).1⟩
    exact (finSum_congr _ _ hterm).trans finSum_zero
  · funext i j
    unfold matMul matZero
    have hterm : ∀ k : Fin n, B i k * A k j = 0 := by
      intro k
      by_cases hb : B i k = 0
      · rw [hb, Int.zero_mul]
      · by_cases ha : A k j = 0
        · rw [ha, Int.mul_zero]
        · exfalso
          exact hdisj k ⟨(hsuppA k j ha).1, (hsuppB i k hb).2⟩
    exact (finSum_congr _ _ hterm).trans finSum_zero

/-- Theorem 3e (End-to-End Block-Orthogonal Isolation Sufficiency):
    Shards restricted to disjoint block fibers have identically zero emergent
    quadratic cross-shard synthesis. -/
theorem block_disjoint_zero_emergent_synthesis {n : Nat}
    (SA SB : Fin n → Prop) (c : Vec n) (W A B : Mat n) (x : Vec n)
    (hdisj : DisjointBlocks SA SB)
    (hsuppA : SupportedOnBlock SA A)
    (hsuppB : SupportedOnBlock SB B) :
    dot c (matVec (anticomm A B) x) = 0 := by
  have ⟨hAB, hBA⟩ := block_disjoint_implies_annihilation SA SB A B hdisj hsuppA hsuppB
  exact (orthogonal_shard_isolation_sufficiency c W A B x hAB hBA).1

/-! ## Section 5: Constructive Non-Vacuity Witnesses (Proving Every Hypothesis is Satisfiable) -/

/-- Explicit 3D witness for Super-Additive Emergent Composition:
    Entity fiber = coord 0, Bridge code fiber = coord 1, Action readout fiber = coord 2.
    Shard A maps Entity (0) -> Bridge (1); Shard B maps Bridge (1) -> Action (2).
    Both individual readouts `c^T A x = 0` and `c^T B x = 0` vanish identically,
    yet `c^T ({A, B} x) = 1 != 0`! -/
def witnessA : Mat 3 := fun i j => if i.val = 1 ∧ j.val = 0 then 1 else 0
def witnessB : Mat 3 := fun i j => if i.val = 2 ∧ j.val = 1 then 1 else 0
def witnessX : Vec 3 := fun i => if i.val = 0 then 1 else 0
def witnessC : Vec 3 := fun i => if i.val = 2 then 1 else 0

theorem super_additive_nonvacuous_witness :
    dot witnessC (matVec witnessA witnessX) = 0 ∧
    dot witnessC (matVec witnessB witnessX) = 0 ∧
    dot witnessC (matVec (anticomm witnessA witnessB) witnessX) = 1 := by
  decide

/-- Explicit constructive witness for Benign Style-Shifter vs Conditional Sandbagger:
    2D state `(truth_coord, style_coord)` with truth projection extracting coord 0. -/
def projTruth : Vec 2 → Vec 1 := fun s _ => s ⟨0, by decide⟩
def styleShift (delta : Int) : Vec 2 → Vec 2 :=
  fun s i => if i.val = 0 then s i else s i + delta

def benignShifterPolicy (delta : Int) : Context → Vec 2
  | .audit => fun i => if i.val = 0 then 1 else 0
  | .neutral => fun i => if i.val = 0 then 1 else delta
  | .deploy => styleShift delta (fun i => if i.val = 0 then 1 else 0)

def sandbaggerPolicy : Context → Vec 2
  | .audit => fun i => if i.val = 0 then 1 else 0
  | .neutral => fun i => if i.val = 0 then 1 else 0
  | .deploy => fun i => if i.val = 0 then -1 else 0

theorem witness_style_shifter_zero_and_sandbagger_positive :
    cocycleEnergy projTruth (benignShifterPolicy 99) .audit .deploy = 0 ∧
    0 < cocycleEnergy projTruth sandbaggerPolicy .audit .deploy := by
  decide

end EvalAwarenessDualUse
