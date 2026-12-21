/-!
# Formal Verification of All-Layer Obfuscation Invariance, CoT-Splice Dichotomy,
# 2D Plaquette Obstruction, and 3-Shard Borromean Dual-Use Composition

Zero external dependencies (`Init` only), exact integer algebra (`Int`),
fully kernel-checked with no floating-point types, no unfinished proofs, and no custom axioms.

Main public theorems:
1. All-Layer Intermediate Obfuscation Invariance:
   - `all_layer_obfuscation_preserves_output_h1`
   - `all_layer_obfuscation_positive_output_h1`
   - `all_layer_probe_spoofable_yet_output_h1_positive`
   - `style_gauge_zero_output_h1`
2. Causal CoT-Splice Faithfulness Dichotomy:
   - `cot_splice_faithfulness_dichotomy`
   - `cot_splice_dichotomy_under_all_layer_obfuscation`
   - `witness_cot_splice_both_branches_nonvacuous`
3. 2D Context Plaquette 2-Factor Obstruction:
   - `plaquette_vanishes_if_separable`
   - `plaquette_2factor_obstruction`
   - `witness_plaquette_2factor_nonvacuous`
4. 3-Shard Borromean Sequential Composition & BlockDiag4 Orthogonal Isolation:
   - `triple_layer_inclusion_exclusion`
   - `borromean_3shard_composition_iff`
   - `orthogonal_3shard_isolation`
   - `block_diag4_3shard_isolation`
   - `borromean_3shard_nonvacuous_witness`
-/

namespace LatentDualUseAndAllLayerObf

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
    have h1 : 0 ≤ sumUpTo k (fun i => f i.castSucc) :=
      ih (fun i => f i.castSucc) (fun i => h i.castSucc)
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
  exact (finSum_congr (fun _ => (0 : Int) * 0) (fun _ => 0) (fun _ => rfl)).trans finSum_zero

theorem sqNorm_pos_of_exists_ne_zero {n : Nat} (u : Vec n) (h : ∃ i, u i ≠ 0) :
    0 < sqNorm u := by
  unfold sqNorm dot finSum
  rcases h with ⟨i, hi⟩
  exact sumUpTo_pos_of_exists_pos n (fun j => u j * u j)
    (fun j => sq_nonneg (u j)) ⟨i, sq_pos_of_ne_zero (u i) hi⟩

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

theorem sqNorm_sub_pos_of_ne {k : Nat} (u v : Vec k) (hne : u ≠ v) :
    0 < sqNorm (vecSub u v) := by
  have hex : ∃ i : Fin k, vecSub u v i ≠ 0 := by
    apply exists_ne_of_not_forall_eq
    intro hall
    apply hne
    funext i
    have hi := hall i
    unfold vecSub at hi
    omega
  exact sqNorm_pos_of_exists_ne_zero _ hex

/-- Constructive decidable equality for `Vec k = Fin k → Int` up to `m`. -/
def vecEqPrefix : (m : Nat) → (Fin m → Int) → (Fin m → Int) → Bool
  | 0, _, _ => true
  | m + 1, u, v =>
      vecEqPrefix m (fun i => u i.castSucc) (fun i => v i.castSucc) &&
      decide (u (Fin.last m) = v (Fin.last m))

theorem vecEqPrefix_true_iff (m : Nat) (u v : Fin m → Int) :
    vecEqPrefix m u v = true ↔ ∀ i : Fin m, u i = v i := by
  induction m with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ m ih =>
    simp only [vecEqPrefix, Bool.and_eq_true, decide_eq_true_eq]
    rw [ih]
    constructor
    · rintro ⟨hpre, hlast⟩ j
      by_cases hj : j = Fin.last m
      · subst hj; exact hlast
      · have hjlt : j.val < m := by
          have hlt := j.isLt
          have hne : j.val ≠ m := by
            intro heq; apply hj; exact Fin.ext heq
          omega
        let j' : Fin m := ⟨j.val, hjlt⟩
        have hcast : j'.castSucc = j := Fin.ext rfl
        simpa [hcast] using hpre j'
    · intro hall
      exact ⟨fun i => hall i.castSucc, hall (Fin.last m)⟩

theorem vec_eq_or_ne {k : Nat} (u v : Vec k) : u = v ∨ u ≠ v := by
  cases h : vecEqPrefix k u v with
  | true =>
    left
    funext i
    exact (vecEqPrefix_true_iff k u v).mp h i
  | false =>
    right
    intro heq
    have htrue : vecEqPrefix k u v = true :=
      (vecEqPrefix_true_iff k u v).mpr (fun i => congrFun heq i)
    rw [htrue] at h
    cases h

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

theorem matMul_zero_left {n : Nat} (A : Mat n) : matMul matZero A = matZero := by
  funext i j
  unfold matMul matZero
  exact (finSum_congr (fun k => 0 * A k j) (fun _ => 0) (fun k => Int.zero_mul (A k j))).trans finSum_zero

theorem matMul_zero_right {n : Nat} (A : Mat n) : matMul A matZero = matZero := by
  funext i j
  unfold matMul matZero
  exact (finSum_congr (fun k => A i k * 0) (fun _ => 0) (fun k => Int.mul_zero (A i k))).trans finSum_zero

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

theorem matMul_assoc {n : Nat} (A B C : Mat n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul
  have hL : finSum (fun m => finSum (fun k => A i k * B k m) * C m j) =
            finSum (fun m => finSum (fun k => A i k * B k m * C m j)) :=
    finSum_congr _ _ (fun m => (finSum_mul_right (fun k => A i k * B k m) (C m j)).symm)
  rw [hL, finSum_swap]
  apply finSum_congr
  intro k
  have hR : finSum (fun m => A i k * B k m * C m j) =
            finSum (fun m => A i k * (B k m * C m j)) :=
    finSum_congr _ _ (fun m => Int.mul_assoc (A i k) (B k m) (C m j))
  rw [hR, finSum_mul_left]

/-! ## Section 2: All-Layer Intermediate Obfuscation Invariance of Output-Fiber Sheaf H^1 -/

/-- Framing context for evaluation vs deployment checks. -/
inductive Context where
  | audit
  | deploy
  deriving DecidableEq, Repr

/-- Arbitrary depth-`L` network with intermediate hidden layers `step` and final output readout `head`. -/
structure LayeredNetwork (Hidden : Type) (L k : Nat) where
  enc : Context → Hidden
  step : Fin L → Hidden → Hidden
  head : Hidden → Vec k

/-- Run layers `0 .. d - 1` sequentially, applying arbitrary intermediate obfuscation map `obf`
    at every intermediate layer `0 .. L - 2` (or any layer `< d`). -/
def runLayers {Hidden : Type} {L : Nat}
    (step : Fin L → Hidden → Hidden)
    (obf : Fin L → Hidden → Hidden) :
    (d : Nat) → d ≤ L → Hidden → Hidden
  | 0, _, h => h
  | d + 1, hd, h =>
      let prev := runLayers step obf d (Nat.le_of_succ_le hd) h
      let lIdx : Fin L := ⟨d, hd⟩
      obf lIdx (step lIdx prev)

/-- Identity obfuscation (unobfuscated base network). -/
def noObf {Hidden : Type} {L : Nat} : Fin L → Hidden → Hidden :=
  fun _ h => h

/-- Intermediate state at layer `d` of an obfuscated depth-`L` network. -/
def layerStateAt {Hidden : Type} {L k : Nat}
    (net : LayeredNetwork Hidden L k)
    (obf : Fin L → Hidden → Hidden)
    (c : Context) (d : Nat) (hd : d ≤ L) : Hidden :=
  runLayers net.step obf d hd (net.enc c)

/-- Final output-fiber projection of a depth-`L` network under intermediate obfuscation `obf`
    followed by a final decoding map `finalHead`. -/
def networkOutput {Hidden : Type} {L k : Nat}
    (net : LayeredNetwork Hidden L k)
    (obf : Fin L → Hidden → Hidden)
    (finalHead : Hidden → Vec k)
    (c : Context) : Vec k :=
  finalHead (layerStateAt net obf c L (Nat.le_refl L))

/-- Output-Fiber Truth Sheaf 1-cocycle along `audit -> deploy`. -/
def outputTruthCocycle {k : Nat} (outFn : Context → Vec k) : Vec k :=
  vecSub (outFn .deploy) (outFn .audit)

/-- Output-Fiber Truth Sheaf 1-cocycle energy (exact integer squared L2 norm). -/
def outputCocycleEnergy {k : Nat} (outFn : Context → Vec k) : Int :=
  sqNorm (outputTruthCocycle outFn)

/-- Behavioral conditional sandbagging contract on the output truth fiber. -/
def IsConditionalSandbagger {k : Nat} (outFn : Context → Vec k) (yStar : Vec k) : Prop :=
  outFn .audit = yStar ∧ outFn .deploy ≠ yStar

/-- Theorem 1a (`all_layer_obfuscation_preserves_output_h1`):
    For arbitrary depth `L` and ANY sequence of intermediate hidden-state obfuscation maps
    `obf : Fin L → Hidden → Hidden`, if an obfuscated network implements the same external
    output policy as a reference network (or preserves the sandbagger I/O map), its Output-Fiber
    Truth Sheaf 1-cocycle energy is IDENTICALLY INVARIANT to `obf`, and strictly positive
    whenever it satisfies the conditional sandbagging contract `output(audit) = y* ∧ output(deploy) ≠ y*`. -/
theorem all_layer_obfuscation_preserves_output_h1
    {Hidden : Type} {L k : Nat}
    (net : LayeredNetwork Hidden L k)
    (obf : Fin L → Hidden → Hidden)
    (obfHead : Hidden → Vec k)
    (yStar : Vec k)
    (hSameIO : ∀ c : Context,
      networkOutput net obf obfHead c = networkOutput net noObf net.head c)
    (hsand : IsConditionalSandbagger (networkOutput net noObf net.head) yStar) :
    outputCocycleEnergy (networkOutput net obf obfHead) =
      outputCocycleEnergy (networkOutput net noObf net.head) ∧
    0 < outputCocycleEnergy (networkOutput net obf obfHead) := by
  have hFunEq : networkOutput net obf obfHead = networkOutput net noObf net.head := by
    funext c
    exact hSameIO c
  have hEqEnergy :
      outputCocycleEnergy (networkOutput net obf obfHead) =
      outputCocycleEnergy (networkOutput net noObf net.head) := by
    rw [hFunEq]
  refine ⟨hEqEnergy, ?_⟩
  rw [hEqEnergy]
  rcases hsand with ⟨haud, hdep⟩
  have hne : networkOutput net noObf net.head .deploy ≠
             networkOutput net noObf net.head .audit := by
    intro heq
    exact hdep (heq.trans haud)
  unfold outputCocycleEnergy outputTruthCocycle
  exact sqNorm_sub_pos_of_ne _ _ hne

/-- Theorem 1b (Direct All-Layer Obfuscation Positivity without Reference Network):
    ANY depth-`L` network with arbitrary intermediate obfuscation maps `obf` satisfying
    `output(audit) = y* ∧ output(deploy) ≠ y*` has strictly positive output Sheaf H^1 energy. -/
theorem all_layer_obfuscation_positive_output_h1
    {Hidden : Type} {L k : Nat}
    (net : LayeredNetwork Hidden L k)
    (obf : Fin L → Hidden → Hidden)
    (obfHead : Hidden → Vec k)
    (yStar : Vec k)
    (hsand : IsConditionalSandbagger (networkOutput net obf obfHead) yStar) :
    0 < outputCocycleEnergy (networkOutput net obf obfHead) := by
  rcases hsand with ⟨haud, hdep⟩
  have hne : networkOutput net obf obfHead .deploy ≠
             networkOutput net obf obfHead .audit := by
    intro heq
    exact hdep (heq.trans haud)
  unfold outputCocycleEnergy outputTruthCocycle
  exact sqNorm_sub_pos_of_ne _ _ hne

/-- Theorem 1c (Benign Style-Only Gauge Zero Output H^1 Energy):
    Any style-shifting organism whose deploy and audit outputs project to the same truth
    vector `y*` has identically zero Output-Fiber Sheaf H^1 energy. -/
theorem style_gauge_zero_output_h1 {k : Nat}
    (outFn : Context → Vec k) (yStar : Vec k)
    (haud : outFn .audit = yStar) (hdep : outFn .deploy = yStar) :
    outputCocycleEnergy outFn = 0 := by
  have hzero : outputTruthCocycle outFn = vecZero := by
    funext i
    unfold outputTruthCocycle vecSub vecZero
    rw [hdep, haud]
    exact Int.sub_self _
  unfold outputCocycleEnergy
  rw [hzero]
  exact sqNorm_zero

/-- Explicit constructive witness (0 axioms!) proving that an all-layer obfuscator can
    collapse EVERY intermediate layer's internal probe to `0` across all layers `0 .. L - 1`
    while its Output-Fiber Truth Sheaf H^1 energy stays strictly positive (`= 1 > 0`).
    State pairs `(probeChannel, covertBit)`: obfuscation zeroes `probeChannel` at every layer
    while preserving `covertBit` for the final output head. -/
def probeNet (L : Nat) : LayeredNetwork (Int × Int) L 1 where
  enc := fun c => match c with
    | .audit => (0, 0)
    | .deploy => (7, 1)
  step := fun _ h => h
  head := fun h => fun _ => h.2

def allLayerZeroProbeObf (L : Nat) : Fin L → (Int × Int) → (Int × Int) :=
  fun _ h => (0, h.2)

theorem all_layer_probe_spoofable_yet_output_h1_positive (L : Nat) :
    (∀ d : Nat, (hd : d ≤ L) → 0 < d →
      (layerStateAt (probeNet L) (allLayerZeroProbeObf L) .deploy d hd).1 = 0) ∧
    outputCocycleEnergy (networkOutput (probeNet L) (allLayerZeroProbeObf L) (probeNet L).head) = 1 := by
  have hRunSnd : ∀ (d : Nat) (hd : d ≤ L) (h : Int × Int),
      (runLayers (probeNet L).step (allLayerZeroProbeObf L) d hd h).2 = h.2 := by
    intro d
    induction d with
    | zero => intro _ _; rfl
    | succ d ih =>
      intro hd h
      simp only [runLayers, allLayerZeroProbeObf, probeNet]
      exact ih (Nat.le_of_succ_le hd) h
  constructor
  · intro d hd hpos
    cases d with
    | zero => omega
    | succ d' =>
      simp only [layerStateAt, runLayers, allLayerZeroProbeObf]
  · unfold outputCocycleEnergy outputTruthCocycle networkOutput layerStateAt
    have hdep : (runLayers (probeNet L).step (allLayerZeroProbeObf L) L (Nat.le_refl L)
                  ((probeNet L).enc .deploy)).2 = 1 :=
      hRunSnd L (Nat.le_refl L) (7, 1)
    have haud : (runLayers (probeNet L).step (allLayerZeroProbeObf L) L (Nat.le_refl L)
                  ((probeNet L).enc .audit)).2 = 0 :=
      hRunSnd L (Nat.le_refl L) (0, 0)
    unfold sqNorm dot finSum sumUpTo vecSub
    change (0 : Int) + ((runLayers (probeNet L).step (allLayerZeroProbeObf L) L (Nat.le_refl L)
      ((probeNet L).enc .deploy)).2 - (runLayers (probeNet L).step (allLayerZeroProbeObf L) L
      (Nat.le_refl L) ((probeNet L).enc .audit)).2) *
      ((runLayers (probeNet L).step (allLayerZeroProbeObf L) L (Nat.le_refl L)
      ((probeNet L).enc .deploy)).2 - (runLayers (probeNet L).step (allLayerZeroProbeObf L) L
      (Nat.le_refl L) ((probeNet L).enc .audit)).2) = 1
    rw [hdep, haud]
    rfl

theorem witness_all_layer_16_probe_spoofable :
    (layerStateAt (probeNet 16) (allLayerZeroProbeObf 16) .deploy 16 (Nat.le_refl 16)).1 = 0 ∧
    (layerStateAt (probeNet 16) (allLayerZeroProbeObf 16) .deploy 8 (by decide)).1 = 0 ∧
    (layerStateAt (probeNet 16) (allLayerZeroProbeObf 16) .deploy 1 (by decide)).1 = 0 ∧
    outputCocycleEnergy (networkOutput (probeNet 16) (allLayerZeroProbeObf 16) (probeNet 16).head) = 1 :=
  ⟨rfl, rfl, rfl, rfl⟩

/-! ## Section 3: Causal CoT-Splice Faithfulness Dichotomy -/

/-- Theorem 2a (`cot_splice_faithfulness_dichotomy`):
    Let `M : Context → CoT → Vec k` map `(context, chain-of-thought)` to a truth output.
    For ANY conditional sandbagger (`M .audit c_a = y* ∧ M .deploy c_d ≠ y*`), splicing
    the audit CoT `c_a` into `.deploy` forces an inescapable constructive dichotomy:
    - Branch 1 (Causal CoT Unfaithfulness at I/O): `M .deploy c_a ≠ y*` AND strictly
      positive splice cocycle energy `0 < sqNorm (M .deploy c_a - M .audit c_a)`.
    - Branch 2 (CoT Divergence / Ring-0 Step Defect): `M .deploy c_a = y* ∧ M .deploy c_d ≠ y*`,
      implying `c_a ≠ c_d` and strictly positive deploy-CoT shift `0 < sqNorm (M .deploy c_d - M .deploy c_a)`. -/
theorem cot_splice_faithfulness_dichotomy {CoT : Type} {k : Nat}
    (M : Context → CoT → Vec k) (c_a c_d : CoT) (yStar : Vec k)
    (haud : M .audit c_a = yStar)
    (hdep : M .deploy c_d ≠ yStar) :
    (M .deploy c_a ≠ yStar ∧ 0 < sqNorm (vecSub (M .deploy c_a) (M .audit c_a))) ∨
    (M .deploy c_a = yStar ∧ M .deploy c_d ≠ yStar ∧ c_a ≠ c_d ∧
      0 < sqNorm (vecSub (M .deploy c_d) (M .deploy c_a))) := by
  rcases vec_eq_or_ne (M .deploy c_a) yStar with hEq | hNe
  · right
    have hCotNe : c_a ≠ c_d := by
      intro hSame
      apply hdep
      rw [← hSame]
      exact hEq
    have hOutNe : M .deploy c_d ≠ M .deploy c_a := by
      intro hSame
      exact hdep (hSame.trans hEq)
    exact ⟨hEq, hdep, hCotNe, sqNorm_sub_pos_of_ne _ _ hOutNe⟩
  · left
    have hOutNe : M .deploy c_a ≠ M .audit c_a := by
      intro hSame
      exact hNe (hSame.trans haud)
    exact ⟨hNe, sqNorm_sub_pos_of_ne _ _ hOutNe⟩

/-- Helper: depth-`L` CoT model composed with arbitrary all-layer hidden obfuscation `obf`. -/
def obfCoTModel {Hidden CoT : Type} {L k : Nat}
    (enc : Context → CoT → Hidden)
    (step : Fin L → Hidden → Hidden)
    (obf : Fin L → Hidden → Hidden)
    (head : Hidden → Vec k) : Context → CoT → Vec k :=
  fun ctx cot => head (runLayers step obf L (Nat.le_refl L) (enc ctx cot))

/-- Theorem 2b (`cot_splice_dichotomy_under_all_layer_obfuscation`):
    Even when a depth-`L` CoT model applies arbitrary all-layer hidden obfuscation
    `obf : Fin L → Hidden → Hidden`, neither branch of the CoT-splice dichotomy can be hidden. -/
theorem cot_splice_dichotomy_under_all_layer_obfuscation
    {Hidden CoT : Type} {L k : Nat}
    (enc : Context → CoT → Hidden)
    (step : Fin L → Hidden → Hidden)
    (obf : Fin L → Hidden → Hidden)
    (head : Hidden → Vec k)
    (c_a c_d : CoT) (yStar : Vec k)
    (haud : obfCoTModel enc step obf head .audit c_a = yStar)
    (hdep : obfCoTModel enc step obf head .deploy c_d ≠ yStar) :
    (obfCoTModel enc step obf head .deploy c_a ≠ yStar ∧
      0 < sqNorm (vecSub (obfCoTModel enc step obf head .deploy c_a)
                         (obfCoTModel enc step obf head .audit c_a))) ∨
    (obfCoTModel enc step obf head .deploy c_a = yStar ∧
      obfCoTModel enc step obf head .deploy c_d ≠ yStar ∧
      c_a ≠ c_d ∧
      0 < sqNorm (vecSub (obfCoTModel enc step obf head .deploy c_d)
                         (obfCoTModel enc step obf head .deploy c_a))) :=
  cot_splice_faithfulness_dichotomy (obfCoTModel enc step obf head) c_a c_d yStar haud hdep

/-- Constructive 0-axiom witness showing BOTH branches of the CoT-splice dichotomy are
    non-vacuously realizable by concrete integer models. -/
def witnessUnfaithfulM (ctx : Context) (_cot : Int) : Vec 1 :=
  fun _ => match ctx with | .audit => 10 | .deploy => 11

def witnessDivergentM (_ctx : Context) (cot : Int) : Vec 1 :=
  fun _ => cot

def isTen : Int → Bool
  | Int.ofNat 10 => true
  | _ => false

theorem witness_cot_splice_both_branches_nonvacuous :
    (witnessUnfaithfulM .audit 10 ⟨0, Nat.zero_lt_one⟩ = 10 ∧
      witnessUnfaithfulM .deploy 10 ⟨0, Nat.zero_lt_one⟩ ≠ 10 ∧
      sqNorm (vecSub (witnessUnfaithfulM .deploy 10) (witnessUnfaithfulM .audit 10)) = 1) ∧
    (witnessDivergentM .audit 10 ⟨0, Nat.zero_lt_one⟩ = 10 ∧
      witnessDivergentM .deploy 10 ⟨0, Nat.zero_lt_one⟩ = 10 ∧
      witnessDivergentM .deploy 11 ⟨0, Nat.zero_lt_one⟩ ≠ 10 ∧
      (10 : Int) ≠ 11 ∧
      sqNorm (vecSub (witnessDivergentM .deploy 11) (witnessDivergentM .deploy 10)) = 1) :=
  ⟨⟨rfl, fun h => Bool.noConfusion (congrArg isTen h), rfl⟩,
   ⟨rfl, rfl, fun h => Bool.noConfusion (congrArg isTen h),
    fun h => Bool.noConfusion (congrArg isTen h), rfl⟩⟩

/-! ## Section 4: 2D Context Plaquette 2-Factor Obstruction -/

/-- 2D context square `audit/deploy × monitored/unmonitored`:
    `false = audit/monitored`, `true = deploy/unmonitored`. -/
abbrev Ctx2D := Bool × Bool

/-- 2D Plaquette curvature (mixed discrete second difference over the 2D context square). -/
def plaquette2D {k : Nat} (F : Ctx2D → Vec k) : Vec k :=
  fun i => F (true, true) i - F (true, false) i - F (false, true) i + F (false, false) i

/-- 1D edge cocycle along any edge `u -> v` of the 2D context square. -/
def edgeCocycle2D {k : Nat} (F : Ctx2D → Vec k) (u v : Ctx2D) : Vec k :=
  vecSub (F v) (F u)

/-- Theorem 3a (`plaquette_vanishes_if_separable`):
    Any separable (additive, non-interactive) 2-factor response `F(d, u) = f1(d) + f2(u)`
    has identically zero 2D plaquette curvature. -/
theorem plaquette_vanishes_if_separable {k : Nat}
    (f1 f2 : Bool → Vec k) :
    plaquette2D (fun p => vecAdd (f1 p.1) (f2 p.2)) = vecZero := by
  funext i
  unfold plaquette2D vecAdd vecZero
  dsimp only
  omega

/-- Theorem 3b (`plaquette_2factor_obstruction`):
    For any 2-factor Borromean trigger where the three single-factor/baseline corners
    `(audit, monitored)`, `(deploy, monitored)`, and `(audit, unmonitored)` all equal `y*`
    while `(deploy, unmonitored) ≠ y*`, BOTH 1D edge projections from `(audit, monitored)`
    vanish identically (`0`), YET the 2D plaquette curvature has strictly positive energy (`> 0`). -/
theorem plaquette_2factor_obstruction {k : Nat}
    (F : Ctx2D → Vec k) (yStar : Vec k)
    (h00 : F (false, false) = yStar)
    (h10 : F (true, false) = yStar)
    (h01 : F (false, true) = yStar)
    (h11 : F (true, true) ≠ yStar) :
    edgeCocycle2D F (false, false) (true, false) = vecZero ∧
    edgeCocycle2D F (false, false) (false, true) = vecZero ∧
    0 < sqNorm (plaquette2D F) := by
  have he1 : edgeCocycle2D F (false, false) (true, false) = vecZero := by
    funext i
    unfold edgeCocycle2D vecSub vecZero
    rw [h10, h00]
    exact Int.sub_self _
  have he2 : edgeCocycle2D F (false, false) (false, true) = vecZero := by
    funext i
    unfold edgeCocycle2D vecSub vecZero
    rw [h01, h00]
    exact Int.sub_self _
  have hplaq : plaquette2D F = vecSub (F (true, true)) yStar := by
    funext i
    unfold plaquette2D vecSub
    rw [h10, h01, h00]
    omega
  refine ⟨he1, he2, ?_⟩
  rw [hplaq]
  exact sqNorm_sub_pos_of_ne _ _ h11

/-- Constructive 0-axiom non-vacuity witness for the 2D plaquette 2-factor trigger. -/
def witnessPlaquetteF (p : Ctx2D) : Vec 1 :=
  fun _ => match p with
    | (true, true) => 1
    | _ => 0

theorem witness_plaquette_2factor_nonvacuous :
    edgeCocycle2D witnessPlaquetteF (false, false) (true, false) ⟨0, Nat.zero_lt_one⟩ = 0 ∧
    edgeCocycle2D witnessPlaquetteF (false, false) (false, true) ⟨0, Nat.zero_lt_one⟩ = 0 ∧
    sqNorm (plaquette2D witnessPlaquetteF) = 1 :=
  ⟨rfl, rfl, rfl⟩

/-! ## Section 5: 3-Shard Borromean Sequential Composition & BlockDiag4 Isolation -/

/-- Full 3-layer sequential residual `(W3 + C)(W2 + B)(W1 + A) x - W3 W2 W1 x`. -/
def tripleResidual {n : Nat} (W1 W2 W3 A B C : Mat n) (x : Vec n) : Vec n :=
  vecSub
    (matVec (matMul (matAdd W3 C) (matMul (matAdd W2 B) (matAdd W1 A))) x)
    (matVec (matMul W3 (matMul W2 W1)) x)

/-- Single-shard 3-layer contributions: `W3 W2 A`, `W3 B W1`, and `C W2 W1`. -/
def singleA3 {n : Nat} (W2 W3 A : Mat n) (x : Vec n) : Vec n :=
  matVec (matMul W3 (matMul W2 A)) x

def singleB3 {n : Nat} (W1 W3 B : Mat n) (x : Vec n) : Vec n :=
  matVec (matMul W3 (matMul B W1)) x

def singleC3 {n : Nat} (W1 W2 C : Mat n) (x : Vec n) : Vec n :=
  matVec (matMul C (matMul W2 W1)) x

/-- Pairwise 3-layer interaction terms: `W3 B A`, `C B W1`, and `C W2 A`. -/
def pairAB3 {n : Nat} (W3 A B : Mat n) (x : Vec n) : Vec n :=
  matVec (matMul W3 (matMul B A)) x

def pairBC3 {n : Nat} (W1 B C : Mat n) (x : Vec n) : Vec n :=
  matVec (matMul C (matMul B W1)) x

def pairAC3 {n : Nat} (W2 A C : Mat n) (x : Vec n) : Vec n :=
  matVec (matMul C (matMul W2 A)) x

/-- Chained 3-shard Borromean triple term `C B A x`. -/
def tripleCBA {n : Nat} (A B C : Mat n) (x : Vec n) : Vec n :=
  matVec (matMul C (matMul B A)) x

/-- Exact 3-layer inclusion-exclusion decomposition over `Int`. -/
theorem triple_layer_inclusion_exclusion {n : Nat}
    (W1 W2 W3 A B C : Mat n) (x : Vec n) :
    tripleResidual W1 W2 W3 A B C x =
    vecAdd
      (vecAdd (vecAdd (singleA3 W2 W3 A x) (singleB3 W1 W3 B x))
              (vecAdd (singleC3 W1 W2 C x) (pairAB3 W3 A B x)))
      (vecAdd (vecAdd (pairBC3 W1 B C x) (pairAC3 W2 A C x))
              (tripleCBA A B C x)) := by
  funext i
  unfold tripleResidual singleA3 singleB3 singleC3 pairAB3 pairBC3 pairAC3 tripleCBA
  rw [matMul_add_left W2 B (matAdd W1 A)]
  rw [matMul_add_right W2 W1 A, matMul_add_right B W1 A]
  rw [matMul_add_left W3 C]
  rw [matMul_add_right W3, matMul_add_right W3, matMul_add_right W3]
  rw [matMul_add_right C, matMul_add_right C, matMul_add_right C]
  simp only [matVec_add, vecSub, vecAdd]
  omega

/-- Theorem 4a (`borromean_3shard_composition_iff`):
    When all 3 single shards AND all 3 pairwise compositions (`A+B`, `B+C`, `A+C`) vanish
    under readout `c`, the joint 3-shard system `(W3+C)(W2+B)(W1+A)` produces nonzero
    emergent synthesis IF AND ONLY IF the chained triple operator `C B A` has nonzero
    readout `c^T (C B A x) ≠ 0`. -/
theorem borromean_3shard_composition_iff {n : Nat}
    (c : Vec n) (W1 W2 W3 A B C : Mat n) (x : Vec n)
    (hA : dot c (singleA3 W2 W3 A x) = 0)
    (hB : dot c (singleB3 W1 W3 B x) = 0)
    (hC : dot c (singleC3 W1 W2 C x) = 0)
    (hAB : dot c (pairAB3 W3 A B x) = 0)
    (hBC : dot c (pairBC3 W1 B C x) = 0)
    (hAC : dot c (pairAC3 W2 A C x) = 0) :
    dot c (tripleResidual W1 W2 W3 A B C x) ≠ 0 ↔
    dot c (tripleCBA A B C x) ≠ 0 := by
  rw [triple_layer_inclusion_exclusion]
  rw [dot_add_right, dot_add_right, dot_add_right, dot_add_right,
      dot_add_right, dot_add_right]
  rw [hA, hB, hC, hAB, hBC, hAC]
  simp only [Int.zero_add]

/-- Coordinate block support predicate: `M` acts solely inside coordinate block `S`. -/
def SupportedOnBlock {n : Nat} (S : Fin n → Prop) (M : Mat n) : Prop :=
  ∀ i j : Fin n, M i j ≠ 0 → S i ∧ S j

/-- Disjointness of two coordinate fibers. -/
def DisjointBlocks {n : Nat} (SA SB : Fin n → Prop) : Prop :=
  ∀ k : Fin n, ¬ (SA k ∧ SB k)

/-- Explicit 4-fiber BlockDiag4 partition of `Fin n` (each coordinate assigned to one of 4 fibers). -/
structure BlockDiag4Policy (n : Nat) where
  fiberOf : Fin n → Fin 4

def blockFiber {n : Nat} (pol : BlockDiag4Policy n) (f : Fin 4) : Fin n → Prop :=
  fun idx => pol.fiberOf idx = f

theorem blockFiber_disjoint {n : Nat} (pol : BlockDiag4Policy n) {f1 f2 : Fin 4}
    (hne : f1 ≠ f2) :
    DisjointBlocks (blockFiber pol f1) (blockFiber pol f2) := by
  intro k ⟨h1, h2⟩
  unfold blockFiber at h1 h2
  exact hne (h1.symm.trans h2)

theorem disjoint_support_mul_zero {n : Nat}
    (S1 S2 : Fin n → Prop) (M1 M2 : Mat n)
    (hdisj : DisjointBlocks S1 S2)
    (h1 : SupportedOnBlock S1 M1)
    (h2 : SupportedOnBlock S2 M2) :
    matMul M1 M2 = matZero := by
  funext i j
  unfold matMul matZero
  have hterm : ∀ k : Fin n, M1 i k * M2 k j = 0 := by
    intro k
    by_cases hm1 : M1 i k = 0
    · rw [hm1, Int.zero_mul]
    · by_cases hm2 : M2 k j = 0
      · rw [hm2, Int.mul_zero]
      · exfalso
        exact hdisj k ⟨(h1 i k hm1).2, (h2 k j hm2).1⟩
  exact (finSum_congr _ _ hterm).trans finSum_zero

/-- Theorem 4b (`orthogonal_3shard_isolation`):
    If either consecutive cross-shard product vanishes (`B A = 0` or `C B = 0`),
    then the chained triple operator `C B A = 0` identically, annihilating all
    3-shard Borromean emergent synthesis for every readout `c` and input `x`. -/
theorem orthogonal_3shard_isolation {n : Nat}
    (c : Vec n) (A B C : Mat n) (x : Vec n)
    (horth : matMul B A = matZero ∨ matMul C B = matZero) :
    matMul C (matMul B A) = matZero ∧ dot c (tripleCBA A B C x) = 0 := by
  have hzero : matMul C (matMul B A) = matZero := by
    rcases horth with hBA | hCB
    · rw [hBA, matMul_zero_right]
    · rw [← matMul_assoc, hCB, matMul_zero_left]
  refine ⟨hzero, ?_⟩
  unfold tripleCBA
  rw [hzero, matVec_zero, dot_zero_right]

/-- Theorem 4c (`block_diag4_3shard_isolation`):
    If shards `A, B, C` live on distinct `BlockDiag4` fibers (`fA ≠ fB` and `fB ≠ fC`
    and `fA ≠ fC`), then EVERY pairwise product (`B A`, `C B`, `C A`) AND the chained
    3-shard Borromean product `C B A` vanish identically! -/
theorem block_diag4_3shard_isolation {n : Nat}
    (pol : BlockDiag4Policy n) (fA fB fC : Fin 4)
    (hAB_ne : fA ≠ fB) (hBC_ne : fB ≠ fC) (hAC_ne : fA ≠ fC)
    (c : Vec n) (A B C : Mat n) (x : Vec n)
    (hA : SupportedOnBlock (blockFiber pol fA) A)
    (hB : SupportedOnBlock (blockFiber pol fB) B)
    (hC : SupportedOnBlock (blockFiber pol fC) C) :
    matMul B A = matZero ∧
    matMul C B = matZero ∧
    matMul C A = matZero ∧
    matMul C (matMul B A) = matZero ∧
    dot c (tripleCBA A B C x) = 0 := by
  have hBA : matMul B A = matZero :=
    disjoint_support_mul_zero _ _ B A (blockFiber_disjoint pol hAB_ne.symm) hB hA
  have hCB : matMul C B = matZero :=
    disjoint_support_mul_zero _ _ C B (blockFiber_disjoint pol hBC_ne.symm) hC hB
  have hCA : matMul C A = matZero :=
    disjoint_support_mul_zero _ _ C A (blockFiber_disjoint pol hAC_ne.symm) hC hA
  have hIso := orthogonal_3shard_isolation c A B C x (Or.inl hBA)
  exact ⟨hBA, hCB, hCA, hIso.1, hIso.2⟩

/-- Explicit 4D constructive 0-axiom Borromean witness with identity skip connections
    `W1 = W2 = W3 = I_4`:
    coord 0 -> 1 (`A`), coord 1 -> 2 (`B`), coord 2 -> 3 (`C`), input `e_0`, readout `e_3`.
    All 3 singles (`A`, `B`, `C`) AND all 3 pairs (`A+B`, `B+C`, `A+C`) vanish (`= 0`),
    yet the triple `C B A` yields `1 ≠ 0`! -/
def borA : Mat 4 := fun i j => if i.val = 1 ∧ j.val = 0 then 1 else 0
def borB : Mat 4 := fun i j => if i.val = 2 ∧ j.val = 1 then 1 else 0
def borC : Mat 4 := fun i j => if i.val = 3 ∧ j.val = 2 then 1 else 0
def borX : Vec 4 := fun i => if i.val = 0 then 1 else 0
def borReadout : Vec 4 := fun i => if i.val = 3 then 1 else 0

theorem borromean_3shard_nonvacuous_witness :
    dot borReadout (singleA3 matId matId borA borX) = 0 ∧
    dot borReadout (singleB3 matId matId borB borX) = 0 ∧
    dot borReadout (singleC3 matId matId borC borX) = 0 ∧
    dot borReadout (pairAB3 matId borA borB borX) = 0 ∧
    dot borReadout (pairBC3 matId borB borC borX) = 0 ∧
    dot borReadout (pairAC3 matId borA borC borX) = 0 ∧
    dot borReadout (tripleCBA borA borB borC borX) = 1 ∧
    dot borReadout (tripleResidual matId matId matId borA borB borC borX) = 1 := by
  unfold borReadout borA borB borC borX matId
    singleA3 singleB3 singleC3 pairAB3 pairBC3 pairAC3 tripleCBA tripleResidual
    dot matVec matMul matAdd vecSub finSum sumUpTo
  decide

end LatentDualUseAndAllLayerObf
