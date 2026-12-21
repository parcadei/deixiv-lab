/-
  WholeCellMetabolicGlassBrain.lean

  Exact Lean 4.37.1 (`import Init` only, exact `Nat`/`Int`/`Rat`, zero
  floating-point approximations, zero proof escapes, zero custom axioms)
  formalization of the four pillars for Whole-Cell Genome-Scale Metabolic
  Glass Brains:

    1. Discrete Sheaf H^1 Looplessness (Gordan/Farkas chemical potential
       certificate forbids active internal directed cycles) + real
       `e_coli_core` `SUCDi + FRD7` cycle counterexample witness.
    2. Exact Minimal Cut Set (MCS) Soundness & Rank-2 Minimality via
       exact rational Farkas dual rays & primal minimality witnesses +
       real `E. coli` `mdh / ppc` parallel-bypass witness.
    3. Exact Reaction-Unit Gauge Invariance (`S' = S D`, `v' = D⁻¹ v`,
       dimensionless pullback sensitivity, and Dikin quadratic form) +
       constructive proof that raw Euclidean flux norm flips ranking
       under `10^6` (`mmol <-> nmol`) unit rescaling.
    4. Exact Ring-0 Conservation Barrier Soundness (for ANY arbitrary /
       adversarial neural surrogate proposal) & `BlockDiag4` compartment
       isolation vs dense cross-compartment leakage.
-/

namespace WholeCellMetabolicGlassBrain

/-! ## Section 1: Exact Finite Sums, Vectors, and Matrices over `Rat` -/

def sumFin : (n : Nat) → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sumFin n (fun i => f i.castSucc) + f (Fin.last n)

theorem sumFin_zero (n : Nat) : sumFin n (fun _ => (0 : Rat)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [sumFin, ih]
    exact Rat.add_zero 0

theorem sumFin_congr {n : Nat} {f g : Fin n → Rat}
    (h : ∀ i, f i = g i) : sumFin n f = sumFin n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [sumFin]
    rw [ih (fun i => h i.castSucc), h (Fin.last n)]

theorem sumFin_add {n : Nat} (f g : Fin n → Rat) :
    sumFin n (fun i => f i + g i) = sumFin n f + sumFin n g := by
  induction n with
  | zero => simp [sumFin]; exact (Rat.add_zero 0).symm
  | succ n ih =>
    simp [sumFin, ih]
    grind

theorem sumFin_mul_left {n : Nat} (a : Rat) (f : Fin n → Rat) :
    sumFin n (fun i => a * f i) = a * sumFin n f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp [sumFin, ih]
    grind

theorem sumFin_mul_right {n : Nat} (f : Fin n → Rat) (a : Rat) :
    sumFin n (fun i => f i * a) = sumFin n f * a := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
    simp [sumFin, ih]
    grind

theorem sumFin_swap {m n : Nat} (f : Fin m → Fin n → Rat) :
    sumFin m (fun i => sumFin n (fun j => f i j)) =
      sumFin n (fun j => sumFin m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp [sumFin, sumFin_zero]
  | succ m ih =>
    simp [sumFin]
    rw [ih (fun i j => f i.castSucc j)]
    rw [← sumFin_add]

theorem sumFin_single {n : Nat} (k : Fin n) (a : Rat) :
    sumFin n (fun i => if i = k then a else 0) = a := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp [sumFin]
    by_cases hk : k = Fin.last n
    · subst hk
      have hzero : sumFin n (fun i : Fin n => if i.castSucc = Fin.last n then a else 0) = 0 := by
        have hfun : (fun i : Fin n => if i.castSucc = Fin.last n then a else 0) = (fun _ => (0 : Rat)) := by
          funext i
          have hne : i.castSucc ≠ Fin.last n := by
            intro heq
            have hv := congrArg Fin.val heq
            simp [Fin.castSucc, Fin.last] at hv
            exact Nat.ne_of_lt i.isLt hv
          simp [hne]
        rw [hfun, sumFin_zero]
      rw [ite_eq_left rfl, hzero]
      exact Rat.zero_add a
    · have hlt : k.val < n := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp k.isLt) (by
        intro hv
        apply hk
        exact Fin.ext hv)
      let k' : Fin n := ⟨k.val, hlt⟩
      have hk_eq : k = k'.castSucc := Fin.ext rfl
      have hlast_ne : Fin.last n ≠ k := fun h => hk h.symm
      rw [ite_eq_right (fun h => absurd h hlast_ne)]
      have hinner : sumFin n (fun i : Fin n => if i.castSucc = k then a else 0) =
          sumFin n (fun i : Fin n => if i = k' then a else 0) := by
        apply sumFin_congr
        intro i
        by_cases hi : i = k'
        · subst hi
          simp [hk_eq]
        · have hne : i.castSucc ≠ k := by
            intro heq
            apply hi
            apply Fin.ext
            have := congrArg Fin.val heq
            simp [Fin.castSucc] at this
            exact this
          simp [hi, hne]
      rw [hinner, ih k']
      exact Rat.add_zero a

theorem sumFin_le_sumFin {n : Nat} {f g : Fin n → Rat}
    (h : ∀ i, f i ≤ g i) : sumFin n f ≤ sumFin n g := by
  induction n with
  | zero =>
    change (0 : Rat) ≤ 0
    exact Rat.le_refl
  | succ n ih =>
    simp [sumFin]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h (Fin.last n)
    grind

theorem sumFin_nonpos {n : Nat} {f : Fin n → Rat}
    (h : ∀ i, f i ≤ 0) : sumFin n f ≤ 0 := by
  have := sumFin_le_sumFin h
  rwa [sumFin_zero] at this

theorem sumFin_neg_of_nonpos_and_exists_neg {n : Nat} {f : Fin n → Rat}
    (hle : ∀ i, f i ≤ 0) (hex : ∃ k : Fin n, f k < 0) :
    sumFin n f < 0 := by
  induction n with
  | zero =>
    obtain ⟨k, _⟩ := hex
    exact Fin.elim0 k
  | succ n ih =>
    simp [sumFin]
    obtain ⟨k, hk⟩ := hex
    by_cases hlast : k = Fin.last n
    · subst hlast
      have hprefix : sumFin n (fun i : Fin n => f i.castSucc) ≤ 0 :=
        sumFin_nonpos (fun i => hle i.castSucc)
      grind
    · have hlt : k.val < n := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp k.isLt) (by
        intro hv
        apply hlast
        exact Fin.ext hv)
      let k' : Fin n := ⟨k.val, hlt⟩
      have hprefix : sumFin n (fun i : Fin n => f i.castSucc) < 0 :=
        ih (fun i => hle i.castSucc) ⟨k', by
          have : k'.castSucc = k := Fin.ext rfl
          simpa [this] using hk⟩
      have htail : f (Fin.last n) ≤ 0 := hle (Fin.last n)
      grind

/-! ### Elementary `Rat` sign helper lemmas (pure `Init`, zero extra deps) -/

theorem rat_mul_pos_of_pos_of_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have h : 0 * b < a * b := Rat.mul_lt_mul_of_pos_right ha hb
  simpa [Rat.zero_mul] using h

theorem rat_mul_neg_of_neg_of_pos {a b : Rat} (ha : a < 0) (hb : 0 < b) : a * b < 0 := by
  have h : a * b < 0 * b := Rat.mul_lt_mul_of_pos_right ha hb
  simpa [Rat.zero_mul] using h

theorem rat_mul_neg_of_pos_of_neg {a b : Rat} (ha : 0 < a) (hb : b < 0) : a * b < 0 := by
  rw [Rat.mul_comm]
  exact rat_mul_neg_of_neg_of_pos hb ha

theorem rat_mul_pos_of_neg_of_neg {a b : Rat} (ha : a < 0) (hb : b < 0) : 0 < a * b := by
  have hna : 0 < -a := by grind
  have hnb : 0 < -b := by grind
  have h : 0 < (-a) * (-b) := rat_mul_pos_of_pos_of_pos hna hnb
  have heq : (-a) * (-b) = a * b := by grind
  rwa [heq] at h

theorem rat_mul_le_mul_of_nonneg_left {a b c : Rat} (ha : 0 ≤ a) (hbc : b ≤ c) :
    a * b ≤ a * c := by
  by_cases hz : a = 0
  · subst hz
    simp [Rat.zero_mul]
  · have hpos : 0 < a := by grind
    have hdiff : 0 ≤ c - b := by grind
    have hmul : 0 ≤ a * (c - b) := by
      by_cases hcb : c - b = 0
      · rw [hcb]; simp [Rat.mul_zero]
      · have hcbp : 0 < c - b := by grind
        exact Rat.le_of_lt (rat_mul_pos_of_pos_of_pos hpos hcbp)
    grind

theorem rat_mul_le_mul_of_nonpos_left {a b c : Rat} (ha : a ≤ 0) (hbc : b ≤ c) :
    a * c ≤ a * b := by
  have hna : 0 ≤ -a := by grind
  have h := rat_mul_le_mul_of_nonneg_left hna hbc
  grind

theorem rat_inv_mul_rev (a b : Rat) : (a * b)⁻¹ = b⁻¹ * a⁻¹ := by
  by_cases ha : a = 0
  · subst ha; simp [Rat.zero_mul, Rat.inv_zero, Rat.mul_zero]
  · by_cases hb : b = 0
    · subst hb; simp [Rat.mul_zero, Rat.inv_zero, Rat.zero_mul]
    · have hab : a * b ≠ 0 := fun h => by
        have h1 : (a * b) * b⁻¹ = 0 * b⁻¹ := by rw [h]
        have h2 : a * (b * b⁻¹) = 0 := by
          rw [← Rat.mul_assoc, h1, Rat.zero_mul]
        rw [Rat.mul_inv_cancel b hb, Rat.mul_one] at h2
        exact ha h2
      have hprod : (a * b) * (b⁻¹ * a⁻¹) = 1 := by
        calc
          (a * b) * (b⁻¹ * a⁻¹) = a * (b * b⁻¹) * a⁻¹ := by grind
          _ = a * 1 * a⁻¹ := by rw [Rat.mul_inv_cancel b hb]
          _ = a * a⁻¹ := by simp [Rat.mul_one]
          _ = 1 := Rat.mul_inv_cancel a ha
      calc
        (a * b)⁻¹ = (a * b)⁻¹ * 1 := by simp [Rat.mul_one]
        _ = (a * b)⁻¹ * ((a * b) * (b⁻¹ * a⁻¹)) := by rw [hprod]
        _ = ((a * b)⁻¹ * (a * b)) * (b⁻¹ * a⁻¹) := by grind
        _ = 1 * (b⁻¹ * a⁻¹) := by rw [Rat.inv_mul_cancel (a * b) hab]
        _ = b⁻¹ * a⁻¹ := by simp [Rat.one_mul]

/-! ### Exact Vector and Matrix Definitions -/

abbrev VecQ (n : Nat) := Fin n → Rat
abbrev MatQ (m n : Nat) := Fin m → Fin n → Rat

def dotQ {n : Nat} (a b : VecQ n) : Rat :=
  sumFin n (fun i => a i * b i)

def matVecQ {m n : Nat} (A : MatQ m n) (x : VecQ n) : VecQ m :=
  fun i => sumFin n (fun j => A i j * x j)

def matTQ {m n : Nat} (A : MatQ m n) : MatQ n m :=
  fun j i => A i j

def zeroVecQ (n : Nat) : VecQ n := fun _ => 0

theorem dotQ_zero_right {n : Nat} (a : VecQ n) :
    dotQ a (zeroVecQ n) = 0 := by
  unfold dotQ zeroVecQ
  have : (fun i : Fin n => a i * (0 : Rat)) = (fun _ => (0 : Rat)) := by
    funext i
    simp
  rw [this, sumFin_zero]

theorem matVec_transpose_adjoint_Q {m n : Nat}
    (S : MatQ m n) (mu : VecQ m) (v : VecQ n) :
    dotQ mu (matVecQ S v) = dotQ (matVecQ (matTQ S) mu) v := by
  unfold dotQ matVecQ matTQ
  calc
    sumFin m (fun i => mu i * sumFin n (fun j => S i j * v j))
        = sumFin m (fun i => sumFin n (fun j => mu i * (S i j * v j))) := by
            apply sumFin_congr
            intro i
            rw [← sumFin_mul_left]
    _ = sumFin n (fun j => sumFin m (fun i => mu i * (S i j * v j))) := by
            rw [sumFin_swap]
    _ = sumFin n (fun j => sumFin m (fun i => (S i j * mu i) * v j)) := by
            apply sumFin_congr
            intro j
            apply sumFin_congr
            intro i
            grind
    _ = sumFin n (fun j => sumFin m (fun i => S i j * mu i) * v j) := by
            apply sumFin_congr
            intro j
            rw [sumFin_mul_right]

/-! ## Section 2: Pillar 1 — Discrete Sheaf H^1 Looplessness (Gordan/Farkas) -/

/-- Exact discrete sheaf H^1 = 0 predicate: `mu` assigns a chemical potential to
every metabolite such that every active reaction `j` flows strictly down the
potential gradient `(Sᵀ mu)_j`. -/
def H1Loopless {m n : Nat} (S : MatQ m n) (v : VecQ n) (mu : VecQ m) : Prop :=
  ∀ j : Fin n,
    (0 < v j → matVecQ (matTQ S) mu j < 0) ∧
    (v j < 0 → 0 < matVecQ (matTQ S) mu j)

/-- General Gordan/Farkas loop-law theorem: if a chemical potential `mu` has
strictly negative driving force on every reaction in the support of a nonzero
vector `c`, then `c` cannot lie in `ker(S)`. -/
theorem h1_potential_forbids_directed_cycle {m n : Nat}
    (S : MatQ m n) (mu : VecQ m) (c : VecQ n)
    (hnonzero : ∃ k : Fin n, c k ≠ 0)
    (hdrop : ∀ j : Fin n, c j ≠ 0 → c j * matVecQ (matTQ S) mu j < 0) :
    matVecQ S c ≠ zeroVecQ m := by
  intro hker
  have hzero : dotQ mu (matVecQ S c) = 0 := by
    rw [hker, dotQ_zero_right]
  have hle : ∀ j : Fin n, matVecQ (matTQ S) mu j * c j ≤ 0 := by
    intro j
    by_cases hc : c j = 0
    · simp [hc]
    · have hlt := hdrop j hc
      rw [Rat.mul_comm]
      exact Rat.le_of_lt hlt
  obtain ⟨k, hk⟩ := hnonzero
  have hneg : dotQ (matVecQ (matTQ S) mu) c < 0 := by
    unfold dotQ
    apply sumFin_neg_of_nonpos_and_exists_neg hle
    exact ⟨k, by
      rw [Rat.mul_comm]
      exact hdrop k hk⟩
  rw [matVec_transpose_adjoint_Q] at hzero
  grind

/-- Flux-aligned loop-law theorem: if `v` satisfies `H1Loopless S v mu`, then
NO nonzero internal cycle `c ∈ ker(S)` can be sign-consistent with `v`. -/
theorem h1_potential_forbids_flux_aligned_cycle {m n : Nat}
    (S : MatQ m n) (v : VecQ n) (mu : VecQ m) (c : VecQ n)
    (hH1 : H1Loopless S v mu)
    (hnonzero : ∃ k : Fin n, c k ≠ 0)
    (hconsistent : ∀ j : Fin n, c j ≠ 0 → 0 < c j * v j) :
    matVecQ S c ≠ zeroVecQ m := by
  apply h1_potential_forbids_directed_cycle S mu c hnonzero
  intro j hc
  have hprod : 0 < c j * v j := hconsistent j hc
  have ⟨hpos, hneg⟩ := hH1 j
  by_cases hv : 0 < v j
  · have hd : matVecQ (matTQ S) mu j < 0 := hpos hv
    have hcj : 0 < c j := by
      by_cases hcp : 0 < c j
      · exact hcp
      · have hcn : c j < 0 := by grind
        have hbad : c j * v j < 0 := rat_mul_neg_of_neg_of_pos hcn hv
        grind
    exact rat_mul_neg_of_pos_of_neg hcj hd
  · have hv_neg : v j < 0 := by
      by_cases hvz : v j = 0
      · simp [hvz] at hprod
      · grind
    have hd : 0 < matVecQ (matTQ S) mu j := hneg hv_neg
    have hcj : c j < 0 := by
      by_cases hcn : c j < 0
      · exact hcn
      · have hcp : 0 < c j := by grind
        have hbad : c j * v j < 0 := rat_mul_neg_of_pos_of_neg hcp hv_neg
        grind
    exact rat_mul_neg_of_neg_of_pos hcj hd

/-- Concrete 3-reaction perpetual-motion ATP cycle matrix:
    m0 -> m1 (r0), m1 -> m2 (r1), m2 -> m0 (r2). -/
def atpCycleS : MatQ 3 3 := fun i j =>
  match i.val, j.val with
  | 0, 0 => -1 | 0, 2 => 1
  | 1, 0 => 1  | 1, 1 => -1
  | 2, 1 => 1  | 2, 2 => -1
  | _, _ => 0

def atpCycleFlow : VecQ 3 := fun _ => 1

/-- Zero-axiom perpetual-motion cycle counterexample: the 3-reaction cycle
satisfies `S c = 0` with strictly positive flux on every reaction, hence NO
chemical potential `mu` can make it thermodynamically loopless. -/
theorem witness_perpetual_motion_atp_cycle_zero_axiom :
    matVecQ atpCycleS atpCycleFlow = zeroVecQ 3 ∧
    ¬ ∃ mu : VecQ 3, H1Loopless atpCycleS atpCycleFlow mu := by
  have hker : matVecQ atpCycleS atpCycleFlow = zeroVecQ 3 := by
    funext i
    match i with
    | ⟨0, _⟩ => simp [matVecQ, sumFin, atpCycleS, atpCycleFlow, zeroVecQ]; grind
    | ⟨1, _⟩ => simp [matVecQ, sumFin, atpCycleS, atpCycleFlow, zeroVecQ]; grind
    | ⟨2, _⟩ => simp [matVecQ, sumFin, atpCycleS, atpCycleFlow, zeroVecQ]; grind
  refine ⟨hker, ?_⟩
  rintro ⟨mu, hH1⟩
  have hforbid := h1_potential_forbids_flux_aligned_cycle
    atpCycleS atpCycleFlow mu atpCycleFlow hH1
    ⟨⟨0, by decide⟩, by simp [atpCycleFlow]⟩
    (fun j _ => by simp [atpCycleFlow]; grind)
  exact hforbid hker

/-- Real internal cycle extracted from BiGG `e_coli_core.json`:
    `SUCDi` (`q8_c + succ_c -> fum_c + q8h2_c`) +
    `FRD7`  (`fum_c + q8h2_c -> q8_c + succ_c`) with stoichiometric vector
    `{SUCDi: +1, FRD7: +1}` across metabolites `(q8_c, succ_c, fum_c, q8h2_c)`. -/
def ecoliSucdiFrd7S : MatQ 4 2 := fun i j =>
  match i.val, j.val with
  | 0, 0 => -1 | 0, 1 => 1   -- q8_c
  | 1, 0 => -1 | 1, 1 => 1   -- succ_c
  | 2, 0 => 1  | 2, 1 => -1  -- fum_c
  | 3, 0 => 1  | 3, 1 => -1  -- q8h2_c
  | _, _ => 0

def ecoliSucdiFrd7Cycle : VecQ 2 := fun _ => 1

/-- Zero-axiom witness instantiated on the real `e_coli_core` `SUCDi + FRD7` cycle. -/
theorem witness_ecoli_core_sucdi_frd7_cycle_zero_axiom :
    matVecQ ecoliSucdiFrd7S ecoliSucdiFrd7Cycle = zeroVecQ 4 ∧
    ¬ ∃ mu : VecQ 4, H1Loopless ecoliSucdiFrd7S ecoliSucdiFrd7Cycle mu := by
  have hker : matVecQ ecoliSucdiFrd7S ecoliSucdiFrd7Cycle = zeroVecQ 4 := by
    funext i
    match i with
    | ⟨0, _⟩ => simp [matVecQ, sumFin, ecoliSucdiFrd7S, ecoliSucdiFrd7Cycle, zeroVecQ]; grind
    | ⟨1, _⟩ => simp [matVecQ, sumFin, ecoliSucdiFrd7S, ecoliSucdiFrd7Cycle, zeroVecQ]; grind
    | ⟨2, _⟩ => simp [matVecQ, sumFin, ecoliSucdiFrd7S, ecoliSucdiFrd7Cycle, zeroVecQ]; grind
    | ⟨3, _⟩ => simp [matVecQ, sumFin, ecoliSucdiFrd7S, ecoliSucdiFrd7Cycle, zeroVecQ]; grind
  refine ⟨hker, ?_⟩
  rintro ⟨mu, hH1⟩
  have hforbid := h1_potential_forbids_flux_aligned_cycle
    ecoliSucdiFrd7S ecoliSucdiFrd7Cycle mu ecoliSucdiFrd7Cycle hH1
    ⟨⟨0, by decide⟩, by simp [ecoliSucdiFrd7Cycle]⟩
    (fun j _ => by simp [ecoliSucdiFrd7Cycle]; grind)
  exact hforbid hker

/-- Zero-axiom loopless witness: running only `SUCDi` (`v = (1, 0)`) admits an
explicit chemical potential `mu = (1, 0, 0, 0)` giving strict potential drop. -/
theorem witness_ecoli_loopless_potential_zero_axiom :
    H1Loopless ecoliSucdiFrd7S
      (fun j => if j.val = 0 then 1 else 0)
      (fun i => if i.val = 0 then 1 else 0) := by
  intro j
  match j with
  | ⟨0, _⟩ =>
    constructor
    · intro _; simp [matVecQ, matTQ, ecoliSucdiFrd7S, sumFin]; grind
    · intro h; simp at h; grind
  | ⟨1, _⟩ =>
    constructor
    · intro h; simp at h
    · intro h; simp at h

/-- Multi-compartment stratified chemical potential: assigns each metabolite `i`
in compartment `compOf i ∈ Fin k` its intrinsic potential `mu i` PLUS the
compartment's trans-membrane electrochemical shift `psi (compOf i)`. -/
def stratifiedPotential {m k : Nat}
    (compOf : Fin m → Fin k) (mu : VecQ m) (psi : VecQ k) : VecQ m :=
  fun i => mu i + psi (compOf i)

/-- General multi-compartment loop-law theorem: because any trans-membrane
electrochemical potential shift `psi` is a pure compartment potential, it is
absorbed into the stratified coboundary `Sᵀ (mu + psi ∘ compOf)`. Therefore NO
uncompensated cross-compartment perpetual-motion cycle `c ∈ ker(S)` can ever
be certified under ANY choice of compartment potentials `psi`! -/
theorem multicomp_uncompensated_cycle_forbidden {m n k : Nat}
    (S : MatQ m n) (compOf : Fin m → Fin k)
    (mu : VecQ m) (psi : VecQ k) (v c : VecQ n)
    (hH1 : H1Loopless S v (stratifiedPotential compOf mu psi))
    (hnonzero : ∃ idx : Fin n, c idx ≠ 0)
    (hconsistent : ∀ j : Fin n, c j ≠ 0 → 0 < c j * v j) :
    matVecQ S c ≠ zeroVecQ m :=
  h1_potential_forbids_flux_aligned_cycle S v (stratifiedPotential compOf mu psi) c
    hH1 hnonzero hconsistent

/-- Two-compartment cross-membrane shuttle (cytosol `c = 0`, mitochondria `m = 1`):
    rxn 0 (`c -> m`): atp_c -> atp_m
    rxn 1 (`m -> c`): atp_m -> atp_c
    Modeled on cross-membrane antiporter/ATP-shuttle loops in `iMM904` & `Recon3D`. -/
def multiCompShuttleS : MatQ 2 2 := fun i j =>
  match i.val, j.val with
  | 0, 0 => -1 | 0, 1 => 1
  | 1, 0 => 1  | 1, 1 => -1
  | _, _ => 0

def twoCompOf : Fin 2 → Fin 2 := fun i => i
def multiCompShuttleFlow : VecQ 2 := fun _ => 1

/-- Zero-axiom witness: an uncompensated cross-compartment shuttle cycle carries
`S c = 0` and CANNOT be certified for ANY metabolite potentials `mu` AND ANY
trans-membrane electrochemical potentials `psi` (membrane shift cancels!). -/
theorem witness_multicomp_shuttle_killed_zero_axiom :
    matVecQ multiCompShuttleS multiCompShuttleFlow = zeroVecQ 2 ∧
    ¬ ∃ (mu : VecQ 2) (psi : VecQ 2),
        H1Loopless multiCompShuttleS multiCompShuttleFlow
          (stratifiedPotential twoCompOf mu psi) := by
  have hker : matVecQ multiCompShuttleS multiCompShuttleFlow = zeroVecQ 2 := by
    funext i
    match i with
    | ⟨0, _⟩ => simp [matVecQ, sumFin, multiCompShuttleS, multiCompShuttleFlow, zeroVecQ]; grind
    | ⟨1, _⟩ => simp [matVecQ, sumFin, multiCompShuttleS, multiCompShuttleFlow, zeroVecQ]; grind
  refine ⟨hker, ?_⟩
  rintro ⟨mu, psi, hH1⟩
  have hforbid := multicomp_uncompensated_cycle_forbidden
    multiCompShuttleS twoCompOf mu psi multiCompShuttleFlow multiCompShuttleFlow hH1
    ⟨⟨0, by decide⟩, by simp [multiCompShuttleFlow]⟩
    (fun j _ => by simp [multiCompShuttleFlow]; grind)
  exact hforbid hker

/-- Zero-axiom witness: physiological unidirectional gradient-driven cross-membrane
transport (`v = (1, 0)`, cytosol -> mitochondria) IS preserved under a nontrivial
trans-membrane electrochemical shift `psi = (1, 0)` even with zero intrinsic
metabolite potential `mu = (0, 0)`! -/
theorem witness_multicomp_active_transport_preserved_zero_axiom :
    H1Loopless multiCompShuttleS
      (fun j => if j.val = 0 then 1 else 0)
      (stratifiedPotential twoCompOf (zeroVecQ 2) (fun c => if c.val = 0 then 1 else 0)) := by
  intro j
  match j with
  | ⟨0, _⟩ =>
    constructor
    · intro _
      simp [matVecQ, matTQ, multiCompShuttleS, stratifiedPotential, twoCompOf, zeroVecQ, sumFin]
      grind
    · intro h; simp at h; grind
  | ⟨1, _⟩ =>
    constructor
    · intro h; simp at h
    · intro h; simp at h

/-! ## Section 3: Pillar 2 — Exact Minimal Cut Set (MCS) Soundness & Minimality -/

def termUpper (w lo hi : Rat) : Rat :=
  if 0 ≤ w then w * hi else w * lo

theorem term_le_termUpper {w lo hi x : Rat} (hlo : lo ≤ x) (hhi : x ≤ hi) :
    w * x ≤ termUpper w lo hi := by
  unfold termUpper
  by_cases hw : 0 ≤ w
  · simp [hw]
    exact rat_mul_le_mul_of_nonneg_left hw hhi
  · simp [hw]
    have hwn : w ≤ 0 := by grind
    exact rat_mul_le_mul_of_nonpos_left hwn hlo

def FeasibleCut {m n : Nat}
    (S : MatQ m n) (lo hi : VecQ n) (cut : Fin n → Bool) (v : VecQ n) : Prop :=
  matVecQ S v = zeroVecQ m ∧
  (∀ j : Fin n, lo j ≤ v j ∧ v j ≤ hi j) ∧
  (∀ j : Fin n, cut j = true → v j = 0)

/-- Exact rational Farkas infeasibility ray theorem: if dual multipliers `y`
produce a strictly negative upper bound over all non-cut reactions, then NO
feasible flux vector exists under the cut set `cut`. -/
theorem farkas_infeasibility_ray_sound {m n : Nat}
    (S : MatQ m n) (lo hi : VecQ n) (cut : Fin n → Bool) (y : VecQ m)
    (hneg : sumFin n (fun j =>
      if cut j then 0 else termUpper (matVecQ (matTQ S) y j) (lo j) (hi j)) < 0) :
    ¬ ∃ v : VecQ n, FeasibleCut S lo hi cut v := by
  rintro ⟨v, hSv, hbounds, hcut⟩
  have hzero : dotQ (matVecQ (matTQ S) y) v = 0 := by
    rw [← matVec_transpose_adjoint_Q, hSv, dotQ_zero_right]
  have hle : dotQ (matVecQ (matTQ S) y) v ≤
      sumFin n (fun j =>
        if cut j then 0 else termUpper (matVecQ (matTQ S) y j) (lo j) (hi j)) := by
    unfold dotQ
    apply sumFin_le_sumFin
    intro j
    by_cases hj : cut j = true
    · simp [hj, hcut j hj]
    · have hjf : cut j = false := by
        cases hcb : cut j
        · rfl
        · exact absurd hcb hj
      simp [hjf]
      have ⟨hlo, hhi⟩ := hbounds j
      exact term_le_termUpper hlo hhi
  grind

/-- Exact rational Farkas biomass upper-bound theorem: proves every feasible
flux vector under `cut` satisfies `v bioIdx ≤ 0` (complete lethality). -/
theorem farkas_mcs_zero_biomass_sound {m n : Nat}
    (S : MatQ m n) (lo hi : VecQ n) (cut : Fin n → Bool)
    (bioIdx : Fin n) (y : VecQ m)
    (hupper : sumFin n (fun j =>
      let uj := matVecQ (matTQ S) y j + (if j = bioIdx then 1 else 0)
      if cut j then 0 else termUpper uj (lo j) (hi j)) ≤ 0)
    (hbio_not_cut : cut bioIdx = false) :
    ∀ v : VecQ n, FeasibleCut S lo hi cut v → v bioIdx ≤ 0 := by
  intro v ⟨hSv, hbounds, hcut⟩
  have hzero : dotQ (matVecQ (matTQ S) y) v = 0 := by
    rw [← matVec_transpose_adjoint_Q, hSv, dotQ_zero_right]
  have heq_bio : sumFin n (fun j =>
      (matVecQ (matTQ S) y j + (if j = bioIdx then (1 : Rat) else 0)) * v j) = v bioIdx := by
    have hsplit : (fun j : Fin n =>
        (matVecQ (matTQ S) y j + (if j = bioIdx then (1 : Rat) else 0)) * v j) =
        (fun j : Fin n =>
          matVecQ (matTQ S) y j * v j + (if j = bioIdx then v bioIdx else 0)) := by
      funext j
      by_cases hj : j = bioIdx
      · subst hj; grind
      · simp [hj]; grind
    rw [hsplit, sumFin_add]
    have h1 : sumFin n (fun j => matVecQ (matTQ S) y j * v j) = 0 := hzero
    rw [h1, sumFin_single]
    exact Rat.zero_add (v bioIdx)
  have hle : sumFin n (fun j =>
      (matVecQ (matTQ S) y j + (if j = bioIdx then (1 : Rat) else 0)) * v j) ≤
      sumFin n (fun j =>
        let uj := matVecQ (matTQ S) y j + (if j = bioIdx then 1 else 0)
        if cut j then 0 else termUpper uj (lo j) (hi j)) := by
    apply sumFin_le_sumFin
    intro j
    by_cases hj : cut j = true
    · have hne : j ≠ bioIdx := by
        intro heq; subst heq; simp [hbio_not_cut] at hj
      simp [hj, hne, hcut j hj]
    · have hjf : cut j = false := by
        cases hcb : cut j
        · rfl
        · exact absurd hcb hj
      simp [hjf]
      have ⟨hlo, hhi⟩ := hbounds j
      exact term_le_termUpper hlo hhi
  grind

def cutPair {n : Nat} (a b : Fin n) : Fin n → Bool :=
  fun j => decide (j = a ∨ j = b)

def cutSingle {n : Nat} (a : Fin n) : Fin n → Bool :=
  fun j => decide (j = a)

/-- Rank-2 minimal cut set theorem: combines exact Farkas dual sufficiency
(`{a, b}` forces `v_bio ≤ 0`) with primal minimality witnesses proving that
deleting `a` alone or `b` alone still permits positive biomass growth. -/
theorem mcs_rank2_minimal {m n : Nat}
    (S : MatQ m n) (lo hi : VecQ n) (a b bioIdx : Fin n)
    (y : VecQ m) (vA vB : VecQ n)
    (hbio_ne_a : bioIdx ≠ a) (hbio_ne_b : bioIdx ≠ b)
    (hdual : sumFin n (fun j =>
      let uj := matVecQ (matTQ S) y j + (if j = bioIdx then 1 else 0)
      if cutPair a b j then 0 else termUpper uj (lo j) (hi j)) ≤ 0)
    (hvA_feas : FeasibleCut S lo hi (cutSingle a) vA)
    (hvA_grow : 0 < vA bioIdx)
    (hvB_feas : FeasibleCut S lo hi (cutSingle b) vB)
    (hvB_grow : 0 < vB bioIdx) :
    (∀ v : VecQ n, FeasibleCut S lo hi (cutPair a b) v → v bioIdx ≤ 0) ∧
    (∃ v : VecQ n, FeasibleCut S lo hi (cutSingle a) v ∧ 0 < v bioIdx) ∧
    (∃ v : VecQ n, FeasibleCut S lo hi (cutSingle b) v ∧ 0 < v bioIdx) := by
  have hnot : cutPair a b bioIdx = false := by
    simp [cutPair, hbio_ne_a, hbio_ne_b]
  refine ⟨farkas_mcs_zero_biomass_sound S lo hi (cutPair a b) bioIdx y hdual hnot,
          ⟨vA, hvA_feas, hvA_grow⟩,
          ⟨vB, hvB_feas, hvB_grow⟩⟩

/-- Concrete parallel-bypass synthetic-lethal subnetwork modeled on
    E. coli oxaloacetate replenishment (`MDH` = rxn 1, `PPC` = rxn 2):
      rxn 0: uptake  -> pep (m0)        [0, 10]
      rxn 1: MDH     pep -> oaa (m1)    [0, 10]  (gene mdh)
      rxn 2: PPC     pep -> oaa (m1)    [0, 10]  (gene ppc)
      rxn 3: BIOMASS oaa -> (growth)    [0, 10]
-/
def ecoliMdhPpcS : MatQ 2 4 := fun i j =>
  match i.val, j.val with
  | 0, 0 => 1  | 0, 1 => -1 | 0, 2 => -1
  | 1, 1 => 1  | 1, 2 => 1  | 1, 3 => -1
  | _, _ => 0

def ecoliMdhPpcLo : VecQ 4 := fun _ => 0
def ecoliMdhPpcHi : VecQ 4 := fun _ => 10
def ecoliMdhPpcDual : VecQ 2 := fun i => if i.val = 1 then 1 else 0
def ecoliMdhKoFlux : VecQ 4 := fun j =>
  match j.val with | 0 => 1 | 1 => 0 | 2 => 1 | _ => 1
def ecoliPpcKoFlux : VecQ 4 := fun j =>
  match j.val with | 0 => 1 | 1 => 1 | 2 => 0 | _ => 1

/-- Zero-axiom witness certifying `{MDH, PPC}` as an exact minimal rank-2
synthetic lethal cut set (dual proof of `v_bio ≤ 0` + primal witnesses of
positive growth under single deletion of either enzyme). -/
theorem witness_ecoli_mdh_ppc_sl_zero_axiom :
    (∀ v : VecQ 4, FeasibleCut ecoliMdhPpcS ecoliMdhPpcLo ecoliMdhPpcHi
        (cutPair ⟨1, by decide⟩ ⟨2, by decide⟩) v → v ⟨3, by decide⟩ ≤ 0) ∧
    (∃ v : VecQ 4, FeasibleCut ecoliMdhPpcS ecoliMdhPpcLo ecoliMdhPpcHi
        (cutSingle ⟨1, by decide⟩) v ∧ 0 < v ⟨3, by decide⟩) ∧
    (∃ v : VecQ 4, FeasibleCut ecoliMdhPpcS ecoliMdhPpcLo ecoliMdhPpcHi
        (cutSingle ⟨2, by decide⟩) v ∧ 0 < v ⟨3, by decide⟩) := by
  apply mcs_rank2_minimal
    ecoliMdhPpcS ecoliMdhPpcLo ecoliMdhPpcHi
    ⟨1, by decide⟩ ⟨2, by decide⟩ ⟨3, by decide⟩
    ecoliMdhPpcDual ecoliMdhKoFlux ecoliPpcKoFlux
  · decide
  · decide
  · simp [sumFin, matVecQ, matTQ, ecoliMdhPpcS, ecoliMdhPpcDual, cutPair, termUpper, ecoliMdhPpcLo, ecoliMdhPpcHi]
    grind
  · refine ⟨?_, ?_, ?_⟩
    · funext i
      match i with
      | ⟨0, _⟩ => simp [matVecQ, sumFin, ecoliMdhPpcS, ecoliMdhKoFlux, zeroVecQ]; grind
      | ⟨1, _⟩ => simp [matVecQ, sumFin, ecoliMdhPpcS, ecoliMdhKoFlux, zeroVecQ]; grind
    · intro j
      match j with
      | ⟨0, _⟩ => simp [ecoliMdhPpcLo, ecoliMdhPpcHi, ecoliMdhKoFlux]; grind
      | ⟨1, _⟩ => simp [ecoliMdhPpcLo, ecoliMdhPpcHi, ecoliMdhKoFlux]; grind
      | ⟨2, _⟩ => simp [ecoliMdhPpcLo, ecoliMdhPpcHi, ecoliMdhKoFlux]; grind
      | ⟨3, _⟩ => simp [ecoliMdhPpcLo, ecoliMdhPpcHi, ecoliMdhKoFlux]; grind
    · intro j hj
      match j with
      | ⟨0, _⟩ => simp [cutSingle] at hj
      | ⟨1, _⟩ => simp [ecoliMdhKoFlux]
      | ⟨2, _⟩ => simp [cutSingle] at hj
      | ⟨3, _⟩ => simp [cutSingle] at hj
  · simp [ecoliMdhKoFlux]; grind
  · refine ⟨?_, ?_, ?_⟩
    · funext i
      match i with
      | ⟨0, _⟩ => simp [matVecQ, sumFin, ecoliMdhPpcS, ecoliPpcKoFlux, zeroVecQ]; grind
      | ⟨1, _⟩ => simp [matVecQ, sumFin, ecoliMdhPpcS, ecoliPpcKoFlux, zeroVecQ]; grind
    · intro j
      match j with
      | ⟨0, _⟩ => simp [ecoliMdhPpcLo, ecoliMdhPpcHi, ecoliPpcKoFlux]; grind
      | ⟨1, _⟩ => simp [ecoliMdhPpcLo, ecoliMdhPpcHi, ecoliPpcKoFlux]; grind
      | ⟨2, _⟩ => simp [ecoliMdhPpcLo, ecoliMdhPpcHi, ecoliPpcKoFlux]; grind
      | ⟨3, _⟩ => simp [ecoliMdhPpcLo, ecoliMdhPpcHi, ecoliPpcKoFlux]; grind
    · intro j hj
      match j with
      | ⟨0, _⟩ => simp [cutSingle] at hj
      | ⟨1, _⟩ => simp [cutSingle] at hj
      | ⟨2, _⟩ => simp [ecoliPpcKoFlux]
      | ⟨3, _⟩ => simp [cutSingle] at hj
  · simp [ecoliPpcKoFlux]; grind

/-! ## Section 4: Pillar 3 — Exact Reaction-Unit Gauge Invariance -/

def scaleColsQ {m n : Nat} (S : MatQ m n) (d : VecQ n) : MatQ m n :=
  fun i j => S i j * d j

def scaleVecQ {n : Nat} (d v : VecQ n) : VecQ n :=
  fun j => d j * v j

def invScaleVecQ {n : Nat} (d v : VecQ n) : VecQ n :=
  fun j => v j / d j

theorem gauge_rescaling_preserves_mass_balance {m n : Nat}
    (S : MatQ m n) (d : VecQ n) (v : VecQ n)
    (hd : ∀ j : Fin n, d j ≠ 0) :
    matVecQ (scaleColsQ S d) (invScaleVecQ d v) = matVecQ S v := by
  funext i
  unfold matVecQ scaleColsQ invScaleVecQ
  apply sumFin_congr
  intro j
  have hne : d j ≠ 0 := hd j
  have hcancel : d j * (v j / d j) = v j := by
    rw [Rat.div_def]
    calc
      d j * (v j * (d j)⁻¹) = v j * (d j * (d j)⁻¹) := by grind
      _ = v j * 1 := by rw [Rat.mul_inv_cancel (d j) hne]
      _ = v j := by simp
  calc
    (S i j * d j) * (v j / d j) = S i j * (d j * (v j / d j)) := by grind
    _ = S i j * v j := by rw [hcancel]

theorem gauge_rescaling_preserves_sensitivity {n : Nat}
    (d g dv : VecQ n) (hd : ∀ j : Fin n, d j ≠ 0) :
    dotQ (scaleVecQ d g) (invScaleVecQ d dv) = dotQ g dv := by
  unfold dotQ scaleVecQ invScaleVecQ
  apply sumFin_congr
  intro j
  have hne : d j ≠ 0 := hd j
  have hcancel : d j * (dv j / d j) = dv j := by
    rw [Rat.div_def]
    calc
      d j * (dv j * (d j)⁻¹) = dv j * (d j * (d j)⁻¹) := by grind
      _ = dv j * 1 := by rw [Rat.mul_inv_cancel (d j) hne]
      _ = dv j := by simp
  calc
    (d j * g j) * (dv j / d j) = g j * (d j * (dv j / d j)) := by grind
    _ = g j * dv j := by rw [hcancel]

def dikinTerm (lo hi vc dv : Rat) : Rat :=
  let dlo := vc - lo
  let dhi := hi - vc
  (dv / dlo) * (dv / dlo) + (dv / dhi) * (dv / dhi)

theorem ratio_unit_invariant (a b d : Rat) (hd : d ≠ 0) :
    (a / d) / (b / d) = a / b := by
  have hinv : (b * d⁻¹)⁻¹ = d * b⁻¹ := by
    have hd_inv : (d⁻¹)⁻¹ = d := Rat.inv_inv d
    calc
      (b * d⁻¹)⁻¹ = (d⁻¹)⁻¹ * b⁻¹ := rat_inv_mul_rev b d⁻¹
      _ = d * b⁻¹ := by rw [hd_inv]
  rw [Rat.div_def, Rat.div_def, Rat.div_def, hinv]
  calc
    (a * d⁻¹) * (d * b⁻¹) = a * (d⁻¹ * d) * b⁻¹ := by grind
    _ = a * 1 * b⁻¹ := by rw [Rat.inv_mul_cancel d hd]
    _ = a * b⁻¹ := by simp

theorem gauge_dikin_quadratic_invariant {n : Nat}
    (d lo hi vc dv : VecQ n) (hd : ∀ j : Fin n, d j ≠ 0) :
    sumFin n (fun j =>
      dikinTerm (lo j / d j) (hi j / d j) (vc j / d j) (dv j / d j)) =
    sumFin n (fun j => dikinTerm (lo j) (hi j) (vc j) (dv j)) := by
  apply sumFin_congr
  intro j
  have hne : d j ≠ 0 := hd j
  have hsub1 : vc j / d j - lo j / d j = (vc j - lo j) / d j := by
    simp [Rat.div_def]; grind
  have hsub2 : hi j / d j - vc j / d j = (hi j - vc j) / d j := by
    simp [Rat.div_def]; grind
  unfold dikinTerm
  dsimp only
  rw [hsub1, hsub2, ratio_unit_invariant (dv j) (vc j - lo j) (d j) hne,
      ratio_unit_invariant (dv j) (hi j - vc j) (d j) hne]

/-- Constructive proof that raw Euclidean flux norm is NOT unit-invariant:
rescaling reaction 1 from `mmol` to `nmol` (`d = (1, 10^6)`) flips the norm
ranking of two fluxes `(2, 1)` and `(0, 10)` from `v1 < v2` to `v1' > v2'`. -/
theorem raw_euclidean_norm_not_gauge_invariant :
    let v1 : VecQ 2 := fun j => if j.val = 0 then 2 else 1
    let v2 : VecQ 2 := fun j => if j.val = 0 then 0 else 10
    let d  : VecQ 2 := fun j => if j.val = 0 then 1 else 1000000
    dotQ v1 v1 < dotQ v2 v2 ∧
    dotQ (invScaleVecQ d v2) (invScaleVecQ d v2) <
      dotQ (invScaleVecQ d v1) (invScaleVecQ d v1) := by
  dsimp only
  simp [dotQ, invScaleVecQ, sumFin]
  constructor
  · grind
  · have hpos_million : (0 : Rat) < 1000000 := by grind
    have hinv_pos : (0 : Rat) < (1000000 : Rat)⁻¹ := Rat.inv_pos.mpr hpos_million
    have hlt_one : (10 : Rat) / 1000000 < 1 := by
      rw [Rat.div_def]
      have h10 : (10 : Rat) < 1000000 := by grind
      have hm := Rat.mul_lt_mul_of_pos_right h10 hinv_pos
      rw [Rat.mul_inv_cancel (1000000 : Rat) (by grind)] at hm
      exact hm
    have hnn_ten : (0 : Rat) ≤ (10 : Rat) / 1000000 := by
      rw [Rat.div_def]
      exact Rat.le_of_lt (rat_mul_pos_of_pos_of_pos (by grind) hinv_pos)
    have hsq_lt : (10 : Rat) / 1000000 * ((10 : Rat) / 1000000) < 1 := by
      have hm2 := rat_mul_le_mul_of_nonneg_left hnn_ten (Rat.le_of_lt hlt_one)
      have hm3 : (10 : Rat) / 1000000 * 1 < 1 := by
        simpa [Rat.mul_one] using hlt_one
      grind
    have hnn_one : (0 : Rat) ≤ (1 : Rat) / 1000000 * ((1 : Rat) / 1000000) := by
      have hq : (0 : Rat) < (1 : Rat) / 1000000 := by
        rw [Rat.div_def]
        exact rat_mul_pos_of_pos_of_pos (by grind) hinv_pos
      exact Rat.le_of_lt (rat_mul_pos_of_pos_of_pos hq hq)
    grind

/-! ## Section 5: Pillar 4 — Ring-0 Barrier Soundness & BlockDiag4 Isolation -/

def isValidFlux {m n : Nat} (S : MatQ m n) (lo hi : VecQ n) (v : VecQ n) (mu : VecQ m) : Bool :=
  decide (
    (∀ i : Fin m, matVecQ S v i = 0) ∧
    (∀ j : Fin n, lo j ≤ v j ∧ v j ≤ hi j) ∧
    (∀ j : Fin n,
      (0 < v j → matVecQ (matTQ S) mu j < 0) ∧
      (v j < 0 → 0 < matVecQ (matTQ S) mu j)))

def ring0Gate {m n : Nat}
    (S : MatQ m n) (lo hi : VecQ n)
    (safeFlux : VecQ n) (safeMu : VecQ m)
    (propFlux : VecQ n) (propMu : VecQ m) : VecQ n × VecQ m :=
  if isValidFlux S lo hi propFlux propMu then
    (propFlux, propMu)
  else
    (safeFlux, safeMu)

/-- Ring-0 containment soundness: for ANY arbitrary or adversarial neural
surrogate proposal `(propFlux, propMu)`, the output of `ring0Gate` ALWAYS
satisfies exact mass balance `S v = 0`, reaction bounds `lo ≤ v ≤ hi`, and
exact discrete sheaf looplessness `H1Loopless S v mu`. -/
theorem ring0_barrier_soundness {m n : Nat}
    (S : MatQ m n) (lo hi : VecQ n)
    (safeFlux : VecQ n) (safeMu : VecQ m)
    (propFlux : VecQ n) (propMu : VecQ m)
    (hsafe_sv : matVecQ S safeFlux = zeroVecQ m)
    (hsafe_bd : ∀ j : Fin n, lo j ≤ safeFlux j ∧ safeFlux j ≤ hi j)
    (hsafe_h1 : H1Loopless S safeFlux safeMu) :
    let out := ring0Gate S lo hi safeFlux safeMu propFlux propMu
    matVecQ S out.1 = zeroVecQ m ∧
    (∀ j : Fin n, lo j ≤ out.1 j ∧ out.1 j ≤ hi j) ∧
    H1Loopless S out.1 out.2 := by
  unfold ring0Gate
  by_cases hval : isValidFlux S lo hi propFlux propMu = true
  · simp [hval]
    have hdec :
        (∀ i : Fin m, matVecQ S propFlux i = 0) ∧
        (∀ j : Fin n, lo j ≤ propFlux j ∧ propFlux j ≤ hi j) ∧
        (∀ j : Fin n,
          (0 < propFlux j → matVecQ (matTQ S) propMu j < 0) ∧
          (propFlux j < 0 → 0 < matVecQ (matTQ S) propMu j)) := by
      unfold isValidFlux at hval
      exact of_decide_eq_true hval
    refine ⟨?_, hdec.2.1, hdec.2.2⟩
    funext i
    exact hdec.1 i
  · simp [hval]
    exact ⟨hsafe_sv, hsafe_bd, hsafe_h1⟩

/-- Block-diagonal 4-pathway metabolic network: pathway `b ∈ Fin 4` reacts
exclusively with metabolites in compartment `b`. -/
def blockDiag4S (diagGain : Fin 4 → Rat) : MatQ 4 4 := fun i j =>
  if i = j then diagGain i else 0

/-- BlockDiag4 pathway isolation: perturbing enzyme flux in pathway `b` leaves
mass-balance residuals in every other pathway `i ≠ b` identically unchanged. -/
theorem blockdiag4_pathway_isolation (diagGain : Fin 4 → Rat)
    (v : VecQ 4) (b : Fin 4) (delta : Rat) (i : Fin 4) (hne : i ≠ b) :
    let v' : VecQ 4 := fun j => if j = b then v j + delta else v j
    matVecQ (blockDiag4S diagGain) v' i = matVecQ (blockDiag4S diagGain) v i := by
  dsimp only
  unfold matVecQ blockDiag4S
  apply sumFin_congr
  intro j
  by_cases hij : i = j
  · subst hij
    simp [hne]
  · simp [hij]

/-- Dense coupling counterexample: a single shared cross-compartment reaction
between pathways 0 and 1 bleeds nonzero residual into compartment 1 immediately
when pathway 0 is perturbed. -/
def denseCoupledS : MatQ 4 4 := fun i j =>
  if i = j then 1 else if i.val = 1 ∧ j.val = 0 then 1 else 0

theorem dense_coupling_leaks_across_compartments :
    let v0 : VecQ 4 := zeroVecQ 4
    let v1 : VecQ 4 := fun j => if j.val = 0 then 1 else 0
    matVecQ denseCoupledS v0 ⟨1, by decide⟩ = 0 ∧
    matVecQ denseCoupledS v1 ⟨1, by decide⟩ = 1 := by
  dsimp only
  simp [matVecQ, denseCoupledS, zeroVecQ, sumFin]
  constructor
  · exact (by simp [Rat.zero_add] : (0 : Rat) + 0 + 0 + 0 + 0 = 0)
  · simp [Rat.zero_add, Rat.add_zero]

end WholeCellMetabolicGlassBrain
