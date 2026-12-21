/-
  RegulatedEcGemProofs.lean
  Formal algebraic proofs for V3-8D:
    1. Layer-1 transcriptional off-mask monotonicity, GPR antitonicity, and MCS cut-set soundness.
    2. Enzyme-mass sMOMENT polytope monotonicity, H^1 = 0 Gordan looplessness compatibility,
       and exact Farkas dual infeasibility witness over rational/integer flux spaces.
    3. Proteomics-weighted isoenzyme dominance bounds (vs unweighted Boolean OR masking).

  Pure Lean 4.37.1 core using only standard kernel axioms.
-/

namespace RegulatedEcGemProofs

/-- Finite-dimensional rational/integer dot product over a finite list of indices. -/
def dotInt {α : Type} (xs : List α) (f g : α → Int) : Int :=
  match xs with
  | [] => 0
  | a :: rest => f a * g a + dotInt rest f g

theorem dotInt_add_right {α : Type} (xs : List α) (f g h : α → Int) :
    dotInt xs f (fun a => g a + h a) = dotInt xs f g + dotInt xs f h := by
  induction xs with
  | nil => simp [dotInt]
  | cons a rest ih =>
    simp [dotInt, ih, Int.mul_add]
    omega

theorem dotInt_nonneg {α : Type} (xs : List α) (f g : α → Int)
    (h : ∀ a, a ∈ xs → 0 ≤ f a * g a) :
    0 ≤ dotInt xs f g := by
  induction xs with
  | nil => simp [dotInt]
  | cons a rest ih =>
    have ha : 0 ≤ f a * g a := h a (by simp)
    have hr : 0 ≤ dotInt rest f g := ih (fun b hb => h b (by simp [hb]))
    simp [dotInt]
    omega

theorem dotInt_pos_of_mem {α : Type} (xs : List α) (f g : α → Int)
    (hnonneg : ∀ a, a ∈ xs → 0 ≤ f a * g a)
    {a0 : α} (hmem : a0 ∈ xs) (hpos : 0 < f a0 * g a0) :
    0 < dotInt xs f g := by
  induction xs with
  | nil => cases hmem
  | cons a rest ih =>
    simp [dotInt]
    cases List.mem_cons.mp hmem with
    | inl heq =>
      subst heq
      have hr : 0 ≤ dotInt rest f g :=
        dotInt_nonneg rest f g (fun b hb => hnonneg b (by simp [hb]))
      omega
    | inr hrest =>
      have ha : 0 ≤ f a * g a := hnonneg a (by simp)
      have hr : 0 < dotInt rest f g :=
        ih (fun b hb => hnonneg b (by simp [hb])) hrest
      omega

theorem dotInt_nonpos_of_all_nonpos {α : Type} (xs : List α) (f g : α → Int)
    (hle : ∀ a, a ∈ xs → f a * g a ≤ 0) :
    dotInt xs f g ≤ 0 := by
  induction xs with
  | nil => simp [dotInt]
  | cons a rest ih =>
    have ha : f a * g a ≤ 0 := hle a (by simp)
    have hr : dotInt rest f g ≤ 0 := ih (fun b hb => hle b (by simp [hb]))
    simp [dotInt]
    omega

theorem dotInt_neg_of_all_neg {α : Type} (xs : List α) (f g : α → Int)
    (hneg : ∀ a, a ∈ xs → f a * g a < 0)
    (hne : xs ≠ []) :
    dotInt xs f g < 0 := by
  cases xs with
  | nil => exact absurd rfl hne
  | cons a rest =>
    have ha : f a * g a < 0 := hneg a (by simp)
    have hrest : dotInt rest f g ≤ 0 :=
      dotInt_nonpos_of_all_nonpos rest f g (fun b hb => Int.le_of_lt (hneg b (by simp [hb])))
    simp [dotInt]
    omega

theorem dotInt_zero_right {α : Type} (xs : List α) (f : α → Int) :
    dotInt xs f (fun _ => 0) = 0 := by
  induction xs with
  | nil => simp [dotInt]
  | cons a rest ih => simp [dotInt, ih]

theorem dotInt_mul_pull {α : Type} (xs : List α) (c : Int) (f g : α → Int) :
    c * dotInt xs f g = dotInt xs g (fun a => c * f a) := by
  induction xs with
  | nil => simp [dotInt]
  | cons a rest ih =>
    have hcomm : c * (f a * g a) = g a * (c * f a) := by
      rw [Int.mul_comm (f a) (g a), ← Int.mul_assoc, Int.mul_comm c (g a), Int.mul_assoc]
    simp only [dotInt, Int.mul_add, ih, hcomm]

theorem dotInt_swap {α β : Type} (ms : List α) (rs : List β)
    (S : α → β → Int) (mu : α → Int) (w : β → Int) :
    dotInt ms mu (fun i => dotInt rs (S i) w) =
    dotInt rs w (fun j => dotInt ms mu (fun i => S i j)) := by
  induction ms with
  | nil =>
    simp [dotInt, dotInt_zero_right]
  | cons i mrest ihm =>
    have hdist :
        dotInt rs w (fun j => mu i * S i j + dotInt mrest mu (fun k => S k j)) =
        dotInt rs w (fun j => mu i * S i j) +
        dotInt rs w (fun j => dotInt mrest mu (fun k => S k j)) :=
      dotInt_add_right rs w (fun j => mu i * S i j) (fun j => dotInt mrest mu (fun k => S k j))
    have hpull :
        mu i * dotInt rs (S i) w = dotInt rs w (fun j => mu i * S i j) :=
      dotInt_mul_pull rs (mu i) (S i) w
    simp only [dotInt, ihm, hdist, hpull]

/-! ## Section 1: Layer-1 Transcriptional Off-Mask Monotonicity & Cut-Set Soundness -/

/-- Monotone Boolean Gene-Protein-Reaction (GPR) abstract syntax tree. -/
inductive GprExpr (Gene : Type) where
  | gene : Gene → GprExpr Gene
  | conj : GprExpr Gene → GprExpr Gene → GprExpr Gene
  | disj : GprExpr Gene → GprExpr Gene → GprExpr Gene
  | constTrue : GprExpr Gene

/-- Evaluate a GPR formula given a predicate `isOff` marking knocked-out / repressed genes. -/
def evalGpr {Gene : Type} (isOff : Gene → Bool) : GprExpr Gene → Bool
  | .gene g => !isOff g
  | .conj a b => evalGpr isOff a && evalGpr isOff b
  | .disj a b => evalGpr isOff a || evalGpr isOff b
  | .constTrue => true

/-- Off-mask inclusion: every gene repressed/KO'd under `m1` is also off under `m2`. -/
def MaskSubset {Gene : Type} (m1 m2 : Gene → Bool) : Prop :=
  ∀ g, m1 g = true → m2 g = true

/-- Union of two Boolean gene off-masks (e.g., KO set union Layer-1 repression mask). -/
def maskUnion {Gene : Type} (m1 m2 : Gene → Bool) (g : Gene) : Bool :=
  m1 g || m2 g

/-- Empty off-mask (unregulated wild type). -/
def emptyMask {Gene : Type} : Gene → Bool := fun _ => false

theorem emptyMask_subset {Gene : Type} (m : Gene → Bool) :
    MaskSubset emptyMask m := by
  intro g h
  simp [emptyMask] at h

theorem maskUnion_subset_left {Gene : Type} (m1 m2 : Gene → Bool) :
    MaskSubset m1 (maskUnion m1 m2) := by
  intro g h
  simp [maskUnion, h]

theorem maskUnion_subset_right {Gene : Type} (m1 m2 : Gene → Bool) :
    MaskSubset m2 (maskUnion m1 m2) := by
  intro g h
  simp [maskUnion, h]

/-- Theorem 1.1: Monotone GPR evaluation is antitone in the off-mask (`m1 ⊆ m2`). -/
theorem evalGpr_antitone {Gene : Type} (e : GprExpr Gene) (m1 m2 : Gene → Bool)
    (hsub : MaskSubset m1 m2) :
    evalGpr m2 e = true → evalGpr m1 e = true := by
  induction e with
  | constTrue => intro _; rfl
  | gene g =>
    intro h
    simp only [evalGpr, Bool.not_eq_true'] at h ⊢
    cases hm1 : m1 g with
    | false => rfl
    | true =>
      have hm2 : m2 g = true := hsub g hm1
      rw [hm2] at h
      contradiction
  | conj a b iha ihb =>
    intro h
    simp only [evalGpr, Bool.and_eq_true] at h ⊢
    exact ⟨iha h.1, ihb h.2⟩
  | disj a b iha ihb =>
    intro h
    simp only [evalGpr, Bool.or_eq_true] at h ⊢
    cases h with
    | inl ha => exact Or.inl (iha ha)
    | inr hb => exact Or.inr (ihb hb)

/-- Flux-cone feasibility under steady state `S v = 0`, flux bounds, and GPR off-mask. -/
structure StoichNetwork (Met Rxn Gene : Type) where
  mets : List Met
  rxns : List Rxn
  S : Met → Rxn → Int
  lb : Rxn → Int
  ub : Rxn → Int
  gpr : Rxn → GprExpr Gene
  bioRxn : Rxn

def Feasible {Met Rxn Gene : Type} (net : StoichNetwork Met Rxn Gene)
    (offMask : Gene → Bool) (v : Rxn → Int) : Prop :=
  (∀ i, i ∈ net.mets → dotInt net.rxns (net.S i) v = 0) ∧
  (∀ j, net.lb j ≤ v j ∧ v j ≤ net.ub j) ∧
  (∀ j, evalGpr offMask (net.gpr j) = false → v j = 0)

/-- Theorem 1.2: Layer-1 off-mask monotonicity: `m1 ⊆ m2 → Feasible(S, m2) ⊆ Feasible(S, m1)`. -/
theorem offMask_feasible_subset {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene) (m1 m2 : Gene → Bool)
    (hsub : MaskSubset m1 m2) (v : Rxn → Int) :
    Feasible net m2 v → Feasible net m1 v := by
  rintro ⟨hss, hbnd, hgpr⟩
  refine ⟨hss, hbnd, ?_⟩
  intro j hj1
  apply hgpr j
  cases hj2 : evalGpr m2 (net.gpr j) with
  | false => rfl
  | true =>
    have hcontra : evalGpr m1 (net.gpr j) = true := evalGpr_antitone (net.gpr j) m1 m2 hsub hj2
    rw [hcontra] at hj1
    contradiction

/-- Theorem 1.3: Specialization to unregulated baseline (`Feasible(S, M) ⊆ Feasible(S, ∅)`). -/
theorem offMask_subset_unregulated {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene) (m : Gene → Bool) (v : Rxn → Int) :
    Feasible net m v → Feasible net emptyMask v :=
  offMask_feasible_subset net emptyMask m (emptyMask_subset m) v

/-- A cut set `K` certifies lethality (no feasible flux exceeds threshold `theta`). -/
def IsCutSet {Met Rxn Gene : Type} (net : StoichNetwork Met Rxn Gene)
    (baseMask koMask : Gene → Bool) (theta : Int) : Prop :=
  ∀ v, Feasible net (maskUnion baseMask koMask) v → v net.bioRxn ≤ theta

/-- Theorem 1.4: Cut-set soundness under Layer-1 repression: every cut set under `∅` remains valid under any `M`. -/
theorem cutSet_sound_under_layer1 {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene) (regMask koMask : Gene → Bool) (theta : Int)
    (hcut : IsCutSet net emptyMask koMask theta) :
    IsCutSet net regMask koMask theta := by
  intro v hv
  apply hcut v
  apply offMask_feasible_subset net (maskUnion emptyMask koMask) (maskUnion regMask koMask)
  · intro g hg
    simp [maskUnion, emptyMask] at hg ⊢
    exact Or.inr hg
  · exact hv

/-- Theorem 1.5: No phantom rescue: if `koMask` is lethal (`v_bio ≤ theta`) with `regMask`, adding extra KOs stays lethal. -/
theorem extra_ko_no_phantom_rescue {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene) (regMask k1 k2 : Gene → Bool) (theta : Int)
    (hsub : MaskSubset k1 k2)
    (hcut : IsCutSet net regMask k1 theta) :
    IsCutSet net regMask k2 theta := by
  intro v hv
  apply hcut v
  apply offMask_feasible_subset net (maskUnion regMask k1) (maskUnion regMask k2)
  · intro g hg
    simp only [maskUnion, Bool.or_eq_true] at hg ⊢
    cases hg with
    | inl hr => exact Or.inl hr
    | inr hk => exact Or.inr (hsub g hk)
  · exact hv

/-! ## Section 2: sMOMENT Enzyme-Mass Polytope, Gordan H^1=0 Compatibility, and Farkas Dual -/

/-- Enzyme-constrained sMOMENT feasibility with integer/scaled nonnegative costs and proteome pool `poolCap`. -/
def SmomentFeasible {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene)
    (offMask : Gene → Bool)
    (enzCost : Rxn → Int)
    (poolCap : Int)
    (v : Rxn → Int) : Prop :=
  Feasible net offMask v ∧ dotInt net.rxns enzCost (fun j => Int.natAbs (v j)) ≤ poolCap

/-- Theorem 2.1: Every sMOMENT-feasible flux is stoichiometrically feasible. -/
theorem smoment_implies_stoich_feasible {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene) (offMask : Gene → Bool)
    (enzCost : Rxn → Int) (poolCap : Int) (v : Rxn → Int) :
    SmomentFeasible net offMask enzCost poolCap v → Feasible net offMask v :=
  fun h => h.1

/-- Theorem 2.2: Shrinking the proteome budget (`p1 ≤ p2`) monotonically shrinks the sMOMENT polytope. -/
theorem smoment_pool_monotone {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene) (offMask : Gene → Bool)
    (enzCost : Rxn → Int) (p1 p2 : Int) (hp : p1 ≤ p2) (v : Rxn → Int) :
    SmomentFeasible net offMask enzCost p1 v → SmomentFeasible net offMask enzCost p2 v := by
  rintro ⟨hfeas, hcap⟩
  exact ⟨hfeas, Int.le_trans hcap hp⟩

/-- Strict Gordan dual potential certifying no directed internal loop on `activeCore`. -/
def HasGordanPotential {Met Rxn : Type}
    (mets : List Met) (S : Met → Rxn → Int)
    (activeCore : List Rxn) (mu : Met → Int) : Prop :=
  ∀ j, j ∈ activeCore → dotInt mets mu (fun i => S i j) < 0

/-- A steady-state nonnegative internal cycle supported on `activeCore` with at least one strictly positive flux. -/
def IsPositiveSteadyCycle {Met Rxn : Type}
    (mets : List Met) (S : Met → Rxn → Int)
    (activeCore : List Rxn) (w : Rxn → Int) : Prop :=
  (∀ i, i ∈ mets → dotInt activeCore (S i) w = 0) ∧
  (∀ j, j ∈ activeCore → 0 ≤ w j) ∧
  (∃ j0, j0 ∈ activeCore ∧ 0 < w j0)

/-- Theorem 2.3: Gordan dual certificate strictly forbids every nonzero steady-state internal cycle (`H^1 = 0`). -/
theorem gordan_forbids_steady_cycle {Met Rxn : Type}
    (mets : List Met) (S : Met → Rxn → Int)
    (activeCore : List Rxn) (mu : Met → Int) (w : Rxn → Int)
    (hgordan : HasGordanPotential mets S activeCore mu)
    (hcyc : IsPositiveSteadyCycle mets S activeCore w) :
    False := by
  rcases hcyc with ⟨hss, hnn, j0, hj0, hw0⟩
  have hzero_gen : ∀ (ms : List Met),
      (∀ i, i ∈ ms → dotInt activeCore (S i) w = 0) →
      dotInt ms mu (fun i => dotInt activeCore (S i) w) = 0 := by
    intro ms hms
    induction ms with
    | nil => simp [dotInt]
    | cons i rest ih =>
      have hi : dotInt activeCore (S i) w = 0 := hms i (by simp)
      have hrest : dotInt rest mu (fun k => dotInt activeCore (S k) w) = 0 :=
        ih (fun k hk => hms k (by simp [hk]))
      simp [dotInt, hi, hrest]
  have hzero : dotInt mets mu (fun i => dotInt activeCore (S i) w) = 0 :=
    hzero_gen mets hss
  have hswap :
      dotInt mets mu (fun i => dotInt activeCore (S i) w) =
      dotInt activeCore w (fun j => dotInt mets mu (fun i => S i j)) :=
    dotInt_swap mets activeCore S mu w
  have hsum_zero : dotInt activeCore w (fun j => dotInt mets mu (fun i => S i j)) = 0 := by
    rw [← hswap]
    exact hzero
  -- Negate the second factor so every term is nonnegative and term j0 is strictly positive.
  have hneg_zero :
      dotInt activeCore w (fun j => -(dotInt mets mu (fun i => S i j))) = 0 := by
    have hflip : ∀ (rs : List Rxn),
        dotInt rs w (fun j => -(dotInt mets mu (fun i => S i j))) =
        -(dotInt rs w (fun j => dotInt mets mu (fun i => S i j))) := by
      intro rs
      induction rs with
      | nil => simp [dotInt]
      | cons j rrest ihr =>
        simp only [dotInt, ihr, Int.mul_neg]
        omega
    rw [hflip activeCore, hsum_zero]
    rfl
  have hpos :
      0 < dotInt activeCore w (fun j => -(dotInt mets mu (fun i => S i j))) := by
    apply dotInt_pos_of_mem activeCore w (fun j => -(dotInt mets mu (fun i => S i j)))
    · intro j hj
      have h1 : 0 ≤ w j := hnn j hj
      have h2 : 0 ≤ -(dotInt mets mu (fun i => S i j)) := by
        have := hgordan j hj
        omega
      exact Int.mul_nonneg h1 h2
    · exact hj0
    · have h2 : 0 < -(dotInt mets mu (fun i => S i j0)) := by
        have := hgordan j0 hj0
        omega
      exact Int.mul_pos hw0 h2
  omega

/-- Theorem 2.4: sMOMENT enzyme-mass crowding is strictly compatible with Gordan H^1=0 looplessness. -/
theorem smoment_gordan_compatible {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene) (offMask : Gene → Bool)
    (enzCost : Rxn → Int) (poolCap : Int)
    (activeCore : List Rxn) (mu : Met → Int) (v : Rxn → Int)
    (_hsm : SmomentFeasible net offMask enzCost poolCap v)
    (hgordan : HasGordanPotential net.mets net.S activeCore mu) :
    ∀ w, IsPositiveSteadyCycle net.mets net.S activeCore w → False :=
  fun w hw => gordan_forbids_steady_cycle net.mets net.S activeCore mu w hgordan hw

/-- Theorem 2.5: Exact Farkas dual infeasibility witness for the sMOMENT proteome inequality. -/
theorem smoment_farkas_infeasible {Met Rxn Gene : Type}
    (net : StoichNetwork Met Rxn Gene) (offMask : Gene → Bool)
    (enzCost : Rxn → Int) (poolCap : Int)
    (y : Met → Int) (alpha : Int) (halpha : 0 ≤ alpha)
    (hdual : ∀ v,
      (∀ j, net.lb j ≤ v j ∧ v j ≤ net.ub j) →
      (∀ j, evalGpr offMask (net.gpr j) = false → v j = 0) →
      0 < dotInt net.mets y (fun i => dotInt net.rxns (net.S i) v) +
          alpha * (dotInt net.rxns enzCost (fun j => Int.natAbs (v j)) - poolCap)) :
    ¬ ∃ v, SmomentFeasible net offMask enzCost poolCap v := by
  rintro ⟨v, ⟨hss, hbnd, hgpr⟩, hcap⟩
  have h1 : dotInt net.mets y (fun i => dotInt net.rxns (net.S i) v) = 0 := by
    have : ∀ (ms : List Met),
        (∀ i, i ∈ ms → dotInt net.rxns (net.S i) v = 0) →
        dotInt ms y (fun i => dotInt net.rxns (net.S i) v) = 0 := by
      intro ms hms
      induction ms with
      | nil => simp [dotInt]
      | cons i rest ih =>
        have hi : dotInt net.rxns (net.S i) v = 0 := hms i (by simp)
        have hrest : dotInt rest y (fun k => dotInt net.rxns (net.S k) v) = 0 :=
          ih (fun k hk => hms k (by simp [hk]))
        simp [dotInt, hi, hrest]
    exact this net.mets hss
  have h2 : alpha * (dotInt net.rxns enzCost (fun j => Int.natAbs (v j)) - poolCap) ≤ 0 := by
    have hdiff : dotInt net.rxns enzCost (fun j => Int.natAbs (v j)) - poolCap ≤ 0 := by omega
    have hneg : 0 ≤ alpha * (poolCap - dotInt net.rxns enzCost (fun j => Int.natAbs (v j))) :=
      Int.mul_nonneg halpha (by omega)
    have heq :
        alpha * (dotInt net.rxns enzCost (fun j => Int.natAbs (v j)) - poolCap) =
        -(alpha * (poolCap - dotInt net.rxns enzCost (fun j => Int.natAbs (v j)))) := by
      rw [← Int.mul_neg]
      congr 1
      omega
    omega
  have hpos := hdual v hbnd hgpr
  omega

/-! ## Section 3: Proteomics-Weighted Isoenzyme Dominance (Exact Integer Numerators / Shared Denominator) -/

/--
  Represent proteomics copy numbers `(cDom, cCryp)` with `cDom + cCryp > 0`
  and scaled relative enzyme activities `0 ≤ aDom, aCryp ≤ scale` (`scale > 0`).
  Weighted total capacity numerator is `cDom * aDom + cCryp * aCryp`
  over denominator `(cDom + cCryp) * scale`.
-/
def weightedCapNum (cDom cCryp aDom aCryp : Int) : Int :=
  cDom * aDom + cCryp * aCryp

/-- Unweighted Boolean OR full-capacity numerator (stays at 100% when cryptic isozyme is WT). -/
def boolOrCapNum (cDom cCryp scale : Int) : Int :=
  (cDom + cCryp) * scale

/-- Theorem 3.1: Weighted capacity is bounded in `[0, 1]` (`0 ≤ capNum ≤ (cDom + cCryp) * scale`). -/
theorem weighted_cap_bounded (cDom cCryp aDom aCryp scale : Int)
    (hcD : 0 ≤ cDom) (hcC : 0 ≤ cCryp)
    (haD0 : 0 ≤ aDom) (haD1 : aDom ≤ scale)
    (haC0 : 0 ≤ aCryp) (haC1 : aCryp ≤ scale) :
    0 ≤ weightedCapNum cDom cCryp aDom aCryp ∧
    weightedCapNum cDom cCryp aDom aCryp ≤ boolOrCapNum cDom cCryp scale := by
  constructor
  · exact Int.add_nonneg (Int.mul_nonneg hcD haD0) (Int.mul_nonneg hcC haC0)
  · have h1 : cDom * aDom ≤ cDom * scale := Int.mul_le_mul_of_nonneg_left haD1 hcD
    have h2 : cCryp * aCryp ≤ cCryp * scale := Int.mul_le_mul_of_nonneg_left haC1 hcC
    have hdist : (cDom + cCryp) * scale = cDom * scale + cCryp * scale := Int.add_mul cDom cCryp scale
    simp only [weightedCapNum, boolOrCapNum, hdist]
    omega

/-- Theorem 3.2: Loss of dominant isozyme (`aDom = 0`) bounds reaction ceiling by cryptic share even when `aCryp = scale`. -/
theorem dominant_ko_bounds_by_cryptic (cDom cCryp aCryp scale : Int)
    (hcC : 0 ≤ cCryp) (haC1 : aCryp ≤ scale) :
    weightedCapNum cDom cCryp 0 aCryp ≤ cCryp * scale := by
  have h2 : cCryp * aCryp ≤ cCryp * scale := Int.mul_le_mul_of_nonneg_left haC1 hcC
  simp only [weightedCapNum, Int.mul_zero, Int.zero_add]
  exact h2

/-- Theorem 3.3: Whenever `cDom > 0` and `aDom < scale`, proteomics-weighted capacity is strictly below Boolean OR (`1`). -/
theorem weighted_cap_strictly_below_boolean_or (cDom cCryp aDom aCryp scale : Int)
    (hcD : 0 < cDom) (hcC : 0 ≤ cCryp)
    (haD : aDom < scale) (haC : aCryp ≤ scale) :
    weightedCapNum cDom cCryp aDom aCryp < boolOrCapNum cDom cCryp scale := by
  have h1 : cDom * aDom < cDom * scale := Int.mul_lt_mul_of_pos_left haD hcD
  have h2 : cCryp * aCryp ≤ cCryp * scale := Int.mul_le_mul_of_nonneg_left haC hcC
  have hdist : (cDom + cCryp) * scale = cDom * scale + cCryp * scale := Int.add_mul cDom cCryp scale
  simp only [weightedCapNum, boolOrCapNum, hdist]
  omega

/-- Theorem 3.4: Dominant isozyme sensitivity strictly exceeds cryptic isozyme sensitivity for equal loss `delta > 0`. -/
theorem dominant_isozyme_dominates_sensitivity (cDom cCryp scale delta : Int)
    (hdom : cCryp < cDom) (hdelta : 0 < delta) :
    weightedCapNum cDom cCryp (scale - delta) scale <
    weightedCapNum cDom cCryp scale (scale - delta) := by
  have hd : cCryp * delta < cDom * delta := Int.mul_lt_mul_of_pos_right hdom hdelta
  have hL : weightedCapNum cDom cCryp (scale - delta) scale = (cDom + cCryp) * scale - cDom * delta := by
    simp only [weightedCapNum, Int.mul_sub, Int.add_mul]
    omega
  have hR : weightedCapNum cDom cCryp scale (scale - delta) = (cDom + cCryp) * scale - cCryp * delta := by
    simp only [weightedCapNum, Int.mul_sub, Int.add_mul]
    omega
  omega

end RegulatedEcGemProofs
