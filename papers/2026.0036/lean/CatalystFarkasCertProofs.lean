import Init

namespace CatalystFarkasCertProofs

/- Exact integer & scaled-rational arithmetic core (zero Float, zero sorry, zero native_decide). -/

def dotInt : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dotInt as bs

def matVec (M : List (List Int)) (x : List Int) : List Int :=
  M.map (fun row => dotInt row x)

def isZeroVec (xs : List Int) : Prop :=
  xs.all (fun x => x == 0) = true

def allNonNeg (xs : List Int) : Prop :=
  xs.all (fun x => decide (0 ≤ x)) = true

def getIntAt (xs : List Int) (idx : Nat) : Int :=
  xs.getD idx 0

def getNatAt (xs : List Nat) (idx : Nat) : Nat :=
  xs.getD idx 0

def zeroOnCut (x : List Int) (cut : List Nat) : Prop :=
  cut.all (fun r => getIntAt x r == 0) = true

def colVec (M : List (List Int)) (j : Nat) : List Int :=
  M.map (fun row => getIntAt row j)

def vecTransposeMul (y : List Int) (M : List (List Int)) (nCols : Nat) : List Int :=
  (List.range nCols).map (fun j => dotInt y (colVec M j))

def checkFarkasDual (M : List (List Int)) (nCols : Nat) (y : List Int) (cut : List Nat) (sideCol : Nat) : Bool :=
  let dualOk := (List.range nCols).all (fun j =>
    if cut.contains j then true else decide (dotInt y (colVec M j) ≤ 0))
  dualOk && decide (dotInt y (colVec M sideCol) < 0)

def checkScaledBounds (x : List Int) (den : Nat) (ubs : List Nat) : Bool :=
  (x.length == ubs.length) &&
  (List.range ubs.length).all (fun j => decide (0 ≤ getIntAt x j && getIntAt x j ≤ (den : Int) * (getNatAt ubs j : Int)))

structure ScaledRatVec where
  den : Nat
  den_pos : 0 < den
  num : List Int

def isSteadyStateConeFlux (M : List (List Int)) (nCols : Nat) (cut : List Nat) (v : ScaledRatVec) : Prop :=
  v.num.length = nCols ∧ isZeroVec (matVec M v.num) ∧ allNonNeg v.num ∧ zeroOnCut v.num cut

def isBoundedWitness (M : List (List Int)) (ubs : List Nat) (cut : List Nat) (exportCol : Nat) (v : ScaledRatVec) : Bool :=
  checkScaledBounds v.num v.den ubs &&
  (matVec M v.num).all (fun z => z == 0) &&
  cut.all (fun r => getIntAt v.num r == 0) &&
  decide (0 < getIntAt v.num exportCol)

theorem dotInt_zero_right : ∀ (a : List Int), dotInt a [] = 0
  | [] => rfl
  | _ :: _ => rfl

theorem dotInt_zero_of_all_zero : ∀ (y xs : List Int), y.length = xs.length → xs.all (fun z => z == 0) = true → dotInt y xs = 0
  | [], [], _, _ => rfl
  | a :: as, b :: bs, hlen, hz => by
    have h1 : (b == 0) = true ∧ bs.all (fun z => z == 0) = true := by
      simpa [List.all_cons, Bool.and_eq_true] using hz
    have hb : b = 0 := eq_of_beq h1.1
    have hlen' : as.length = bs.length := by simpa using hlen
    simp [dotInt, hb, dotInt_zero_of_all_zero as bs hlen' h1.2]

theorem dotInt_add_right : ∀ (y a b : List Int), a.length = b.length →
    dotInt y (List.zipWith (· + ·) a b) = dotInt y a + dotInt y b
  | [], a, b, _ => by
    cases a <;> cases b <;> rfl
  | _ :: _, [], [], _ => rfl
  | c :: cs, a :: as, b :: bs, hlen => by
    have hlen' : as.length = bs.length := by simpa using hlen
    simp only [List.zipWith_cons_cons, dotInt, dotInt_add_right cs as bs hlen']
    rw [Int.mul_add]
    omega

theorem dotInt_scale_right : ∀ (y : List Int) (k : Int) (col : List Int),
    dotInt y (col.map (fun a => a * k)) = dotInt y col * k
  | [], _, _ => by simp [dotInt]
  | _ :: _, _, [] => by simp [dotInt]
  | c :: cs, k, a :: as => by
    simp only [List.map_cons, dotInt, dotInt_scale_right cs k as]
    rw [Int.add_mul, Int.mul_assoc]

theorem sum_map_zero_nat : ∀ (ks : List Nat), (ks.map (fun _ => (0 : Int))).sum = 0
  | [] => rfl
  | _ :: js => by simp [sum_map_zero_nat js]

/- Exact discrete adjoint: sum_j (y . M[:, j]) * x_j = y . (M x). -/
theorem dot_matVec_eq_dual_sum_aux :
    ∀ (y : List Int) (M : List (List Int)) (x : List Int),
    (∀ r ∈ M, r.length = x.length) →
    dotInt y (matVec M x) =
      ((List.range x.length).map (fun j => dotInt y (colVec M j) * getIntAt x j)).sum
  | [], _, x, _ => by
    simp only [dotInt, Int.zero_mul]
    exact (sum_map_zero_nat (List.range x.length)).symm
  | _ :: _, [], x, _ => by
    simp only [matVec, List.map_nil, dotInt, colVec, Int.zero_mul]
    exact (sum_map_zero_nat (List.range x.length)).symm
  | c :: cs, row :: rows, x, hlen => by
    have hrow : row.length = x.length := hlen row (List.mem_cons_self)
    have hrows : ∀ r ∈ rows, r.length = x.length := fun r hr => hlen r (List.mem_cons_of_mem _ hr)
    have ih := dot_matVec_eq_dual_sum_aux cs rows x hrows
    change c * dotInt row x + dotInt cs (matVec rows x) = _
    rw [ih]
    have h_head : c * dotInt row x =
        ((List.range x.length).map (fun j => c * getIntAt row j * getIntAt x j)).sum := by
      have h_inner : ∀ (r xs : List Int), r.length = xs.length →
          c * dotInt r xs = ((List.range xs.length).map (fun j => c * getIntAt r j * getIntAt xs j)).sum := by
        intro r xs hrlen
        induction r generalizing xs with
        | nil =>
          cases xs with
          | nil => simp [dotInt]
          | cons _ _ => simp at hrlen
        | cons a as ih2 =>
          cases xs with
          | nil => simp at hrlen
          | cons b bs =>
            have hbs : as.length = bs.length := by simpa using hrlen
            rw [List.length_cons, List.range_succ_eq_map, List.map_cons, List.sum_cons]
            simp only [dotInt, getIntAt, List.getD_cons_zero, List.map_map]
            have hshift : List.map ((fun j => c * (a :: as).getD j 0 * (b :: bs).getD j 0) ∘ Nat.succ) (List.range bs.length) =
                List.map (fun j => c * as.getD j 0 * bs.getD j 0) (List.range bs.length) := by
              apply List.map_congr_left
              intro j _
              simp
            rw [hshift]
            have ih2_eq := ih2 bs hbs
            simp only [getIntAt] at ih2_eq
            rw [← ih2_eq, Int.mul_add, Int.mul_assoc]
      exact h_inner row x hrow
    rw [h_head]
    have h_sum_add : ∀ (ks : List Nat),
        (ks.map (fun j => c * getIntAt row j * getIntAt x j)).sum +
        (ks.map (fun j => dotInt cs (colVec rows j) * getIntAt x j)).sum =
        (ks.map (fun j => dotInt (c :: cs) (colVec (row :: rows) j) * getIntAt x j)).sum := by
      intro ks
      induction ks with
      | nil => simp
      | cons j js ihk =>
        simp only [List.map_cons, List.sum_cons]
        have hcol : dotInt (c :: cs) (colVec (row :: rows) j) * getIntAt x j =
            c * getIntAt row j * getIntAt x j + dotInt cs (colVec rows j) * getIntAt x j := by
          simp only [colVec, List.map_cons, dotInt]
          rw [Int.add_mul, Int.mul_assoc]
        rw [hcol]
        omega
    exact h_sum_add (List.range x.length)

theorem sum_nonpos_of_all_nonpos : ∀ (ks : List Nat) (f : Nat → Int),
    (∀ j ∈ ks, f j ≤ 0) → (ks.map f).sum ≤ 0
  | [], _, _ => by simp
  | j :: js, f, hnp => by
    simp only [List.map_cons, List.sum_cons]
    have hj : f j ≤ 0 := hnp j (by simp)
    have hrest : (js.map f).sum ≤ 0 := sum_nonpos_of_all_nonpos js f (fun k hk => hnp k (by simp [hk]))
    omega

theorem sum_nonpos_with_strict_neg : ∀ (ks : List Nat) (f : Nat → Int) (target : Nat),
    (∀ j ∈ ks, f j ≤ 0) → target ∈ ks → f target < 0 → (ks.map f).sum < 0
  | [], _, _, _, hmem, _ => by cases hmem
  | j :: js, f, target, hnp, hmem, hlt => by
    simp only [List.map_cons, List.sum_cons]
    have htail_le : (js.map f).sum ≤ 0 :=
      sum_nonpos_of_all_nonpos js f (fun k hk => hnp k (by simp [hk]))
    cases hmem with
    | head => omega
    | tail _ hmem' =>
      have hj : f j ≤ 0 := hnp j (by simp)
      have hsub := sum_nonpos_with_strict_neg js f target (fun k hk => hnp k (by simp [hk])) hmem' hlt
      omega

theorem getIntAt_nonneg_of_allNonNeg (x : List Int) (h : allNonNeg x) (j : Nat) (hj : j < x.length) :
    0 ≤ getIntAt x j := by
  unfold allNonNeg at h
  rw [List.all_eq_true] at h
  have hmem : x[j] ∈ x := List.getElem_mem hj
  have hd := h x[j] hmem
  simp only [getIntAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
  exact of_decide_eq_true hd

/- Master exact Farkas soundness theorem for ANY scaled-rational steady-state flux (unbounded). -/
theorem farkas_dual_blocks_rational_side_flux
    (M : List (List Int)) (nCols : Nat) (y : List Int) (cut : List Nat) (sideCol : Nat)
    (hM_len : y.length = M.length)
    (hM_cols : ∀ r ∈ M, r.length = nCols)
    (hside_lt : sideCol < nCols)
    (_hside_not_cut : cut.contains sideCol = false)
    (hcert : checkFarkasDual M nCols y cut sideCol = true)
    (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux M nCols cut v) :
    ¬ (0 < getIntAt v.num sideCol) := by
  intro hpos
  rcases hv with ⟨hlen, hbal, hnn, hcut⟩
  have h_cols_v : ∀ r ∈ M, r.length = v.num.length := fun r hr => by rw [hlen]; exact hM_cols r hr
  have h_zero_lhs : dotInt y (matVec M v.num) = 0 := by
    apply dotInt_zero_of_all_zero
    · simp [matVec, hM_len]
    · exact hbal
  have h_adj := dot_matVec_eq_dual_sum_aux y M v.num h_cols_v
  rw [hlen] at h_adj
  unfold checkFarkasDual at hcert
  simp only [Bool.and_eq_true] at hcert
  have hdual_all := hcert.1
  have hside_lt_zero : dotInt y (colVec M sideCol) < 0 := of_decide_eq_true hcert.2
  rw [List.all_eq_true] at hdual_all
  have h_term_nonpos : ∀ j ∈ List.range nCols, dotInt y (colVec M j) * getIntAt v.num j ≤ 0 := by
    intro j hj
    have hj_lt : j < nCols := List.mem_range.mp hj
    have hcheck := hdual_all j hj
    by_cases hc : cut.contains j = true
    · unfold zeroOnCut at hcut
      rw [List.all_eq_true] at hcut
      have hmem_cut : j ∈ cut := List.contains_iff_mem.mp hc
      have hxj : getIntAt v.num j = 0 := eq_of_beq (hcut j hmem_cut)
      simp [hxj]
    · simp only [hc, Bool.false_eq_true, ↓reduceIte] at hcheck
      have hdot_le : dotInt y (colVec M j) ≤ 0 := of_decide_eq_true hcheck
      have hxj_ge : 0 ≤ getIntAt v.num j := getIntAt_nonneg_of_allNonNeg v.num hnn j (by omega)
      have hmul : dotInt y (colVec M j) * getIntAt v.num j ≤ 0 * getIntAt v.num j := Int.mul_le_mul_of_nonneg_right hdot_le hxj_ge
      simpa using hmul
  have h_side_neg : dotInt y (colVec M sideCol) * getIntAt v.num sideCol < 0 := by
    have hmul : dotInt y (colVec M sideCol) * getIntAt v.num sideCol < 0 * getIntAt v.num sideCol := by
      exact Int.mul_lt_mul_of_pos_right hside_lt_zero hpos
    simpa using hmul
  have h_sum_neg : ((List.range nCols).map (fun j => dotInt y (colVec M j) * getIntAt v.num j)).sum < 0 := by
    exact sum_nonpos_with_strict_neg (List.range nCols) _ sideCol h_term_nonpos (List.mem_range.mpr hside_lt) h_side_neg
  rw [h_zero_lhs] at h_adj
  omega

/- Exact inclusion-minimality theorem: restoration witnesses rule out every proper subset. -/
theorem no_proper_subset_blocks_of_restorations
    (M : List (List Int)) (nCols : Nat) (cut : List Nat) (sideCol : Nat)
    (hrest : ∀ r ∈ cut, ∃ v : ScaledRatVec, isSteadyStateConeFlux M nCols (cut.filter (fun x => x != r)) v ∧ 0 < getIntAt v.num sideCol)
    (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ cut)
    (hproper : ∃ r ∈ cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux M nCols sub v ∧ 0 < getIntAt v.num sideCol := by
  rcases hproper with ⟨r, hr_in, hr_not⟩
  rcases hrest r hr_in with ⟨v, ⟨hlen, hbal, hnn, hzero⟩, hpos⟩
  refine ⟨v, ⟨hlen, hbal, hnn, ?_⟩, hpos⟩
  unfold zeroOnCut at hzero ⊢
  rw [List.all_eq_true] at hzero ⊢
  intro x hx_sub
  have hx_cut : x ∈ cut := hsub x hx_sub
  have hx_ne : (x != r) = true := by
    have : x ≠ r := fun heq => hr_not (heq ▸ hx_sub)
    simp [bne_iff_ne, this]
  exact hzero x (List.mem_filter.mpr ⟨hx_cut, hx_ne⟩)

/- Exact rational primal survival witness extraction helper. -/
theorem valid_bounded_witness_is_cone_flux
    (M : List (List Int)) (ubs : List Nat) (cut : List Nat) (exportCol : Nat) (v : ScaledRatVec)
    (hv : isBoundedWitness M ubs cut exportCol v = true) :
    isSteadyStateConeFlux M ubs.length cut v ∧ 0 < getIntAt v.num exportCol := by
  unfold isBoundedWitness checkScaledBounds at hv
  simp only [Bool.and_eq_true] at hv
  rcases hv with ⟨⟨⟨⟨hlen_b, hbnd⟩, hbal⟩, hcut⟩, hpos⟩
  have hlen : v.num.length = ubs.length := eq_of_beq hlen_b
  refine ⟨⟨hlen, hbal, ?_, hcut⟩, of_decide_eq_true hpos⟩
  unfold allNonNeg
  rw [List.all_eq_true]
  intro a ha
  rcases List.getElem_of_mem ha with ⟨j, hj, rfl⟩
  rw [List.all_eq_true] at hbnd
  have hj_ub : j ∈ List.range ubs.length := List.mem_range.mpr (by omega)
  have hrange := of_decide_eq_true (hbnd j hj_ub)
  simp only [getIntAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some] at hrange
  exact hrange.1

/- ==================== Network: syngas_methanol_coke ==================== -/
def syngasAtomMatrix : List (List Int) :=
  [[1, 0, 1, 0, 1, 1, 1, 1],
   [0, 2, 0, 2, 4, 4, 0, 2],
   [1, 0, 2, 1, 0, 1, 0, 2]]
def syngasStoich : List (List Int) :=
  [[(-1), (-1), 0, (-1), 0, (-2), (-1), 0, (-1), 0, 0],
   [1, (-3), (-4), (-2), (-3), 0, (-1), 2, 0, 1, (-2)],
   [1, 0, (-1), 0, (-1), 1, 0, 0, 0, 1, 0],
   [(-1), 1, 2, 0, 1, 0, 1, 0, (-1), 0, 1],
   [0, 1, 1, 0, 0, 0, 0, (-1), 0, 0, 0],
   [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1],
   [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
   [0, 0, 0, 0, 0, 0, 0, 0, 1, (-1), (-1)]]
def syngasAugMatrix : List (List Int) :=
  [[(-1), (-1), 0, (-1), 0, (-2), (-1), 0, (-1), 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
   [1, (-3), (-4), (-2), (-3), 0, (-1), 2, 0, 1, (-2), 0, 1, 0, 0, 0, 0, 0, 0, 0],
   [1, 0, (-1), 0, (-1), 1, 0, 0, 0, 1, 0, 0, 0, 0, (-1), 0, 0, 0, 0, 0],
   [(-1), 1, 2, 0, 1, 0, 1, 0, (-1), 0, 1, 0, 0, 1, 0, (-1), 0, 0, 0, 0],
   [0, 1, 1, 0, 0, 0, 0, (-1), 0, 0, 0, 0, 0, 0, 0, 0, (-1), 0, 0, 0],
   [0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, (-1), 0, 0],
   [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1), 0],
   [0, 0, 0, 0, 0, 0, 0, 0, 1, (-1), (-1), 0, 0, 0, 0, 0, 0, 0, 0, (-1)]]
def syngasUpperBounds : List Nat :=
  [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 40, 40, 40, 40, 40, 40, 40, 40, 40]
def syngasNumCols : Nat := 20
def syngasTargetCol : Nat := 17
def syngasSideCol : Nat := 18

theorem syngas_atom_balance_exact :
    (List.range 3).all (fun e =>
      (List.range 11).all (fun r =>
        dotInt (syngasAtomMatrix.getD e []) (colVec syngasStoich r) == 0)) = true := by decide

theorem syngas_aug_cols_uniform : ∀ r ∈ syngasAugMatrix, r.length = syngasNumCols := by decide

/- syngas_methanol_coke_mcs_1: ['R6_Boudouard_Coke', 'R7_CO_Red_Coke', 'R8_CH4_Crack_Coke'] -/
def syngas_mcs1_cut : List Nat := [5, 6, 7]
def syngas_mcs1_dual : List Int := [0, 0, 0, 0, 0, 0, 1, 0]
def syngas_mcs1_primal : ScaledRatVec :=
  ⟨3, by decide, [30, 0, 0, 30, 10, 0, 0, 0, 30, 0, 30, 90, 120, 20, 20, 0, 0, 70, 0, 0]⟩

theorem syngas_mcs1_farkas_blocks_all (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux syngasAugMatrix syngasNumCols syngas_mcs1_cut v) :
    ¬ (0 < getIntAt v.num syngasSideCol) :=
  farkas_dual_blocks_rational_side_flux
    syngasAugMatrix syngasNumCols syngas_mcs1_dual syngas_mcs1_cut syngasSideCol
    (by decide) syngas_aug_cols_uniform (by decide) (by decide) (by decide) v hv

theorem syngas_mcs1_preserves_target :
    isSteadyStateConeFlux syngasAugMatrix syngasNumCols syngas_mcs1_cut syngas_mcs1_primal ∧
    0 < getIntAt syngas_mcs1_primal.num syngasTargetCol :=
  valid_bounded_witness_is_cone_flux
    syngasAugMatrix syngasUpperBounds syngas_mcs1_cut syngasTargetCol syngas_mcs1_primal (by decide)

def syngas_mcs1_rest_r5 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 20, 0, 0, 10, 0, 0, 0, 10, 0]⟩
def syngas_mcs1_rest_r6 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 10, 10, 0, 0, 10, 0, 0, 10, 0]⟩
def syngas_mcs1_rest_r7 : ScaledRatVec :=
  ⟨1, by decide, [0, 10, 0, 0, 0, 0, 0, 10, 10, 0, 10, 20, 30, 0, 0, 10, 0, 10, 10, 0]⟩

theorem syngas_mcs1_minimal_restorations :
    ∀ r ∈ syngas_mcs1_cut, ∃ v : ScaledRatVec,
      isSteadyStateConeFlux syngasAugMatrix syngasNumCols (syngas_mcs1_cut.filter (fun x => x != r)) v ∧
      0 < getIntAt v.num syngasSideCol := by
  intro r hr
  simp only [syngas_mcs1_cut, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs1_rest_r5, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs1_cut.filter (fun x => x != 5)) syngasSideCol syngas_mcs1_rest_r5 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs1_rest_r6, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs1_cut.filter (fun x => x != 6)) syngasSideCol syngas_mcs1_rest_r6 (by decide)⟩
  · subst hr
    exact ⟨syngas_mcs1_rest_r7, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs1_cut.filter (fun x => x != 7)) syngasSideCol syngas_mcs1_rest_r7 (by decide)⟩

theorem syngas_mcs1_no_proper_subset_blocks (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ syngas_mcs1_cut) (hproper : ∃ r ∈ syngas_mcs1_cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux syngasAugMatrix syngasNumCols sub v ∧ 0 < getIntAt v.num syngasSideCol :=
  no_proper_subset_blocks_of_restorations syngasAugMatrix syngasNumCols syngas_mcs1_cut syngasSideCol syngas_mcs1_minimal_restorations sub hsub hproper

/- syngas_methanol_coke_mcs_2: ['R2_CO_Methanation', 'R3_CO2_Methanation', 'R6_Boudouard_Coke', 'R7_CO_Red_Coke'] -/
def syngas_mcs2_cut : List Nat := [1, 2, 5, 6]
def syngas_mcs2_dual : List Int := [0, 0, 0, 0, 1, 0, 1, 0]
def syngas_mcs2_primal : ScaledRatVec :=
  ⟨3, by decide, [30, 0, 0, 30, 10, 0, 0, 0, 30, 0, 30, 90, 120, 20, 20, 0, 0, 70, 0, 0]⟩

theorem syngas_mcs2_farkas_blocks_all (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux syngasAugMatrix syngasNumCols syngas_mcs2_cut v) :
    ¬ (0 < getIntAt v.num syngasSideCol) :=
  farkas_dual_blocks_rational_side_flux
    syngasAugMatrix syngasNumCols syngas_mcs2_dual syngas_mcs2_cut syngasSideCol
    (by decide) syngas_aug_cols_uniform (by decide) (by decide) (by decide) v hv

theorem syngas_mcs2_preserves_target :
    isSteadyStateConeFlux syngasAugMatrix syngasNumCols syngas_mcs2_cut syngas_mcs2_primal ∧
    0 < getIntAt syngas_mcs2_primal.num syngasTargetCol :=
  valid_bounded_witness_is_cone_flux
    syngasAugMatrix syngasUpperBounds syngas_mcs2_cut syngasTargetCol syngas_mcs2_primal (by decide)

def syngas_mcs2_rest_r1 : ScaledRatVec :=
  ⟨1, by decide, [0, 10, 0, 0, 0, 0, 0, 10, 10, 0, 10, 20, 30, 0, 0, 10, 0, 10, 10, 0]⟩
def syngas_mcs2_rest_r2 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 10, 0, 0, 0, 0, 10, 10, 10, 0, 10, 10, 0, 0, 10, 0, 0, 10, 0]⟩
def syngas_mcs2_rest_r5 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 20, 0, 0, 10, 0, 0, 0, 10, 0]⟩
def syngas_mcs2_rest_r6 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 0, 0, 10, 0, 10, 0, 0, 30, 0, 10, 10, 0, 0, 0, 10, 10]⟩

theorem syngas_mcs2_minimal_restorations :
    ∀ r ∈ syngas_mcs2_cut, ∃ v : ScaledRatVec,
      isSteadyStateConeFlux syngasAugMatrix syngasNumCols (syngas_mcs2_cut.filter (fun x => x != r)) v ∧
      0 < getIntAt v.num syngasSideCol := by
  intro r hr
  simp only [syngas_mcs2_cut, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs2_rest_r1, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs2_cut.filter (fun x => x != 1)) syngasSideCol syngas_mcs2_rest_r1 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs2_rest_r2, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs2_cut.filter (fun x => x != 2)) syngasSideCol syngas_mcs2_rest_r2 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs2_rest_r5, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs2_cut.filter (fun x => x != 5)) syngasSideCol syngas_mcs2_rest_r5 (by decide)⟩
  · subst hr
    exact ⟨syngas_mcs2_rest_r6, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs2_cut.filter (fun x => x != 6)) syngasSideCol syngas_mcs2_rest_r6 (by decide)⟩

theorem syngas_mcs2_no_proper_subset_blocks (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ syngas_mcs2_cut) (hproper : ∃ r ∈ syngas_mcs2_cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux syngasAugMatrix syngasNumCols sub v ∧ 0 < getIntAt v.num syngasSideCol :=
  no_proper_subset_blocks_of_restorations syngasAugMatrix syngasNumCols syngas_mcs2_cut syngasSideCol syngas_mcs2_minimal_restorations sub hsub hproper

/- syngas_methanol_coke_mcs_3: ['R1_WGS', 'R2_CO_Methanation', 'R6_Boudouard_Coke', 'R7_CO_Red_Coke', 'R9_Formate_Hydration'] -/
def syngas_mcs3_cut : List Nat := [0, 1, 5, 6, 8]
def syngas_mcs3_dual : List Int := [0, 0, 1, 0, 1, 0, 1, 1]
def syngas_mcs3_primal : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 10, 20, 40, 0, 40, 0, 10, 0, 0]⟩

theorem syngas_mcs3_farkas_blocks_all (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux syngasAugMatrix syngasNumCols syngas_mcs3_cut v) :
    ¬ (0 < getIntAt v.num syngasSideCol) :=
  farkas_dual_blocks_rational_side_flux
    syngasAugMatrix syngasNumCols syngas_mcs3_dual syngas_mcs3_cut syngasSideCol
    (by decide) syngas_aug_cols_uniform (by decide) (by decide) (by decide) v hv

theorem syngas_mcs3_preserves_target :
    isSteadyStateConeFlux syngasAugMatrix syngasNumCols syngas_mcs3_cut syngas_mcs3_primal ∧
    0 < getIntAt syngas_mcs3_primal.num syngasTargetCol :=
  valid_bounded_witness_is_cone_flux
    syngasAugMatrix syngasUpperBounds syngas_mcs3_cut syngasTargetCol syngas_mcs3_primal (by decide)

def syngas_mcs3_rest_r0 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 10, 0, 0, 0, 0, 10, 0, 0, 0, 10, 10, 0, 0, 10, 0, 0, 10, 0]⟩
def syngas_mcs3_rest_r1 : ScaledRatVec :=
  ⟨1, by decide, [0, 10, 0, 0, 0, 0, 0, 10, 0, 0, 0, 10, 10, 30, 0, 40, 0, 0, 10, 0]⟩
def syngas_mcs3_rest_r5 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 10, 0, 0, 10, 0, 10, 0, 0, 0, 20, 20, 20, 0, 40, 0, 0, 20, 0]⟩
def syngas_mcs3_rest_r6 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 10, 10, 30, 0, 40, 0, 0, 10, 0]⟩
def syngas_mcs3_rest_r8 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 10, 0, 0, 0, 0, 10, 10, 10, 0, 10, 10, 0, 0, 10, 0, 0, 10, 0]⟩

theorem syngas_mcs3_minimal_restorations :
    ∀ r ∈ syngas_mcs3_cut, ∃ v : ScaledRatVec,
      isSteadyStateConeFlux syngasAugMatrix syngasNumCols (syngas_mcs3_cut.filter (fun x => x != r)) v ∧
      0 < getIntAt v.num syngasSideCol := by
  intro r hr
  simp only [syngas_mcs3_cut, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs3_rest_r0, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs3_cut.filter (fun x => x != 0)) syngasSideCol syngas_mcs3_rest_r0 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs3_rest_r1, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs3_cut.filter (fun x => x != 1)) syngasSideCol syngas_mcs3_rest_r1 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs3_rest_r5, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs3_cut.filter (fun x => x != 5)) syngasSideCol syngas_mcs3_rest_r5 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs3_rest_r6, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs3_cut.filter (fun x => x != 6)) syngasSideCol syngas_mcs3_rest_r6 (by decide)⟩
  · subst hr
    exact ⟨syngas_mcs3_rest_r8, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs3_cut.filter (fun x => x != 8)) syngasSideCol syngas_mcs3_rest_r8 (by decide)⟩

theorem syngas_mcs3_no_proper_subset_blocks (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ syngas_mcs3_cut) (hproper : ∃ r ∈ syngas_mcs3_cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux syngasAugMatrix syngasNumCols sub v ∧ 0 < getIntAt v.num syngasSideCol :=
  no_proper_subset_blocks_of_restorations syngasAugMatrix syngasNumCols syngas_mcs3_cut syngasSideCol syngas_mcs3_minimal_restorations sub hsub hproper

/- syngas_methanol_coke_mcs_4: ['R1_WGS', 'R2_CO_Methanation', 'R6_Boudouard_Coke', 'R7_CO_Red_Coke', 'R10_Formate_Decomp'] -/
def syngas_mcs4_cut : List Nat := [0, 1, 5, 6, 9]
def syngas_mcs4_dual : List Int := [0, 0, 1, 0, 1, 0, 1, 0]
def syngas_mcs4_primal : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 10, 0, 0, 0, 0, 10, 0, 10, 20, 40, 0, 0, 0, 0, 20, 0, 0]⟩

theorem syngas_mcs4_farkas_blocks_all (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux syngasAugMatrix syngasNumCols syngas_mcs4_cut v) :
    ¬ (0 < getIntAt v.num syngasSideCol) :=
  farkas_dual_blocks_rational_side_flux
    syngasAugMatrix syngasNumCols syngas_mcs4_dual syngas_mcs4_cut syngasSideCol
    (by decide) syngas_aug_cols_uniform (by decide) (by decide) (by decide) v hv

theorem syngas_mcs4_preserves_target :
    isSteadyStateConeFlux syngasAugMatrix syngasNumCols syngas_mcs4_cut syngas_mcs4_primal ∧
    0 < getIntAt syngas_mcs4_primal.num syngasTargetCol :=
  valid_bounded_witness_is_cone_flux
    syngasAugMatrix syngasUpperBounds syngas_mcs4_cut syngasTargetCol syngas_mcs4_primal (by decide)

def syngas_mcs4_rest_r0 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 10, 0, 0, 0, 0, 10, 10, 0, 0, 20, 10, 0, 0, 0, 0, 0, 10, 10]⟩
def syngas_mcs4_rest_r1 : ScaledRatVec :=
  ⟨1, by decide, [0, 10, 0, 0, 0, 0, 0, 10, 0, 0, 0, 10, 10, 0, 0, 10, 0, 0, 10, 0]⟩
def syngas_mcs4_rest_r5 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 10, 0, 0, 10, 0, 10, 0, 0, 0, 20, 20, 0, 0, 20, 0, 0, 20, 0]⟩
def syngas_mcs4_rest_r6 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 10, 10, 0, 0, 10, 0, 0, 10, 0]⟩
def syngas_mcs4_rest_r9 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 10, 0, 0, 0, 0, 10, 10, 10, 0, 10, 10, 0, 0, 10, 0, 0, 10, 0]⟩

theorem syngas_mcs4_minimal_restorations :
    ∀ r ∈ syngas_mcs4_cut, ∃ v : ScaledRatVec,
      isSteadyStateConeFlux syngasAugMatrix syngasNumCols (syngas_mcs4_cut.filter (fun x => x != r)) v ∧
      0 < getIntAt v.num syngasSideCol := by
  intro r hr
  simp only [syngas_mcs4_cut, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs4_rest_r0, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs4_cut.filter (fun x => x != 0)) syngasSideCol syngas_mcs4_rest_r0 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs4_rest_r1, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs4_cut.filter (fun x => x != 1)) syngasSideCol syngas_mcs4_rest_r1 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs4_rest_r5, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs4_cut.filter (fun x => x != 5)) syngasSideCol syngas_mcs4_rest_r5 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨syngas_mcs4_rest_r6, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs4_cut.filter (fun x => x != 6)) syngasSideCol syngas_mcs4_rest_r6 (by decide)⟩
  · subst hr
    exact ⟨syngas_mcs4_rest_r9, valid_bounded_witness_is_cone_flux syngasAugMatrix syngasUpperBounds (syngas_mcs4_cut.filter (fun x => x != 9)) syngasSideCol syngas_mcs4_rest_r9 (by decide)⟩

theorem syngas_mcs4_no_proper_subset_blocks (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ syngas_mcs4_cut) (hproper : ∃ r ∈ syngas_mcs4_cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux syngasAugMatrix syngasNumCols sub v ∧ 0 < getIntAt v.num syngasSideCol :=
  no_proper_subset_blocks_of_restorations syngasAugMatrix syngasNumCols syngas_mcs4_cut syngasSideCol syngas_mcs4_minimal_restorations sub hsub hproper

/- ==================== Network: ammonia_nox_hydrazine ==================== -/
def ammoniaAtomMatrix : List (List Int) :=
  [[2, 0, 1, 0, 1, 1, 2, 0, 2],
   [0, 2, 3, 0, 0, 0, 0, 2, 4],
   [0, 0, 0, 2, 1, 2, 1, 1, 0]]
def ammoniaStoich : List (List Int) :=
  [[(-1), (-1), 0, (-2), 0, 0, 0, 5, 0, (-1), 0, 0],
   [(-3), 0, 0, 0, (-1), 0, 0, 0, (-2), (-2), (-1), 0],
   [2, 0, 0, 0, 0, (-4), (-2), (-4), 0, 0, 2, 0],
   [0, (-1), (-1), (-1), 0, (-5), (-2), 0, (-1), 0, 0, (-3)],
   [0, 2, (-2), 0, (-2), 4, 0, (-6), 0, 0, 0, 0],
   [0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
   [0, 0, 0, 2, 1, 0, 1, 0, 0, 0, 0, 2],
   [0, 0, 0, 0, 1, 6, 3, 6, 2, 0, 0, 4],
   [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, (-1), (-2)]]
def ammoniaAugMatrix : List (List Int) :=
  [[(-1), (-1), 0, (-2), 0, 0, 0, 5, 0, (-1), 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
   [(-3), 0, 0, 0, (-1), 0, 0, 0, (-2), (-2), (-1), 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
   [2, 0, 0, 0, 0, (-4), (-2), (-4), 0, 0, 2, 0, 0, 0, 0, (-1), 0, 0, 0, 0, 0],
   [0, (-1), (-1), (-1), 0, (-5), (-2), 0, (-1), 0, 0, (-3), 0, 0, 1, 0, 0, 0, 0, 0, 0],
   [0, 2, (-2), 0, (-2), 4, 0, (-6), 0, 0, 0, 0, 0, 0, 0, 0, (-1), 0, 0, 0, 0],
   [0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (-1), 0, 0, 0],
   [0, 0, 0, 2, 1, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, (-1), 0, 0],
   [0, 0, 0, 0, 1, 6, 3, 6, 2, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, (-1), 0],
   [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, (-1), (-2), 0, 0, 0, 0, 0, 0, 0, 0, (-1)]]
def ammoniaUpperBounds : List Nat :=
  [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 40, 40, 40, 40, 40, 40, 40, 40, 40]
def ammoniaNumCols : Nat := 21
def ammoniaTargetCol : Nat := 15
def ammoniaSideCol : Nat := 18

theorem ammonia_atom_balance_exact :
    (List.range 3).all (fun e =>
      (List.range 12).all (fun r =>
        dotInt (ammoniaAtomMatrix.getD e []) (colVec ammoniaStoich r) == 0)) = true := by decide

theorem ammonia_aug_cols_uniform : ∀ r ∈ ammoniaAugMatrix, r.length = ammoniaNumCols := by decide

/- ammonia_nox_hydrazine_mcs_1: ['R4_N2O_from_N2', 'R5_NO_Red_N2O', 'R7_NH3_Ox_N2O', 'R10_Hydrazine_Synth'] -/
def ammonia_mcs1_cut : List Nat := [3, 4, 6, 9]
def ammonia_mcs1_dual : List Int := [0, 0, 0, 0, 0, 0, 1, 0, 1]
def ammonia_mcs1_primal : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 30, 0, 20, 0, 0, 0, 0, 0]⟩

theorem ammonia_mcs1_farkas_blocks_all (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols ammonia_mcs1_cut v) :
    ¬ (0 < getIntAt v.num ammoniaSideCol) :=
  farkas_dual_blocks_rational_side_flux
    ammoniaAugMatrix ammoniaNumCols ammonia_mcs1_dual ammonia_mcs1_cut ammoniaSideCol
    (by decide) ammonia_aug_cols_uniform (by decide) (by decide) (by decide) v hv

theorem ammonia_mcs1_preserves_target :
    isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols ammonia_mcs1_cut ammonia_mcs1_primal ∧
    0 < getIntAt ammonia_mcs1_primal.num ammoniaTargetCol :=
  valid_bounded_witness_is_cone_flux
    ammoniaAugMatrix ammoniaUpperBounds ammonia_mcs1_cut ammoniaTargetCol ammonia_mcs1_primal (by decide)

def ammonia_mcs1_rest_r3 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 30, 30, 10, 20, 0, 0, 20, 0, 0]⟩
def ammonia_mcs1_rest_r4 : ScaledRatVec :=
  ⟨1, by decide, [10, 10, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 20, 40, 10, 20, 0, 0, 10, 10, 0]⟩
def ammonia_mcs1_rest_r6 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 10, 30, 20, 0, 0, 0, 10, 30, 0]⟩
def ammonia_mcs1_rest_r9 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 5, 10, 20, 15, 0, 0, 0, 10, 20, 0]⟩

theorem ammonia_mcs1_minimal_restorations :
    ∀ r ∈ ammonia_mcs1_cut, ∃ v : ScaledRatVec,
      isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols (ammonia_mcs1_cut.filter (fun x => x != r)) v ∧
      0 < getIntAt v.num ammoniaSideCol := by
  intro r hr
  simp only [ammonia_mcs1_cut, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs1_rest_r3, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs1_cut.filter (fun x => x != 3)) ammoniaSideCol ammonia_mcs1_rest_r3 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs1_rest_r4, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs1_cut.filter (fun x => x != 4)) ammoniaSideCol ammonia_mcs1_rest_r4 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs1_rest_r6, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs1_cut.filter (fun x => x != 6)) ammoniaSideCol ammonia_mcs1_rest_r6 (by decide)⟩
  · subst hr
    exact ⟨ammonia_mcs1_rest_r9, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs1_cut.filter (fun x => x != 9)) ammoniaSideCol ammonia_mcs1_rest_r9 (by decide)⟩

theorem ammonia_mcs1_no_proper_subset_blocks (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ ammonia_mcs1_cut) (hproper : ∃ r ∈ ammonia_mcs1_cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols sub v ∧ 0 < getIntAt v.num ammoniaSideCol :=
  no_proper_subset_blocks_of_restorations ammoniaAugMatrix ammoniaNumCols ammonia_mcs1_cut ammoniaSideCol ammonia_mcs1_minimal_restorations sub hsub hproper

/- ammonia_nox_hydrazine_mcs_2: ['R4_N2O_from_N2', 'R5_NO_Red_N2O', 'R7_NH3_Ox_N2O', 'R12_Hydrazine_Ox_N2O'] -/
def ammonia_mcs2_cut : List Nat := [3, 4, 6, 11]
def ammonia_mcs2_dual : List Int := [0, 0, 0, 0, 0, 0, 1, 0, 0]
def ammonia_mcs2_primal : ScaledRatVec :=
  ⟨3, by decide, [30, 0, 0, 0, 0, 0, 0, 0, 0, 10, 10, 0, 40, 120, 0, 80, 0, 0, 0, 0, 0]⟩

theorem ammonia_mcs2_farkas_blocks_all (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols ammonia_mcs2_cut v) :
    ¬ (0 < getIntAt v.num ammoniaSideCol) :=
  farkas_dual_blocks_rational_side_flux
    ammoniaAugMatrix ammoniaNumCols ammonia_mcs2_dual ammonia_mcs2_cut ammoniaSideCol
    (by decide) ammonia_aug_cols_uniform (by decide) (by decide) (by decide) v hv

theorem ammonia_mcs2_preserves_target :
    isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols ammonia_mcs2_cut ammonia_mcs2_primal ∧
    0 < getIntAt ammonia_mcs2_primal.num ammoniaTargetCol :=
  valid_bounded_witness_is_cone_flux
    ammoniaAugMatrix ammoniaUpperBounds ammonia_mcs2_cut ammoniaTargetCol ammonia_mcs2_primal (by decide)

def ammonia_mcs2_rest_r3 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 10, 0, 0, 0, 20, 0, 0]⟩
def ammonia_mcs2_rest_r4 : ScaledRatVec :=
  ⟨1, by decide, [0, 10, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 10, 10, 10, 0, 0, 0, 10, 10, 0]⟩
def ammonia_mcs2_rest_r6 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 10, 30, 20, 0, 0, 0, 10, 30, 0]⟩
def ammonia_mcs2_rest_r11 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 5, 10, 20, 15, 0, 0, 0, 10, 20, 0]⟩

theorem ammonia_mcs2_minimal_restorations :
    ∀ r ∈ ammonia_mcs2_cut, ∃ v : ScaledRatVec,
      isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols (ammonia_mcs2_cut.filter (fun x => x != r)) v ∧
      0 < getIntAt v.num ammoniaSideCol := by
  intro r hr
  simp only [ammonia_mcs2_cut, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs2_rest_r3, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs2_cut.filter (fun x => x != 3)) ammoniaSideCol ammonia_mcs2_rest_r3 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs2_rest_r4, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs2_cut.filter (fun x => x != 4)) ammoniaSideCol ammonia_mcs2_rest_r4 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs2_rest_r6, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs2_cut.filter (fun x => x != 6)) ammoniaSideCol ammonia_mcs2_rest_r6 (by decide)⟩
  · subst hr
    exact ⟨ammonia_mcs2_rest_r11, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs2_cut.filter (fun x => x != 11)) ammoniaSideCol ammonia_mcs2_rest_r11 (by decide)⟩

theorem ammonia_mcs2_no_proper_subset_blocks (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ ammonia_mcs2_cut) (hproper : ∃ r ∈ ammonia_mcs2_cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols sub v ∧ 0 < getIntAt v.num ammoniaSideCol :=
  no_proper_subset_blocks_of_restorations ammoniaAugMatrix ammoniaNumCols ammonia_mcs2_cut ammoniaSideCol ammonia_mcs2_minimal_restorations sub hsub hproper

/- ammonia_nox_hydrazine_mcs_3: ['R2_NO_Synthesis', 'R4_N2O_from_N2', 'R6_Ostwald_NO', 'R7_NH3_Ox_N2O', 'R10_Hydrazine_Synth'] -/
def ammonia_mcs3_cut : List Nat := [1, 3, 5, 6, 9]
def ammonia_mcs3_dual : List Int := [0, 0, 0, 0, 1, 0, 2, 0, 2]
def ammonia_mcs3_primal : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 30, 0, 20, 0, 0, 0, 0, 0]⟩

theorem ammonia_mcs3_farkas_blocks_all (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols ammonia_mcs3_cut v) :
    ¬ (0 < getIntAt v.num ammoniaSideCol) :=
  farkas_dual_blocks_rational_side_flux
    ammoniaAugMatrix ammoniaNumCols ammonia_mcs3_dual ammonia_mcs3_cut ammoniaSideCol
    (by decide) ammonia_aug_cols_uniform (by decide) (by decide) (by decide) v hv

theorem ammonia_mcs3_preserves_target :
    isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols ammonia_mcs3_cut ammonia_mcs3_primal ∧
    0 < getIntAt ammonia_mcs3_primal.num ammoniaTargetCol :=
  valid_bounded_witness_is_cone_flux
    ammoniaAugMatrix ammoniaUpperBounds ammonia_mcs3_cut ammoniaTargetCol ammonia_mcs3_primal (by decide)

def ammonia_mcs3_rest_r1 : ScaledRatVec :=
  ⟨1, by decide, [0, 10, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 10, 10, 10, 0, 0, 0, 10, 10, 0]⟩
def ammonia_mcs3_rest_r3 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 10, 0, 0, 0, 20, 0, 0]⟩
def ammonia_mcs3_rest_r5 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 10, 5, 0, 0, 0, 0, 0, 0, 10, 40, 25, 0, 0, 0, 10, 40, 0]⟩
def ammonia_mcs3_rest_r6 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 10, 30, 20, 0, 0, 0, 10, 30, 0]⟩
def ammonia_mcs3_rest_r9 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 5, 10, 20, 15, 0, 0, 0, 10, 20, 0]⟩

theorem ammonia_mcs3_minimal_restorations :
    ∀ r ∈ ammonia_mcs3_cut, ∃ v : ScaledRatVec,
      isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols (ammonia_mcs3_cut.filter (fun x => x != r)) v ∧
      0 < getIntAt v.num ammoniaSideCol := by
  intro r hr
  simp only [ammonia_mcs3_cut, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs3_rest_r1, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs3_cut.filter (fun x => x != 1)) ammoniaSideCol ammonia_mcs3_rest_r1 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs3_rest_r3, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs3_cut.filter (fun x => x != 3)) ammoniaSideCol ammonia_mcs3_rest_r3 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs3_rest_r5, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs3_cut.filter (fun x => x != 5)) ammoniaSideCol ammonia_mcs3_rest_r5 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs3_rest_r6, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs3_cut.filter (fun x => x != 6)) ammoniaSideCol ammonia_mcs3_rest_r6 (by decide)⟩
  · subst hr
    exact ⟨ammonia_mcs3_rest_r9, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs3_cut.filter (fun x => x != 9)) ammoniaSideCol ammonia_mcs3_rest_r9 (by decide)⟩

theorem ammonia_mcs3_no_proper_subset_blocks (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ ammonia_mcs3_cut) (hproper : ∃ r ∈ ammonia_mcs3_cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols sub v ∧ 0 < getIntAt v.num ammoniaSideCol :=
  no_proper_subset_blocks_of_restorations ammoniaAugMatrix ammoniaNumCols ammonia_mcs3_cut ammoniaSideCol ammonia_mcs3_minimal_restorations sub hsub hproper

/- ammonia_nox_hydrazine_mcs_4: ['R2_NO_Synthesis', 'R4_N2O_from_N2', 'R6_Ostwald_NO', 'R7_NH3_Ox_N2O', 'R12_Hydrazine_Ox_N2O'] -/
def ammonia_mcs4_cut : List Nat := [1, 3, 5, 6, 11]
def ammonia_mcs4_dual : List Int := [0, 0, 0, 0, 1, 0, 2, 0, 0]
def ammonia_mcs4_primal : ScaledRatVec :=
  ⟨3, by decide, [30, 0, 0, 0, 0, 0, 0, 0, 0, 10, 10, 0, 40, 120, 0, 80, 0, 0, 0, 0, 0]⟩

theorem ammonia_mcs4_farkas_blocks_all (v : ScaledRatVec)
    (hv : isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols ammonia_mcs4_cut v) :
    ¬ (0 < getIntAt v.num ammoniaSideCol) :=
  farkas_dual_blocks_rational_side_flux
    ammoniaAugMatrix ammoniaNumCols ammonia_mcs4_dual ammonia_mcs4_cut ammoniaSideCol
    (by decide) ammonia_aug_cols_uniform (by decide) (by decide) (by decide) v hv

theorem ammonia_mcs4_preserves_target :
    isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols ammonia_mcs4_cut ammonia_mcs4_primal ∧
    0 < getIntAt ammonia_mcs4_primal.num ammoniaTargetCol :=
  valid_bounded_witness_is_cone_flux
    ammoniaAugMatrix ammoniaUpperBounds ammonia_mcs4_cut ammoniaTargetCol ammonia_mcs4_primal (by decide)

def ammonia_mcs4_rest_r1 : ScaledRatVec :=
  ⟨1, by decide, [0, 10, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 10, 10, 10, 0, 0, 0, 10, 10, 0]⟩
def ammonia_mcs4_rest_r3 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 10, 0, 0, 0, 20, 0, 0]⟩
def ammonia_mcs4_rest_r5 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 10, 5, 0, 0, 0, 0, 0, 0, 10, 40, 25, 0, 0, 0, 10, 40, 0]⟩
def ammonia_mcs4_rest_r6 : ScaledRatVec :=
  ⟨1, by decide, [10, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 10, 30, 20, 0, 0, 0, 10, 30, 0]⟩
def ammonia_mcs4_rest_r11 : ScaledRatVec :=
  ⟨1, by decide, [0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 0, 5, 10, 20, 15, 0, 0, 0, 10, 20, 0]⟩

theorem ammonia_mcs4_minimal_restorations :
    ∀ r ∈ ammonia_mcs4_cut, ∃ v : ScaledRatVec,
      isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols (ammonia_mcs4_cut.filter (fun x => x != r)) v ∧
      0 < getIntAt v.num ammoniaSideCol := by
  intro r hr
  simp only [ammonia_mcs4_cut, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs4_rest_r1, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs4_cut.filter (fun x => x != 1)) ammoniaSideCol ammonia_mcs4_rest_r1 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs4_rest_r3, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs4_cut.filter (fun x => x != 3)) ammoniaSideCol ammonia_mcs4_rest_r3 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs4_rest_r5, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs4_cut.filter (fun x => x != 5)) ammoniaSideCol ammonia_mcs4_rest_r5 (by decide)⟩
  rcases hr with rfl | hr
  · exact ⟨ammonia_mcs4_rest_r6, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs4_cut.filter (fun x => x != 6)) ammoniaSideCol ammonia_mcs4_rest_r6 (by decide)⟩
  · subst hr
    exact ⟨ammonia_mcs4_rest_r11, valid_bounded_witness_is_cone_flux ammoniaAugMatrix ammoniaUpperBounds (ammonia_mcs4_cut.filter (fun x => x != 11)) ammoniaSideCol ammonia_mcs4_rest_r11 (by decide)⟩

theorem ammonia_mcs4_no_proper_subset_blocks (sub : List Nat)
    (hsub : ∀ x ∈ sub, x ∈ ammonia_mcs4_cut) (hproper : ∃ r ∈ ammonia_mcs4_cut, r ∉ sub) :
    ∃ v : ScaledRatVec, isSteadyStateConeFlux ammoniaAugMatrix ammoniaNumCols sub v ∧ 0 < getIntAt v.num ammoniaSideCol :=
  no_proper_subset_blocks_of_restorations ammoniaAugMatrix ammoniaNumCols ammonia_mcs4_cut ammoniaSideCol ammonia_mcs4_minimal_restorations sub hsub hproper

end CatalystFarkasCertProofs
