import Std
import BF16Exact
import SchurScale
import CholeskySOS
import BlockDiagZeroBleed

/-!
# Verified Single-Pass Executable Checkers and Soundness Refinement Proofs

Provides tail-recursive `ByteArray`/`Array`-backed executable checkers invoked directly
by `BF16CertChecker.lean` AND machine-checked Lean 4.37.1 refinement theorems proving
that every acceptance (`true` / `some`) strictly implies the arbitrary-dimension
mathematical theorems in `BF16Exact`, `SchurScale`, `CholeskySOS`, and `BlockDiagZeroBleed`.
-/

namespace VerifiedExec

open BF16Exact
open SchurScale
open CholeskySOS
open BlockDiagZeroBleed

-- ============================================================================
-- Section 1: Exact Little-Endian Binary Readers & Boundedness
-- ============================================================================

/-- Read little-endian 16-bit unsigned integer at element index `idx` (`0` if out of bounds). -/
@[inline] def readU16LE (b : ByteArray) (idx : Nat) : Nat :=
  let off := idx * 2
  if off + 1 < b.size then
    (b.get! off).toNat + (b.get! (off + 1)).toNat * 256
  else
    0

theorem readU16LE_lt (b : ByteArray) (idx : Nat) : readU16LE b idx < 65536 := by
  unfold readU16LE
  dsimp only
  split
  · have h0 : (b.get! (idx * 2)).toNat < 256 := UInt8.toNat_lt _
    have h1 : (b.get! (idx * 2 + 1)).toNat < 256 := UInt8.toNat_lt _
    omega
  · decide

/-- Exact integer ceiling square root: smallest `s` with `s * s ≥ n`. -/
@[inline] def ceilSqrt (n : Nat) : Nat :=
  let r := Nat.sqrt n
  if r * r == n then r else r + 1

theorem ceilSqrt_sq_ge (n : Nat) : n ≤ ceilSqrt n * ceilSqrt n := by
  unfold ceilSqrt
  by_cases h : Nat.sqrt n * Nat.sqrt n = n
  · simp [h]
  · simp only [beq_iff_eq, h, ↓reduceIte]
    exact Nat.le_of_lt (Nat.lt_succ_sqrt n)

private theorem array_getD_setIfInBounds {α : Type} (xs : Array α) (i j : Nat) (v d : α)
    (hi : i < xs.size) :
    (xs.setIfInBounds i v).getD j d = if i = j then v else xs.getD j d := by
  unfold Array.getD
  have hsz : (xs.setIfInBounds i v).size = xs.size := Array.size_setIfInBounds
  by_cases hj : j < xs.size
  · have hj' : j < (xs.setIfInBounds i v).size := by omega
    simp only [hj, hj', ↓reduceDIte]
    exact Array.getElem_setIfInBounds hj
  · have hj' : ¬ j < (xs.setIfInBounds i v).size := by omega
    have hne : ¬ i = j := by omega
    simp only [hj, hj', hne, ↓reduceDIte, ↓reduceIte]

private theorem array_getD_replicate {α : Type} (n j : Nat) (v d : α) (hj : j < n) :
    (Array.replicate n v).getD j d = v := by
  unfold Array.getD
  have hj' : j < (Array.replicate n v).size := by rw [Array.size_replicate]; exact hj
  simp only [hj', ↓reduceDIte]
  exact Array.getElem_replicate _

-- ============================================================================
-- Section 2: Tail-Recursive Loop Primitives & Exact `Fin` Equivalence
-- ============================================================================

/-- Tail-recursive universal check over `0 ≤ k < n` (compiles to a zero-stack C loop). -/
def allUpTo (p : Nat → Bool) : Nat → Bool
  | 0 => true
  | k + 1 => if p k then allUpTo p k else false

theorem allUpTo_eq_true_iff (p : Nat → Bool) :
    ∀ n : Nat, allUpTo p n = true ↔ ∀ i : Fin n, p i.val = true := by
  intro n
  induction n with
  | zero =>
    constructor
    · intro _ i; exact Fin.elim0 i
    · intro _; rfl
  | succ n ih =>
    simp only [allUpTo]
    constructor
    · intro h i
      by_cases hp : p n = true
      · simp only [hp, ↓reduceIte] at h
        have hprev := ih.mp h
        by_cases hlast : i.val = n
        · rw [hlast]; exact hp
        · exact hprev ⟨i.val, by omega⟩
      · simp only [hp, ↓reduceIte, Bool.false_eq_true] at h
    · intro h
      have hlast : p n = true := h (Fin.last n)
      simp only [hlast, ↓reduceIte]
      exact ih.mpr (fun i => h i.castSucc)

/-- Tail-recursive `Nat` sum over `0 ≤ k < n`. -/
def sumUpToNatAcc (f : Nat → Nat) : Nat → Nat → Nat
  | 0, acc => acc
  | k + 1, acc => sumUpToNatAcc f k (acc + f k)

def sumUpToNat (f : Nat → Nat) (n : Nat) : Nat :=
  sumUpToNatAcc f n 0

theorem sumUpToNatAcc_eq (f : Nat → Nat) :
    ∀ (n acc : Nat), sumUpToNatAcc f n acc = acc + sumFinNat (fun i : Fin n => f i.val) := by
  intro n
  induction n with
  | zero =>
    intro acc
    simp [sumUpToNatAcc, sumFinNat]
  | succ n ih =>
    intro acc
    simp only [sumUpToNatAcc, sumFinNat]
    rw [ih (acc + f n)]
    dsimp [Fin.castSucc, Fin.last]
    omega

theorem sumUpToNat_eq_sumFinNat (f : Nat → Nat) (n : Nat) :
    sumUpToNat f n = sumFinNat (fun i : Fin n => f i.val) := by
  unfold sumUpToNat
  rw [sumUpToNatAcc_eq]
  omega

/-- Tail-recursive `Int` sum over `0 ≤ k < n`. -/
def sumUpToIntAcc (f : Nat → Int) : Nat → Int → Int
  | 0, acc => acc
  | k + 1, acc => sumUpToIntAcc f k (acc + f k)

def sumUpToInt (f : Nat → Int) (n : Nat) : Int :=
  sumUpToIntAcc f n 0

theorem sumUpToIntAcc_eq (f : Nat → Int) :
    ∀ (n : Nat) (acc : Int), sumUpToIntAcc f n acc = acc + sumFinInt (fun i : Fin n => f i.val) := by
  intro n
  induction n with
  | zero =>
    intro acc
    simp [sumUpToIntAcc, sumFinInt]
  | succ n ih =>
    intro acc
    simp only [sumUpToIntAcc, sumFinInt]
    rw [ih (acc + f n)]
    dsimp [Fin.castSucc, Fin.last]
    omega

theorem sumUpToInt_eq_sumFinInt (f : Nat → Int) (n : Nat) :
    sumUpToInt f n = sumFinInt (fun i : Fin n => f i.val) := by
  unfold sumUpToInt
  rw [sumUpToIntAcc_eq]
  omega

-- ============================================================================
-- Section 3: Verified Single-Pass Cache-Friendly Weighted Schur Checker
-- ============================================================================

/-- Functional view of a raw 2D little-endian BF16 `ByteArray` matrix. -/
def rawMatrixAt (raw : ByteArray) (cols : Nat) {m n : Nat} (i : Fin m) (j : Fin n) : Nat :=
  readU16LE raw (i.val * cols + j.val)

/-- Functional view of a 1D `Array Nat`. -/
def natVecAt (arr : Array Nat) {n : Nat} (i : Fin n) : Nat :=
  arr.getD i.val 0

/-- Functional view of a 2D row-major `Array Int`. -/
def intMatAt (arr : Array Int) (cols : Nat) {m n : Nat} (i : Fin m) (j : Fin n) : Int :=
  arr.getD (i.val * cols + j.val) 0

/-- Single-pass row scanner: verifies `rawFitsFloor eBase` on every entry in row `r`,
computes exact weighted `rowSum = ∑_j rawLocalAbs eBase raw[r,j] * v[j]`,
and accumulates `rawLocalAbs eBase raw[r,j] * uVal` into `colSums[j]` in-place. -/
def scanRowSchur (raw : ByteArray) (cols eBase r uVal : Nat) (vVec : Array Nat)
    : Nat → Nat → Array Nat → Option (Nat × Array Nat)
  | 0, rowSum, colSums => some (rowSum, colSums)
  | j + 1, rowSum, colSums =>
    let u16 := readU16LE raw (r * cols + j)
    if rawFitsFloor eBase u16 then
      let mag := rawLocalAbs eBase u16
      let vj := vVec.getD j 0
      let prevC := colSums.getD j 0
      let colSums' := colSums.setIfInBounds j (prevC + mag * uVal)
      scanRowSchur raw cols eBase r uVal vVec j (rowSum + mag * vj) colSums'
    else
      none

theorem scanRowSchur_spec (raw : ByteArray) (cols eBase r uVal : Nat) (vVec : Array Nat) :
    ∀ (k rowAcc : Nat) (colSums : Array Nat) (rowOut : Nat) (colOut : Array Nat),
      colSums.size = cols →
      k ≤ cols →
      scanRowSchur raw cols eBase r uVal vVec k rowAcc colSums = some (rowOut, colOut) →
      colOut.size = cols ∧
      (∀ j : Fin k, rawFitsFloor eBase (readU16LE raw (r * cols + j.val)) = true) ∧
      rowOut = rowAcc + sumFinNat (fun j : Fin k => rawLocalAbs eBase (readU16LE raw (r * cols + j.val)) * vVec.getD j.val 0) ∧
      (∀ j : Nat, j < cols →
        colOut.getD j 0 =
          if j < k then
            colSums.getD j 0 + rawLocalAbs eBase (readU16LE raw (r * cols + j)) * uVal
          else
            colSums.getD j 0) := by
  intro k
  induction k with
  | zero =>
    intro rowAcc colSums rowOut colOut hsz _ heq
    simp only [scanRowSchur, Option.some.injEq, Prod.mk.injEq] at heq
    rcases heq with ⟨rfl, rfl⟩
    refine ⟨hsz, fun j => Fin.elim0 j, ?_, ?_⟩
    · simp [sumFinNat]
    · intro j _; simp
  | succ k ih =>
    intro rowAcc colSums rowOut colOut hsz hkle hcall
    simp only [scanRowSchur] at hcall
    by_cases hfit : rawFitsFloor eBase (readU16LE raw (r * cols + k)) = true
    · simp only [hfit, ↓reduceIte] at hcall
      let magK := rawLocalAbs eBase (readU16LE raw (r * cols + k))
      let colSums' := colSums.setIfInBounds k (colSums.getD k 0 + magK * uVal)
      have hsz' : colSums'.size = cols := by
        dsimp [colSums']
        rw [Array.size_setIfInBounds, hsz]
      have hrec := ih (rowAcc + magK * vVec.getD k 0) colSums' rowOut colOut hsz' (by omega) hcall
      rcases hrec with ⟨hszOut, hfitPrev, hrowEq, hcolEq⟩
      refine ⟨hszOut, ?_, ?_, ?_⟩
      · intro j
        by_cases hjk : j.val = k
        · rw [hjk]; exact hfit
        · exact hfitPrev ⟨j.val, by omega⟩
      · simp only [sumFinNat]
        dsimp [Fin.castSucc, Fin.last]
        rw [hrowEq]
        dsimp [magK]
        omega
      · intro j hj
        have hstep := hcolEq j hj
        have hget' : colSums'.getD j 0 =
            if k = j then colSums.getD k 0 + magK * uVal else colSums.getD j 0 := by
          dsimp [colSums']
          exact array_getD_setIfInBounds colSums k j (colSums.getD k 0 + magK * uVal) 0 (by omega)
        by_cases hjk : j < k
        · have hne : ¬ k = j := by omega
          have hlt1 : j < k + 1 := by omega
          simp only [hjk, ↓reduceIte] at hstep
          simp only [hne, ↓reduceIte] at hget'
          simp only [hlt1, ↓reduceIte]
          rw [hstep, hget']
        · by_cases heqk : j = k
          · subst heqk
            have hlt1 : j < j + 1 := by omega
            have hnotlt : ¬ j < j := by omega
            simp only [hnotlt, ↓reduceIte] at hstep
            simp only [↓reduceIte] at hget'
            simp only [hlt1, ↓reduceIte]
            rw [hstep, hget']
          · have hnotlt1 : ¬ j < k + 1 := by omega
            have hne : ¬ k = j := by omega
            simp only [hjk, ↓reduceIte] at hstep
            simp only [hne, ↓reduceIte] at hget'
            simp only [hnotlt1, ↓reduceIte]
            rw [hstep, hget']
    · simp only [hfit, ↓reduceIte, reduceCtorEq] at hcall

/-- Single-pass matrix scanner across `0 ≤ r < rows`:
checks every row `r` satisfies `rawFitsFloor eBase` and `rowSum ≤ R * u[r]`,
accumulating `colSums` simultaneously in one cache-friendly row-major sweep. -/
def scanAllRowsSchur (raw : ByteArray) (cols eBase R : Nat) (uVec vVec : Array Nat)
    : Nat → Nat → Array Nat → Option (Nat × Array Nat)
  | 0, maxR, colSums => some (maxR, colSums)
  | r + 1, maxR, colSums =>
    let ui := uVec.getD r 0
    match scanRowSchur raw cols eBase r ui vVec cols 0 colSums with
    | none => none
    | some (rowSum, colSums') =>
      if rowSum ≤ R * ui then
        let ratio := if ui == 0 then 0 else (rowSum + ui - 1) / ui
        let maxR' := if ratio > maxR then ratio else maxR
        scanAllRowsSchur raw cols eBase R uVec vVec r maxR' colSums'
      else
        none

theorem scanAllRowsSchur_spec (raw : ByteArray) (cols eBase R : Nat) (uVec vVec : Array Nat) :
    ∀ (m maxAcc : Nat) (colSums : Array Nat) (maxOut : Nat) (colOut : Array Nat),
      colSums.size = cols →
      scanAllRowsSchur raw cols eBase R uVec vVec m maxAcc colSums = some (maxOut, colOut) →
      colOut.size = cols ∧
      (∀ (i : Fin m) (j : Fin cols), rawFitsFloor eBase (readU16LE raw (i.val * cols + j.val)) = true) ∧
      (∀ i : Fin m,
        sumFinNat (fun j : Fin cols => rawLocalAbs eBase (readU16LE raw (i.val * cols + j.val)) * vVec.getD j.val 0) ≤
          R * uVec.getD i.val 0) ∧
      (∀ j : Nat, j < cols →
        colOut.getD j 0 =
          colSums.getD j 0 +
            sumFinNat (fun i : Fin m => rawLocalAbs eBase (readU16LE raw (i.val * cols + j)) * uVec.getD i.val 0)) := by
  intro m
  induction m with
  | zero =>
    intro maxAcc colSums maxOut colOut hsz hcall
    simp only [scanAllRowsSchur, Option.some.injEq, Prod.mk.injEq] at hcall
    rcases hcall with ⟨rfl, rfl⟩
    refine ⟨hsz, fun i => Fin.elim0 i, fun i => Fin.elim0 i, ?_⟩
    intro j _
    simp [sumFinNat]
  | succ m ih =>
    intro maxAcc colSums maxOut colOut hsz hcall
    unfold scanAllRowsSchur at hcall
    dsimp only at hcall
    cases hscan : scanRowSchur raw cols eBase m (uVec.getD m 0) vVec cols 0 colSums with
    | none =>
      rw [hscan] at hcall
      cases hcall
    | some pair =>
      rcases pair with ⟨rowSum, colSums'⟩
      rw [hscan] at hcall
      dsimp only at hcall
      by_cases hle : rowSum ≤ R * uVec.getD m 0
      · simp only [hle, ↓reduceIte] at hcall
        have hrow := scanRowSchur_spec raw cols eBase m (uVec.getD m 0) vVec cols 0 colSums rowSum colSums' hsz (Nat.le_refl _) hscan
        rcases hrow with ⟨hsz', hfitM, hrowSumEq, hcolStep⟩
        let ratio := if (uVec.getD m 0 == 0) then 0 else (rowSum + uVec.getD m 0 - 1) / uVec.getD m 0
        let maxAcc' := if ratio > maxAcc then ratio else maxAcc
        have hrec := ih maxAcc' colSums' maxOut colOut hsz' hcall
        rcases hrec with ⟨hszOut, hfitPrev, hrowPrev, hcolPrev⟩
        refine ⟨hszOut, ?_, ?_, ?_⟩
        · intro i j
          by_cases him : i.val = m
          · rw [him]; exact hfitM j
          · exact hfitPrev ⟨i.val, by omega⟩ j
        · intro i
          by_cases him : i.val = m
          · rw [him]
            have : rowSum = sumFinNat (fun j : Fin cols =>
                rawLocalAbs eBase (readU16LE raw (m * cols + j.val)) * vVec.getD j.val 0) := by omega
            omega
          · exact hrowPrev ⟨i.val, by omega⟩
        · intro j hj
          have hp := hcolPrev j hj
          have hs := hcolStep j hj
          simp only [hj, ↓reduceIte] at hs
          simp only [sumFinNat]
          dsimp [Fin.castSucc, Fin.last]
          rw [hp, hs]
          omega
      · simp only [hle, ↓reduceIte, reduceCtorEq] at hcall

/-- Output summary returned by the verified single-pass Schur executable checker. -/
structure ExecSchurResult where
  ok : Bool
  maxRowRatio : Nat
  maxColRatio : Nat

/-- Tail-recursive column bound verification returning `some maxColRatio` iff all columns pass. -/
def checkColsAcc (vVec colSums : Array Nat) (C : Nat) : Nat → Nat → Option Nat
  | 0, maxC => some maxC
  | j + 1, maxC =>
    let vj := vVec.getD j 0
    let csum := colSums.getD j 0
    if csum ≤ C * vj then
      let ratio := if vj == 0 then 0 else (csum + vj - 1) / vj
      let maxC' := if ratio > maxC then ratio else maxC
      checkColsAcc vVec colSums C j maxC'
    else
      none

theorem checkColsAcc_spec (vVec colSums : Array Nat) (C : Nat) :
    ∀ (k maxAcc maxOut : Nat),
      checkColsAcc vVec colSums C k maxAcc = some maxOut →
      ∀ j : Fin k, colSums.getD j.val 0 ≤ C * vVec.getD j.val 0 := by
  intro k
  induction k with
  | zero => intro _ _ _ j; exact Fin.elim0 j
  | succ k ih =>
    intro maxAcc maxOut hcall j
    unfold checkColsAcc at hcall
    dsimp only at hcall
    by_cases hle : colSums.getD k 0 ≤ C * vVec.getD k 0
    · simp only [hle, ↓reduceIte] at hcall
      by_cases hjk : j.val = k
      · rw [hjk]; exact hle
      · exact ih _ maxOut hcall ⟨j.val, by omega⟩
    · simp only [hle, ↓reduceIte, reduceCtorEq] at hcall

/-- Verified single-pass executable BF16 weighted Schur checker called directly by `BF16CertChecker`. -/
def execCheckSchur (raw : ByteArray) (rows cols eBase : Nat) (uVec vVec : Array Nat) (R C : Nat) :
    ExecSchurResult :=
  if !(decide (1 ≤ eBase) &&
       allUpTo (fun i => decide (0 < uVec.getD i 0)) rows &&
       allUpTo (fun j => decide (0 < vVec.getD j 0)) cols) then
    { ok := false, maxRowRatio := 0, maxColRatio := 0 }
  else
    match scanAllRowsSchur raw cols eBase R uVec vVec rows 0 (Array.replicate cols 0) with
    | none => { ok := false, maxRowRatio := 0, maxColRatio := 0 }
    | some (maxR, colSums) =>
      match checkColsAcc vVec colSums C cols 0 with
      | none => { ok := false, maxRowRatio := maxR, maxColRatio := 0 }
      | some maxC => { ok := true, maxRowRatio := maxR, maxColRatio := maxC }

/-- Refinement & Soundness Theorem for `execCheckSchur`:
if `(execCheckSchur raw rows cols eBase uVec vVec R C).ok = true`, then
`checkWeightedSchurBF16` holds AND the exact BF16 operator norm is bounded by `R * C * scale^2`. -/
theorem execCheckSchur_refines (raw : ByteArray) (rows cols eBase : Nat) (uVec vVec : Array Nat) (R C : Nat)
    (hok : (execCheckSchur raw rows cols eBase uVec vVec R C).ok = true) :
    checkWeightedSchurBF16 eBase (rawMatrixAt raw cols (m := rows) (n := cols))
      (natVecAt uVec) (natVecAt vVec) R C = true := by
  unfold execCheckSchur at hok
  cases hpre : (decide (1 ≤ eBase) &&
      allUpTo (fun i => decide (0 < uVec.getD i 0)) rows &&
      allUpTo (fun j => decide (0 < vVec.getD j 0)) cols)
  · rw [hpre] at hok; simp only [Bool.not_false, ↓reduceIte, Bool.false_eq_true] at hok
  · rw [hpre] at hok
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hok
    simp only [Bool.and_eq_true, decide_eq_true_eq, allUpTo_eq_true_iff] at hpre
    rcases hpre with ⟨⟨heBase, hu⟩, hv⟩
    cases hscan : scanAllRowsSchur raw cols eBase R uVec vVec rows 0 (Array.replicate cols 0) with
    | none => rw [hscan] at hok; simp only [Bool.false_eq_true] at hok
    | some pair =>
      rcases pair with ⟨maxR, colSums⟩
      rw [hscan] at hok
      dsimp only at hok
      cases hcols : checkColsAcc vVec colSums C cols 0 with
      | none => rw [hcols] at hok; simp only [Bool.false_eq_true] at hok
      | some maxC =>
        have hspec := scanAllRowsSchur_spec raw cols eBase R uVec vVec rows 0
          (Array.replicate cols 0) maxR colSums Array.size_replicate hscan
        rcases hspec with ⟨_, hfitAll, hrowAll, hcolEq⟩
        have hcolLe := checkColsAcc_spec vVec colSums C cols 0 maxC hcols
        unfold checkWeightedSchurBF16
        simp only [Bool.and_eq_true, decide_eq_true_eq, allFin_eq_true_iff]
        refine ⟨⟨⟨⟨⟨heBase, hu⟩, hv⟩, hfitAll⟩, hrowAll⟩, ?_⟩
        intro j
        have hle := hcolLe j
        have hval := hcolEq j.val j.isLt
        have hrep := array_getD_replicate cols j.val 0 0 j.isLt
        rw [hval, hrep, Nat.zero_add] at hle
        exact hle

theorem execCheckSchur_sound (raw : ByteArray) (rows cols eBase : Nat) (uVec vVec : Array Nat) (R C : Nat)
    (hok : (execCheckSchur raw rows cols eBase uVec vVec R C).ok = true)
    (x : Fin cols → Rat) :
    let scale : Rat := ((2 ^ (eBase - 1) : Nat) : Rat) / (bf16QuantumDen : Rat)
    sumFin (fun i : Fin rows =>
        sumFin (fun j : Fin cols => (BF16.ofRaw16 (rawMatrixAt raw cols i j)).toRat * x j) *
        sumFin (fun j : Fin cols => (BF16.ofRaw16 (rawMatrixAt raw cols i j)).toRat * x j)) ≤
      (((R * C : Nat) : Rat) * (scale * scale)) * sumFin (fun j : Fin cols => x j * x j) :=
  checkWeightedSchurBF16_sound eBase (rawMatrixAt raw cols) (natVecAt uVec) (natVecAt vVec) R C
    (execCheckSchur_refines raw rows cols eBase uVec vVec R C hok) x

-- ============================================================================
-- Section 4: Verified Single-Pass Block-Norm Extractor (`schur-blocks`)
-- ============================================================================

/-- Functional view of tile `(a, b)` of size `br × bc` inside a full `cols`-wide BF16 `ByteArray`. -/
def blockMatrixAt (raw : ByteArray) (cols a b br bc : Nat) (i : Fin br) (j : Fin bc) : Nat :=
  readU16LE raw ((a * br + i.val) * cols + (b * bc + j.val))

/-- Single-pass row scanner for tile `(a, b)` (unweighted Schur: `u = 1, v = 1`). -/
def scanBlockRow (raw : ByteArray) (cols eBase rOff cOff : Nat)
    : Nat → Nat → Array Nat → Option (Nat × Array Nat)
  | 0, rSum, cSums => some (rSum, cSums)
  | j + 1, rSum, cSums =>
    let u16 := readU16LE raw (rOff + cOff + j)
    if rawFitsFloor eBase u16 then
      let mag := rawLocalAbs eBase u16
      let prev := cSums.getD j 0
      scanBlockRow raw cols eBase rOff cOff j (rSum + mag) (cSums.setIfInBounds j (prev + mag))
    else
      none

theorem scanBlockRow_spec (raw : ByteArray) (cols eBase rOff cOff bc : Nat) :
    ∀ (k rAcc : Nat) (cSums : Array Nat) (rOut : Nat) (cOut : Array Nat),
      cSums.size = bc →
      k ≤ bc →
      scanBlockRow raw cols eBase rOff cOff k rAcc cSums = some (rOut, cOut) →
      cOut.size = bc ∧
      (∀ j : Fin k, rawFitsFloor eBase (readU16LE raw (rOff + cOff + j.val)) = true) ∧
      rOut = rAcc + sumFinNat (fun j : Fin k => rawLocalAbs eBase (readU16LE raw (rOff + cOff + j.val))) ∧
      (∀ j : Nat, j < bc →
        cOut.getD j 0 =
          if j < k then cSums.getD j 0 + rawLocalAbs eBase (readU16LE raw (rOff + cOff + j))
          else cSums.getD j 0) := by
  intro k
  induction k with
  | zero =>
    intro rAcc cSums rOut cOut hsz _ heq
    simp only [scanBlockRow, Option.some.injEq, Prod.mk.injEq] at heq
    rcases heq with ⟨rfl, rfl⟩
    refine ⟨hsz, fun j => Fin.elim0 j, by simp [sumFinNat], fun j _ => by simp⟩
  | succ k ih =>
    intro rAcc cSums rOut cOut hsz hkle hcall
    simp only [scanBlockRow] at hcall
    by_cases hfit : rawFitsFloor eBase (readU16LE raw (rOff + cOff + k)) = true
    · simp only [hfit, ↓reduceIte] at hcall
      let magK := rawLocalAbs eBase (readU16LE raw (rOff + cOff + k))
      let cSums' := cSums.setIfInBounds k (cSums.getD k 0 + magK)
      have hsz' : cSums'.size = bc := by dsimp [cSums']; rw [Array.size_setIfInBounds, hsz]
      have hrec := ih (rAcc + magK) cSums' rOut cOut hsz' (by omega) hcall
      rcases hrec with ⟨hszOut, hfitPrev, hrEq, hcEq⟩
      refine ⟨hszOut, ?_, ?_, ?_⟩
      · intro j
        by_cases hjk : j.val = k
        · rw [hjk]; exact hfit
        · exact hfitPrev ⟨j.val, by omega⟩
      · simp only [sumFinNat]; dsimp [Fin.castSucc, Fin.last]; rw [hrEq]; dsimp [magK]; omega
      · intro j hj
        have hstep := hcEq j hj
        have hget' : cSums'.getD j 0 =
            if k = j then cSums.getD k 0 + magK else cSums.getD j 0 := by
          dsimp [cSums']
          exact array_getD_setIfInBounds cSums k j (cSums.getD k 0 + magK) 0 (by omega)
        by_cases hjk : j < k
        · have hne : ¬ k = j := by omega
          have hlt1 : j < k + 1 := by omega
          simp only [hjk, ↓reduceIte] at hstep
          simp only [hne, ↓reduceIte] at hget'
          simp only [hlt1, ↓reduceIte]
          rw [hstep, hget']
        · by_cases heqk : j = k
          · subst heqk
            have hlt1 : j < j + 1 := by omega
            have hnotlt : ¬ j < j := by omega
            simp only [hnotlt, ↓reduceIte] at hstep
            simp only [↓reduceIte] at hget'
            simp only [hlt1, ↓reduceIte]
            rw [hstep, hget']
          · have hnotlt1 : ¬ j < k + 1 := by omega
            have hne : ¬ k = j := by omega
            simp only [hjk, ↓reduceIte] at hstep
            simp only [hne, ↓reduceIte] at hget'
            simp only [hnotlt1, ↓reduceIte]
            rw [hstep, hget']
    · simp only [hfit, ↓reduceIte, reduceCtorEq] at hcall

/-- Scan all `br` rows of block `(a, b)`, computing `(maxRowSum, colSums)` in one pass. -/
def scanBlockAllRows (raw : ByteArray) (cols eBase a b br bc : Nat)
    : Nat → Nat → Array Nat → Option (Nat × Array Nat)
  | 0, maxR, cSums => some (maxR, cSums)
  | i + 1, maxR, cSums =>
    let rOff := (a * br + i) * cols
    match scanBlockRow raw cols eBase rOff (b * bc) bc 0 cSums with
    | none => none
    | some (rSum, cSums') =>
      let maxR' := if rSum > maxR then rSum else maxR
      scanBlockAllRows raw cols eBase a b br bc i maxR' cSums'

theorem scanBlockAllRows_spec (raw : ByteArray) (cols eBase a b br bc : Nat) :
    ∀ (k maxAcc : Nat) (cSums : Array Nat) (maxOut : Nat) (cOut : Array Nat),
      cSums.size = bc →
      scanBlockAllRows raw cols eBase a b br bc k maxAcc cSums = some (maxOut, cOut) →
      cOut.size = bc ∧
      maxAcc ≤ maxOut ∧
      (∀ (i : Fin k) (j : Fin bc),
        rawFitsFloor eBase (readU16LE raw ((a * br + i.val) * cols + (b * bc + j.val))) = true) ∧
      (∀ i : Fin k,
        sumFinNat (fun j : Fin bc =>
          rawLocalAbs eBase (readU16LE raw ((a * br + i.val) * cols + (b * bc + j.val)))) ≤ maxOut) ∧
      (∀ j : Nat, j < bc →
        cOut.getD j 0 =
          cSums.getD j 0 +
            sumFinNat (fun i : Fin k =>
              rawLocalAbs eBase (readU16LE raw ((a * br + i.val) * cols + (b * bc + j))))) := by
  intro k
  induction k with
  | zero =>
    intro maxAcc cSums maxOut cOut hsz hcall
    simp only [scanBlockAllRows, Option.some.injEq, Prod.mk.injEq] at hcall
    rcases hcall with ⟨rfl, rfl⟩
    refine ⟨hsz, Nat.le_refl _, fun i => Fin.elim0 i, fun i => Fin.elim0 i, fun j _ => by simp [sumFinNat]⟩
  | succ k ih =>
    intro maxAcc cSums maxOut cOut hsz hcall
    unfold scanBlockAllRows at hcall
    dsimp only at hcall
    cases hrow : scanBlockRow raw cols eBase ((a * br + k) * cols) (b * bc) bc 0 cSums with
    | none => rw [hrow] at hcall; cases hcall
    | some pair =>
      rcases pair with ⟨rSum, cSums'⟩
      rw [hrow] at hcall
      dsimp only at hcall
      have hsp := scanBlockRow_spec raw cols eBase ((a * br + k) * cols) (b * bc) bc bc 0 cSums rSum cSums' hsz (Nat.le_refl _) hrow
      rcases hsp with ⟨hsz', hfitK, hrEq, hcStep⟩
      let maxAcc' := if rSum > maxAcc then rSum else maxAcc
      have hmaxAcc_ge1 : maxAcc ≤ maxAcc' := by
        dsimp [maxAcc']; split <;> omega
      have hmaxAcc_ge2 : rSum ≤ maxAcc' := by
        dsimp [maxAcc']; split <;> omega
      have hrec := ih maxAcc' cSums' maxOut cOut hsz' hcall
      rcases hrec with ⟨hszOut, hmaxLe, hfitPrev, hrPrev, hcPrev⟩
      have hadd_assoc : ∀ x y z : Nat, x + y + z = x + (y + z) := fun x y z => Nat.add_assoc x y z
      refine ⟨hszOut, Nat.le_trans hmaxAcc_ge1 hmaxLe, ?_, ?_, ?_⟩
      · intro i j
        by_cases hik : i.val = k
        · rw [hik, ← hadd_assoc]; exact hfitK j
        · exact hfitPrev ⟨i.val, by omega⟩ j
      · intro i
        by_cases hik : i.val = k
        · rw [hik]
          have hr' : sumFinNat (fun j : Fin bc =>
              rawLocalAbs eBase (readU16LE raw ((a * br + k) * cols + (b * bc + j.val)))) = rSum := by
            have heqf : (fun j : Fin bc =>
                rawLocalAbs eBase (readU16LE raw ((a * br + k) * cols + (b * bc + j.val)))) =
                (fun j : Fin bc =>
                rawLocalAbs eBase (readU16LE raw ((a * br + k) * cols + b * bc + j.val))) := by
              funext j; rw [hadd_assoc]
            rw [heqf]; omega
          rw [hr']; exact Nat.le_trans hmaxAcc_ge2 hmaxLe
        · exact hrPrev ⟨i.val, by omega⟩
      · intro j hj
        have hp := hcPrev j hj
        have hs := hcStep j hj
        simp only [hj, ↓reduceIte] at hs
        simp only [sumFinNat]; dsimp [Fin.castSucc, Fin.last]
        rw [hp, hs, hadd_assoc ((a * br + k) * cols) (b * bc) j]
        omega

/-- Tail-recursive maximum of `Array Nat` over `0 ≤ j < k`. -/
def maxUpToAcc (arr : Array Nat) : Nat → Nat → Nat
  | 0, acc => acc
  | j + 1, acc =>
    let v := arr.getD j 0
    maxUpToAcc arr j (if v > acc then v else acc)

theorem maxUpToAcc_spec (arr : Array Nat) :
    ∀ (k acc : Nat), acc ≤ maxUpToAcc arr k acc ∧
      ∀ j : Fin k, arr.getD j.val 0 ≤ maxUpToAcc arr k acc := by
  intro k
  induction k with
  | zero => intro acc; exact ⟨Nat.le_refl _, fun j => Fin.elim0 j⟩
  | succ k ih =>
    intro acc
    unfold maxUpToAcc
    dsimp only
    let acc' := if arr.getD k 0 > acc then arr.getD k 0 else acc
    have h1 : acc ≤ acc' := by dsimp [acc']; split <;> omega
    have h2 : arr.getD k 0 ≤ acc' := by dsimp [acc']; split <;> omega
    have ⟨hge, hall⟩ := ih acc'
    refine ⟨Nat.le_trans h1 hge, ?_⟩
    intro j
    by_cases hjk : j.val = k
    · rw [hjk]; exact Nat.le_trans h2 hge
    · exact hall ⟨j.val, by omega⟩

/-- Verified single-pass block spectral bound extractor called directly by `BF16CertChecker schur-blocks`. -/
def execComputeBlockBound (raw : ByteArray) (cols eBase a b br bc : Nat) : Option Nat :=
  if eBase < 1 then
    none
  else
    match scanBlockAllRows raw cols eBase a b br bc br 0 (Array.replicate bc 0) with
    | none => none
    | some (maxR, cSums) =>
      let maxC := maxUpToAcc cSums bc 0
      some (ceilSqrt (maxR * maxC))

/-- Soundness Theorem for `execComputeBlockBound`:
if `execComputeBlockBound` returns `some bBound`, then EVERY raw BF16 entry in tile `(a, b)`
is finite and fits `eBase`, AND for EVERY `y : Fin bc → Rat`,
`‖W_{a,b} y‖_2^2 ≤ (bBound * scale)^2 * ‖y‖_2^2` — directly supplying the exact `hblk`
precondition of `SchurScale.checkCoarseBlockSchur_sound`. -/
theorem execComputeBlockBound_sound (raw : ByteArray) (cols eBase a b br bc bBound : Nat)
    (hok : execComputeBlockBound raw cols eBase a b br bc = some bBound)
    (y : Fin bc → Rat) :
    let scale : Rat := ((2 ^ (eBase - 1) : Nat) : Rat) / (bf16QuantumDen : Rat)
    sumFin (fun i : Fin br =>
        sumFin (fun j : Fin bc => (BF16.ofRaw16 (blockMatrixAt raw cols a b br bc i j)).toRat * y j) *
        sumFin (fun j : Fin bc => (BF16.ofRaw16 (blockMatrixAt raw cols a b br bc i j)).toRat * y j)) ≤
      (((bBound : Rat) * scale) * ((bBound : Rat) * scale)) * sumFin (fun j : Fin bc => y j * y j) := by
  unfold execComputeBlockBound at hok
  by_cases hlt : eBase < 1
  · simp only [hlt, ↓reduceIte, reduceCtorEq] at hok
  · simp only [hlt, ↓reduceIte] at hok
    cases hscan : scanBlockAllRows raw cols eBase a b br bc br 0 (Array.replicate bc 0) with
    | none => rw [hscan] at hok; cases hok
    | some pair =>
      rcases pair with ⟨maxR, cSums⟩
      rw [hscan] at hok
      simp only [Option.some.injEq] at hok
      subst hok
      have hsp := scanBlockAllRows_spec raw cols eBase a b br bc br 0 (Array.replicate bc 0) maxR cSums Array.size_replicate hscan
      rcases hsp with ⟨_, _, hfitAll, hrowAll, hcolEq⟩
      have hmaxC := (maxUpToAcc_spec cSums bc 0).2
      let maxC := maxUpToAcc cSums bc 0
      have hschur := bf16_matrix_weighted_schur_sound eBase (by omega)
        (blockMatrixAt raw cols a b br bc) hfitAll
        (fun _ => 1) (fun _ => 1) maxR maxC
        (fun _ => by decide) (fun _ => by decide)
        (fun i => by
          have heq : (fun j : Fin bc => rawLocalAbs eBase (blockMatrixAt raw cols a b br bc i j) * 1) =
              (fun j : Fin bc => rawLocalAbs eBase (readU16LE raw ((a * br + i.val) * cols + (b * bc + j.val)))) := by
            funext j; simp [blockMatrixAt]
          rw [heq, Nat.mul_one]
          exact hrowAll i)
        (fun j => by
          have heq : (fun i : Fin br => rawLocalAbs eBase (blockMatrixAt raw cols a b br bc i j) * 1) =
              (fun i : Fin br => rawLocalAbs eBase (readU16LE raw ((a * br + i.val) * cols + (b * bc + j.val)))) := by
            funext i; simp [blockMatrixAt]
          rw [heq, Nat.mul_one]
          have hle := hmaxC j
          have hval := hcolEq j.val j.isLt
          have hrep := array_getD_replicate bc j.val 0 0 j.isLt
          rw [hval, hrep, Nat.zero_add] at hle
          exact hle)
        y
      intro scale
      have hceil : maxR * maxC ≤ ceilSqrt (maxR * maxC) * ceilSqrt (maxR * maxC) :=
        ceilSqrt_sq_ge (maxR * maxC)
      have hceil_rat : ((maxR * maxC : Nat) : Rat) ≤
          ((ceilSqrt (maxR * maxC) * ceilSqrt (maxR * maxC) : Nat) : Rat) :=
        rat_natCast_le hceil
      have hss_nn : 0 ≤ scale * scale := rat_sq_nonneg scale
      have hnorm_nn : 0 ≤ sumFin (fun j : Fin bc => y j * y j) :=
        sumFin_nonneg (fun j => rat_sq_nonneg _)
      have hstep := rat_mul_le_mul_of_nonneg_right
        (rat_mul_le_mul_of_nonneg_right hceil_rat hss_nn) hnorm_nn
      have hrew : (((ceilSqrt (maxR * maxC) * ceilSqrt (maxR * maxC) : Nat) : Rat) * (scale * scale)) =
          ((ceilSqrt (maxR * maxC) : Rat) * scale) * ((ceilSqrt (maxR * maxC) : Rat) * scale) := by
        rw [rat_natCast_mul]; grind
      rw [hrew] at hstep
      exact Rat.le_trans hschur hstep

-- ============================================================================
-- Section 5: Verified Executable Higham-Rump Cholesky SOS Checker
-- ============================================================================

/-- Exact integer residual `S^2 G_{ij} - ∑_k L_{ik} L_{jk}` via tail-recursive `sumUpToInt`. -/
def execCholeskyResidual (G L : Array Int) (n S i j : Nat) : Int :=
  ((S * S : Nat) : Int) * G.getD (i * n + j) 0 -
    sumUpToInt (fun k => L.getD (i * n + k) 0 * L.getD (j * n + k) 0) n

theorem execCholeskyResidual_eq (G L : Array Int) (n S : Nat) (i j : Fin n) :
    execCholeskyResidual G L n S i.val j.val =
      choleskyResidual (intMatAt G n (m := n) (n := n)) (intMatAt L n (m := n) (n := n)) S i j := by
  unfold execCholeskyResidual choleskyResidual intMatAt
  rw [sumUpToInt_eq_sumFinInt]

/-- Verified executable Higham-Rump Cholesky SOS checker called directly by `BF16CertChecker`. -/
def execCheckCholesky (G L : Array Int) (n S : Nat) (epsNum : Array Nat) (epsDen muMin : Nat) : Bool :=
  decide (0 < S) &&
  decide (0 < epsDen) &&
  decide (0 < muMin) &&
  allUpTo (fun i => allUpTo (fun j => decide (G.getD (i * n + j) 0 = G.getD (j * n + i) 0)) n) n &&
  allUpTo (fun i =>
    let Rii := execCholeskyResidual G L n S i i
    let off := sumUpToNat (fun j => if i = j then 0 else (execCholeskyResidual G L n S i j).natAbs) n
    decide (((muMin + off : Nat) : Int) * (epsDen : Int) +
            ((S * S * epsNum.getD i 0 : Nat) : Int) ≤ Rii * (epsDen : Int))) n

theorem execCheckCholesky_refines (G L : Array Int) (n S : Nat) (epsNum : Array Nat) (epsDen muMin : Nat)
    (hok : execCheckCholesky G L n S epsNum epsDen muMin = true) :
    checkCholeskySOSExec (intMatAt G n (m := n) (n := n)) (intMatAt L n (m := n) (n := n))
      S (natVecAt epsNum) epsDen muMin = true := by
  unfold execCheckCholesky at hok
  simp only [Bool.and_eq_true, decide_eq_true_eq, allUpTo_eq_true_iff] at hok
  rcases hok with ⟨⟨⟨⟨hS, hden⟩, hmu⟩, hsym⟩, hrows⟩
  unfold checkCholeskySOSExec
  simp only [Bool.and_eq_true, decide_eq_true_eq, allFin_eq_true_iff]
  refine ⟨⟨⟨⟨hS, hden⟩, hmu⟩, hsym⟩, ?_⟩
  intro i
  have hri := hrows i
  rw [execCholeskyResidual_eq G L n S i i] at hri
  have hoff : sumUpToNat (fun j => if i.val = j then 0 else (execCholeskyResidual G L n S i.val j).natAbs) n =
      sumFinNat (fun j : Fin n => if i = j then 0 else (choleskyResidual (intMatAt G n) (intMatAt L n) S i j).natAbs) := by
    rw [sumUpToNat_eq_sumFinNat]
    congr 1
    funext j
    by_cases hij : i = j
    · simp [hij]
    · have hne : ¬ i.val = j.val := fun h => hij (Fin.ext h)
      simp only [hij, hne, ↓reduceIte]
      rw [execCholeskyResidual_eq G L n S i j]
  rw [hoff] at hri
  exact hri

theorem execCheckCholesky_sound (G L : Array Int) (n S : Nat) (epsNum : Array Nat) (epsDen muMin : Nat)
    (hok : execCheckCholesky G L n S epsNum epsDen muMin = true)
    (Δ : Fin n → Fin n → Rat)
    (hsymΔ : ∀ i j, Δ i j = Δ j i)
    (hΔ : ∀ i, sumFin (fun j => ratAbs (Δ i j)) ≤ (natVecAt epsNum i : Rat) / (epsDen : Rat)) :
    (∀ x : Fin n → Rat,
      ((muMin : Rat) / ((S * S : Nat) : Rat)) * sumFin (fun i => x i * x i) ≤
        sumFin (fun i => sumFin (fun j => x i * ((intMatAt G n i j : Rat) - Δ i j) * x j))) ∧
    (∀ x : Fin n → Rat, (∃ i, x i ≠ 0) →
      0 < sumFin (fun i => sumFin (fun j => x i * ((intMatAt G n i j : Rat) - Δ i j) * x j))) :=
  checkCholeskySOSExec_sound (intMatAt G n) (intMatAt L n) S (natVecAt epsNum) epsDen muMin
    (execCheckCholesky_refines G L n S epsNum epsDen muMin hok) Δ hsymΔ hΔ

-- ============================================================================
-- Section 6: Verified Single-Pass Executable `BlockDiag4` Zero-Bleed Checker
-- ============================================================================

/-- Verified executable `BlockDiag4` zero-bleed checker invoking `BF16Exact.rawIsFinite`
and `BlockDiagZeroBleed.uniformBlock4` directly in one single tail-recursive pass. -/
def execCheckBlockDiag4 (raw : ByteArray) (d : Nat) : Bool :=
  let b := d / 4
  allUpTo (fun i =>
    let bi := uniformBlock4 b i
    allUpTo (fun j =>
      let u16 := readU16LE raw (i * d + j)
      rawIsFinite u16 && (decide (bi = uniformBlock4 b j) || decide (u16 % 32768 = 0))) d) d

theorem execCheckBlockDiag4_refines (raw : ByteArray) (d : Nat)
    (hok : execCheckBlockDiag4 raw d = true) :
    checkBlockDiag4Exec (fun i : Fin d => uniformBlock4 (d / 4) i.val)
      (rawMatrixAt raw d (m := d) (n := d)) = true := by
  unfold execCheckBlockDiag4 at hok
  simp only [allUpTo_eq_true_iff, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hok
  unfold checkBlockDiag4Exec
  simp only [allFin_eq_true_iff, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq]
  intro i j
  have ⟨hfin, hor⟩ := hok i j
  exact ⟨⟨readU16LE_lt raw (i.val * d + j.val), hfin⟩, hor⟩

theorem execCheckBlockDiag4_sound (raw : ByteArray) (d : Nat)
    (hok : execCheckBlockDiag4 raw d = true) :
    (∀ i j : Fin d, (BF16.ofRaw16 (rawMatrixAt raw d i j)).isFinite = true) ∧
    (∀ (c : Fin 4) (x : Fin d → Rat), (∀ j : Fin d, uniformBlock4 (d / 4) j.val ≠ c → x j = 0) →
      ∀ i : Fin d, uniformBlock4 (d / 4) i.val ≠ c →
        sumFin (fun j : Fin d => (BF16.ofRaw16 (rawMatrixAt raw d i j)).toRat * x j) = 0) :=
  checkBlockDiag4Exec_sound (fun i : Fin d => uniformBlock4 (d / 4) i.val) (rawMatrixAt raw d)
    (execCheckBlockDiag4_refines raw d hok)

end VerifiedExec
