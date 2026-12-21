import Std
import BF16Exact
import SchurScale

/-!
# Exact Arbitrary-Width `BlockDiag4` Zero-Bleed BF16 Bit-Mask & Zero Holonomy Certificate

Proves for ANY ambient width `d : Nat` (e.g. `d = 4096` with `4 × 1024` blocks) that
a raw IEEE-754 BF16 weight matrix whose off-diagonal entries satisfy `(raw i j) % 32768 = 0`
(exact `+0.0 = 0x0000` or `-0.0 = 0x8000`) exhibits:
1. Exact zero cross-block signal bleed (`W x` has zero energy outside support block `c`),
2. Exact commutativity with all 4 block projections (`W (P_c x) = P_c (W x)`),
3. Exact vanishing of cross-block products, Lie commutator `[A, B] = 0`, and graded
   Maurer-Cartan anticommutator `{A, B} = 0` (exact zero cross-block holonomy),
4. Exact block-diagonal spectral decoupling (`‖W‖_2 ≤ max_c ‖W_c‖_2`).
-/

namespace BlockDiagZeroBleed

open BF16Exact
open SchurScale

/-- Uniform 4-block assignment for width `d = 4 * b`: maps index `i` to `Fin 4`
without invoking `omega` or classical axioms so concrete `rfl` kernels remain axiom-free. -/
def uniformBlock4 (b : Nat) (i : Nat) : Fin 4 :=
  match i / b with
  | 0 => ⟨0, Nat.zero_lt_succ 3⟩
  | 1 => ⟨1, Nat.succ_lt_succ (Nat.zero_lt_succ 2)⟩
  | 2 => ⟨2, Nat.succ_lt_succ (Nat.succ_lt_succ (Nat.zero_lt_succ 1))⟩
  | _ => ⟨3, Nat.lt_succ_self 3⟩

/-- Exact matrix multiplication over `Fin d → Fin d → Rat`. -/
def matMul {d : Nat} (A B : Fin d → Fin d → Rat) (i j : Fin d) : Rat :=
  sumFin (fun k => A i k * B k j)

/-- Exact Lie commutator `[A, B] = A * B - B * A`. -/
def lieComm {d : Nat} (A B : Fin d → Fin d → Rat) (i j : Fin d) : Rat :=
  matMul A B i j - matMul B A i j

/-- Exact graded degree-1 symmetric bracket `{A, B} = A * B + B * A`. -/
def gradedAnticomm {d : Nat} (A B : Fin d → Fin d → Rat) (i j : Fin d) : Rat :=
  matMul A B i j + matMul B A i j

/-- Orthogonal coordinate projection onto block `c : Fin 4`. -/
def blockProj {d : Nat} (blk : Fin d → Fin 4) (c : Fin 4) (x : Fin d → Rat) (i : Fin d) : Rat :=
  if blk i = c then x i else 0

theorem sumFin_eq_zero_of_all_zero {n : Nat} (f : Fin n → Rat) (h : ∀ i, f i = 0) :
    sumFin f = 0 := by
  rw [sumFin_congr h, sumFin_zero]

/-- Raw 16-bit zero-magnitude mask (`u % 32768 = 0`, accepting `+0.0` and `-0.0`,
rejecting any subnormal `0x0001`, normal, or `NaN`/`Inf`) implies exact rational zero. -/
theorem offdiag_bitmask_zero_implies_toRat_zero (u : Nat) (hu : u < 65536)
    (hm : u % 32768 = 0) : (BF16.ofRaw16 u).toRat = 0 := by
  have ⟨hz, _⟩ := (raw_zero_mask_iff u hu).mp hm
  exact toRat_zero_of_isZero (BF16.ofRaw16 u) hz

/-- Theorem 1 (Exact Zero Cross-Block Bleed for Arbitrary Width `d`):
if every off-diagonal BF16 raw bit-pattern satisfies `u < 65536 ∧ u % 32768 = 0`,
then for ANY input `x` supported in block `c`, the output `W x` is strictly `0` on
every block `c' ≠ c`. -/
theorem blockdiag4_zero_cross_bleed {d : Nat} (blk : Fin d → Fin 4)
    (raw : Fin d → Fin d → Nat)
    (hmask : ∀ i j, blk i ≠ blk j → raw i j < 65536 ∧ raw i j % 32768 = 0)
    (c : Fin 4) (x : Fin d → Rat) (hsupp : ∀ j, blk j ≠ c → x j = 0)
    (i : Fin d) (hi : blk i ≠ c) :
    sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) = 0 := by
  refine sumFin_eq_zero_of_all_zero _ (fun j => ?_)
  by_cases hj : blk j = c
  · have hne : blk i ≠ blk j := by rw [hj]; exact hi
    have ⟨hlt, hm⟩ := hmask i j hne
    rw [offdiag_bitmask_zero_implies_toRat_zero (raw i j) hlt hm, Rat.zero_mul]
  · rw [hsupp j hj, Rat.mul_zero]

/-- Theorem 2 (Exact Projection Commutation `W (P_c x) = P_c (W x)`):
every `BlockDiag4`-masked BF16 matrix commutes identically with all 4 block projections. -/
theorem blockdiag4_commutes_projection {d : Nat} (blk : Fin d → Fin 4)
    (raw : Fin d → Fin d → Nat)
    (hmask : ∀ i j, blk i ≠ blk j → raw i j < 65536 ∧ raw i j % 32768 = 0)
    (c : Fin 4) (x : Fin d → Rat) (i : Fin d) :
    sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * blockProj blk c x j) =
      blockProj blk c (fun r => sumFin (fun j => (BF16.ofRaw16 (raw r j)).toRat * x j)) i := by
  dsimp [blockProj]
  by_cases hi : blk i = c
  · simp only [hi, ↓reduceIte]
    refine sumFin_congr (fun j => ?_)
    by_cases hj : blk j = c
    · simp [hj]
    · simp only [hj, ↓reduceIte, Rat.mul_zero]
      have hne : blk i ≠ blk j := by rw [hi]; exact Ne.symm hj
      have ⟨hlt, hm⟩ := hmask i j hne
      rw [offdiag_bitmask_zero_implies_toRat_zero (raw i j) hlt hm, Rat.zero_mul]
  · simp only [hi, ↓reduceIte]
    exact blockdiag4_zero_cross_bleed blk raw hmask c (blockProj blk c x)
      (fun j hj => by simp [blockProj, hj]) i hi

/-- Theorem 3 (Disjoint Block-Supported Operators Annihilate Under Matrix Product):
if BF16 operators `A` and `B` live on disjoint blocks `c1 ≠ c2`, then `A * B = 0` and `B * A = 0`. -/
theorem blockdiag4_disjoint_product_zero {d : Nat} (blk : Fin d → Fin 4)
    (rawA rawB : Fin d → Fin d → Nat) (c1 c2 : Fin 4) (hc : c1 ≠ c2)
    (hA : ∀ i j, (blk i ≠ c1 ∨ blk j ≠ c1) → rawA i j < 65536 ∧ rawA i j % 32768 = 0)
    (hB : ∀ i j, (blk i ≠ c2 ∨ blk j ≠ c2) → rawB i j < 65536 ∧ rawB i j % 32768 = 0)
    (i j : Fin d) :
    matMul (fun r s => (BF16.ofRaw16 (rawA r s)).toRat)
           (fun r s => (BF16.ofRaw16 (rawB r s)).toRat) i j = 0 := by
  unfold matMul
  refine sumFin_eq_zero_of_all_zero _ (fun k => ?_)
  by_cases hk : blk k = c1
  · have hk2 : blk k ≠ c2 := by rw [hk]; exact hc
    have ⟨hlt, hm⟩ := hB k j (Or.inl hk2)
    dsimp only
    rw [offdiag_bitmask_zero_implies_toRat_zero (rawB k j) hlt hm, Rat.mul_zero]
  · have ⟨hlt, hm⟩ := hA i k (Or.inr hk)
    dsimp only
    rw [offdiag_bitmask_zero_implies_toRat_zero (rawA i k) hlt hm, Rat.zero_mul]

/-- Theorem 4 (Exact Zero Cross-Block Holonomy: Lie Commutator & Graded Maurer-Cartan Bracket):
disjoint BF16 block operators satisfy `[A, B] = 0` AND `{A, B} = 0` identically at ANY width `d`. -/
theorem blockdiag4_zero_holonomy_brackets {d : Nat} (blk : Fin d → Fin 4)
    (rawA rawB : Fin d → Fin d → Nat) (c1 c2 : Fin 4) (hc : c1 ≠ c2)
    (hA : ∀ i j, (blk i ≠ c1 ∨ blk j ≠ c1) → rawA i j < 65536 ∧ rawA i j % 32768 = 0)
    (hB : ∀ i j, (blk i ≠ c2 ∨ blk j ≠ c2) → rawB i j < 65536 ∧ rawB i j % 32768 = 0)
    (i j : Fin d) :
    let A := fun r s => (BF16.ofRaw16 (rawA r s)).toRat
    let B := fun r s => (BF16.ofRaw16 (rawB r s)).toRat
    lieComm A B i j = 0 ∧ gradedAnticomm A B i j = 0 := by
  have hAB := blockdiag4_disjoint_product_zero blk rawA rawB c1 c2 hc hA hB i j
  have hBA := blockdiag4_disjoint_product_zero blk rawB rawA c2 c1 (Ne.symm hc) hB hA i j
  constructor
  · unfold lieComm; rw [hAB, hBA]; grind
  · unfold gradedAnticomm; rw [hAB, hBA]; grind

/-- Helper: decomposing a `Fin d` sum into the sum over the 4 disjoint blocks `Fin 4`. -/
theorem sumFin_partition4 {d : Nat} (blk : Fin d → Fin 4) (f : Fin d → Rat) :
    sumFin f = sumFin (fun c : Fin 4 => sumFin (fun i : Fin d => if blk i = c then f i else 0)) := by
  rw [sumFin_comm]
  refine sumFin_congr (fun i => ?_)
  have h4 : ∀ (b : Fin 4) (v : Rat),
      sumFin (fun c : Fin 4 => if b = c then v else (0 : Rat)) = v := by
    intro ⟨b, hb⟩ v
    have hcases : b = 0 ∨ b = 1 ∨ b = 2 ∨ b = 3 := by omega
    rcases hcases with rfl | rfl | rfl | rfl <;> simp [sumFin] <;> grind
  exact (h4 (blk i) (f i)).symm

/-- Theorem 5 (Exact Block-Diagonal Spectral Decoupling):
if a `BlockDiag4` BF16 matrix has each diagonal block `c` bounded by `M` (`‖W (P_c x)‖_2^2 ≤ M ‖P_c x‖_2^2`),
then the full `d × d` matrix satisfies `‖W x‖_2^2 ≤ M ‖x‖_2^2`. -/
theorem blockdiag4_spectral_decoupling {d : Nat} (blk : Fin d → Fin 4)
    (raw : Fin d → Fin d → Nat)
    (hmask : ∀ i j, blk i ≠ blk j → raw i j < 65536 ∧ raw i j % 32768 = 0)
    (M : Rat)
    (hblk : ∀ (c : Fin 4) (y : Fin d → Rat),
      sumFin (fun i =>
        sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * blockProj blk c y j) *
        sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * blockProj blk c y j)) ≤
      M * sumFin (fun j => blockProj blk c y j * blockProj blk c y j))
    (x : Fin d → Rat) :
    sumFin (fun i =>
      sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) *
      sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j)) ≤
    M * sumFin (fun j => x j * x j) := by
  rw [sumFin_partition4 blk (fun i => sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) *
                                      sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j))]
  rw [sumFin_partition4 blk (fun j => x j * x j), ← sumFin_mul_left]
  refine sumFin_le_sumFin (fun c => ?_)
  have hlhs : sumFin (fun i => if blk i = c then
        sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) *
        sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) else 0) =
      sumFin (fun i =>
        sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * blockProj blk c x j) *
        sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * blockProj blk c x j)) := by
    refine sumFin_congr (fun i => ?_)
    rw [blockdiag4_commutes_projection blk raw hmask c x i]
    dsimp [blockProj]
    by_cases hi : blk i = c <;> simp [hi]
  have hrhs : sumFin (fun j => if blk j = c then x j * x j else 0) =
      sumFin (fun j => blockProj blk c x j * blockProj blk c x j) := by
    refine sumFin_congr (fun j => ?_)
    dsimp [blockProj]
    by_cases hj : blk j = c <;> simp [hj]
  rw [hlhs, hrhs]
  exact hblk c x

-- ============================================================================
-- Section 2: Proved-Sound Executable BlockDiag4 Zero-Bleed Bit-Mask Checker
-- ============================================================================

/-- Executable `BlockDiag4` zero-bleed & finiteness bit-mask checker:
verifies every entry is `< 65536`, finite (`exp < 255`), and every off-diagonal
entry satisfies `u % 32768 = 0` (exact BF16 `+0.0` or `-0.0`). -/
def checkBlockDiag4Exec {d : Nat} (blk : Fin d → Fin 4) (raw : Fin d → Fin d → Nat) : Bool :=
  allFin d (fun i => allFin d (fun j =>
    decide (raw i j < 65536) &&
    rawIsFinite (raw i j) &&
    (decide (blk i = blk j) || decide (raw i j % 32768 = 0))))

/-- Soundness Theorem for Executable `BlockDiag4` Checker:
returning `true` certifies universal finiteness AND exact zero cross-block bleed
for every input vector supported on any single block `c : Fin 4`. -/
theorem checkBlockDiag4Exec_sound {d : Nat} (blk : Fin d → Fin 4) (raw : Fin d → Fin d → Nat)
    (hok : checkBlockDiag4Exec blk raw = true) :
    (∀ i j, (BF16.ofRaw16 (raw i j)).isFinite = true) ∧
    (∀ (c : Fin 4) (x : Fin d → Rat), (∀ j, blk j ≠ c → x j = 0) →
      ∀ i, blk i ≠ c → sumFin (fun j => (BF16.ofRaw16 (raw i j)).toRat * x j) = 0) := by
  unfold checkBlockDiag4Exec at hok
  simp only [allFin_eq_true_iff, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq] at hok
  refine ⟨fun i j => (rawIsFinite_iff (raw i j)).mp (hok i j).1.2, ?_⟩
  intro c x hsupp i hi
  exact blockdiag4_zero_cross_bleed blk raw (fun r s hrs => by
    have ⟨⟨hlt, _⟩, hor⟩ := hok r s
    exact ⟨hlt, hor.resolve_left hrs⟩) c x hsupp i hi

end BlockDiagZeroBleed
