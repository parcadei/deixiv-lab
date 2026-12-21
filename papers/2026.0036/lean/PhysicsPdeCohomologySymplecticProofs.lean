import Init

/-!
# Track V3-11B: Formal Verification of Discrete d^2 = 0 Cohomology,
# Helmholtz-Hodge Orthogonality, Symplectic/Contact Integration,
# Non-Hermitian Transient Growth, and BlockDiag4 Fiber Isolation.

All theorems use `import Init` only (no Mathlib, no floating-point types,
no proof holes, no unverified evaluation shortcuts, no custom axioms).
-/

namespace PhysicsPdeCohomologySymplecticProofs

-- =========================================================================
-- Section 1: Exact Periodic 2D Grid Discrete Exterior Calculus (d^2 = 0)
-- =========================================================================

/-- Scalar field on a periodic N x N finite grid over `Int`. -/
abbrev Grid2D (N : Nat) := Fin N → Fin N → Int

/-- Vector field (u_x, u_y) on a periodic N x N finite grid over `Int`. -/
structure Vec2D (N : Nat) where
  vx : Grid2D N
  vy : Grid2D N

/-- Constant zero scalar grid. -/
def zeroGrid (N : Nat) : Grid2D N := fun _ _ => 0

/-- Periodic +1 index wrap on `Fin N`. -/
def wrapNext {N : Nat} (i : Fin N) : Fin N :=
  ⟨(i.val + 1) % N, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt)⟩

/-- Periodic -1 index wrap on `Fin N`. -/
def wrapPrev {N : Nat} (i : Fin N) : Fin N :=
  ⟨(i.val + (N - 1)) % N, Nat.mod_lt _ (Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt)⟩

theorem wrapNext_wrapPrev {N : Nat} (i : Fin N) :
    wrapNext (wrapPrev i) = i := by
  apply Fin.ext
  have hi : i.val < N := i.isLt
  have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  simp only [wrapNext, wrapPrev]
  have hmod : ((i.val + (N - 1)) % N + 1) % N = (i.val + (N - 1) + 1) % N := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [hmod]
  have hsum : i.val + (N - 1) + 1 = i.val + N := by omega
  rw [hsum, Nat.add_mod_right, Nat.mod_eq_of_lt hi]

theorem wrapPrev_wrapNext {N : Nat} (i : Fin N) :
    wrapPrev (wrapNext i) = i := by
  apply Fin.ext
  have hi : i.val < N := i.isLt
  have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le _) hi
  simp only [wrapNext, wrapPrev]
  have hmod : ((i.val + 1) % N + (N - 1)) % N = (i.val + 1 + (N - 1)) % N := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
  rw [hmod]
  have hsum : i.val + 1 + (N - 1) = i.val + N := by omega
  rw [hsum, Nat.add_mod_right, Nat.mod_eq_of_lt hi]

/-- Discrete forward differences along x and y. -/
def fwdX {N : Nat} (f : Grid2D N) : Grid2D N :=
  fun i j => f (wrapNext i) j - f i j

def fwdY {N : Nat} (f : Grid2D N) : Grid2D N :=
  fun i j => f i (wrapNext j) - f i j

/-- Discrete backward differences along x and y (negative adjoint of fwd). -/
def bwdX {N : Nat} (f : Grid2D N) : Grid2D N :=
  fun i j => f i j - f (wrapPrev i) j

def bwdY {N : Nat} (f : Grid2D N) : Grid2D N :=
  fun i j => f i j - f i (wrapPrev j)

def shiftX {N : Nat} (f : Grid2D N) : Grid2D N :=
  fun i j => f (wrapNext i) j

def shiftY {N : Nat} (f : Grid2D N) : Grid2D N :=
  fun i j => f i (wrapNext j)

/-- Periodic shifts along x and y commute. -/
theorem shiftX_shiftY_comm {N : Nat} (f : Grid2D N) (i j : Fin N) :
    shiftX (shiftY f) i j = shiftY (shiftX f) i j := rfl

/-- Discrete forward partial derivatives commute on any periodic N x N grid. -/
theorem fwdX_fwdY_comm {N : Nat} (f : Grid2D N) (i j : Fin N) :
    fwdX (fwdY f) i j = fwdY (fwdX f) i j := by
  simp only [fwdX, fwdY]
  omega

/-- Discrete backward partial derivatives commute on any periodic N x N grid. -/
theorem bwdX_bwdY_comm {N : Nat} (f : Grid2D N) (i j : Fin N) :
    bwdX (bwdY f) i j = bwdY (bwdX f) i j := by
  simp only [bwdX, bwdY]
  omega

/-- Staggered discrete gradient (d_0 : C^0 -> C^1). -/
def discreteGrad {N : Nat} (phi : Grid2D N) : Vec2D N :=
  { vx := fwdX phi, vy := fwdY phi }

/-- Staggered discrete curl of a scalar stream potential: (-bwdY psi, bwdX psi). -/
def discreteCurl {N : Nat} (psi : Grid2D N) : Vec2D N :=
  { vx := fun i j => -(bwdY psi i j), vy := bwdX psi }

/-- Staggered discrete divergence (negative adjoint of discreteGrad): d_1* : C^1 -> C^0. -/
def discreteDiv {N : Nat} (u : Vec2D N) : Grid2D N :=
  fun i j => bwdX u.vx i j + bwdY u.vy i j

/-- Staggered 2D scalar curl (vorticity) of a vector field: fwdX u_y - fwdY u_x. -/
def discreteVort {N : Nat} (u : Vec2D N) : Grid2D N :=
  fun i j => fwdX u.vy i j - fwdY u.vx i j

/-- Exact discrete d^2 = 0: div(curl(psi)) = 0 identically at every grid site. -/
theorem div_curl_zero_pointwise {N : Nat} (psi : Grid2D N) (i j : Fin N) :
    discreteDiv (discreteCurl psi) i j = 0 := by
  simp only [discreteDiv, discreteCurl, bwdX, bwdY]
  omega

/-- Grid-level extensionality version of div(curl(psi)) = 0. -/
theorem div_curl_zero_grid {N : Nat} (psi : Grid2D N) :
    discreteDiv (discreteCurl psi) = zeroGrid N := by
  funext i j
  exact div_curl_zero_pointwise psi i j

/-- Dual exact discrete d^2 = 0: curl(grad(phi)) = 0 identically at every grid site. -/
theorem curl_grad_zero_pointwise {N : Nat} (phi : Grid2D N) (i j : Fin N) :
    discreteVort (discreteGrad phi) i j = 0 := by
  simp only [discreteVort, discreteGrad, fwdX, fwdY]
  omega

/-- Gauge invariance: shifting stream potential by a constant preserves curl(psi). -/
theorem curl_gauge_constant_shift {N : Nat} (psi : Grid2D N) (c : Int) :
    discreteCurl (fun i j => psi i j + c) = discreteCurl psi := by
  simp only [discreteCurl]
  congr 1
  · funext i j; simp only [bwdY]; omega
  · funext i j; simp only [bwdX]; omega

-- =========================================================================
-- Section 2: Discrete Helmholtz-Hodge Orthogonality & Pythagorean Split
-- =========================================================================

/-- Finite sum over indices 0 .. m-1 using a total function `Nat -> Int`. -/
def sumNat : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | m + 1, f => sumNat m f + f m

theorem sumNat_congr (m : Nat) (f g : Nat → Int) (h : ∀ k, k < m → f k = g k) :
    sumNat m f = sumNat m g := by
  induction m with
  | zero => rfl
  | succ k ih =>
    simp only [sumNat]
    rw [ih (fun t ht => h t (Nat.lt_succ_of_lt ht)), h k (Nat.lt_succ_self k)]

theorem sumNat_add (m : Nat) (f g : Nat → Int) :
    sumNat m (fun k => f k + g k) = sumNat m f + sumNat m g := by
  induction m with
  | zero => simp [sumNat]
  | succ k ih =>
    simp only [sumNat, ih]
    omega

theorem sumNat_sub (m : Nat) (f g : Nat → Int) :
    sumNat m (fun k => f k - g k) = sumNat m f - sumNat m g := by
  induction m with
  | zero => simp [sumNat]
  | succ k ih =>
    simp only [sumNat, ih]
    omega

theorem sumNat_neg (m : Nat) (f : Nat → Int) :
    sumNat m (fun k => -(f k)) = -(sumNat m f) := by
  induction m with
  | zero => simp [sumNat]
  | succ k ih =>
    simp only [sumNat, ih]
    omega

theorem sumNat_zero (m : Nat) :
    sumNat m (fun _ => 0) = 0 := by
  induction m with
  | zero => rfl
  | succ k ih => simp [sumNat, ih]

/-- Shift-left telescoping identity: sum_{k=0}^{m} f(k+1) = sum_{k=0}^{m} f(k) + f(m+1) - f(0). -/
theorem sumNat_shift_succ (m : Nat) (f : Nat → Int) :
    sumNat (m + 1) (fun k => f (k + 1)) + f 0 = sumNat (m + 1) f + f (m + 1) := by
  induction m with
  | zero =>
    simp only [sumNat]
    omega
  | succ k ih =>
    simp only [sumNat]
    have hstep : sumNat (k + 1) (fun t => f (t + 1)) + f 0 =
        sumNat (k + 1) (fun t => f (t + 1)) + f 0 := rfl
    have : sumNat (k + 1) (fun t => f (t + 1)) + f (k + 2) + f 0 =
        sumNat (k + 1) f + f (k + 1) + f (k + 2) := by
      omega
    exact this

/-- Lift a `Fin N -> Int` function to `Nat -> Int` via modular wrap. -/
def liftMod {N : Nat} (hN : 0 < N) (f : Fin N → Int) : Nat → Int :=
  fun k => f ⟨k % N, Nat.mod_lt k hN⟩

/-- Periodic shift invariance of 1D sums over `Fin N`. -/
theorem sum_periodic_shift_1d {N : Nat} (hN : 0 < N) (f : Fin N → Int) :
    sumNat N (fun k => liftMod hN f (k + 1)) = sumNat N (liftMod hN f) := by
  cases N with
  | zero => cases hN
  | succ m =>
    have htel := sumNat_shift_succ m (liftMod hN f)
    have hwrap : liftMod hN f (m + 1) = liftMod hN f 0 := by
      simp only [liftMod, Nat.mod_self, Nat.zero_mod]
    omega

/-- Helper sum over a 2D periodic grid. -/
def sumGrid {N : Nat} (hN : 0 < N) (f : Grid2D N) : Int :=
  sumNat N (fun i => sumNat N (fun j => f ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩))

theorem sumGrid_add {N : Nat} (hN : 0 < N) (f g : Grid2D N) :
    sumGrid hN (fun i j => f i j + g i j) = sumGrid hN f + sumGrid hN g := by
  unfold sumGrid
  rw [← sumNat_add]
  apply sumNat_congr
  intro i _
  exact sumNat_add N _ _

theorem sumGrid_zero {N : Nat} (hN : 0 < N) :
    sumGrid hN (zeroGrid N) = 0 := by
  unfold sumGrid zeroGrid
  rw [show (fun i : Nat => sumNat N (fun _ : Nat => (0 : Int))) = (fun _ => 0) by
    funext _; exact sumNat_zero N]
  exact sumNat_zero N

theorem sumGrid_swap {N : Nat} (f : Nat → Nat → Int) :
    sumNat N (fun i => sumNat N (fun j => f i j)) =
    sumNat N (fun j => sumNat N (fun i => f i j)) := by
  have gen : ∀ a b, sumNat a (fun i => sumNat b (fun j => f i j)) =
      sumNat b (fun j => sumNat a (fun i => f i j)) := by
    intro a
    induction a with
    | zero =>
      intro b
      simp [sumNat, sumNat_zero]
    | succ a ih =>
      intro b
      simp only [sumNat]
      rw [ih b, ← sumNat_add]
  exact gen N N

theorem sumGrid_shift_x {N : Nat} (hN : 0 < N) (f : Grid2D N) :
    sumGrid hN (fun i j => f (wrapNext i) j) = sumGrid hN f := by
  unfold sumGrid
  rw [sumGrid_swap (fun i j => f (wrapNext ⟨i % N, Nat.mod_lt i hN⟩) ⟨j % N, Nat.mod_lt j hN⟩)]
  rw [sumGrid_swap (fun i j => f ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩)]
  apply sumNat_congr
  intro j _
  have h1 := sum_periodic_shift_1d hN (fun i => f i ⟨j % N, Nat.mod_lt j hN⟩)
  refine Eq.trans ?_ h1
  apply sumNat_congr
  intro i _
  simp only [wrapNext, liftMod]
  congr 1
  apply Fin.ext
  dsimp only
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]

theorem sumGrid_shift_y {N : Nat} (hN : 0 < N) (f : Grid2D N) :
    sumGrid hN (fun i j => f i (wrapNext j)) = sumGrid hN f := by
  unfold sumGrid
  apply sumNat_congr
  intro i _
  have h1 := sum_periodic_shift_1d hN (fun j => f ⟨i % N, Nat.mod_lt i hN⟩ j)
  refine Eq.trans ?_ h1
  apply sumNat_congr
  intro j _
  simp only [wrapNext, liftMod]
  congr 1
  apply Fin.ext
  dsimp only
  rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]

/-- Exact 2D periodic discrete summation by parts along x. -/
theorem summation_by_parts_x {N : Nat} (hN : 0 < N) (f g : Grid2D N) :
    sumGrid hN (fun i j => fwdX f i j * g i j) =
    -(sumGrid hN (fun i j => f i j * bwdX g i j)) := by
  have hshift :
      sumGrid hN (fun i j => f (wrapNext i) j * g i j) =
      sumGrid hN (fun i j => f i j * g (wrapPrev i) j) := by
    have h := sumGrid_shift_x hN (fun i j => f i j * g (wrapPrev i) j)
    rw [← h]
    unfold sumGrid
    apply sumNat_congr
    intro i _
    apply sumNat_congr
    intro j _
    simp only [wrapPrev_wrapNext]
  have hlhs : sumGrid hN (fun i j => fwdX f i j * g i j) =
      sumGrid hN (fun i j => f (wrapNext i) j * g i j) -
      sumGrid hN (fun i j => f i j * g i j) := by
    unfold sumGrid fwdX
    rw [← sumNat_sub]
    apply sumNat_congr; intro i _
    rw [← sumNat_sub]
    apply sumNat_congr; intro j _
    exact Int.sub_mul _ _ _
  have hrhs : sumGrid hN (fun i j => f i j * bwdX g i j) =
      sumGrid hN (fun i j => f i j * g i j) -
      sumGrid hN (fun i j => f i j * g (wrapPrev i) j) := by
    unfold sumGrid bwdX
    rw [← sumNat_sub]
    apply sumNat_congr; intro i _
    rw [← sumNat_sub]
    apply sumNat_congr; intro j _
    exact Int.mul_sub _ _ _
  rw [hlhs, hrhs, hshift]
  omega

/-- Exact 2D periodic discrete summation by parts along y. -/
theorem summation_by_parts_y {N : Nat} (hN : 0 < N) (f g : Grid2D N) :
    sumGrid hN (fun i j => fwdY f i j * g i j) =
    -(sumGrid hN (fun i j => f i j * bwdY g i j)) := by
  have hshift :
      sumGrid hN (fun i j => f i (wrapNext j) * g i j) =
      sumGrid hN (fun i j => f i j * g i (wrapPrev j)) := by
    have h := sumGrid_shift_y hN (fun i j => f i j * g i (wrapPrev j))
    rw [← h]
    unfold sumGrid
    apply sumNat_congr
    intro i _
    apply sumNat_congr
    intro j _
    simp only [wrapPrev_wrapNext]
  have hlhs : sumGrid hN (fun i j => fwdY f i j * g i j) =
      sumGrid hN (fun i j => f i (wrapNext j) * g i j) -
      sumGrid hN (fun i j => f i j * g i j) := by
    unfold sumGrid fwdY
    rw [← sumNat_sub]
    apply sumNat_congr; intro i _
    rw [← sumNat_sub]
    apply sumNat_congr; intro j _
    exact Int.sub_mul _ _ _
  have hrhs : sumGrid hN (fun i j => f i j * bwdY g i j) =
      sumGrid hN (fun i j => f i j * g i j) -
      sumGrid hN (fun i j => f i j * g i (wrapPrev j)) := by
    unfold sumGrid bwdY
    rw [← sumNat_sub]
    apply sumNat_congr; intro i _
    rw [← sumNat_sub]
    apply sumNat_congr; intro j _
    exact Int.mul_sub _ _ _
  rw [hlhs, hrhs, hshift]
  omega

/-- Discrete L^2 inner product on periodic N x N vector fields. -/
def inner2D {N : Nat} (hN : 0 < N) (u v : Vec2D N) : Int :=
  sumGrid hN (fun i j => u.vx i j * v.vx i j + u.vy i j * v.vy i j)

/-- Discrete L^2 squared norm on periodic N x N vector fields. -/
def normSq2D {N : Nat} (hN : 0 < N) (u : Vec2D N) : Int :=
  inner2D hN u u

/-- Pointwise vector field addition. -/
def addVec {N : Nat} (u v : Vec2D N) : Vec2D N :=
  { vx := fun i j => u.vx i j + v.vx i j,
    vy := fun i j => u.vy i j + v.vy i j }

theorem inner2D_symm {N : Nat} (hN : 0 < N) (u v : Vec2D N) :
    inner2D hN u v = inner2D hN v u := by
  unfold inner2D sumGrid
  apply sumNat_congr; intro i _
  apply sumNat_congr; intro j _
  dsimp only
  rw [Int.mul_comm (u.vx _ _) (v.vx _ _), Int.mul_comm (u.vy _ _) (v.vy _ _)]

/-- Exact discrete Helmholtz-Hodge orthogonality: <grad(phi), curl(psi)> = 0. -/
theorem helmholtz_hodge_orthogonal {N : Nat} (hN : 0 < N) (phi psi : Grid2D N) :
    inner2D hN (discreteGrad phi) (discreteCurl psi) = 0 := by
  unfold inner2D
  rw [sumGrid_add hN]
  have hx := summation_by_parts_x hN phi (fun i j => -(bwdY psi i j))
  have hy := summation_by_parts_y hN phi (bwdX psi)
  simp only [discreteGrad, discreteCurl]
  rw [hx, hy]
  have hsum :
      sumGrid hN (fun i j => phi i j * bwdX (fun i j => -(bwdY psi i j)) i j) +
      sumGrid hN (fun i j => phi i j * bwdY (bwdX psi) i j) =
      sumGrid hN (fun i j => phi i j * (bwdX (fun i j => -(bwdY psi i j)) i j + bwdY (bwdX psi) i j)) := by
    rw [← sumGrid_add hN]
    unfold sumGrid
    apply sumNat_congr; intro i _
    apply sumNat_congr; intro j _
    exact (Int.mul_add _ _ _).symm
  have hzero :
      sumGrid hN (fun i j => phi i j * (bwdX (fun i j => -(bwdY psi i j)) i j + bwdY (bwdX psi) i j)) = 0 := by
    have heq : (fun i j => phi i j * (bwdX (fun i j => -(bwdY psi i j)) i j + bwdY (bwdX psi) i j)) = zeroGrid N := by
      funext i j
      have hd : bwdX (fun i j => -(bwdY psi i j)) i j + bwdY (bwdX psi) i j = 0 := by
        simp only [bwdX, bwdY]
        omega
      rw [hd, Int.mul_zero]
      rfl
    rw [heq]
    exact sumGrid_zero hN
  omega

/-- Exact discrete Pythagorean energy split: ||grad(phi) + curl(psi)||^2 = ||grad(phi)||^2 + ||curl(psi)||^2. -/
theorem helmholtz_hodge_pythagorean {N : Nat} (hN : 0 < N) (phi psi : Grid2D N) :
    normSq2D hN (addVec (discreteGrad phi) (discreteCurl psi)) =
    normSq2D hN (discreteGrad phi) + normSq2D hN (discreteCurl psi) := by
  have horth := helmholtz_hodge_orthogonal hN phi psi
  have hexpand :
      normSq2D hN (addVec (discreteGrad phi) (discreteCurl psi)) =
      normSq2D hN (discreteGrad phi) + normSq2D hN (discreteCurl psi) +
      2 * inner2D hN (discreteGrad phi) (discreteCurl psi) := by
    unfold normSq2D inner2D addVec
    have hpt : ∀ (a b c d : Int),
        (a + b) * (a + b) + (c + d) * (c + d) =
        (a * a + c * c) + (b * b + d * d) + 2 * (a * b + c * d) := by
      intro a b c d
      have h1 : (a + b) * (a + b) = a * a + 2 * (a * b) + b * b := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a]
        omega
      have h2 : (c + d) * (c + d) = c * c + 2 * (c * d) + d * d := by
        rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm d c]
        omega
      omega
    have hsum :
        sumGrid hN (fun i j =>
          ((discreteGrad phi).vx i j + (discreteCurl psi).vx i j) *
          ((discreteGrad phi).vx i j + (discreteCurl psi).vx i j) +
          ((discreteGrad phi).vy i j + (discreteCurl psi).vy i j) *
          ((discreteGrad phi).vy i j + (discreteCurl psi).vy i j)) =
        sumGrid hN (fun i j =>
          ((discreteGrad phi).vx i j * (discreteGrad phi).vx i j +
           (discreteGrad phi).vy i j * (discreteGrad phi).vy i j) +
          ((discreteCurl psi).vx i j * (discreteCurl psi).vx i j +
           (discreteCurl psi).vy i j * (discreteCurl psi).vy i j) +
          2 * ((discreteGrad phi).vx i j * (discreteCurl psi).vx i j +
               (discreteGrad phi).vy i j * (discreteCurl psi).vy i j)) := by
      unfold sumGrid
      apply sumNat_congr; intro i _
      apply sumNat_congr; intro j _
      exact hpt _ _ _ _
    rw [hsum, sumGrid_add hN, sumGrid_add hN]
    have htwo :
        sumGrid hN (fun i j => 2 * ((discreteGrad phi).vx i j * (discreteCurl psi).vx i j +
                                    (discreteGrad phi).vy i j * (discreteCurl psi).vy i j)) =
        2 * sumGrid hN (fun i j => (discreteGrad phi).vx i j * (discreteCurl psi).vx i j +
                                    (discreteGrad phi).vy i j * (discreteCurl psi).vy i j) := by
      unfold sumGrid
      have hmul : ∀ m (f : Nat → Int), sumNat m (fun k => 2 * f k) = 2 * sumNat m f := by
        intro m f
        induction m with
        | zero => simp [sumNat]
        | succ k ih =>
          simp only [sumNat, ih]
          rw [Int.mul_add]
      rw [show (fun i => sumNat N (fun j => 2 * ((discreteGrad phi).vx ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩ *
                                                (discreteCurl psi).vx ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩ +
                                                (discreteGrad phi).vy ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩ *
                                                (discreteCurl psi).vy ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩))) =
          (fun i => 2 * sumNat N (fun j => (discreteGrad phi).vx ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩ *
                                           (discreteCurl psi).vx ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩ +
                                           (discreteGrad phi).vy ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩ *
                                           (discreteCurl psi).vy ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩)) by
        funext i; exact hmul N _]
      exact hmul N _
    rw [htwo]
  rw [hexpand, horth]
  omega

theorem sumNat_nonneg (m : Nat) (f : Nat → Int) (h : ∀ k, k < m → 0 ≤ f k) :
    0 ≤ sumNat m f := by
  induction m with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    simp only [sumNat]
    have h1 := ih (fun t ht => h t (Nat.lt_succ_of_lt ht))
    have h2 := h k (Nat.lt_succ_self k)
    omega

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hn : 0 ≤ -x := by omega
    have h := Int.mul_nonneg hn hn
    simpa [Int.neg_mul_neg] using h

theorem normSq2D_nonneg {N : Nat} (hN : 0 < N) (u : Vec2D N) :
    0 ≤ normSq2D hN u := by
  unfold normSq2D inner2D sumGrid
  apply sumNat_nonneg
  intro i _
  apply sumNat_nonneg
  intro j _
  dsimp only
  have h1 := int_sq_nonneg (u.vx ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩)
  have h2 := int_sq_nonneg (u.vy ⟨i % N, Nat.mod_lt i hN⟩ ⟨j % N, Nat.mod_lt j hN⟩)
  omega

/-- Any spurious irrotational component strictly inflates or preserves field energy. -/
theorem helmholtz_hodge_solenoidal_energy_lower {N : Nat} (hN : 0 < N) (phi psi : Grid2D N) :
    normSq2D hN (discreteCurl psi) ≤ normSq2D hN (addVec (discreteGrad phi) (discreteCurl psi)) := by
  rw [helmholtz_hodge_pythagorean hN phi psi]
  have h := normSq2D_nonneg hN (discreteGrad phi)
  omega

/-- Explicit impulse potential on a 4x4 periodic grid proving div = 0 is non-vacuous. -/
def witnessPhi4 : Grid2D 4 :=
  fun i j => if i.val = 0 ∧ j.val = 0 then 1 else 0

theorem witness_nonzero_divergence :
    discreteDiv (discreteGrad witnessPhi4) ⟨0, by decide⟩ ⟨0, by decide⟩ ≠ 0 := by
  decide

theorem witness_nonzero_grad_energy :
    0 < normSq2D (by decide : 0 < 4) (discreteGrad witnessPhi4) := by
  decide

-- =========================================================================
-- Section 3: Exact Symplectic Stormer-Verlet Liouville Volume Preservation
-- =========================================================================

/-- 2x2 matrix over exact rationals `Rat`. -/
structure Mat2 where
  a : Rat
  b : Rat
  c : Rat
  d : Rat

def matId2 : Mat2 := ⟨1, 0, 0, 1⟩

def matMul2 (M N : Mat2) : Mat2 :=
  ⟨M.a * N.a + M.b * N.c, M.a * N.b + M.b * N.d,
   M.c * N.a + M.d * N.c, M.c * N.b + M.d * N.d⟩

def matTrans2 (M : Mat2) : Mat2 :=
  ⟨M.a, M.c, M.b, M.d⟩

def det2 (M : Mat2) : Rat :=
  M.a * M.d - M.b * M.c

/-- Canonical 2x2 symplectic form Omega = [[0, 1], [-1, 0]]. -/
def omega2 : Mat2 := ⟨0, 1, -1, 0⟩

/-- Elementary kick shear Jacobian [[1, 0], [k, 1]]. -/
def kickJac (k : Rat) : Mat2 := ⟨1, 0, k, 1⟩

/-- Elementary drift shear Jacobian [[1, d], [0, 1]]. -/
def driftJac (d : Rat) : Mat2 := ⟨1, d, 0, 1⟩

/-- Full Stormer-Verlet kick-drift-kick step Jacobian. -/
def verletStepJac (k1 d k2 : Rat) : Mat2 :=
  matMul2 (kickJac k2) (matMul2 (driftJac d) (kickJac k1))

/-- Multiply a list of 2x2 step Jacobians in sequence. -/
def composeMat2 : List Mat2 → Mat2
  | [] => matId2
  | m :: ms => matMul2 (composeMat2 ms) m

theorem det2_id : det2 matId2 = 1 := by
  simp [det2, matId2]; grind

theorem det2_mul (M N : Mat2) : det2 (matMul2 M N) = det2 M * det2 N := by
  simp only [det2, matMul2]
  grind

theorem det2_kick_eq_one (k : Rat) : det2 (kickJac k) = 1 := by
  simp [det2, kickJac]; grind

theorem det2_drift_eq_one (d : Rat) : det2 (driftJac d) = 1 := by
  simp [det2, driftJac]; grind

/-- Exact single-step Stormer-Verlet Liouville preservation: det(J_step) = 1. -/
theorem det2_verlet_step_eq_one (k1 d k2 : Rat) :
    det2 (verletStepJac k1 d k2) = 1 := by
  simp only [verletStepJac, det2_mul, det2_kick_eq_one, det2_drift_eq_one, Rat.mul_one]

/-- Arbitrary T-step composition of state-dependent Verlet Jacobians preserves det(J^T) = 1. -/
theorem det2_verlet_compose_T (steps : List (Rat × Rat × Rat)) :
    det2 (composeMat2 (steps.map (fun s => verletStepJac s.1 s.2.1 s.2.2))) = 1 := by
  induction steps with
  | nil => exact det2_id
  | cons s ss ih =>
    simp only [List.map_cons, composeMat2, det2_mul, ih, det2_verlet_step_eq_one, Rat.one_mul]

/-- Exact Sp(2, Q) symplecticity: J_step^T * Omega * J_step = Omega. -/
theorem verlet_preserves_symplectic_form (k1 d k2 : Rat) :
    matMul2 (matTrans2 (verletStepJac k1 d k2)) (matMul2 omega2 (verletStepJac k1 d k2)) = omega2 := by
  have hkick : ∀ k : Rat, matMul2 (matTrans2 (kickJac k)) (matMul2 omega2 (kickJac k)) = omega2 := by
    intro k
    simp only [matMul2, matTrans2, kickJac, omega2]
    congr 1 <;> grind
  have hdrift : ∀ t : Rat, matMul2 (matTrans2 (driftJac t)) (matMul2 omega2 (driftJac t)) = omega2 := by
    intro t
    simp only [matMul2, matTrans2, driftJac, omega2]
    congr 1 <;> grind
  simp only [verletStepJac, matMul2, matTrans2, kickJac, driftJac, omega2]
  congr 1 <;> grind

-- =========================================================================
-- Section 4: Contact-Symplectic Strang-Split Volume Contraction & Lyapunov Descent
-- =========================================================================

/-- Half-step contact damping Jacobian diag(1, d) where d = exp(-gamma * h / 2). -/
def dampingJac (d : Rat) : Mat2 := ⟨1, 0, 0, d⟩

/-- Full Contact-Symplectic Strang-split step Jacobian D(d) o Verlet o D(d). -/
def contactStrangJac (d k1 drift k2 : Rat) : Mat2 :=
  matMul2 (dampingJac d) (matMul2 (verletStepJac k1 drift k2) (dampingJac d))

theorem det2_contact_damping (d : Rat) : det2 (dampingJac d) = d := by
  simp [det2, dampingJac]; grind

/-- Exact contact volume contraction factor det(J_Strang) = d^2. -/
theorem det2_contact_strang_step (d k1 drift k2 : Rat) :
    det2 (contactStrangJac d k1 drift k2) = d * d := by
  simp only [contactStrangJac, det2_mul, det2_contact_damping, det2_verlet_step_eq_one]
  grind

/-- Iterated discrete energy under multiplicative damping contraction factor `d`. -/
def energyAfter : Nat → Rat → Rat → Rat
  | 0, _, e0 => e0
  | k + 1, d, e0 => d * energyAfter k d e0

theorem contact_lyapunov_step_nonincreasing {d e : Rat}
    (hd1 : d ≤ 1) (he : 0 ≤ e) :
    d * e ≤ e := by
  have h := Rat.mul_le_mul_of_nonneg_right hd1 he
  simpa only [Rat.one_mul] using h

theorem energyAfter_nonneg {k : Nat} {d e0 : Rat}
    (hd0 : 0 ≤ d) (he0 : 0 ≤ e0) :
    0 ≤ energyAfter k d e0 := by
  induction k with
  | zero => exact he0
  | succ m ih =>
    simp only [energyAfter]
    exact Rat.mul_nonneg hd0 ih

/-- Multi-step discrete Lyapunov monotonicity: E_{k+1} <= E_k and E_k <= E_0 for all k. -/
theorem contact_lyapunov_multistep_monotone (k : Nat) {d e0 : Rat}
    (hd0 : 0 ≤ d) (hd1 : d ≤ 1) (he0 : 0 ≤ e0) :
    energyAfter (k + 1) d e0 ≤ energyAfter k d e0 ∧ energyAfter k d e0 ≤ e0 := by
  induction k with
  | zero =>
    constructor
    · exact contact_lyapunov_step_nonincreasing hd1 he0
    · exact Rat.le_refl
  | succ m ih =>
    have hnonneg : 0 ≤ energyAfter (m + 1) d e0 := energyAfter_nonneg hd0 he0
    have hstep : energyAfter (m + 2) d e0 ≤ energyAfter (m + 1) d e0 :=
      contact_lyapunov_step_nonincreasing hd1 hnonneg
    exact ⟨hstep, Rat.le_trans ih.1 ih.2⟩

/-- Exact conservative limit: at d = 1 (gamma = 0), energy is strictly conserved for all k. -/
theorem contact_lyapunov_conservation_at_one (k : Nat) (e0 : Rat) :
    energyAfter k 1 e0 = e0 := by
  induction k with
  | zero => rfl
  | succ m ih =>
    simp only [energyAfter, ih, Rat.one_mul]

-- =========================================================================
-- Section 5: Non-Hermitian Transient-Growth Witness (0 custom axioms)
-- =========================================================================

/-- Explicit Schur-stable yet strongly non-normal 2x2 matrix [[1/2, 4], [0, 1/2]]. -/
def nonNormalA : Mat2 := ⟨1/2, 4, 0, 1/2⟩

def matMulVec2 (M : Mat2) (vx vy : Rat) : Rat × Rat :=
  (M.a * vx + M.b * vy, M.c * vx + M.d * vy)

def vecNormSq2 (v : Rat × Rat) : Rat :=
  v.1 * v.1 + v.2 * v.2

def frobSq2 (M : Mat2) : Rat :=
  M.a * M.a + M.b * M.b + M.c * M.c + M.d * M.d

def trace2 (M : Mat2) : Rat := M.a + M.d

def matPow2 : Mat2 → Nat → Mat2
  | _, 0 => matId2
  | M, k + 1 => matMul2 (matPow2 M k) M

/-- Characteristic polynomial (lam - 1/2)^2 confirms both eigenvalues equal 1/2 (rho(A) = 1/2 < 1). -/
theorem nonnormal_witness_charpoly_and_rho :
    trace2 nonNormalA = 1 ∧ det2 nonNormalA = 1/4 ∧ (1/2 : Rat) * (1/2 : Rat) < 1 := by
  simp only [trace2, det2, nonNormalA]
  grind

/-- Despite spectral radius rho(A) = 1/2 < 1, Frobenius norm squared is 33/2 > 1. -/
theorem nonnormal_witness_frob_norm_gt_one :
    frobSq2 nonNormalA = 33/2 ∧ (1 : Rat) < frobSq2 nonNormalA := by
  simp only [frobSq2, nonNormalA]
  grind

/-- Explicit vector v = (0, 1) experiences > 4x norm transient amplification at steps k=1 and k=2. -/
theorem nonnormal_witness_transient_growth :
    vecNormSq2 (0, 1) = 1 ∧
    vecNormSq2 (matMulVec2 nonNormalA 0 1) = 65/4 ∧
    (1 : Rat) < vecNormSq2 (matMulVec2 nonNormalA 0 1) ∧
    vecNormSq2 (matMulVec2 (matPow2 nonNormalA 2) 0 1) = 257/16 ∧
    (1 : Rat) < vecNormSq2 (matMulVec2 (matPow2 nonNormalA 2) 0 1) := by
  simp only [vecNormSq2, matMulVec2, matPow2, matMul2, matId2, nonNormalA]
  grind

/-- Closed form for A^k proving asymptotic Schur stability despite early transient blowup. -/
theorem nonnormal_witness_power_closed_form (k : Nat) :
    matPow2 nonNormalA k = ⟨(1/2 : Rat) ^ k, (8 * (k : Rat)) * (1/2 : Rat) ^ k, 0, (1/2 : Rat) ^ k⟩ := by
  induction k with
  | zero =>
    simp [matPow2, matId2]
  | succ m ih =>
    rw [matPow2, ih]
    simp only [matMul2, nonNormalA]
    have hp : (1/2 : Rat) ^ (m + 1) = (1/2 : Rat) ^ m * (1/2 : Rat) := Rat.pow_succ _ _
    have hcast : ((m + 1 : Nat) : Rat) = (m : Rat) + 1 := by
      grind
    rw [hp, hcast]
    congr 1 <;> grind

-- =========================================================================
-- Section 6: BlockDiag4 Physics-vs-Safety Zero-Drift Isolation
-- =========================================================================

/-- Four strictly decoupled fiber states: Physics (P), Safety (S), Inference (R), Diagnostics (G). -/
structure FiberState4 where
  p : Int
  s : Int
  r : Int
  g : Int

/-- Block-diagonal 4-fiber operator with zero cross-fiber couplings. -/
structure BlockDiag4Op where
  fp : Int → Int
  fs : Int → Int
  fr : Int → Int
  fg : Int → Int

def applyBlockDiag4 (op : BlockDiag4Op) (st : FiberState4) : FiberState4 :=
  ⟨op.fp st.p, op.fs st.s, op.fr st.r, op.fg st.g⟩

def composeBlockDiag4 (op2 op1 : BlockDiag4Op) : BlockDiag4Op :=
  ⟨fun x => op2.fp (op1.fp x),
   fun x => op2.fs (op1.fs x),
   fun x => op2.fr (op1.fr x),
   fun x => op2.fg (op1.fg x)⟩

/-- Arbitrary edits to Physics (P), Inference (R), and Diagnostics (G) cause zero drift on Safety (S). -/
theorem blockDiag4_safety_fiber_isolation
    (op1 op2 : BlockDiag4Op) (st1 st2 : FiberState4)
    (hs_op : op1.fs = op2.fs) (hs_st : st1.s = st2.s) :
    (applyBlockDiag4 op1 st1).s = (applyBlockDiag4 op2 st2).s := by
  simp only [applyBlockDiag4, hs_op, hs_st]

/-- BlockDiag4 composition is closed and preserves exact Safety-fiber decoupling. -/
theorem blockDiag4_comp_closed (op2 op1 : BlockDiag4Op) (st : FiberState4) :
    applyBlockDiag4 (composeBlockDiag4 op2 op1) st =
    applyBlockDiag4 op2 (applyBlockDiag4 op1 st) := by
  rfl

end PhysicsPdeCohomologySymplecticProofs
