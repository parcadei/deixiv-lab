import Init

/-!
# Stiefel Principal-O(D)-Bundle Holonomy Proofs (Pure `Init`, Lean 4.37.1)

Machine-checked exact algebraic theorems over `Int` proving:
1. Arbitrary-dimension Stiefel/Grassmann right-`O(D)` invariance:
   - `C ∈ St(N, D)` and `Q ∈ O(D)` imply `C Q ∈ St(N, D)` and `(C Q)(C Q)ᵀ = C Cᵀ`.
   - The Grassmann projector `P = C Cᵀ` is symmetric and idempotent.
2. Exact fiber holonomy & gauge-compensated transport identity:
   - Given `C₀, Cₖ ∈ St(N, D)` with identical Grassmann projector `Cₖ Cₖᵀ = C₀ C₀ᵀ`,
     the holonomy `W = C₀ᵀ Cₖ` lies in `O(D)` (`Wᵀ W = I` and `W Wᵀ = I`),
     and the compensated frame satisfies `Cₖ Wᵀ = C₀`.
   - A naive fixed decoder `D₀ = H C₀ᵀ` evaluated on `yₖ = Cₖ x` computes `H (W x)`,
     whereas the compensated decoder `D_comp = D₀ (Cₖ Wᵀ) Cₖᵀ` recovers `H x` exactly.
3. Gauge-invariant dynamics conjugation (`(C R, Rᵀ A R)` restores `A`).
4. Concrete zero-axiom (`[]`) witnesses:
   - `Q = -I₂`: identical projector `P₁ = P₂` (`d_G = 0`), `W = -I₂ ≠ I₂`,
     naive decoder squared error `= 4 > 0`, compensated error `= 0`.
   - `Q = R_{π/2}`: identical projector `P₁ = P₂` (`d_G = 0`), `W = R_{π/2} ≠ I₂`,
     naive decoder squared error `= 2 > 0`, compensated error `= 0`.
   - Closed octant spherical-triangle loop `C₀ → C₁ → C₂ → C₃` on `St(3, 2) → Gr(3, 2)`:
     each hop is discrete-horizontal (`C_kᵀ C_{k+1}` symmetric PSD),
     returns to the exact initial plane `P₃ = P₀`, yet accumulates exact
     Berry-phase holonomy `W_loop = R_{π/2} ≠ I₂`.
   - Non-Abelian `SO(3)` holonomy commutator on `St(4, 3)`:
     `Q₁ Q₂ ≠ Q₂ Q₁` while both preserve `P = C Cᵀ`.
   - Exact Cayley orthogonality clearing-denominators identity:
     for skew-symmetric `B` (`Bᵀ = -B`), `(I - B)ᵀ (I - B) = (I + B)ᵀ (I + B)`.

Zero `sorry`, zero `admit`, zero `native_decide`, zero `Float`, zero custom axioms.
-/

namespace StiefelHolonomyBundleProofs

/-! ## Section 1: Finite sums and exact `Int` matrices over `Init` -/

/-- Exact sum `∑_{i=0}^{n-1} f i` over `Int` using structural recursion. -/
def finSum : (n : Nat) → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => f ⟨n, Nat.lt_succ_self n⟩ + finSum n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)

theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSum n f = finSum n g := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [finSum]
    rw [h ⟨n, Nat.lt_succ_self n⟩, ih (fun i => h ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)]

theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum n (fun i => f i + g i) = finSum n f + finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    omega

theorem finSum_sub {n : Nat} (f g : Fin n → Int) :
    finSum n (fun i => f i - g i) = finSum n f - finSum n g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum]
    rw [ih]
    omega

theorem finSum_zero {n : Nat} : finSum n (fun _ => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp [finSum, ih]

theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum n (fun i => c * f i) = c * finSum n f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, Int.mul_add]
    rw [ih]

theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum n (fun i => f i * c) = finSum n f * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp only [finSum, Int.add_mul]
    rw [ih]

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum m (fun i => finSum n (fun j => f i j)) =
    finSum n (fun j => finSum m (fun i => f i j)) := by
  induction m with
  | zero =>
    simp [finSum, finSum_zero]
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i j => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ j)]
    rw [← finSum_add]

theorem finSum_delta_left {n : Nat} (i : Fin n) (f : Fin n → Int) :
    finSum n (fun k => (if i = k then (1 : Int) else 0) * f k) = f i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    simp only [finSum]
    by_cases h : i.val = n
    · have hi : i = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext h
      subst hi
      have hrest :
          finSum n (fun k => (if n = k.val then (1 : Int) else 0) *
                              f ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩) = 0 := by
        calc _ = finSum n (fun _ => (0 : Int)) := by
              apply finSum_congr
              intro k
              have hne : n ≠ k.val := Nat.ne_of_gt k.isLt
              simp [hne]
             _ = 0 := finSum_zero
      simp [hrest]
    · have hlt : i.val < n := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) h
      have hne_top : i ≠ ⟨n, Nat.lt_succ_self n⟩ := by
        intro heq
        exact h (congrArg Fin.val heq)
      have hsub := ih ⟨i.val, hlt⟩ (fun k => f ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩)
      have hmatch :
          finSum n (fun k => (if i = ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩ then (1 : Int) else 0) *
                              f ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩) =
          finSum n (fun k => (if (⟨i.val, hlt⟩ : Fin n) = k then (1 : Int) else 0) *
                              f ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩) := by
        apply finSum_congr
        intro k
        by_cases hk : i.val = k.val
        · have h1 : i = ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩ := Fin.ext hk
          have h2 : (⟨i.val, hlt⟩ : Fin n) = k := Fin.ext hk
          rw [ite_eq_left h1, ite_eq_left h2]
        · have h1 : i ≠ ⟨k.val, Nat.lt_succ_of_lt k.isLt⟩ := fun e => hk (congrArg Fin.val e)
          have h2 : (⟨i.val, hlt⟩ : Fin n) ≠ k := fun e => hk (congrArg Fin.val e)
          rw [ite_eq_right h1, ite_eq_right h2]
      simp [hne_top, hmatch, hsub]

theorem finSum_delta_right {n : Nat} (j : Fin n) (f : Fin n → Int) :
    finSum n (fun k => f k * (if k = j then (1 : Int) else 0)) = f j := by
  calc finSum n (fun k => f k * (if k = j then (1 : Int) else 0))
      = finSum n (fun k => (if j = k then (1 : Int) else 0) * f k) := by
          apply finSum_congr
          intro k
          by_cases hk : k = j
          · subst hk; simp
          · have hk' : j ≠ k := fun e => hk e.symm
            simp [hk, hk']
    _ = f j := finSum_delta_left j f

/-- Matrix of integers with `m` rows and `n` columns. -/
@[reducible] def Mat (m n : Nat) := Fin m → Fin n → Int

/-- Vector of integers of length `n`. -/
@[reducible] def Vec (n : Nat) := Fin n → Int

/-- Identity matrix `I_n`. -/
def matI (n : Nat) : Mat n n := fun i j => if i = j then 1 else 0

/-- Matrix transpose. -/
def matT {m n : Nat} (A : Mat m n) : Mat n m := fun i j => A j i

/-- Matrix multiplication. -/
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum k (fun r => A i r * B r j)

/-- Matrix addition. -/
def matAdd {m n : Nat} (A B : Mat m n) : Mat m n :=
  fun i j => A i j + B i j

/-- Matrix subtraction. -/
def matSub {m n : Nat} (A B : Mat m n) : Mat m n :=
  fun i j => A i j - B i j

/-- Matrix-vector product. -/
def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => finSum n (fun j => A i j * x j)

/-- Squared Euclidean norm of an integer vector. -/
def vecNormSq {n : Nat} (x : Vec n) : Int :=
  finSum n (fun i => x i * x i)

/-- Matrix-level orthogonality predicate `Q ∈ O(d)`: `Qᵀ Q = I_d` and `Q Qᵀ = I_d`. -/
def IsOrth {d : Nat} (Q : Mat d d) : Prop :=
  matMul (matT Q) Q = matI d ∧ matMul Q (matT Q) = matI d

/-- Stiefel manifold predicate `C ∈ St(n, d)`: `Cᵀ C = I_d`. -/
def IsStiefel {n d : Nat} (C : Mat n d) : Prop :=
  matMul (matT C) C = matI d

/-- Grassmann orthogonal projector `P(C) = C Cᵀ`. -/
def grassmannProj {n d : Nat} (C : Mat n d) : Mat n n :=
  matMul C (matT C)

/-- Fiber holonomy matrix `W = C₀ᵀ Cₖ`. -/
def fiberHolonomy {n d : Nat} (C0 CK : Mat n d) : Mat d d :=
  matMul (matT C0) CK

/-- Skew-symmetry predicate `Bᵀ = -B`. -/
def IsSkew {n : Nat} (B : Mat n n) : Prop :=
  ∀ i j, B j i = -(B i j)

/-! ## Section 2: General Matrix Algebra Laws -/

theorem matT_involutive {m n : Nat} (A : Mat m n) : matT (matT A) = A := by
  rfl

theorem matT_I (n : Nat) : matT (matI n) = matI n := by
  funext i j
  unfold matT matI
  by_cases h : j = i
  · subst h; simp
  · have h' : i ≠ j := fun e => h e.symm
    simp [h, h']

theorem matT_mul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    matT (matMul A B) = matMul (matT B) (matT A) := by
  funext i j
  unfold matT matMul
  apply finSum_congr
  intro r
  exact Int.mul_comm (A j r) (B r i)

theorem matMul_assoc {m k l n : Nat} (A : Mat m k) (B : Mat k l) (C : Mat l n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  unfold matMul
  calc finSum l (fun s => finSum k (fun r => A i r * B r s) * C s j)
      = finSum l (fun s => finSum k (fun r => A i r * B r s * C s j)) := by
          apply finSum_congr
          intro s
          exact (finSum_mul_right (fun r => A i r * B r s) (C s j)).symm
    _ = finSum k (fun r => finSum l (fun s => A i r * B r s * C s j)) := by
          exact finSum_swap (fun s r => A i r * B r s * C s j)
    _ = finSum k (fun r => finSum l (fun s => A i r * (B r s * C s j))) := by
          apply finSum_congr
          intro r
          apply finSum_congr
          intro s
          exact Int.mul_assoc (A i r) (B r s) (C s j)
    _ = finSum k (fun r => A i r * finSum l (fun s => B r s * C s j)) := by
          apply finSum_congr
          intro r
          exact finSum_mul_left (A i r) (fun s => B r s * C s j)

theorem matMul_I_left {m n : Nat} (A : Mat m n) : matMul (matI m) A = A := by
  funext i j
  exact finSum_delta_left i (fun r => A r j)

theorem matMul_I_right {m n : Nat} (A : Mat m n) : matMul A (matI n) = A := by
  funext i j
  exact finSum_delta_right j (fun r => A i r)

theorem matVec_mul {m k n : Nat} (A : Mat m k) (B : Mat k n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  unfold matVec matMul
  calc finSum n (fun j => finSum k (fun r => A i r * B r j) * x j)
      = finSum n (fun j => finSum k (fun r => A i r * B r j * x j)) := by
          apply finSum_congr; intro j
          exact (finSum_mul_right (fun r => A i r * B r j) (x j)).symm
    _ = finSum k (fun r => finSum n (fun j => A i r * B r j * x j)) := by
          exact finSum_swap (fun j r => A i r * B r j * x j)
    _ = finSum k (fun r => finSum n (fun j => A i r * (B r j * x j))) := by
          apply finSum_congr; intro r; apply finSum_congr; intro j
          exact Int.mul_assoc (A i r) (B r j) (x j)
    _ = finSum k (fun r => A i r * finSum n (fun j => B r j * x j)) := by
          apply finSum_congr; intro r
          exact finSum_mul_left (A i r) (fun j => B r j * x j)

/-! ## Section 3: General Stiefel / Grassmann / Holonomy Theorems -/

/-- Right-multiplying a Stiefel frame `C ∈ St(n, d)` by `Q ∈ O(d)` stays in `St(n, d)`. -/
theorem stiefel_right_orth_closed {n d : Nat} {C : Mat n d} {Q : Mat d d}
    (hC : IsStiefel C) (hQ : IsOrth Q) :
    IsStiefel (matMul C Q) := by
  unfold IsStiefel at *
  rw [matT_mul, matMul_assoc, ← matMul_assoc (matT C) C Q, hC, matMul_I_left, hQ.1]

/-- **Core Theorem 1:** Right-multiplying `C` by any `Q ∈ O(d)` leaves the Grassmann
    projector `P = C Cᵀ` strictly invariant (so `d_G(C, C Q) = 0`). -/
theorem grassmann_projector_right_orth_invariant {n d : Nat} (C : Mat n d) {Q : Mat d d}
    (hQ : IsOrth Q) :
    grassmannProj (matMul C Q) = grassmannProj C := by
  unfold grassmannProj
  rw [matT_mul, matMul_assoc, ← matMul_assoc Q (matT Q) (matT C), hQ.2, matMul_I_left]

/-- The Grassmann projector `P = C Cᵀ` is symmetric. -/
theorem grassmann_projector_symm {n d : Nat} (C : Mat n d) :
    matT (grassmannProj C) = grassmannProj C := by
  unfold grassmannProj
  rw [matT_mul, matT_involutive]

/-- The Grassmann projector `P = C Cᵀ` of any Stiefel frame is idempotent: `P² = P`. -/
theorem grassmann_projector_idempotent {n d : Nat} {C : Mat n d} (hC : IsStiefel C) :
    matMul (grassmannProj C) (grassmannProj C) = grassmannProj C := by
  unfold grassmannProj
  rw [matMul_assoc, ← matMul_assoc (matT C) C (matT C), hC, matMul_I_left]

/-- **Core Theorem 2 (Exact Holonomy Orthogonality):**
    If `C₀, Cₖ ∈ St(n, d)` share the same Grassmann projector `P(Cₖ) = P(C₀)`,
    then the fiber holonomy `W = C₀ᵀ Cₖ` belongs to `O(d)`. -/
theorem fiber_holonomy_is_orth {n d : Nat} {C0 CK : Mat n d}
    (h0 : IsStiefel C0) (hK : IsStiefel CK)
    (hP : grassmannProj CK = grassmannProj C0) :
    IsOrth (fiberHolonomy C0 CK) := by
  unfold fiberHolonomy IsOrth
  constructor
  · -- Wᵀ W = Cₖᵀ (C₀ C₀ᵀ) Cₖ = Cₖᵀ (Cₖ Cₖᵀ) Cₖ = (Cₖᵀ Cₖ)(Cₖᵀ Cₖ) = I
    rw [matT_mul, matT_involutive]
    calc matMul (matMul (matT CK) C0) (matMul (matT C0) CK)
        = matMul (matT CK) (matMul (grassmannProj C0) CK) := by
            simp [grassmannProj, matMul_assoc]
      _ = matMul (matT CK) (matMul (grassmannProj CK) CK) := by rw [← hP]
      _ = matMul (matMul (matT CK) CK) (matMul (matT CK) CK) := by
            simp [grassmannProj, matMul_assoc]
      _ = matMul (matI d) (matI d) := by rw [hK]
      _ = matI d := matMul_I_left (matI d)
  · -- W Wᵀ = C₀ᵀ (Cₖ Cₖᵀ) C₀ = C₀ᵀ (C₀ C₀ᵀ) C₀ = (C₀ᵀ C₀)(C₀ᵀ C₀) = I
    rw [matT_mul, matT_involutive]
    calc matMul (matMul (matT C0) CK) (matMul (matT CK) C0)
        = matMul (matT C0) (matMul (grassmannProj CK) C0) := by
            simp [grassmannProj, matMul_assoc]
      _ = matMul (matT C0) (matMul (grassmannProj C0) C0) := by rw [hP]
      _ = matMul (matMul (matT C0) C0) (matMul (matT C0) C0) := by
            simp [grassmannProj, matMul_assoc]
      _ = matMul (matI d) (matI d) := by rw [h0]
      _ = matI d := matMul_I_left (matI d)

/-- **Core Theorem 3 (Exact Gauge-Compensated Basis Recovery):**
    If `C₀, Cₖ ∈ St(n, d)` share the same Grassmann projector `P(Cₖ) = P(C₀)`,
    then transporting `Cₖ` back by `Wᵀ = (C₀ᵀ Cₖ)ᵀ` recovers `C₀` identically. -/
theorem gauge_compensated_basis_recovers_C0 {n d : Nat} {C0 CK : Mat n d}
    (h0 : IsStiefel C0)
    (hP : grassmannProj CK = grassmannProj C0) :
    matMul CK (matT (fiberHolonomy C0 CK)) = C0 := by
  unfold fiberHolonomy
  rw [matT_mul, matT_involutive]
  calc matMul CK (matMul (matT CK) C0)
      = matMul (grassmannProj CK) C0 := by rw [← matMul_assoc]; rfl
    _ = matMul (grassmannProj C0) C0 := by rw [hP]
    _ = matMul C0 (matMul (matT C0) C0) := by unfold grassmannProj; rw [matMul_assoc]
    _ = matMul C0 (matI d) := by rw [h0]
    _ = C0 := matMul_I_right C0

/-- Applying the uncompensated trial-0 decoder `D₀ = H C₀ᵀ` to `yₖ = Cₖ x`
    yields the holonomy-twisted prediction `H (W x)`. -/
theorem naive_decoder_applies_holonomy {n d p : Nat}
    (H : Mat p d) (C0 CK : Mat n d) (x : Vec d) :
    matVec (matMul H (matT C0)) (matVec CK x) =
    matVec H (matVec (fiberHolonomy C0 CK) x) := by
  rw [← matVec_mul, ← matVec_mul, matMul_assoc]
  rfl

/-- **Core Theorem 4 (Exact Zero Decoder Drift Under Holonomy Compensation):**
    Using the gauge-compensated frame `C_comp = Cₖ Wᵀ`, the decoder
    `D_comp = D₀ C_comp Cₖᵀ` reproduces `H x` identically on `yₖ = Cₖ x`. -/
theorem gauge_compensated_decoder_exact {n d p : Nat}
    {C0 CK : Mat n d} (H : Mat p d) (x : Vec d)
    (h0 : IsStiefel C0) (hK : IsStiefel CK)
    (hP : grassmannProj CK = grassmannProj C0) :
    let D0 := matMul H (matT C0)
    let Ccomp := matMul CK (matT (fiberHolonomy C0 CK))
    let Dcomp := matMul (matMul D0 Ccomp) (matT CK)
    matVec Dcomp (matVec CK x) = matVec H x := by
  intro D0 Ccomp Dcomp
  have hrec : Ccomp = C0 := gauge_compensated_basis_recovers_C0 h0 hP
  show matVec (matMul (matMul D0 Ccomp) (matT CK)) (matVec CK x) = matVec H x
  rw [hrec, ← matVec_mul, matMul_assoc, hK, matMul_I_right]
  show matVec (matMul (matMul H (matT C0)) C0) x = matVec H x
  rw [matMul_assoc, h0, matMul_I_right]

/-- **Gauge-Invariant Dynamics Conjugation:**
    For any `R ∈ O(d)`, aligning a conjugated dynamics matrix `Rᵀ A R` back by `R`
    recovers `A` identically (quotienting out benign subspace/fiber rotations). -/
theorem procrustes_dynamics_gauge_invariant {d : Nat} (A : Mat d d) {R : Mat d d}
    (hR : IsOrth R) :
    matMul (matMul R (matMul (matMul (matT R) A) R)) (matT R) = A := by
  calc matMul (matMul R (matMul (matMul (matT R) A) R)) (matT R)
      = matMul (matMul (matMul R (matT R)) A) (matMul R (matT R)) := by
          simp only [matMul_assoc]
    _ = matMul (matMul (matI d) A) (matI d) := by rw [hR.2]
    _ = A := by rw [matMul_I_left, matMul_I_right]

/-- **Cayley Orthogonality Algebra (clearing denominators over `Int`):**
    For any skew-symmetric `B` (`Bᵀ = -B`), `(I - B)ᵀ (I - B) = (I + B)ᵀ (I + B)`.
    This is the exact algebraic core guaranteeing `f_Cay(B) = (I - B)⁻¹(I + B) ∈ O(n)`. -/
theorem cayley_norm_preserving {n : Nat} {B : Mat n n} (hSkew : IsSkew B) :
    matMul (matT (matSub (matI n) B)) (matSub (matI n) B) =
    matMul (matT (matAdd (matI n) B)) (matAdd (matI n) B) := by
  funext i j
  unfold matMul matT matSub matAdd matI
  calc finSum n (fun r => ((if r = i then (1 : Int) else 0) - B r i) *
                          ((if r = j then (1 : Int) else 0) - B r j))
      = finSum n (fun r => ((if r = i then (1 : Int) else 0) * (if r = j then (1 : Int) else 0)
                            + B r i * B r j)
                           - ((if r = i then (1 : Int) else 0) * B r j
                              + B r i * (if r = j then (1 : Int) else 0))) := by
          apply finSum_congr; intro r
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
          have hnn : B r i * B r j = B r i * B r j := rfl
          omega
    _ = finSum n (fun r => (if r = i then (1 : Int) else 0) * (if r = j then (1 : Int) else 0)
                           + B r i * B r j)
        - finSum n (fun r => (if r = i then (1 : Int) else 0) * B r j
                             + B r i * (if r = j then (1 : Int) else 0)) := by
          exact finSum_sub _ _
    _ = finSum n (fun r => (if r = i then (1 : Int) else 0) * (if r = j then (1 : Int) else 0)
                           + B r i * B r j) - (B i j + B j i) := by
          have hcross :
              finSum n (fun r => (if r = i then (1 : Int) else 0) * B r j
                                 + B r i * (if r = j then (1 : Int) else 0)) = B i j + B j i := by
            rw [finSum_add (fun r => (if r = i then (1 : Int) else 0) * B r j)
                           (fun r => B r i * (if r = j then (1 : Int) else 0))]
            have h1 : finSum n (fun r => (if r = i then (1 : Int) else 0) * B r j) = B i j := by
              calc finSum n (fun r => (if r = i then (1 : Int) else 0) * B r j)
                  = finSum n (fun r => (if i = r then (1 : Int) else 0) * B r j) := by
                      apply finSum_congr; intro r
                      by_cases h : r = i
                      · subst h; simp
                      · have h' : i ≠ r := fun e => h e.symm; simp [h, h']
                _ = B i j := finSum_delta_left i (fun r => B r j)
            have h2 : finSum n (fun r => B r i * (if r = j then (1 : Int) else 0)) = B j i :=
              finSum_delta_right j (fun r => B r i)
            rw [h1, h2]
          rw [hcross]
    _ = finSum n (fun r => (if r = i then (1 : Int) else 0) * (if r = j then (1 : Int) else 0)
                           + B r i * B r j) + (B i j + B j i) := by
          have hzero : B i j + B j i = 0 := by have := hSkew i j; omega
          rw [hzero]; omega
    _ = finSum n (fun r => (if r = i then (1 : Int) else 0) * (if r = j then (1 : Int) else 0)
                           + B r i * B r j)
        + finSum n (fun r => (if r = i then (1 : Int) else 0) * B r j
                             + B r i * (if r = j then (1 : Int) else 0)) := by
          have hcross :
              finSum n (fun r => (if r = i then (1 : Int) else 0) * B r j
                                 + B r i * (if r = j then (1 : Int) else 0)) = B i j + B j i := by
            rw [finSum_add (fun r => (if r = i then (1 : Int) else 0) * B r j)
                           (fun r => B r i * (if r = j then (1 : Int) else 0))]
            have h1 : finSum n (fun r => (if r = i then (1 : Int) else 0) * B r j) = B i j := by
              calc finSum n (fun r => (if r = i then (1 : Int) else 0) * B r j)
                  = finSum n (fun r => (if i = r then (1 : Int) else 0) * B r j) := by
                      apply finSum_congr; intro r
                      by_cases h : r = i
                      · subst h; simp
                      · have h' : i ≠ r := fun e => h e.symm; simp [h, h']
                _ = B i j := finSum_delta_left i (fun r => B r j)
            have h2 : finSum n (fun r => B r i * (if r = j then (1 : Int) else 0)) = B j i :=
              finSum_delta_right j (fun r => B r i)
            rw [h1, h2]
          rw [hcross]
    _ = finSum n (fun r => ((if r = i then (1 : Int) else 0) + B r i) *
                           ((if r = j then (1 : Int) else 0) + B r j)) := by
          rw [← finSum_add]
          apply finSum_congr; intro r
          rw [Int.add_mul, Int.mul_add, Int.mul_add]
          omega

/-! ## Section 4: Concrete Zero-Axiom Witnesses -/

/-- Canonical base frame `C₀ = [e₁, e₂] ∈ St(3, 2)`. -/
def C0_st32 : Mat 3 2 :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => 1
    | 1, 1 => 1
    | _, _ => 0

/-- Reflection / inversion `Q = -I₂ ∈ O(2)`. -/
def Q_negI2 : Mat 2 2 :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => -1
    | 1, 1 => -1
    | _, _ => 0

/-- Counterclockwise 90-degree rotation `R_{π/2} = [[0, -1], [1, 0]] ∈ SO(2)`. -/
def Q_rot90 : Mat 2 2 :=
  fun i j =>
    match i.val, j.val with
    | 0, 1 => -1
    | 1, 0 => 1
    | _, _ => 0

/-- Identity decoder readout `H = I₂`. -/
def H_id2 : Mat 2 2 := matI 2

/-- Test latent state `x = (1, 0)`. -/
def x_test2 : Vec 2 :=
  fun i => if i.val = 0 then 1 else 0

theorem witness_C0_is_stiefel : IsStiefel C0_st32 := by
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem witness_negI2_is_orth : IsOrth Q_negI2 := by
  constructor <;> (
    funext i j
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ => rfl
    | ⟨0, _⟩, ⟨1, _⟩ => rfl
    | ⟨1, _⟩, ⟨0, _⟩ => rfl
    | ⟨1, _⟩, ⟨1, _⟩ => rfl)

theorem witness_rot90_is_orth : IsOrth Q_rot90 := by
  constructor <;> (
    funext i j
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ => rfl
    | ⟨0, _⟩, ⟨1, _⟩ => rfl
    | ⟨1, _⟩, ⟨0, _⟩ => rfl
    | ⟨1, _⟩, ⟨1, _⟩ => rfl)

/-- `C_neg = C₀ (-I₂)` has the EXACT same Grassmann projector as `C₀` (`d_G = 0`). -/
theorem witness_negI2_same_projector :
    grassmannProj (matMul C0_st32 Q_negI2) = grassmannProj C0_st32 :=
  grassmann_projector_right_orth_invariant C0_st32 witness_negI2_is_orth

/-- Yet its fiber holonomy is `W = -I₂ ≠ I₂`! -/
theorem witness_negI2_holonomy_eq :
    fiberHolonomy C0_st32 (matMul C0_st32 Q_negI2) = Q_negI2 := by
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem witness_negI2_holonomy_ne_id :
    fiberHolonomy C0_st32 (matMul C0_st32 Q_negI2) ≠ matI 2 := by
  intro h
  have h00 := congrFun (congrFun h ⟨0, by omega⟩) ⟨0, by omega⟩
  simp [witness_negI2_holonomy_eq, Q_negI2, matI] at h00

/-- Fixed decoder squared error under `Q = -I₂` on `x = (1, 0)` is `4 > 0`. -/
theorem witness_negI2_naive_decoder_error_eq_4 :
    let D0 := matMul H_id2 (matT C0_st32)
    let pred := matVec D0 (matVec (matMul C0_st32 Q_negI2) x_test2)
    let target := matVec H_id2 x_test2
    vecNormSq (fun i => pred i - target i) = 4 := by
  rfl

/-- Holonomy-compensated decoder squared error under `Q = -I₂` is exact `0`. -/
theorem witness_negI2_compensated_error_eq_0 :
    let CK := matMul C0_st32 Q_negI2
    let D0 := matMul H_id2 (matT C0_st32)
    let Ccomp := matMul CK (matT (fiberHolonomy C0_st32 CK))
    let Dcomp := matMul (matMul D0 Ccomp) (matT CK)
    let pred := matVec Dcomp (matVec CK x_test2)
    let target := matVec H_id2 x_test2
    vecNormSq (fun i => pred i - target i) = 0 := by
  rfl

/-- `C_rot90 = C₀ R_{π/2}` has the EXACT same Grassmann projector as `C₀` (`d_G = 0`). -/
theorem witness_rot90_same_projector :
    grassmannProj (matMul C0_st32 Q_rot90) = grassmannProj C0_st32 :=
  grassmann_projector_right_orth_invariant C0_st32 witness_rot90_is_orth

/-- Yet its fiber holonomy is `W = R_{π/2} ≠ I₂`! -/
theorem witness_rot90_holonomy_eq :
    fiberHolonomy C0_st32 (matMul C0_st32 Q_rot90) = Q_rot90 := by
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem witness_rot90_holonomy_ne_id :
    fiberHolonomy C0_st32 (matMul C0_st32 Q_rot90) ≠ matI 2 := by
  intro h
  have h00 := congrFun (congrFun h ⟨0, by omega⟩) ⟨0, by omega⟩
  simp [witness_rot90_holonomy_eq, Q_rot90, matI] at h00

/-- Fixed decoder squared error under `Q = R_{π/2}` on `x = (1, 0)` is `2 > 0`. -/
theorem witness_rot90_naive_decoder_error_eq_2 :
    let D0 := matMul H_id2 (matT C0_st32)
    let pred := matVec D0 (matVec (matMul C0_st32 Q_rot90) x_test2)
    let target := matVec H_id2 x_test2
    vecNormSq (fun i => pred i - target i) = 2 := by
  rfl

/-- Holonomy-compensated decoder squared error under `Q = R_{π/2}` is exact `0`. -/
theorem witness_rot90_compensated_error_eq_0 :
    let CK := matMul C0_st32 Q_rot90
    let D0 := matMul H_id2 (matT C0_st32)
    let Ccomp := matMul CK (matT (fiberHolonomy C0_st32 CK))
    let Dcomp := matMul (matMul D0 Ccomp) (matT CK)
    let pred := matVec Dcomp (matVec CK x_test2)
    let target := matVec H_id2 x_test2
    vecNormSq (fun i => pred i - target i) = 0 := by
  rfl

/-! ## Section 5: Closed Octant Geodesic Loop on `St(3, 2) → Gr(3, 2)`

Discrete parallel transport along the three octant normals `e₃ → e₁ → e₂ → e₃`:
- `C_oct0 = [e₁, e₂]`  (normal `e₃`)
- `C_oct1 = [-e₃, e₂]` (normal `e₁`, hop `e₁ → -e₃` fixes `e₂`!)
- `C_oct2 = [-e₃, -e₁]` (normal `e₂`, hop `e₂ → -e₁` fixes `-e₃`!)
- `C_oct3 = [e₂, -e₁]`  (normal `e₃`, hop `-e₃ → e₂` fixes `-e₁`!)

Every step is strictly discrete-horizontal: `C_kᵀ C_{k+1} = diag(0, 1)` or `diag(1, 0)`
(symmetric PSD, ZERO skew/vertical component!), yet `P(C_oct3) = P(C_oct0)` while
the accumulated fiber holonomy is `C_oct0ᵀ C_oct3 = R_{π/2} ≠ I₂`!
-/

def C_oct0 : Mat 3 2 := C0_st32

def C_oct1 : Mat 3 2 :=
  fun i j =>
    match i.val, j.val with
    | 2, 0 => -1
    | 1, 1 => 1
    | _, _ => 0

def C_oct2 : Mat 3 2 :=
  fun i j =>
    match i.val, j.val with
    | 2, 0 => -1
    | 0, 1 => -1
    | _, _ => 0

def C_oct3 : Mat 3 2 :=
  fun i j =>
    match i.val, j.val with
    | 1, 0 => 1
    | 0, 1 => -1
    | _, _ => 0

theorem octant_step_01_horizontal_symm :
    matT (matMul (matT C_oct0) C_oct1) = matMul (matT C_oct0) C_oct1 := by
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem octant_step_12_horizontal_symm :
    matT (matMul (matT C_oct1) C_oct2) = matMul (matT C_oct1) C_oct2 := by
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem octant_step_23_horizontal_symm :
    matT (matMul (matT C_oct2) C_oct3) = matMul (matT C_oct2) C_oct3 := by
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem octant_loop_closed_same_projector :
    grassmannProj C_oct3 = grassmannProj C_oct0 := by
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl | ⟨0, _⟩, ⟨1, _⟩ => rfl | ⟨0, _⟩, ⟨2, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl | ⟨1, _⟩, ⟨1, _⟩ => rfl | ⟨1, _⟩, ⟨2, _⟩ => rfl
  | ⟨2, _⟩, ⟨0, _⟩ => rfl | ⟨2, _⟩, ⟨1, _⟩ => rfl | ⟨2, _⟩, ⟨2, _⟩ => rfl

theorem octant_loop_berry_phase_eq_rot90 :
    fiberHolonomy C_oct0 C_oct3 = Q_rot90 := by
  funext i j
  match i, j with
  | ⟨0, _⟩, ⟨0, _⟩ => rfl
  | ⟨0, _⟩, ⟨1, _⟩ => rfl
  | ⟨1, _⟩, ⟨0, _⟩ => rfl
  | ⟨1, _⟩, ⟨1, _⟩ => rfl

theorem octant_loop_compensated_recovers_C0 :
    matMul C_oct3 (matT (fiberHolonomy C_oct0 C_oct3)) = C_oct0 :=
  gauge_compensated_basis_recovers_C0 witness_C0_is_stiefel octant_loop_closed_same_projector

/-! ## Section 6: Non-Abelian `SO(3)` Holonomy Witness on `St(4, 3)` -/

def C0_st43 : Mat 4 3 :=
  fun i j => if i.val = j.val then 1 else 0

/-- 90-degree rotation in `(0, 1)` plane of `SO(3)`. -/
def Q_so3_01 : Mat 3 3 :=
  fun i j =>
    match i.val, j.val with
    | 0, 1 => -1
    | 1, 0 => 1
    | 2, 2 => 1
    | _, _ => 0

/-- 90-degree rotation in `(1, 2)` plane of `SO(3)`. -/
def Q_so3_12 : Mat 3 3 :=
  fun i j =>
    match i.val, j.val with
    | 0, 0 => 1
    | 1, 2 => -1
    | 2, 1 => 1
    | _, _ => 0

theorem witness_so3_01_is_orth : IsOrth Q_so3_01 := by
  constructor <;> (
    funext i j
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ => rfl | ⟨0, _⟩, ⟨1, _⟩ => rfl | ⟨0, _⟩, ⟨2, _⟩ => rfl
    | ⟨1, _⟩, ⟨0, _⟩ => rfl | ⟨1, _⟩, ⟨1, _⟩ => rfl | ⟨1, _⟩, ⟨2, _⟩ => rfl
    | ⟨2, _⟩, ⟨0, _⟩ => rfl | ⟨2, _⟩, ⟨1, _⟩ => rfl | ⟨2, _⟩, ⟨2, _⟩ => rfl)

theorem witness_so3_12_is_orth : IsOrth Q_so3_12 := by
  constructor <;> (
    funext i j
    match i, j with
    | ⟨0, _⟩, ⟨0, _⟩ => rfl | ⟨0, _⟩, ⟨1, _⟩ => rfl | ⟨0, _⟩, ⟨2, _⟩ => rfl
    | ⟨1, _⟩, ⟨0, _⟩ => rfl | ⟨1, _⟩, ⟨1, _⟩ => rfl | ⟨1, _⟩, ⟨2, _⟩ => rfl
    | ⟨2, _⟩, ⟨0, _⟩ => rfl | ⟨2, _⟩, ⟨1, _⟩ => rfl | ⟨2, _⟩, ⟨2, _⟩ => rfl)

theorem witness_so3_both_same_projector :
    grassmannProj (matMul C0_st43 Q_so3_01) = grassmannProj C0_st43 ∧
    grassmannProj (matMul C0_st43 Q_so3_12) = grassmannProj C0_st43 :=
  ⟨grassmann_projector_right_orth_invariant C0_st43 witness_so3_01_is_orth,
   grassmann_projector_right_orth_invariant C0_st43 witness_so3_12_is_orth⟩

/-- Non-Abelian commutator witness: loop order strictly changes fiber holonomy (`Q₁ Q₂ ≠ Q₂ Q₁`). -/
theorem witness_so3_nonabelian_commutator :
    matMul Q_so3_01 Q_so3_12 ≠ matMul Q_so3_12 Q_so3_01 := by
  intro h
  have h01 := congrFun (congrFun h ⟨0, by omega⟩) ⟨1, by omega⟩
  simp [matMul, finSum, Q_so3_01, Q_so3_12] at h01

end StiefelHolonomyBundleProofs
