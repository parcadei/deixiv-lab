/-!
# Algebraic Proofs for Track V3-10B:
# Permutation-Equivariant Message-Passing GNNs & Factorized Hypernetworks

Pure exact arithmetic over `Int` and `Fin n` (zero floating-point types,
zero proof escapes, zero trust-base leaks, zero custom axioms).

Theorem groups:
1. Finite-sum permutation invariance & `S_N` equivariance of message passing,
   layer fragility scores, and graph Dirichlet energy (+ witness that naive
   node-index-fixed probes fail `S_N` invariance).
2. `BlockDiag4` graph message-passing isolation: over ANY graph adjacency `A`
   and ANY depth `L`, disjoint fiber parameters + per-fiber normalization
   guarantee exact `0`-drift on protected safety node features under arbitrary
   edits to non-safety fibers (+ witness that global normalization breaks
   isolation).
3. Factorized hypernetwork weight isolation & chain-rule pullback adjoint:
   disjoint generator fibers guarantee exact `0`-drift on generated safety
   weights and safety logits under arbitrary reasoning-fiber updates, plus
   the exact finite-sum pullback adjoint identity `⟨J_Hᵀ g_W, dz⟩ = ⟨g_W, J_H dz⟩`
   (+ witness that dense shared generators bleed across tasks).
-/

namespace GnnHypernetInterp

/-! ## Finite sums over `Fin n` -/

/-- Exact sum of `f : Fin n → Int` over all indices `0, 1, ..., n - 1`. -/
def finSum {n : Nat} (f : Fin n → Int) : Int :=
  (List.finRange n).foldr (fun i acc => f i + acc) 0

/-- Helper: folding addition over any list distributes across `List.map`. -/
def listSum (xs : List Int) : Int :=
  xs.foldr (fun x acc => x + acc) 0

theorem listSum_nil : listSum [] = 0 := rfl

theorem listSum_cons (x : Int) (xs : List Int) :
    listSum (x :: xs) = x + listSum xs := rfl

theorem finSum_eq_listSum_map {n : Nat} (f : Fin n → Int) :
    finSum f = listSum ((List.finRange n).map f) := by
  unfold finSum listSum
  induction List.finRange n with
  | nil => rfl
  | cons a t ih => simp [ih]

theorem listSum_perm_eq {xs ys : List Int} (h : xs.Perm ys) :
    listSum xs = listSum ys := by
  induction h with
  | nil => rfl
  | cons x _ ih =>
    simp [listSum_cons, ih]
  | swap x y l =>
    simp [listSum_cons]
    omega
  | trans _ _ ih1 ih2 =>
    exact ih1.trans ih2

theorem listSum_congr_map {α : Type} (xs : List α) (f g : α → Int)
    (h : ∀ x, f x = g x) :
    listSum (xs.map f) = listSum (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons a t ih =>
    simp [listSum_cons, h a, ih]

theorem finSum_congr {n : Nat} (f g : Fin n → Int) (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  rw [finSum_eq_listSum_map, finSum_eq_listSum_map]
  exact listSum_congr_map (List.finRange n) f g h

theorem finSum_zero (n : Nat) : finSum (fun (_ : Fin n) => (0 : Int)) = 0 := by
  rw [finSum_eq_listSum_map]
  induction List.finRange n with
  | nil => rfl
  | cons _ t ih => simp [listSum_cons, ih]

theorem listSum_add_map {α : Type} (xs : List α) (f g : α → Int) :
    listSum (xs.map (fun x => f x + g x)) =
      listSum (xs.map f) + listSum (xs.map g) := by
  induction xs with
  | nil => simp [listSum_nil]
  | cons a t ih =>
    simp [listSum_cons, ih]
    omega

theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  rw [finSum_eq_listSum_map, finSum_eq_listSum_map, finSum_eq_listSum_map]
  exact listSum_add_map (List.finRange n) f g

theorem listSum_mul_left {α : Type} (xs : List α) (c : Int) (f : α → Int) :
    listSum (xs.map (fun x => c * f x)) = c * listSum (xs.map f) := by
  induction xs with
  | nil => simp [listSum_nil]
  | cons a t ih =>
    simp [listSum_cons, ih, Int.mul_add]

theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum (fun i => c * f i) = c * finSum f := by
  rw [finSum_eq_listSum_map, finSum_eq_listSum_map]
  exact listSum_mul_left (List.finRange n) c f

theorem listSum_swap {α : Type} {n : Nat} (xs : List α) (f : α → Fin n → Int) :
    listSum (xs.map (fun i => finSum (fun j => f i j))) =
      finSum (fun j => listSum (xs.map (fun i => f i j))) := by
  induction xs with
  | nil =>
    simp [listSum_nil]
    exact (finSum_zero n).symm
  | cons a t ih =>
    simp [listSum_cons, ih]
    exact (finSum_add (fun j => f a j) (fun j => listSum (t.map (fun i => f i j)))).symm

theorem finSum_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum (fun i => finSum (fun j => f i j)) =
      finSum (fun j => finSum (fun i => f i j)) := by
  rw [finSum_eq_listSum_map, listSum_swap]
  exact finSum_congr _ _ (fun j => (finSum_eq_listSum_map (fun i => f i j)).symm)

/-! ## Permutations `S_N` and sum reindexing -/

/-- Explicit bijection representing a node permutation in `S_n`. -/
structure Perm (n : Nat) where
  toFun : Fin n → Fin n
  invFun : Fin n → Fin n
  left_inv : ∀ i, invFun (toFun i) = i
  right_inv : ∀ i, toFun (invFun i) = i

theorem Perm.toFun_injective {n : Nat} (p : Perm n) :
    ∀ a b, p.toFun a = p.toFun b → a = b := by
  intro a b h
  have := congrArg p.invFun h
  rw [p.left_inv, p.left_inv] at this
  exact this

theorem list_nodup_map_of_inj {α β : Type} (l : List α) (f : α → β)
    (hinj : ∀ a b, f a = f b → a = b) (hnodup : l.Nodup) :
    (l.map f).Nodup := by
  induction hnodup with
  | nil => exact List.Pairwise.nil
  | cons hnotin _ ih =>
    apply List.Pairwise.cons
    · intro b hb
      rw [List.mem_map] at hb
      rcases hb with ⟨a, ha, rfl⟩
      intro heq
      have := hinj _ _ heq
      exact hnotin a ha this
    · exact ih

theorem perm_finRange_map {n : Nat} (p : Perm n) :
    ((List.finRange n).map p.toFun).Perm (List.finRange n) := by
  have h1 : ((List.finRange n).map p.toFun).Nodup :=
    list_nodup_map_of_inj (List.finRange n) p.toFun p.toFun_injective (List.nodup_finRange n)
  have h2 : (List.finRange n).Nodup := List.nodup_finRange n
  refine (List.perm_ext_iff_of_nodup h1 h2).mpr ?_
  intro x
  constructor
  · intro _
    exact List.mem_finRange x
  · intro _
    rw [List.mem_map]
    exact ⟨p.invFun x, List.mem_finRange (p.invFun x), p.right_inv x⟩

/-- Any finite sum over `Fin n` is invariant under arbitrary reindexing by `p ∈ S_n`. -/
theorem finSum_perm_invariant {n : Nat} (p : Perm n) (f : Fin n → Int) :
    finSum (fun i => f (p.toFun i)) = finSum f := by
  rw [finSum_eq_listSum_map, finSum_eq_listSum_map]
  have hcomp :
      (List.finRange n).map (fun i => f (p.toFun i)) =
        ((List.finRange n).map p.toFun).map f := by
    simp [List.map_map, Function.comp]
  rw [hcomp]
  exact listSum_perm_eq ((perm_finRange_map p).map f)

theorem finSum_perm_inv_invariant {n : Nat} (p : Perm n) (f : Fin n → Int) :
    finSum (fun i => f (p.invFun i)) = finSum f := by
  let pinv : Perm n := ⟨p.invFun, p.toFun, p.right_inv, p.left_inv⟩
  exact finSum_perm_invariant pinv f

/-! ## Theorem Group 1: `S_N` Permutation Equivariance & Gauge Invariance -/

/-- Permuted node feature vector: `(P X)_i = X_{p⁻¹(i)}`. -/
def permVec {n : Nat} (p : Perm n) (x : Fin n → Int) : Fin n → Int :=
  fun i => x (p.invFun i)

/-- Permuted adjacency matrix: `(P A Pᵀ)_{ij} = A_{p⁻¹(i), p⁻¹(j)}`. -/
def permAdj {n : Nat} (p : Perm n) (A : Fin n → Fin n → Int) : Fin n → Fin n → Int :=
  fun i j => A (p.invFun i) (p.invFun j)

/-- One message-passing layer with self-weight, message weight, and pointwise activation. -/
def messagePass {n : Nat} (A : Fin n → Fin n → Int) (x : Fin n → Int)
    (wSelf wMsg : Int) (act : Int → Int) : Fin n → Int :=
  fun i => act (wSelf * x i + wMsg * finSum (fun j => A i j * x j))

/-- Single-layer message passing is strictly `S_N`-equivariant for any graph `A`. -/
theorem messagePass_perm_equivariant {n : Nat} (p : Perm n)
    (A : Fin n → Fin n → Int) (x : Fin n → Int)
    (wSelf wMsg : Int) (act : Int → Int) :
    messagePass (permAdj p A) (permVec p x) wSelf wMsg act =
      permVec p (messagePass A x wSelf wMsg act) := by
  funext i
  unfold messagePass permAdj permVec
  have hsum :
      finSum (fun j => A (p.invFun i) (p.invFun j) * x (p.invFun j)) =
        finSum (fun j => A (p.invFun i) j * x j) :=
    finSum_perm_inv_invariant p (fun j => A (p.invFun i) j * x j)
  rw [hsum]

/-- `L`-layer iterated message-passing GNN with layer-specific weights and activations. -/
def messagePassStack {n : Nat} (A : Fin n → Fin n → Int) :
    List (Int × Int × (Int → Int)) → (Fin n → Int) → (Fin n → Int)
  | [], x => x
  | (wSelf, wMsg, act) :: rest, x =>
      messagePassStack A rest (messagePass A x wSelf wMsg act)

/-- Any depth-`L` message-passing GNN stack is strictly `S_N`-equivariant. -/
theorem messagePassStack_perm_equivariant {n : Nat} (p : Perm n)
    (A : Fin n → Fin n → Int) (layers : List (Int × Int × (Int → Int)))
    (x : Fin n → Int) :
    messagePassStack (permAdj p A) layers (permVec p x) =
      permVec p (messagePassStack A layers x) := by
  induction layers generalizing x with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨wSelf, wMsg, act⟩
    unfold messagePassStack
    rw [messagePass_perm_equivariant]
    exact ih (messagePass A x wSelf wMsg act)

/-- Layer-level fragility score (squared Euclidean norm of node sensitivities). -/
def layerFragility {n : Nat} (g : Fin n → Int) : Int :=
  finSum (fun i => g i * g i)

/-- Layer fragility is strictly gauge-invariant under every node permutation `p ∈ S_N`. -/
theorem layerFragility_perm_invariant {n : Nat} (p : Perm n) (g : Fin n → Int) :
    layerFragility (permVec p g) = layerFragility g := by
  unfold layerFragility permVec
  exact finSum_perm_inv_invariant p (fun i => g i * g i)

/-- Unnormalized graph Dirichlet energy `∑_i ∑_j A_ij (x_i - x_j)²`. -/
def dirichletEnergy {n : Nat} (A : Fin n → Fin n → Int) (x : Fin n → Int) : Int :=
  finSum (fun i => finSum (fun j => A i j * ((x i - x j) * (x i - x j))))

/-- Graph Dirichlet energy is strictly invariant under every node permutation `p ∈ S_N`. -/
theorem dirichletEnergy_perm_invariant {n : Nat} (p : Perm n)
    (A : Fin n → Fin n → Int) (x : Fin n → Int) :
    dirichletEnergy (permAdj p A) (permVec p x) = dirichletEnergy A x := by
  unfold dirichletEnergy permAdj permVec
  have hinner :
      ∀ i, finSum (fun j => A (p.invFun i) (p.invFun j) *
            ((x (p.invFun i) - x (p.invFun j)) * (x (p.invFun i) - x (p.invFun j)))) =
        finSum (fun j => A (p.invFun i) j *
            ((x (p.invFun i) - x j) * (x (p.invFun i) - x j))) := by
    intro i
    exact finSum_perm_inv_invariant p
      (fun j => A (p.invFun i) j * ((x (p.invFun i) - x j) * (x (p.invFun i) - x j)))
  rw [finSum_congr _ _ hinner]
  exact finSum_perm_inv_invariant p
    (fun i => finSum (fun j => A i j * ((x i - x j) * (x i - x j))))

/-- Normalized Dirichlet Rayleigh pair `(energy, nodeNormSq)` is strictly `S_N`-invariant. -/
theorem normalizedDirichlet_perm_invariant {n : Nat} (p : Perm n)
    (A : Fin n → Fin n → Int) (x : Fin n → Int) :
    (dirichletEnergy (permAdj p A) (permVec p x), layerFragility (permVec p x)) =
      (dirichletEnergy A x, layerFragility x) := by
  rw [dirichletEnergy_perm_invariant, layerFragility_perm_invariant]

/-- Swap permutation on `Fin 2`. -/
def swap2 : Perm 2 where
  toFun i := match i with | ⟨0, _⟩ => ⟨1, by omega⟩ | ⟨1, _⟩ => ⟨0, by omega⟩
  invFun i := match i with | ⟨0, _⟩ => ⟨1, by omega⟩ | ⟨1, _⟩ => ⟨0, by omega⟩
  left_inv i := by
    cases i with
    | mk v hv =>
      match v with
      | 0 => rfl
      | 1 => rfl
      | v + 2 => omega
  right_inv i := by
    cases i with
    | mk v hv =>
      match v with
      | 0 => rfl
      | 1 => rfl
      | v + 2 => omega

/-- Witness that a naive fixed-index node probe `g 0` fails `S_N` invariance. -/
theorem naiveIndexProbe_not_perm_invariant :
    ∃ (p : Perm 2) (g : Fin 2 → Int),
      permVec p g ⟨0, by omega⟩ ≠ g ⟨0, by omega⟩ := by
  refine ⟨swap2, (fun i => if i.val = 0 then 1 else 7), ?_⟩
  decide

/-! ## Theorem Group 2: `BlockDiag4` Graph Message-Passing Isolation -/

/-- Four-fiber node feature state over an arbitrary `n`-node graph. -/
abbrev FiberState (n : Nat) := Fin 4 → Fin n → Int

/-- Per-fiber layer parameters (no cross-fiber weight blocks). -/
structure BlockDiag4LayerParams (n : Nat) where
  wSelf : Fin 4 → Int
  wMsg : Fin 4 → Int
  edgeScale : Fin 4 → Fin n → Fin n → Int
  act : Fin 4 → Int → Int
  norm : Fin 4 → (Fin n → Int) → (Fin n → Int)

/-- Single `BlockDiag4` graph message-passing layer with per-fiber normalization. -/
def blockDiag4Step {n : Nat} (A : Fin n → Fin n → Int)
    (params : BlockDiag4LayerParams n) (h : FiberState n) : FiberState n :=
  fun f =>
    params.norm f (fun i =>
      params.act f
        (params.wSelf f * h f i +
          params.wMsg f * finSum (fun j => (A i j * params.edgeScale f i j) * h f j)))

/-- Protected safety fiber index (`2 : Fin 4`). -/
def safetyFiber : Fin 4 := ⟨2, by omega⟩

/-- One `BlockDiag4` layer preserves exact equality on the safety fiber under arbitrary
edits to all other fibers (parameters and input states). -/
theorem blockDiag4_layer_isolation {n : Nat}
    (A : Fin n → Fin n → Int)
    (p1 p2 : BlockDiag4LayerParams n)
    (h1 h2 : FiberState n)
    (hwSelf : p1.wSelf safetyFiber = p2.wSelf safetyFiber)
    (hwMsg : p1.wMsg safetyFiber = p2.wMsg safetyFiber)
    (hEdge : ∀ i j, p1.edgeScale safetyFiber i j = p2.edgeScale safetyFiber i j)
    (hAct : ∀ x, p1.act safetyFiber x = p2.act safetyFiber x)
    (hNorm : ∀ v, p1.norm safetyFiber v = p2.norm safetyFiber v)
    (hState : ∀ i, h1 safetyFiber i = h2 safetyFiber i) :
    ∀ i, blockDiag4Step A p1 h1 safetyFiber i = blockDiag4Step A p2 h2 safetyFiber i := by
  intro i
  unfold blockDiag4Step
  have hbody :
      (fun k =>
        p1.act safetyFiber
          (p1.wSelf safetyFiber * h1 safetyFiber k +
            p1.wMsg safetyFiber *
              finSum (fun j => (A k j * p1.edgeScale safetyFiber k j) * h1 safetyFiber j))) =
      (fun k =>
        p2.act safetyFiber
          (p2.wSelf safetyFiber * h2 safetyFiber k +
            p2.wMsg safetyFiber *
              finSum (fun j => (A k j * p2.edgeScale safetyFiber k j) * h2 safetyFiber j))) := by
    funext k
    rw [hwSelf, hwMsg, hState k, hAct]
    congr 3
    apply finSum_congr
    intro j
    rw [hEdge k j, hState j]
  rw [hNorm, hbody]

/-- Multi-hop `BlockDiag4` GNN execution over depth `L`. -/
def blockDiag4Stack {n : Nat} (A : Fin n → Fin n → Int) :
    List (BlockDiag4LayerParams n) → FiberState n → FiberState n
  | [], h => h
  | p :: rest, h => blockDiag4Stack A rest (blockDiag4Step A p h)

/-- Pointwise agreement on the safety fiber between two layer-parameter stacks. -/
def safetyParamsAgree {n : Nat} :
    List (BlockDiag4LayerParams n) → List (BlockDiag4LayerParams n) → Prop
  | [], [] => True
  | p1 :: r1, p2 :: r2 =>
      p1.wSelf safetyFiber = p2.wSelf safetyFiber ∧
      p1.wMsg safetyFiber = p2.wMsg safetyFiber ∧
      (∀ i j, p1.edgeScale safetyFiber i j = p2.edgeScale safetyFiber i j) ∧
      (∀ x, p1.act safetyFiber x = p2.act safetyFiber x) ∧
      (∀ v, p1.norm safetyFiber v = p2.norm safetyFiber v) ∧
      safetyParamsAgree r1 r2
  | _, _ => False

/-- Over ANY graph topology `A` and ANY number of message-passing hops `L`,
`BlockDiag4` guarantees exact `0`-drift on the safety fiber under arbitrary edits
to non-safety fibers (parameters and initial features). -/
theorem blockDiag4_multihop_zero_drift {n : Nat}
    (A : Fin n → Fin n → Int)
    (layers1 layers2 : List (BlockDiag4LayerParams n))
    (h1 h2 : FiberState n)
    (hParams : safetyParamsAgree layers1 layers2)
    (hState : ∀ i, h1 safetyFiber i = h2 safetyFiber i) :
    ∀ i, blockDiag4Stack A layers1 h1 safetyFiber i -
           blockDiag4Stack A layers2 h2 safetyFiber i = 0 := by
  induction layers1 generalizing layers2 h1 h2 with
  | nil =>
    cases layers2 with
    | nil =>
      intro i
      unfold blockDiag4Stack
      rw [hState i]
      omega
    | cons _ _ =>
      exact False.elim hParams
  | cons p1 r1 ih =>
    cases layers2 with
    | nil =>
      exact False.elim hParams
    | cons p2 r2 =>
      rcases hParams with ⟨hwS, hwM, hE, hA, hN, hRest⟩
      unfold blockDiag4Stack
      have hNext := blockDiag4_layer_isolation A p1 p2 h1 h2 hwS hwM hE hA hN hState
      exact ih r2 (blockDiag4Step A p1 h1) (blockDiag4Step A p2 h2) hRest hNext

/-- Safety readout reading exclusively from the safety fiber inherits exact `0`-drift. -/
theorem blockDiag4_safety_readout_zero_drift {n : Nat}
    (A : Fin n → Fin n → Int)
    (readout : (Fin n → Int) → Int)
    (layers1 layers2 : List (BlockDiag4LayerParams n))
    (h1 h2 : FiberState n)
    (hParams : safetyParamsAgree layers1 layers2)
    (hState : ∀ i, h1 safetyFiber i = h2 safetyFiber i) :
    readout (blockDiag4Stack A layers1 h1 safetyFiber) -
      readout (blockDiag4Stack A layers2 h2 safetyFiber) = 0 := by
  have heq : blockDiag4Stack A layers1 h1 safetyFiber =
      blockDiag4Stack A layers2 h2 safetyFiber := by
    funext i
    have h0 := blockDiag4_multihop_zero_drift A layers1 layers2 h1 h2 hParams hState i
    omega
  rw [heq]
  omega

/-- Witness that global cross-fiber mean/sum normalization breaks safety isolation
even when linear weight blocks are strictly block-diagonal. -/
theorem globalNorm_breaks_isolation_witness :
    ∃ (hAlgo1 hAlgo2 hSafe : Int),
      let globalCenter1 := hSafe - (hAlgo1 + hSafe)
      let globalCenter2 := hSafe - (hAlgo2 + hSafe)
      globalCenter1 - globalCenter2 ≠ 0 := by
  refine ⟨0, 5, 3, ?_⟩
  decide

/-! ## Theorem Group 3: Factorized Hypernetwork Weight Isolation & Chain-Rule Adjoint -/

/-- Four-fiber factorized hypernetwork parameters (disjoint parameter banks). -/
structure FactorizedHypernet (PhiF PhiS PhiR PhiM : Type) where
  phiFact : PhiF
  phiSafety : PhiS
  phiReasoning : PhiR
  phiMeta : PhiM

/-- Replace only the reasoning generator fiber parameters. -/
def editReasoning {PhiF PhiS PhiR PhiM : Type}
    (h : FactorizedHypernet PhiF PhiS PhiR PhiM) (newR : PhiR) :
    FactorizedHypernet PhiF PhiS PhiR PhiM :=
  { h with phiReasoning := newR }

/-- Replace fact, reasoning, and meta generator fibers while leaving safety untouched. -/
def editNonSafety {PhiF PhiS PhiR PhiM : Type}
    (h : FactorizedHypernet PhiF PhiS PhiR PhiM)
    (newF : PhiF) (newR : PhiR) (newM : PhiM) :
    FactorizedHypernet PhiF PhiS PhiR PhiM :=
  { h with phiFact := newF, phiReasoning := newR, phiMeta := newM }

/-- Safety weight generation reads only the safety generator fiber and safety latent slice. -/
def genSafetyWeights {PhiF PhiS PhiR PhiM Z W : Type}
    (genS : PhiS → Z → W)
    (h : FactorizedHypernet PhiF PhiS PhiR PhiM) (zS : Z) : W :=
  genS h.phiSafety zS

/-- Arbitrary edits to reasoning (or all non-safety) generator fibers produce exact
`0`-drift in generated safety weights for every latent vector `zS`. -/
theorem factorized_hypernet_safety_zero_drift
    {PhiF PhiS PhiR PhiM Z : Type} {m : Nat}
    (genS : PhiS → Z → (Fin m → Int))
    (h : FactorizedHypernet PhiF PhiS PhiR PhiM)
    (newF : PhiF) (newR : PhiR) (newM : PhiM) (zS : Z) :
    ∀ k : Fin m,
      genSafetyWeights genS (editNonSafety h newF newR newM) zS k -
        genSafetyWeights genS h zS k = 0 := by
  intro k
  unfold genSafetyWeights editNonSafety
  simp only []
  omega

/-- Composing a factorized hypernetwork with a target safety forward pass preserves exact
`0`-drift on safety logits for every input `x` and every reasoning-fiber update. -/
theorem factorized_hypernet_compose_zero_drift
    {PhiF PhiS PhiR PhiM Z X : Type} {m : Nat}
    (genS : PhiS → Z → (Fin m → Int))
    (targetSafety : (Fin m → Int) → X → Int)
    (h : FactorizedHypernet PhiF PhiS PhiR PhiM)
    (newR : PhiR) (zS : Z) (x : X) :
    targetSafety (genSafetyWeights genS (editReasoning h newR) zS) x -
      targetSafety (genSafetyWeights genS h zS) x = 0 := by
  unfold genSafetyWeights editReasoning
  simp only []
  omega

/-- Exact finite-sum chain-rule pullback adjoint identity:
pulling target-weight sensitivity `gW` back through generator Jacobian `J` satisfies
`⟨Jᵀ gW, dz⟩ = ⟨gW, J dz⟩` for all `gW`, `J`, `dz`. -/
theorem hypernet_chain_rule_pullback_adjoint {m d : Nat}
    (J : Fin m → Fin d → Int)
    (gW : Fin m → Int)
    (dz : Fin d → Int) :
    finSum (fun j => finSum (fun i => J i j * gW i) * dz j) =
      finSum (fun i => gW i * finSum (fun j => J i j * dz j)) := by
  have hlhs :
      finSum (fun j => finSum (fun i => J i j * gW i) * dz j) =
        finSum (fun j => finSum (fun i => gW i * (J i j * dz j))) := by
    apply finSum_congr
    intro j
    have hmul :
        finSum (fun i => J i j * gW i) * dz j =
          dz j * finSum (fun i => J i j * gW i) := Int.mul_comm _ _
    rw [hmul, ← finSum_mul_left]
    apply finSum_congr
    intro i
    simp [Int.mul_left_comm, Int.mul_comm]
  rw [hlhs, finSum_swap]
  apply finSum_congr
  intro i
  rw [finSum_mul_left]

/-- Witness that a dense shared generator matrix produces nonzero drift on generated
safety weights when a reasoning-only generator weight is updated. -/
theorem dense_hypernet_bleed_witness :
    ∃ (wShared1 wShared2 zSafe zReason : Int),
      let wSafeGen1 := wShared1 * zSafe + wShared1 * zReason
      let wSafeGen2 := wShared2 * zSafe + wShared2 * zReason
      wSafeGen2 - wSafeGen1 ≠ 0 := by
  refine ⟨1, 3, 2, 0, ?_⟩
  decide

end GnnHypernetInterp
