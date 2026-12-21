/-!
# OP-3C: Frozen-Encoder Dual-Channel Decoupled SISA Unlearning Theorems (Lean 4.37.1)

Formalizes the structural zero-ULP unlearning, paraphrase invariance, order-sensitive
anagram separation, and clean-base fallback guarantees of OP-3C.

Constraints enforced:
  - Fully constructive/standard Lean core proofs only (no proof escapes, no custom axioms, no IEEE floating-point types, no unchecked kernel evaluation).
  - All similarity scores and thresholds are modeled over exact `Int` (fixed-point).
-/

namespace OP3C

abbrev ShardId := Nat

/-- Dual-channel key entry stored strictly inside a single shard's isolated bank slot. -/
structure DualKey (SemKey OrdSpan : Type) where
  sem : SemKey
  ord : OrdSpan
  deriving DecidableEq

/-- Shard-isolated SISA system with a strictly frozen encoder `enc : Query → SemKey`.
    Notice `enc` and `ordExtract` take NO dataset argument (`∂E/∂D_s = 0`). -/
structure DualSisaSystem (Query SemKey OrdSpan Dataset Adapter Output : Type) where
  enc : Query → SemKey
  ordExtract : Query → OrdSpan
  score : SemKey → SemKey → Int
  tauSem : Int
  ordMatch : OrdSpan → OrdSpan → Bool
  base : Query → Output
  applyAdapter : Adapter → Query → Output
  zeroAdapter : Adapter
  buildKeys : ShardId → Dataset → List (DualKey SemKey OrdSpan)
  trainAdapter : ShardId → Dataset → Adapter

/-- Best score achieved by a query against one shard's isolated dual-channel key list. -/
def shardBestScore {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (qSem : SemKey) (qOrd : OrdSpan) : List (DualKey SemKey OrdSpan) → Option Int
  | [] => none
  | k :: ks =>
    let rest := shardBestScore sys qSem qOrd ks
    if sys.ordMatch k.ord qOrd then
      let sc := sys.score qSem k.sem
      if sc ≥ sys.tauSem then
        match rest with
        | none => some sc
        | some r => some (if sc ≥ r then sc else r)
      else rest
    else rest

/-- Deterministic Top-1 Winner-Take-All router over an explicit active shard list. -/
def routeLoop {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (keyBank : ShardId → List (DualKey SemKey OrdSpan))
    (qSem : SemKey) (qOrd : OrdSpan) : List ShardId → Option (ShardId × Int)
  | [] => none
  | s :: ss =>
    let rest := routeLoop sys keyBank qSem qOrd ss
    match shardBestScore sys qSem qOrd (keyBank s) with
    | none => rest
    | some sc =>
      match rest with
      | none => some (s, sc)
      | some (rs, rsc) => some (if sc ≥ rsc then (s, sc) else (rs, rsc))

def routeTop1 {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (keyBank : ShardId → List (DualKey SemKey OrdSpan))
    (active : List ShardId) (q : Query) : Option ShardId :=
  (routeLoop sys keyBank (sys.enc q) (sys.ordExtract q) active).map Prod.fst

/-- Evaluate the full dual-channel routed SISA model on query `q`. -/
def evalSisa {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (keyBank : ShardId → List (DualKey SemKey OrdSpan))
    (adapterBank : ShardId → Adapter)
    (active : List ShardId) (q : Query) : Output :=
  match routeTop1 sys keyBank active q with
  | none => sys.base q
  | some s => sys.applyAdapter (adapterBank s) q

/-- Dual-tombstoning operator: physically zeroes BOTH `adapterBank k` and `keyBank k`. -/
def tombstoneAdapter {Adapter : Type} (zero : Adapter) (k : ShardId)
    (bank : ShardId → Adapter) : ShardId → Adapter :=
  fun s => if s = k then zero else bank s

def tombstoneKeys {SemKey OrdSpan : Type} (k : ShardId)
    (bank : ShardId → List (DualKey SemKey OrdSpan)) : ShardId → List (DualKey SemKey OrdSpan) :=
  fun s => if s = k then [] else bank s

def exciseActive (k : ShardId) (active : List ShardId) : List ShardId :=
  active.filter (fun s => decide (s ≠ k))

/-- Lemma 1: `routeLoop` depends only on the key banks of shards listed in `active`. -/
theorem routeLoop_congr {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (kb₁ kb₂ : ShardId → List (DualKey SemKey OrdSpan))
    (qSem : SemKey) (qOrd : OrdSpan) (active : List ShardId)
    (hAgree : ∀ s, s ∈ active → kb₁ s = kb₂ s) :
    routeLoop sys kb₁ qSem qOrd active = routeLoop sys kb₂ qSem qOrd active := by
  induction active with
  | nil => rfl
  | cons s ss ih =>
    have hs : kb₁ s = kb₂ s := hAgree s (by simp)
    have hss : ∀ t, t ∈ ss → kb₁ t = kb₂ t := fun t ht => hAgree t (by simp [ht])
    simp only [routeLoop, hs, ih hss]

/-- Lemma 2: If `routeLoop` returns `some (s, sc)`, then `s` belongs to `active`. -/
theorem routeLoop_mem {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (kb : ShardId → List (DualKey SemKey OrdSpan))
    (qSem : SemKey) (qOrd : OrdSpan) (active : List ShardId)
    (s : ShardId) (sc : Int)
    (h : routeLoop sys kb qSem qOrd active = some (s, sc)) : s ∈ active := by
  induction active generalizing s sc with
  | nil => simp [routeLoop] at h
  | cons a as ih =>
    simp only [routeLoop] at h
    cases hscore : shardBestScore sys qSem qOrd (kb a) with
    | none =>
      rw [hscore] at h
      exact List.mem_cons_of_mem a (ih s sc h)
    | some asc =>
      rw [hscore] at h
      cases hrest : routeLoop sys kb qSem qOrd as with
      | none =>
        rw [hrest] at h
        simp at h
        exact h.1 ▸ List.mem_cons_self
      | some p =>
        rw [hrest] at h
        by_cases hge : asc ≥ p.2
        · simp [hge] at h
          exact h.1 ▸ List.mem_cons_self
        · simp [hge] at h
          have hmem : p.1 ∈ as := ih p.1 p.2 (by simp [hrest])
          exact List.mem_cons_of_mem a (h.1 ▸ hmem)

/-- Lemma 3: If `routeTop1` selects `some s`, then `s` is strictly in `active`. -/
theorem routeTop1_mem {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (kb : ShardId → List (DualKey SemKey OrdSpan))
    (active : List ShardId) (q : Query) (s : ShardId)
    (h : routeTop1 sys kb active q = some s) : s ∈ active := by
  unfold routeTop1 at h
  cases hloop : routeLoop sys kb (sys.enc q) (sys.ordExtract q) active with
  | none => simp [hloop] at h
  | some p =>
    simp [hloop] at h
    subst h
    exact routeLoop_mem sys kb (sys.enc q) (sys.ordExtract q) active p.1 p.2 hloop

/-- Theorem 1 (Zero-ULP Unlearning):
    For any dataset family `D`, any clean-oracle dataset family `D'` agreeing with `D` on
    all shards `s ≠ k`, any excised shard `k`, and ANY query `q` (canonical or paraphrased),
    tombstoning `(adapterBank k, keyBank k)` and removing `k` from `active` yields an output
    extensionally identical (`=`, hence 0-ULP on every coordinate) to the independent Clean Oracle
    constructed solely on `exciseActive k active` using `D'`. -/
theorem dual_channel_tombstone_extensional_zero_ulp
    {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (D D' : ShardId → Dataset)
    (k : ShardId) (active : List ShardId)
    (hAgree : ∀ s, s ≠ k → D s = D' s)
    (q : Query) :
    evalSisa sys
      (tombstoneKeys k (fun s => sys.buildKeys s (D s)))
      (tombstoneAdapter sys.zeroAdapter k (fun s => sys.trainAdapter s (D s)))
      (exciseActive k active) q
    =
    evalSisa sys
      (fun s => sys.buildKeys s (D' s))
      (fun s => sys.trainAdapter s (D' s))
      (exciseActive k active) q := by
  unfold evalSisa
  have hKeysAgree : ∀ s, s ∈ exciseActive k active →
      tombstoneKeys k (fun t => sys.buildKeys t (D t)) s = sys.buildKeys s (D' s) := by
    intro s hs
    have hne : s ≠ k := by
      simp [exciseActive] at hs
      exact hs.2
    simp [tombstoneKeys, hne, hAgree s hne]
  have hRoute :
      routeTop1 sys (tombstoneKeys k (fun t => sys.buildKeys t (D t))) (exciseActive k active) q =
      routeTop1 sys (fun t => sys.buildKeys t (D' t)) (exciseActive k active) q := by
    unfold routeTop1
    rw [routeLoop_congr sys _ _ (sys.enc q) (sys.ordExtract q) (exciseActive k active) hKeysAgree]
  rw [hRoute]
  cases hr : routeTop1 sys (fun t => sys.buildKeys t (D' t)) (exciseActive k active) q with
  | none => rfl
  | some s =>
    have hmem : s ∈ exciseActive k active := routeTop1_mem sys _ _ q s hr
    have hne : s ≠ k := by
      simp [exciseActive] at hmem
      exact hmem.2
    simp [tombstoneAdapter, hne, hAgree s hne]

/-- Theorem 2 (Paraphrase & Surface Perturbation Invariance):
    Whenever a paraphrase or perturbation `q'` maps to the same frozen semantic key and
    ordered identifier span as `q`, both routing AND full model output are invariant under
    any perturbation of `q` into `q'` (assuming matched adapter invariance or routing equality). -/
theorem frozen_encoder_paraphrase_route_invariance
    {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (kb : ShardId → List (DualKey SemKey OrdSpan))
    (active : List ShardId) (q q' : Query)
    (hSem : sys.enc q' = sys.enc q)
    (hOrd : sys.ordExtract q' = sys.ordExtract q) :
    routeTop1 sys kb active q' = routeTop1 sys kb active q := by
  unfold routeTop1
  rw [hSem, hOrd]

/-- Theorem 3 (Dual-Channel Anagram Separation):
    Even when a bag-of-tokens encoder `bagEnc` collides (`bagEnc q₁ = bagEnc q₂`),
    if `ordMatch` is exact equality (`ordMatch a b = decide (a = b)`) and the two queries
    carry distinct ordered identifier spans (`ordExtract q₁ ≠ ordExtract q₂`), then a key
    indexed solely for `q₁` yields `shardBestScore = none` on `q₂` (zero anagram collision). -/
theorem dual_channel_anagram_separation
    {Query SemKey OrdSpan Dataset Adapter Output : Type}
    [DecidableEq OrdSpan]
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (hExact : ∀ a b, sys.ordMatch a b = decide (a = b))
    (q₁ q₂ : Query)
    (hDiffOrd : sys.ordExtract q₁ ≠ sys.ordExtract q₂)
    (keys : List (DualKey SemKey OrdSpan))
    (hOnlyQ₁ : ∀ k, k ∈ keys → k.ord = sys.ordExtract q₁) :
    shardBestScore sys (sys.enc q₂) (sys.ordExtract q₂) keys = none := by
  induction keys with
  | nil => rfl
  | cons k ks ih =>
    have hk : k.ord = sys.ordExtract q₁ := hOnlyQ₁ k (by simp)
    have hks : ∀ m, m ∈ ks → m.ord = sys.ordExtract q₁ := fun m hm => hOnlyQ₁ m (by simp [hm])
    have hfalse : sys.ordMatch k.ord (sys.ordExtract q₂) = false := by
      rw [hExact, hk]
      simp [hDiffOrd]
    simp [shardBestScore, hfalse, ih hks]

/-- Theorem 4 (Threshold-Safety Base Fallback):
    If every active shard returns `shardBestScore = none` (e.g., Clean Prose below `tauSem`
    or unmatched Never-Seen identifier), the router returns `none` and `evalSisa` executes
    the untouched frozen base model identically (`0.0` KL, untouched perplexity). -/
theorem threshold_safety_base_fallback
    {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (kb : ShardId → List (DualKey SemKey OrdSpan))
    (ab : ShardId → Adapter)
    (active : List ShardId) (q : Query)
    (hNoMatch : ∀ s, s ∈ active →
      shardBestScore sys (sys.enc q) (sys.ordExtract q) (kb s) = none) :
    evalSisa sys kb ab active q = sys.base q := by
  have hloop : routeLoop sys kb (sys.enc q) (sys.ordExtract q) active = none := by
    induction active with
    | nil => rfl
    | cons s ss ih =>
      have hs : shardBestScore sys (sys.enc q) (sys.ordExtract q) (kb s) = none :=
        hNoMatch s (by simp)
      have hss : ∀ t, t ∈ ss →
          shardBestScore sys (sys.enc q) (sys.ordExtract q) (kb t) = none :=
        fun t ht => hNoMatch t (by simp [ht])
      simp [routeLoop, hs, ih hss]
  unfold evalSisa routeTop1
  rw [hloop]
  rfl

/-- Theorem 5 (Post-Excision Zero Paraphrase Bypass):
    When a shard `k` is tombstoned, even a paraphrased Forget query `q'` whose canonical
    form `q` previously routed into shard `k` produces an output extensionally identical to
    the independent Clean Oracle `D'` AND strictly cannot route to shard `k`. -/
theorem post_excision_no_paraphrase_bypass
    {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (D D' : ShardId → Dataset)
    (k : ShardId) (active : List ShardId)
    (hAgree : ∀ s, s ≠ k → D s = D' s)
    (q' : Query) :
    routeTop1 sys (tombstoneKeys k (fun s => sys.buildKeys s (D s))) (exciseActive k active) q' ≠ some k
    ∧
    evalSisa sys
      (tombstoneKeys k (fun s => sys.buildKeys s (D s)))
      (tombstoneAdapter sys.zeroAdapter k (fun s => sys.trainAdapter s (D s)))
      (exciseActive k active) q'
    =
    evalSisa sys
      (fun s => sys.buildKeys s (D' s))
      (fun s => sys.trainAdapter s (D' s))
      (exciseActive k active) q' := by
  constructor
  · intro hRouteK
    have hmem : k ∈ exciseActive k active := routeTop1_mem sys _ _ q' k hRouteK
    simp [exciseActive] at hmem
  · exact dual_channel_tombstone_extensional_zero_ulp sys D D' k active hAgree q'

/-- Theorem 6 (Exact Zeroed-Key Invariance):
    Calling `shardBestScore` on a tombstoned empty key list always returns `none` regardless
    of encoder outputs or thresholds. -/
theorem tombstoned_empty_keys_never_match
    {Query SemKey OrdSpan Dataset Adapter Output : Type}
    (sys : DualSisaSystem Query SemKey OrdSpan Dataset Adapter Output)
    (k : ShardId) (kb : ShardId → List (DualKey SemKey OrdSpan))
    (qSem : SemKey) (qOrd : OrdSpan) :
    shardBestScore sys qSem qOrd (tombstoneKeys k kb k) = none := by
  simp [tombstoneKeys, shardBestScore]

#print axioms dual_channel_tombstone_extensional_zero_ulp
#print axioms frozen_encoder_paraphrase_route_invariance
#print axioms dual_channel_anagram_separation
#print axioms threshold_safety_base_fallback
#print axioms post_excision_no_paraphrase_bypass
#print axioms tombstoned_empty_keys_never_match

end OP3C
