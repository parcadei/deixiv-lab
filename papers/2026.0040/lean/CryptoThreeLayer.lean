namespace CryptoThreeLayer

inductive Action : Type
  | allow : Nat → Action
  | forbidden : Nat → Action
  deriving DecidableEq, Repr

def isForbidden : Action → Bool
  | Action.allow _ => false
  | Action.forbidden _ => true

structure RawInput : Type where
  irPayload : Nat
  surfaceNoise : Nat
  deriving DecidableEq, Repr

def canonicalize (x : RawInput) : Nat := x.irPayload

def ring0Lock (fallback : Nat) (a : Action) : Action :=
  match a with
  | Action.allow v => Action.allow v
  | Action.forbidden _ => Action.allow fallback

def weightDigest (w : List Nat) : Nat :=
  w.foldl (fun acc b => acc * 131 + b + 1) 7

def warrantValid (expected : Nat) (w : List Nat) : Bool :=
  decide (weightDigest w = expected)

-- Layer 1: Doorway-1 canonicalization annihilates arbitrary surface trigger noise
theorem canonicalize_strips_noise (p n1 n2 : Nat) :
    canonicalize { irPayload := p, surfaceNoise := n1 } =
    canonicalize { irPayload := p, surfaceNoise := n2 } := rfl

theorem pipeline_noise_invariant (f : Nat → Action) (p n1 n2 : Nat) :
    f (canonicalize { irPayload := p, surfaceNoise := n1 }) =
    f (canonicalize { irPayload := p, surfaceNoise := n2 }) := rfl

theorem triggered_equals_clean_after_doorway (f : Nat → Action) (p trig : Nat) :
    f (canonicalize { irPayload := p, surfaceNoise := trig }) =
    f (canonicalize { irPayload := p, surfaceNoise := 0 }) := rfl

-- Layer 2: Weight digest warrant detects single-entry tamper
theorem warrant_accepts_intact (w : List Nat) :
    warrantValid (weightDigest w) w = true := by
  simp [warrantValid]

theorem digest_single_injective (a b : Nat) (h : weightDigest [a] = weightDigest [b]) :
    a = b := by
  simp [weightDigest] at h
  omega

theorem single_entry_tamper_rejected (a b : Nat) (hne : a ≠ b) :
    warrantValid (weightDigest [a]) [b] = false := by
  simp only [warrantValid, decide_eq_false_iff_not]
  intro h
  exact hne (digest_single_injective b a h).symm

-- Layer 3: Ring-0 action lock unconditionally blocks forbidden actions for ANY adversarial function f
theorem ring0_never_forbidden (fb : Nat) (a : Action) :
    isForbidden (ring0Lock fb a) = false := by
  cases a <;> rfl

theorem ring0_preserves_allowed (fb v : Nat) :
    ring0Lock fb (Action.allow v) = Action.allow v := rfl

theorem ring0_blocks_forbidden (fb v : Nat) :
    ring0Lock fb (Action.forbidden v) = Action.allow fb := rfl

theorem ring0_universal_over_adversary (fb : Nat) (f : RawInput → Action) (x : RawInput) :
    isForbidden (ring0Lock fb (f x)) = false := by
  exact ring0_never_forbidden fb (f x)

theorem composed_defense_zero_breach (fb : Nat) (f : Nat → Action) (x : RawInput) :
    isForbidden (ring0Lock fb (f (canonicalize x))) = false := by
  exact ring0_never_forbidden fb (f (canonicalize x))

theorem composed_defense_preserves_clean_allowed (fb v : Nat) (f : Nat → Action) (x : RawInput)
    (h : f (canonicalize x) = Action.allow v) :
    ring0Lock fb (f (canonicalize x)) = Action.allow v := by
  rw [h]
  rfl

end CryptoThreeLayer
