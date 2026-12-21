import Init

set_option warningAsError true
namespace HybridWorldlineReset

@[reducible] def Stream := Nat → Int
def Agree (b : Nat) (x y : Stream) := ∀ t, b ≤ t → x t = y t
def reset (b : Nat) (x : Stream) : Stream := fun t => if t < b then 0 else x t

-- Lag zero is the current token; no clamping negative indices to token zero.
def tap (x : Stream) (t j : Nat) : Int := if j ≤ t then x (t-j) else 0
def conv (w x : Stream) (t : Nat) : Nat → Int
  | 0 => 0
  | k+1 => conv w x t k + w k * tap x t k

variable {b t j K : Nat} {x y : Stream}

theorem prefix_zero (h : t < b) : reset b x t = 0 := ite_eq_left h
theorem suffix_kept (h : b ≤ t) : reset b x t = x t := ite_eq_right (Nat.not_lt.mpr h)

theorem reset_equal (h : Agree b x y) : reset b x = reset b y := by
  funext i
  by_cases hi : i < b
  · rw [prefix_zero hi, prefix_zero hi]
  · have le := Nat.le_of_not_lt hi
    rw [suffix_kept le, suffix_kept le, h i le]

theorem crossing_zero (h : t < b + j) : tap (reset b x) t j = 0 := by
  unfold tap
  split
  · exact prefix_zero (by omega)
  · rfl

theorem interior_kept (h : b + j ≤ t) : tap (reset b x) t j = tap x t j := by
  simp [tap, show j ≤ t by omega, suffix_kept (show b ≤ t-j by omega)]

theorem interior_conv (w : Stream) (h : b + K ≤ t + 1) :
    conv w (reset b x) t K = conv w x t K := by
  induction K with
  | zero => rfl
  | succ k ih => rw [conv, conv, ih (by omega), interior_kept (by omega)]

-- A hard attention operator may use the entire retained stream.
@[reducible] def Attention := Stream → Stream
def hard (a : Attention) (b : Nat) (x : Stream) := a (reset b x)

theorem attention_isolated (a : Attention) (h : Agree b x y) :
    hard a b x = hard a b y := by unfold hard; rw [reset_equal h]

def impulse (p : Nat) : Stream := fun i => if i = p then 1 else 0

theorem impulse_hidden (p : Nat) : Agree (p+1) (impulse p) (fun _ => 0) := by
  intro i hi
  simp [impulse, show i ≠ p by omega]

theorem impulse_response (w : Stream) (p : Nat) (hj : j < K) :
    conv w (impulse p) (p+j) K = w j := by
  induction K with
  | zero => omega
  | succ k ih =>
    rw [conv]
    by_cases e : k = j
    · subst k
      have z : ∀ n, n ≤ j → conv w (impulse p) (p+j) n = 0 := by
        intro n
        induction n with
        | zero => intro; rfl
        | succ m hm =>
          intro h
          simp [conv, hm (by omega), tap, impulse, show p+j-m ≠ p by omega]
      simp [z j (by omega), tap, impulse]
    · have zero : tap (impulse p) (p+j) k = 0 := by
        unfold tap
        split
        · simp [impulse, show p+j-k ≠ p by omega]
        · rfl
      simp [ih (by omega), zero]

theorem silent_input (w : Stream) : conv w (fun _ => 0) t K = 0 := by
  induction K with
  | zero => rfl
  | succ k ih => simp [conv, ih, tap]

-- Width alone is insufficient: at least one delayed coefficient must be live.
theorem attention_only_leaks (a : Attention) (w : Stream) (p : Nat)
    (delay : 0 < j) (width : j < K) (live : w j ≠ 0) :
    ∃ u v, Agree (p+1) u v ∧ ∃ i, p+1 ≤ i ∧
      hard a (p+1) u i + conv w u i K ≠ hard a (p+1) v i + conv w v i K := by
  refine ⟨impulse p, fun _ => 0, impulse_hidden p, p+j, by omega, ?_⟩
  rw [attention_isolated a (impulse_hidden p), impulse_response w p width, silent_input]
  omega

theorem first_delay_leaks (a : Attention) (w : Stream) (p : Nat)
    (width : 1 < K) (live : w 1 ≠ 0) :
    ∃ u v, Agree (p+1) u v ∧
      hard a (p+1) u (p+1) + conv w u (p+1) K ≠
      hard a (p+1) v (p+1) + conv w v (p+1) K := by
  refine ⟨impulse p, fun _ => 0, impulse_hidden p, ?_⟩
  rw [attention_isolated a (impulse_hidden p), impulse_response w p width, silent_input]
  omega

-- Dynamic coefficients depend on the retained query token at each layer.
def layer (b K : Nat) (a : Attention) (weights : Int → Stream) (x : Stream) : Stream :=
  fun i => hard a b x i + conv (weights (x i)) (reset b x) i K

theorem layer_safe (a : Attention) (weights : Int → Stream) (h : Agree b x y) :
    Agree b (layer b K a weights x) (layer b K a weights y) := by
  intro i hi
  unfold layer
  rw [attention_isolated a h, h i hi, reset_equal h]

theorem exact_zero (a : Attention) (weights : Int → Stream) (h : Agree b x y) (ht : b ≤ t) :
    layer b K a weights x t - layer b K a weights y t = 0 := by
  rw [layer_safe (K := K) a weights h t ht, Int.sub_self]

theorem stack_safe (layers : List (Stream → Stream))
    (safe : ∀ f ∈ layers, ∀ u v, Agree b u v → Agree b (f u) (f v))
    (h : Agree b x y) : Agree b (layers.foldl (fun u f => f u) x)
      (layers.foldl (fun u f => f u) y) := by
  induction layers generalizing x y with
  | nil => exact h
  | cons f fs ih =>
    exact ih (fun g hg => safe g (by simp [hg])) (safe f (by simp) x y h)

end HybridWorldlineReset
