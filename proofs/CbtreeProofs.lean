/-
  CbtreeProofs.lean — Machine-checked formal proofs for core invariants of cbtree.
  Zero external dependencies (pure Lean 4 core), zero `sorry`.

  Verified properties:
    1. WAL Crash Recovery: Torn-tail invariance & transaction atomicity.
    2. Checkpoint Salt-Epoch Protocol: No stale WAL replay after checkpoint.
    3. Variable-Size B+Tree Leaf Split Feasibility: Split point always exists.
    4. Per-Node Prefix Stripping & Lexicographical Order Preservation.
    5. 3-Epoch Memory Reclamation (EBR): Zero Use-After-Free safety.
    6. Pointer Swizzling: Unswizzle-on-retire preserves live-target invariant.
-/

namespace Cbtree

/-! ## 1. WAL Crash Recovery: Atomicity & Torn-Tail Invariance -/

structure WalFrame where
  salt       : Nat
  lsn        : Nat
  pageId     : Nat
  frameSeq   : Nat
  totalFrames: Nat
  isCommit   : Bool
  crcValid   : Bool
  deriving Repr, DecidableEq

/-- A complete, well-formed transaction block of frames in the WAL. -/
def isCommittedTxn (salt : Nat) (minLSN : Nat) (frames : List WalFrame) : Prop :=
  frames ≠ [] ∧
  ∀ f ∈ frames, f.salt = salt ∧ f.crcValid = true ∧ f.lsn > minLSN ∧ f.totalFrames = frames.length

/-- Simplified WAL recovery scanner: consumes valid committed blocks, stops at first torn/invalid block. -/
inductive WalBlock where
  | committed (lsn : Nat) (pages : List Nat)
  | tornOrUncommitted
  deriving Repr, DecidableEq

def recoverBlocks : List WalBlock → List (Nat × List Nat)
  | [] => []
  | WalBlock.committed lsn pages :: rest => (lsn, pages) :: recoverBlocks rest
  | WalBlock.tornOrUncommitted :: _ => []

/-- Predicate: every block in `bs` is a committed transaction. -/
def allCommitted : List WalBlock → Prop
  | [] => True
  | WalBlock.committed _ _ :: rest => allCommitted rest
  | WalBlock.tornOrUncommitted :: _ => False

/-- Theorem 1 (Torn-Tail Invariance):
    Appending any torn write or uncommitted tail after committed WAL blocks
    does not alter the recovered committed transactions. -/
theorem wal_recover_torn_tail_invariance
    (committed : List WalBlock) (tail : List WalBlock)
    (h : allCommitted committed) :
    recoverBlocks (committed ++ WalBlock.tornOrUncommitted :: tail) =
    recoverBlocks committed := by
  induction committed with
  | nil =>
    simp [recoverBlocks]
  | cons b bs ih =>
    cases b with
    | committed lsn pages =>
      simp only [List.cons_append, recoverBlocks]
      rw [ih h]
    | tornOrUncommitted =>
      exact False.elim h

/-! ## 2. Checkpoint Salt-Epoch Protocol Safety -/

structure RecoveryState where
  dbMetaValid     : Bool
  dbCheckpointEp  : Nat
  walValid        : Bool
  walSalt         : Nat
  deriving Repr, DecidableEq

inductive RecoverySource where
  | useDBAndResetWAL
  | useWALOverlay
  | corruptUnrecoverable
  deriving Repr, DecidableEq

/-- Exact decision rule implemented in `cbtree.c:pager_init_or_recover`. -/
def chooseRecoverySource (s : RecoveryState) : RecoverySource :=
  if s.walValid then
    if s.dbMetaValid && decide (s.walSalt ≤ s.dbCheckpointEp) then
      RecoverySource.useDBAndResetWAL
    else
      RecoverySource.useWALOverlay
  else
    if s.dbMetaValid then
      RecoverySource.useDBAndResetWAL
    else
      RecoverySource.corruptUnrecoverable

/-- Theorem 2a (Crash right after DB Meta fsync, before WAL reset):
    When DB Meta is valid and `walSalt ≤ dbCheckpointEp`, recovery NEVER replays
    the stale WAL; it uses the newer checkpointed DB and resets WAL. -/
theorem checkpoint_crash_before_wal_reset_safe
    (s : RecoveryState)
    (hDb : s.dbMetaValid = true)
    (hWal : s.walValid = true)
    (hStale : s.walSalt ≤ s.dbCheckpointEp) :
    chooseRecoverySource s = RecoverySource.useDBAndResetWAL := by
  simp [chooseRecoverySource, hDb, hWal, hStale]

/-- Theorem 2b (Crash mid-checkpoint tearing DB Page 0 before WAL reset):
    When DB Meta is torn (`dbMetaValid = false`) while WAL is intact (`walValid = true`),
    recovery ALWAYS recovers from the WAL overlay. -/
theorem mid_checkpoint_torn_meta_recoverable
    (s : RecoveryState)
    (hDbTorn : s.dbMetaValid = false)
    (hWal : s.walValid = true) :
    chooseRecoverySource s = RecoverySource.useWALOverlay := by
  simp [chooseRecoverySource, hDbTorn, hWal]

/-- Theorem 2c (Active WAL ahead of DB checkpoint epoch):
    When `walSalt = dbCheckpointEp + 1`, recovery ALWAYS applies the WAL overlay. -/
theorem active_wal_always_recovered
    (s : RecoveryState)
    (hWal : s.walValid = true)
    (hAhead : s.walSalt = s.dbCheckpointEp + 1) :
    chooseRecoverySource s = RecoverySource.useWALOverlay := by
  have hNotLe : ¬ (s.walSalt ≤ s.dbCheckpointEp) := by omega
  simp [chooseRecoverySource, hWal, hNotLe]

/-! ## 3. Variable-Size B+Tree Leaf Split Feasibility -/

def listSum : List Nat → Nat
  | [] => 0
  | x :: xs => x + listSum xs

theorem listSum_append (xs ys : List Nat) :
    listSum (xs ++ ys) = listSum xs + listSum ys := by
  induction xs with
  | nil => simp [listSum]
  | cons x xs ih =>
    simp [listSum, ih]
    omega

/-- Helper: given a prefix sum `acc ≤ P` and remaining non-empty list whose total
    with `acc` exceeds `P` (but `≤ P + P / 2`), and every element `≤ P / 2`,
    we can always split into non-empty left and right halves each `≤ P`. -/
theorem find_split_aux (P : Nat) :
    ∀ (ys : List Nat) (acc : Nat),
      acc ≤ P →
      acc + listSum ys > P →
      acc + listSum ys ≤ P + P / 2 →
      (∀ x ∈ ys, x ≤ P / 2) →
      ∃ l r : List Nat,
        l ++ r = ys ∧
        (acc > 0 ∨ l ≠ []) ∧
        r ≠ [] ∧
        acc + listSum l ≤ P ∧
        listSum r ≤ P := by
  intro ys
  induction ys with
  | nil =>
    intro acc hAcc hGt _ _
    simp [listSum] at hGt
    omega
  | cons y rest ih =>
    intro acc hAcc hGt hBound hSmall
    have hy : y ≤ P / 2 := hSmall y (by simp)
    have hRestSmall : ∀ x ∈ rest, x ≤ P / 2 := fun x hx => hSmall x (by simp [hx])
    by_cases hFit : acc + y ≤ P
    · -- `y` still fits in the left half; recurse on `rest` with `acc + y`.
      have hGt' : (acc + y) + listSum rest > P := by
        simp [listSum] at hGt; omega
      have hBound' : (acc + y) + listSum rest ≤ P + P / 2 := by
        simp [listSum] at hBound; omega
      have ⟨l, r, hApp, _, hRne, hLle, hRle⟩ := ih (acc + y) hFit hGt' hBound' hRestSmall
      refine ⟨y :: l, r, ?_, Or.inr (by simp), hRne, ?_, hRle⟩
      · simp [hApp]
      · simp [listSum]; omega
    · -- Adding `y` would overflow `P`: cut right before `y`!
      -- Since `y ≤ P / 2` and `acc + y > P`, we have `acc > P - P / 2 ≥ P / 2`,
      -- so `listSum (y :: rest) = (acc + listSum (y :: rest)) - acc < (P + P/2) - P/2 = P`!
      have hAccPos : acc > 0 := by omega
      have hRightLe : listSum (y :: rest) ≤ P := by
        simp [listSum] at hBound ⊢
        omega
      exact ⟨[], y :: rest, rfl, Or.inl hAccPos, by simp, by simp [listSum]; exact hAcc, hRightLe⟩

/-- Theorem 3 (Leaf Split Feasibility):
    In `cbtree`, every leaf record satisfies `size ≤ P / 2` (enforced by `bt_max_leaf_record_size`).
    Whenever inserting/updating one record causes an otherwise valid leaf (total `≤ P`) to overflow
    (`P < total ≤ P + P / 2`), there ALWAYS exists a split into two non-empty halves `l ++ r = xs`
    with `listSum l ≤ P` and `listSum r ≤ P`. Hence `choose_leaf_split_index` can never fail. -/
theorem leaf_split_always_exists
    (P : Nat) (xs : List Nat)
    (hOverflow : listSum xs > P)
    (hUpper : listSum xs ≤ P + P / 2)
    (hEach : ∀ x ∈ xs, x ≤ P / 2) :
    ∃ l r : List Nat,
      l ++ r = xs ∧ l ≠ [] ∧ r ≠ [] ∧ listSum l ≤ P ∧ listSum r ≤ P := by
  have ⟨l, r, hApp, hLne, hRne, hLle, hRle⟩ :=
    find_split_aux P xs 0 (Nat.zero_le P) (by omega) (by omega) hEach
  rcases hLne with hZero | hNe
  · omega
  · exact ⟨l, r, hApp, hNe, hRne, by simpa using hLle, hRle⟩

/-! ## 4. Per-Node Prefix Stripping Order Preservation -/

/-- Lexicographical strict order on byte lists (matches `bt_bytes_cmp`). -/
def lexLt : List UInt8 → List UInt8 → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs =>
    if a < b then true
    else if a > b then false
    else lexLt as bs

/-- Theorem 4 (Per-Node Prefix Stripping Soundness):
    If two keys share a common prefix `p`, comparing the full keys `p ++ a` and `p ++ b`
    is strictly identical to comparing their suffixes `a` and `b`. -/
theorem prefix_stripping_preserves_order (p a b : List UInt8) :
    lexLt (p ++ a) (p ++ b) = lexLt a b := by
  induction p with
  | nil => rfl
  | cons x xs ih =>
    have hLt : ¬ (x < x) := Nat.lt_irrefl x.toNat
    simp [lexLt, hLt, ih]

/-! ## 5. 3-Epoch Memory Reclamation (EBR) Zero-UAF Safety -/

/-- Models an EBR reclamation step from `cbtree.c:bt_ebr_try_reclaim`:
    - `g` is the current `global_epoch` (≥ 1).
    - Every active reader holds an epoch `r ≥ g` (checked before advancing).
    - An object retired in epoch `e_ret` can only be observed by readers whose
      entry epoch `r ≤ e_ret`.
    - When `global_epoch` advances to `g + 1`, we reclaim objects retired in
      `e_ret ≤ g - 1` (two epochs behind `g + 1`). -/
theorem ebr_reclaim_no_use_after_free
    (g r e_ret : Nat)
    (hReaderActive : r ≥ g)
    (hReclaimBucket : e_ret + 1 ≤ g) :
    ¬ (r ≤ e_ret) := by
  omega

/-! ## 6. Pointer Swizzling Live-Target Invariant -/

/-- Abstract cache state: `live` is the set of cached node IDs, and `swizzled`
    maps `(parentId, slotIdx)` to an optional target node ID. -/
structure SwizzleState where
  live     : Nat → Bool
  swizzled : Nat → Nat → Option Nat

def swizzleSafe (st : SwizzleState) : Prop :=
  ∀ p idx target, st.live p = true → st.swizzled p idx = some target → st.live target = true

/-- Retiring node `victim` unswizzles every parent slot pointing to `victim`
    and marks `victim` as no longer live. -/
def retireNode (st : SwizzleState) (victim : Nat) : SwizzleState :=
  { live := fun id => if id = victim then false else st.live id
    swizzled := fun p idx =>
      match st.swizzled p idx with
      | some t => if t = victim then none else some t
      | none => none }

/-- Theorem 6 (Pointer Swizzling Safety):
    If `swizzleSafe` holds before retiring any node `victim`, then after
    `retireNode st victim` (corresponding to `node_unswizzle_on_retire`),
    no live parent can ever hold a dangling pointer to `victim` or any non-live node. -/
theorem swizzle_retire_preserves_safety
    (st : SwizzleState) (victim : Nat)
    (hSafe : swizzleSafe st) :
    swizzleSafe (retireNode st victim) := by
  intro p idx target hLiveP hSwiz
  simp only [retireNode] at hLiveP hSwiz
  have hpNe : p ≠ victim := by
    intro hEq; subst hEq; simp at hLiveP
  have hOldLiveP : st.live p = true := by simpa [hpNe] using hLiveP
  cases hOld : st.swizzled p idx with
  | none =>
    simp [hOld] at hSwiz
  | some t =>
    simp [hOld] at hSwiz
    rcases hSwiz with ⟨htNe, rfl⟩
    have hOldLiveT : st.live t = true := hSafe p idx t hOldLiveP hOld
    simp [retireNode, htNe, hOldLiveT]

end Cbtree
