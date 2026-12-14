/-
  CbtreeProofs.lean — Machine-checked formal proofs for core invariants of cbtree.
  Zero external dependencies (pure Lean 4 core), zero `sorry`.

  Verified properties:
    1. WAL Crash Recovery: Torn-tail invariance & transaction atomicity.
    2. Checkpoint Salt-Epoch Protocol: No stale WAL replay after checkpoint.
    3. Variable-Size B+Tree Leaf Split Feasibility: Split point always exists.
    4. Per-Node Prefix Stripping & Lexicographical Order Preservation.
    5. 3-Epoch Memory Reclamation (EBR): Zero Use-After-Free safety.
    6. Pointer Swizzling: Unswizzle-on-retire & live-child install invariants.
    7. Dual-WAL Background Checkpoint Rotation Recovery & Salt-Gap Detection.
    8. Seqlock (`cache_seq`) + `src_seq` Optimistic Read-Through & mmap Consistency.
    9. Bit-Exact IEEE 802.3 CRC32 GF(2) Split-Append & Compact Zero-Tail Algebra.
   10. Asymmetric EBR (`membarrier`) Safety (Zero Use-After-Free without Reader Fence).
   11. Diverging-Prefix Stable Bucket/Radix Sort Duplicate-Key Order Preservation.
   12. Database Identity (`db_id`) & Strict Salt Validation (Issue #31).
   13. 4-Phase Logical-Only Doublewrite Crash Recovery (Issue #24).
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

/-- Installing a swizzle link `parent[idx] := child` guarded by BOTH `live parent`
    and `live child` (matches `cbtree.c` Phase C fix in `get_batch_chunk`). -/
def installSwizzle (st : SwizzleState) (parent idx child : Nat) : SwizzleState :=
  if st.live parent && st.live child then
    { st with
      swizzled := fun p i =>
        if p = parent ∧ i = idx then some child else st.swizzled p i }
  else
    st

/-- Theorem 6b (Pointer Swizzling Install Safety):
    Guarding swizzle installation on both `st.live parent` and `st.live child`
    preserves `swizzleSafe`. -/
theorem swizzle_install_preserves_safety
    (st : SwizzleState) (parent idx child : Nat)
    (hSafe : swizzleSafe st) :
    swizzleSafe (installSwizzle st parent idx child) := by
  unfold installSwizzle
  split
  · rename_i hBoth
    simp only [Bool.and_eq_true] at hBoth
    rcases hBoth with ⟨_, hLiveC⟩
    intro p i target hLiveP hSwiz
    simp only at hLiveP hSwiz
    by_cases hHit : p = parent ∧ i = idx
    · simp [hHit] at hSwiz
      subst hSwiz
      exact hLiveC
    · simp [hHit] at hSwiz
      exact hSafe p i target hLiveP hSwiz
  · exact hSafe

/-- Theorem 6c (Necessity of Child Liveness Check):
    Installing a swizzle into a live parent WITHOUT checking `st.live child`
    (e.g., when a node evicted earlier in the same `get_batch` wave has `evict_seq = 0`)
    breaks `swizzleSafe`. -/
theorem swizzle_install_unchecked_breaks_safety :
    ∃ (st : SwizzleState) (parent idx child : Nat),
      swizzleSafe st ∧
      st.live parent = true ∧
      st.live child = false ∧
      ¬ swizzleSafe { st with
        swizzled := fun p i => if p = parent ∧ i = idx then some child else st.swizzled p i } := by
  let st : SwizzleState := { live := fun id => id == 1, swizzled := fun _ _ => none }
  refine ⟨st, 1, 0, 2, ?_, rfl, rfl, ?_⟩
  · intro p idx target _ hSwiz
    simp [st] at hSwiz
  · intro hBad
    have hLive2 := hBad 1 0 2 rfl (by simp)
    simp [st] at hLive2

/-! ## 7. Dual-WAL Background Checkpoint Rotation Recovery -/

inductive DualWalPlan where
  | noneActive
  | singleActive (salt : Nat)
  | replayFrozenThenActive (frozenSalt activeSalt : Nat)
  | corruptSaltGap
  deriving Repr, DecidableEq

/-- Exact dual-WAL salt classifier from `cbtree.c:pager_init_or_recover`
    given DB checkpoint epoch `E` and optional valid header salts `(sA, sB)` of
    `<db>.wal` and `<db>.wal-old` (independent of filename). -/
def classifyDualWal (E : Nat) (sA sB : Option Nat) : DualWalPlan :=
  let hasE1 := (sA == some (E + 1)) || (sB == some (E + 1))
  let hasE2 := (sA == some (E + 2)) || (sB == some (E + 2))
  if hasE1 && hasE2 then
    DualWalPlan.replayFrozenThenActive (E + 1) (E + 2)
  else if hasE1 then
    DualWalPlan.singleActive (E + 1)
  else if hasE2 then
    DualWalPlan.corruptSaltGap
  else
    DualWalPlan.noneActive

/-- Theorem 7a (Crash Mid-Background-Checkpoint Before DB Meta Update):
    When rotation created salt `E + 2` alongside frozen salt `E + 1` (in either filename
    order due to `renameat2(RENAME_EXCHANGE)`), recovery ALWAYS replays `E + 1` before `E + 2`. -/
theorem dual_wal_crash_before_meta_orders_replay (E : Nat) :
    classifyDualWal E (some (E + 1)) (some (E + 2)) =
      DualWalPlan.replayFrozenThenActive (E + 1) (E + 2) ∧
    classifyDualWal E (some (E + 2)) (some (E + 1)) =
      DualWalPlan.replayFrozenThenActive (E + 1) (E + 2) := by
  constructor <;> simp [classifyDualWal]

/-- Theorem 7b (Crash After DB Meta Update to `E + 1`, Before Truncating Frozen WAL):
    Once DB Meta records `E' = E + 1`, the old frozen file (`E + 1 ≤ E'`) is ignored
    and the rotated active WAL (`E + 2 = E' + 1`) becomes the sole active WAL. -/
theorem dual_wal_crash_after_meta_selects_new_active (E : Nat) :
    classifyDualWal (E + 1) (some (E + 1)) (some (E + 2)) =
      DualWalPlan.singleActive (E + 2) ∧
    classifyDualWal (E + 1) (some (E + 2)) (some (E + 1)) =
      DualWalPlan.singleActive (E + 2) := by
  constructor <;> simp [classifyDualWal]

/-- Theorem 7c (Necessity of Syncing Frozen WAL in `cbtree_sync()`):
    If `E + 2` reaches disk while `E + 1` is lost (e.g., an unsynced `--no-sync`
    frozen WAL), recovery deterministically rejects the gap (`corruptSaltGap`). -/
theorem dual_wal_missing_frozen_is_corrupt_gap (E : Nat) :
    classifyDualWal E (some (E + 2)) none = DualWalPlan.corruptSaltGap := by
  simp [classifyDualWal]

/-! ## 8. Seqlock (`cache_seq`) + `src_seq` Optimistic Read-Through Consistency -/

/-- A trace event on a page's backing storage (`db_map` / WAL file) and `src_seq`.
    Every in-place overwrite MUST increment `src_seq` before mutating the image. -/
inductive BackingStep (Img : Type) where
  | noop
  | overwrite (newImg : Img)
  deriving Repr, DecidableEq

structure BackingState (Img : Type) where
  srcSeq : Nat
  img    : Img
  deriving Repr, DecidableEq

def applyBackingStep {Img : Type} (st : BackingState Img) : BackingStep Img → BackingState Img
  | .noop => st
  | .overwrite newImg => { srcSeq := st.srcSeq + 1, img := newImg }

def applyBackingTrace {Img : Type} (st : BackingState Img) : List (BackingStep Img) → BackingState Img
  | [] => st
  | step :: rest => applyBackingTrace (applyBackingStep st step) rest

theorem applyBackingTrace_seq_mono {Img : Type} (st : BackingState Img) (tr : List (BackingStep Img)) :
    st.srcSeq ≤ (applyBackingTrace st tr).srcSeq := by
  induction tr generalizing st with
  | nil => exact Nat.le_refl _
  | cons s rest ih =>
    cases s with
    | noop => exact ih st
    | overwrite newImg =>
      have h1 := ih { srcSeq := st.srcSeq + 1, img := newImg }
      simp [applyBackingTrace, applyBackingStep] at h1 ⊢
      omega

/-- Theorem 8 (Optimistic `src_seq` Snapshot Soundness):
    If a reader snapshots `seq0 = st.srcSeq` before reading `db_map`/WAL bytes and
    verifies `(applyBackingTrace st tr).srcSeq = seq0` after reading (as in
    `point_raw_done()`, `bt_pager_read_overflow_run()`, and `bt_pager_read_overflow_page()`),
    then zero in-place overwrites occurred during `tr` and the backing image is unchanged. -/
theorem src_seq_unchanged_implies_img_unchanged
    {Img : Type} (st : BackingState Img) (tr : List (BackingStep Img))
    (hSame : (applyBackingTrace st tr).srcSeq = st.srcSeq) :
    (applyBackingTrace st tr).img = st.img := by
  induction tr generalizing st with
  | nil => rfl
  | cons s rest ih =>
    cases s with
    | noop =>
      exact ih st hSame
    | overwrite newImg =>
      have hMono := applyBackingTrace_seq_mono { srcSeq := st.srcSeq + 1, img := newImg } rest
      simp [applyBackingTrace, applyBackingStep] at hSame hMono
      omega

/-! ## 9. Bit-Exact IEEE 802.3 CRC32 GF(2) Split-Append & Zero-Tail Algebra -/

/-- One reflected bit step of IEEE 802.3 CRC32 (`0xEDB88320`, matches `cbtree.c`). -/
def crcBit (c : BitVec 32) : BitVec 32 :=
  if c.getLsbD 0 then (c >>> 1) ^^^ 0xEDB88320#32 else c >>> 1

/-- Linearity of `crcBit` over GF(2) (`BitVec 32` XOR). -/
theorem crcBit_xor (a b : BitVec 32) :
    crcBit (a ^^^ b) = crcBit a ^^^ crcBit b := by
  unfold crcBit
  rw [BitVec.getLsbD_xor]
  cases ha : a.getLsbD 0 <;> cases hb : b.getLsbD 0 <;> simp
  · exact BitVec.ushiftRight_xor_distrib a b 1
  · rw [BitVec.ushiftRight_xor_distrib, BitVec.xor_assoc]
  · rw [BitVec.ushiftRight_xor_distrib, BitVec.xor_assoc, BitVec.xor_comm (b >>> 1) (0xEDB88320#32),
        ← BitVec.xor_assoc]
  · rw [BitVec.ushiftRight_xor_distrib,
        BitVec.xor_assoc (a >>> 1) (0xEDB88320#32),
        BitVec.xor_comm (0xEDB88320#32) (b >>> 1 ^^^ 0xEDB88320#32),
        BitVec.xor_assoc (b >>> 1) (0xEDB88320#32) (0xEDB88320#32),
        BitVec.xor_self, BitVec.xor_zero]

def crcBits : Nat → BitVec 32 → BitVec 32
  | 0, c => c
  | k + 1, c => crcBits k (crcBit c)

theorem crcBits_xor (k : Nat) (a b : BitVec 32) :
    crcBits k (a ^^^ b) = crcBits k a ^^^ crcBits k b := by
  induction k generalizing a b with
  | zero => rfl
  | succ k ih =>
    simp only [crcBits, crcBit_xor]
    exact ih (crcBit a) (crcBit b)

/-- Exact single-byte IEEE 802.3 CRC32 transition (`bt_crc32_update` for 1 byte). -/
def crcByte (c : BitVec 32) (b : UInt8) : BitVec 32 :=
  crcBits 8 (c ^^^ BitVec.ofNat 32 b.toNat)

/-- Zero-byte transition (`crc32_append_zeros` for 1 byte). -/
def crcZeroByte (c : BitVec 32) : BitVec 32 :=
  crcBits 8 c

theorem crcByte_eq_xor (c : BitVec 32) (b : UInt8) :
    crcByte c b = crcZeroByte c ^^^ crcByte 0#32 b := by
  unfold crcByte crcZeroByte
  rw [BitVec.zero_xor, ← crcBits_xor]

/-- Exact multi-byte IEEE 802.3 CRC32 update (`bt_crc32_update`). -/
def crcUpdate : BitVec 32 → List UInt8 → BitVec 32
  | c, [] => c
  | c, b :: bs => crcUpdate (crcByte c b) bs

/-- Exact GF(2) zero-extension (`crc32_append_zeros`). -/
def crcAppendZeros : BitVec 32 → Nat → BitVec 32
  | c, 0 => c
  | c, n + 1 => crcAppendZeros (crcZeroByte c) n

theorem crcAppendZeros_xor (n : Nat) (a b : BitVec 32) :
    crcAppendZeros (a ^^^ b) n = crcAppendZeros a n ^^^ crcAppendZeros b n := by
  induction n generalizing a b with
  | zero => rfl
  | succ n ih =>
    simp only [crcAppendZeros, crcZeroByte, crcBits_xor]
    exact ih (crcBits 8 a) (crcBits 8 b)

/-- Theorem 9a (Chunked Zero-Extension Additivity):
    Splitting `crc32_append_zeros` into chunks (such as `1 << 19` blocks for >1 MiB
    `WALL` batches in `bt_wal_append_logical_prepacked`) is bit-for-bit identical. -/
theorem crcAppendZeros_add (c : BitVec 32) (m n : Nat) :
    crcAppendZeros (crcAppendZeros c m) n = crcAppendZeros c (m + n) := by
  induction m generalizing c with
  | zero => simp [crcAppendZeros]
  | succ m ih =>
    simp only [crcAppendZeros]
    rw [Nat.succ_add]
    exact ih (crcZeroByte c)

/-- Theorem 9b (Compact Zero-Tail Equivalence for `page_checksum_compact` / `page_verify_ex`):
    Updating CRC with `k` zero bytes is bit-for-bit identical to `crcAppendZeros`. -/
theorem crcUpdate_replicate_zero (c : BitVec 32) (k : Nat) :
    crcUpdate c (List.replicate k (0 : UInt8)) = crcAppendZeros c k := by
  induction k generalizing c with
  | zero => rfl
  | succ k ih =>
    simp only [List.replicate_succ, crcUpdate, crcAppendZeros, crcByte, crcZeroByte]
    have h0 : BitVec.ofNat 32 (0 : UInt8).toNat = 0#32 := rfl
    rw [h0, BitVec.xor_zero]
    exact ih (crcBits 8 c)

/-- Theorem 9c (Prepacked `WALL` Split-CRC32 Exactness):
    Computing the payload CRC `crcUpdate 0#32 pay` outside `write_mu` and combining
    with the 28-byte header state `hc = crcUpdate init hdr` inside `write_mu` via
    `crcAppendZeros hc pay.length ^^^ crcUpdate 0#32 pay` is bit-for-bit identical
    to hashing `hdr ++ pay` sequentially. -/
theorem crcUpdate_split_exact (c : BitVec 32) (pay : List UInt8) :
    crcUpdate c pay = crcAppendZeros c pay.length ^^^ crcUpdate 0#32 pay := by
  induction pay generalizing c with
  | nil =>
    simp [crcUpdate, crcAppendZeros, BitVec.xor_zero]
  | cons b bs ih =>
    simp only [crcUpdate, List.length_cons]
    rw [ih (crcByte c b), ih (crcByte 0#32 b)]
    rw [crcByte_eq_xor c b, crcAppendZeros_xor, BitVec.xor_assoc]
    rfl

/-! ## 10. Asymmetric EBR (`membarrier`) Safety -/

/-- Models the global synchronization point induced by Linux
    `membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)` in `bt_ebr_try_reclaim()`:
    - Writer clears all entry pointers to object `N` at timestamp `tUnlink`,
      retires `N` into epoch `e_ret`, and later executes `membarrier` at `tMb > tUnlink`
      before scanning reader epoch slots and advancing `g → g + 1` to drain `e_ret + 1 ≤ g`.
    - Reader stores its entry epoch `r` at `tStore` and (separated by `atomic_signal_fence`)
      loads an entry pointer at `tLoad > tStore`. -/
structure AsymEbrExec where
  g       : Nat
  e_ret   : Nat
  r       : Nat
  tUnlink : Nat
  tMb     : Nat
  tStore  : Nat
  tLoad   : Nat
  /-- Reclaiming bucket two epochs behind `g + 1`. -/
  hBucket : e_ret + 1 ≤ g
  /-- Writer unlinks `N` strictly before issuing `membarrier`. -/
  hUnlinkBeforeMb : tUnlink < tMb
  /-- Reader's compiler barrier keeps epoch store strictly before pointer load. -/
  hStoreBeforeLoad : tStore < tLoad
  /-- `membarrier` guarantee: if `tStore < tMb`, reclaimer's post-`membarrier` scan
      observes the reader's epoch `r`, so advancing `g → g + 1` required `r ≥ g`. -/
  hMbVisibility : tStore < tMb → r ≥ g

/-- Theorem 10 (Asymmetric EBR Zero Use-After-Free):
    In every valid `AsymEbrExec`, either the reader loaded the pointer AFTER `N` was
    already unlinked (`tUnlink < tLoad`, so it could never obtain `N`), OR the reader
    entered at an epoch strictly newer than `e_ret` (`¬ (r ≤ e_ret)`). -/
theorem asymmetric_ebr_no_uaf (ex : AsymEbrExec) :
    ex.tUnlink < ex.tLoad ∨ ¬ (ex.r ≤ ex.e_ret) := by
  by_cases hBefore : ex.tStore < ex.tMb
  · right
    have hGe : ex.r ≥ ex.g := ex.hMbVisibility hBefore
    have hBk := ex.hBucket
    omega
  · left
    have hU := ex.hUnlinkBeforeMb
    have hSL := ex.hStoreBeforeLoad
    omega

/-! ## 11. Diverging-Prefix Stable Bucket/Radix Sort Duplicate Preservation -/

/-- Stable single-pass bucket sort partitioning `xs` by any deterministic key projection
    `proj : α → Nat` over buckets `0 .. B - 1` (models each pass of `cbtree_put_batch`
    radix sort on `bt_key_prefix_at(key, base_plen)`). -/
def bucketPass {α : Type} (proj : α → Nat) : Nat → List α → List α
  | 0, _ => []
  | b + 1, xs => bucketPass proj b xs ++ xs.filter (fun x => proj x == b)

/-- Theorem 11 (Duplicate-Key Order Preservation Under Arbitrary Key Projection):
    Filtering the sorted output of `bucketPass` to all entries with a fixed key `k`
    (provided `proj k < B` and equal keys project identically) yields the EXACT
    original list of entries with key `k` in their original arrival order.
    Hence last-write-wins semantics for duplicate keys inside `cbtree_put_batch`
    holds for ANY `base_plen`, even when keys in the batch have heterogeneous prefixes. -/
theorem filter_bucketPass_eq
    {α : Type} [DecidableEq α]
    (proj : α → Nat) (target : α) (B : Nat) (xs : List α)
    (hBound : proj target < B) :
    (bucketPass proj B xs).filter (fun x => x == target) =
    xs.filter (fun x => x == target) := by
  induction B with
  | zero => omega
  | succ b ih =>
    simp only [bucketPass, List.filter_append, List.filter_filter]
    by_cases hEq : proj target = b
    · -- All entries `x == target` land exclusively in bucket `b`; earlier buckets `0..b-1` have none.
      have hEarlier :
          ∀ m ≤ b, (bucketPass proj m xs).filter (fun x => x == target) = [] := by
        intro m hm
        induction m with
        | zero => simp [bucketPass]
        | succ m' ihm =>
          simp only [bucketPass, List.filter_append, List.filter_filter]
          rw [ihm (by omega), List.nil_append]
          rw [List.filter_eq_nil_iff]
          intro x _
          simp only [Bool.and_eq_true, beq_iff_eq, not_and]
          intro hX hProj
          subst hX
          omega
      rw [hEarlier b (Nat.le_refl b), List.nil_append]
      apply List.filter_congr
      intro x _
      by_cases hx : x = target
      · subst hx; simp [hEq]
      · simp [hx]
    · -- Bucket `b` contains zero entries with `x == target`; induction hypothesis handles `0..b-1`.
      have hLt : proj target < b := by omega
      rw [ih hLt]
      have hEmpty :
          (xs.filter (fun x => (x == target) && (proj x == b))) = [] := by
        rw [List.filter_eq_nil_iff]
        intro x _
        simp only [Bool.and_eq_true, beq_iff_eq, not_and]
        intro hX hProj
        subst hX
        exact hEq hProj
      rw [hEmpty, List.append_nil]

/-! ## 12. Database Identity (`db_id`) & Strict Salt Validation (Issue #31) -/

/-- Exact identity matcher from `cbtree.c:bt_db_id_matches` (0 = legacy wildcard). -/
def dbIdMatches (dbId walDbId : Nat) : Bool :=
  (dbId == 0) || (walDbId == 0) || (dbId == walDbId)

inductive BoundWalAction where
  | ignoreAndReset
  | overlayWAL
  | corruptSaltGap
  deriving Repr, DecidableEq

/-- Models `cbtree.c:pager_init_or_recover` with `db_id` binding and strict salt validation
    for a valid DB meta `(dbId, E)` and a WAL file `(walDbId, walSalt, walNonEmpty, hasFrozenE1)`. -/
def decideBoundWal (dbId E walDbId walSalt : Nat) (walNonEmpty hasFrozenE1 : Bool) : BoundWalAction :=
  if !dbIdMatches dbId walDbId then
    BoundWalAction.ignoreAndReset
  else if !hasFrozenE1 && decide (walSalt ≥ E + 2) then
    if walNonEmpty then BoundWalAction.corruptSaltGap else BoundWalAction.ignoreAndReset
  else if decide (walSalt ≤ E) then
    BoundWalAction.ignoreAndReset
  else if walNonEmpty then
    BoundWalAction.overlayWAL
  else
    BoundWalAction.ignoreAndReset

/-- Theorem 12a (Foreign WAL Never Overlaid — Issue #31):
    Whenever a restored DB and leftover WAL carry distinct non-zero `db_id`s, recovery
    ALWAYS ignores/resets the foreign WAL and NEVER overlays it onto the DB, regardless
    of `walSalt` or whether the WAL is non-empty. -/
theorem wal_foreign_db_id_never_overlaid
    (dbId E walDbId walSalt : Nat) (walNonEmpty hasFrozenE1 : Bool)
    (hDbPos : dbId ≠ 0) (hWalPos : walDbId ≠ 0) (hNe : dbId ≠ walDbId) :
    decideBoundWal dbId E walDbId walSalt walNonEmpty hasFrozenE1 = BoundWalAction.ignoreAndReset := by
  have hMis : dbIdMatches dbId walDbId = false := by
    simp [dbIdMatches, hDbPos, hWalPos, hNe]
  simp [decideBoundWal, hMis]

/-- Theorem 12b (Same-`db_id` Salt Gap Rejected — Issue #31):
    Even when a raw OS file copy preserves `db_id`, any non-empty WAL at `walSalt ≥ E + 2`
    without a matching frozen `E + 1` WAL is deterministically rejected with `corruptSaltGap`
    (never silently overlaid onto epoch `E`). -/
theorem wal_same_db_id_salt_gap_rejected
    (dbId E walSalt : Nat)
    (hGap : walSalt ≥ E + 2) :
    decideBoundWal dbId E dbId walSalt true false = BoundWalAction.corruptSaltGap := by
  have hMatch : dbIdMatches dbId dbId = true := by simp [dbIdMatches]
  simp [decideBoundWal, hMatch, hGap]

/-! ## 13. 4-Phase Logical-Only Doublewrite Crash Recovery (Issue #24) -/

/-- Abstract page store for a mixed `WALF` (`W`) + `WALL` (`L`) checkpoint:
    - `base p`   : page `p` in `<db>` before checkpoint (epoch `E`).
    - `walfImg p`: post-`WALF` image of page `p` in the WAL (defined for `p ∈ W`).
    - `logImg p` : post-`WALL` image of page `p` in memory & logical-only `<db>.dw` (defined for `p ∈ L`).
    - `isW`, `isL`: disjoint membership predicates (`W ∩ L = ∅`, neither contains page `0`).
    - Page `0` is the Meta Page (`mOld` at epoch `E`, `mNew` at epoch `E + 1`). -/
structure MixedCkptModel (Img : Type) where
  base    : Nat → Img
  walfImg : Nat → Img
  logImg  : Nat → Img
  isW     : Nat → Bool
  isL     : Nat → Bool
  mOld    : Img
  mNew    : Img
  hDisj   : ∀ p, ¬ (isW p = true ∧ isL p = true)
  hWNot0  : isW 0 = false
  hLNot0  : isL 0 = false

/-- Target consistent post-checkpoint image of every page `p`. -/
def targetImage {Img : Type} (m : MixedCkptModel Img) (p : Nat) : Img :=
  if p = 0 then m.mNew
  else if m.isL p then m.logImg p
  else if m.isW p then m.walfImg p
  else m.base p

/-- Phase-1 crash disk state: arbitrary subset of `W` pages in `<db>` may be torn or updated;
    `L` pages and Page `0` (`mOld`) are untouched, and `<db>.dw` does not exist yet. -/
def phase1CrashDisk {Img : Type} (m : MixedCkptModel Img) (tornW : Nat → Img) (p : Nat) : Img :=
  if p = 0 then m.mOld
  else if m.isW p then tornW p
  else m.base p

/-- WAL recovery from a Phase-1 crash (no `.dw`, Meta Page is `mOld`):
    overlays `WALF` (`W`) over disk, then replays `WALL` (`L`), yielding final tree + `mNew`. -/
def recoverFromWal {Img : Type} (m : MixedCkptModel Img) (disk : Nat → Img) (p : Nat) : Img :=
  if p = 0 then m.mNew
  else if m.isL p then m.logImg p
  else if m.isW p then m.walfImg p
  else disk p

/-- Theorem 13a (Phase-1 Crash Exact Recovery — Issue #24):
    Crashing anywhere during Phase 1 (flushing `W` before writing `<db>.dw`) with arbitrary
    torn `W` pages recovers the exact `targetImage` for every page `p`. -/
theorem logical_dw_phase1_crash_recovers_exact
    {Img : Type} (m : MixedCkptModel Img) (tornW : Nat → Img) (p : Nat) :
    recoverFromWal m (phase1CrashDisk m tornW) p = targetImage m p := by
  unfold recoverFromWal phase1CrashDisk targetImage
  by_cases h0 : p = 0
  · simp [h0]
  · cases hL : m.isL p
    · cases hW : m.isW p <;> simp [h0]
    · simp [h0]

/-- Phase-3/4 crash disk state: Phase 1 already flushed 100% of `W` durably to `<db>`, and
    Phase 2 persisted logical-only `<db>.dw` (`L` + `mNew`); arbitrary pages in `L ∪ {0}`
    may now be torn on disk. -/
def phase34CrashDisk {Img : Type} (m : MixedCkptModel Img) (tornL0 : Nat → Img) (p : Nat) : Img :=
  if p = 0 then tornL0 0
  else if m.isL p then tornL0 p
  else if m.isW p then m.walfImg p
  else m.base p

/-- Logical-only Doublewrite recovery (`pager_recover_doublewrite`): replays ONLY `L ∪ {0}`
    from `<db>.dw` onto disk (touching zero `W` pages). -/
def replayLogicalDw {Img : Type} (m : MixedCkptModel Img) (disk : Nat → Img) (p : Nat) : Img :=
  if p = 0 then m.mNew
  else if m.isL p then m.logImg p
  else disk p

/-- Theorem 13b (Phase-3/4 Logical-Only DW Crash Exact Recovery — Issue #24):
    After Phase 1 makes `W` durable and Phase 2 makes logical-only `<db>.dw` (`L ∪ {0}`)
    durable, crashing during Phase 3 or Phase 4 with arbitrary torn pages in `L ∪ {0}`
    and replaying ONLY `L ∪ {0}` from `<db>.dw` recovers the exact `targetImage` for
    EVERY page `p` (whether `p = 0`, `p ∈ L`, `p ∈ W`, or unmodified). -/
theorem logical_dw_phase3_4_crash_recovers_exact
    {Img : Type} (m : MixedCkptModel Img) (tornL0 : Nat → Img) (p : Nat) :
    replayLogicalDw m (phase34CrashDisk m tornL0) p = targetImage m p := by
  unfold replayLogicalDw phase34CrashDisk targetImage
  by_cases h0 : p = 0
  · simp [h0]
  · cases hL : m.isL p
    · cases hW : m.isW p <;> simp [h0]
    · simp [h0]

end Cbtree
