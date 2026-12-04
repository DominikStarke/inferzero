# The feature branches and how they are moved forward

The work on a split model's sums, its caches and its drafting lives on a set of branches that are **independent of
each other** and are brought forward onto `origin/main` as a whole. This file says what the structure is and how to
move it, so the same thing does not have to be worked out again every time.

## 1. The structure

Every branch starts at `origin/main` (or at another branch it needs, see below). None of them is a stack: a branch
holds **its own commits only**, never the commits of the branches it does not need.

```
origin/main
 ├── feat/mtp-split            2   MTP drafting on a split model
 ├── feat/tp-sums              5   the sum kernel, its benchmark, the P2P switch
 ├── feat/session-cache        7   the prompt and session caches on a split model
 ├── feat/fn-mixer-split       1   Flash Next's mixer up projection split
 ├── feat/replay-split         2   ARC_REPLAY=1 on a split model and on verify() passes
 ├── feat/gemv-mt-db           1   gemv_mt: one-window read-ahead (-DGEMV_DB)
 ├── feat/gemv-mt-gu           1   gemv_mt: gate and up in one launch (-DGU2)
 ├── feat/moe-nvfp4-xmx        1   16-lane XMX MoE NVFP4 kernels, 16-row repacking
 ├── fix/tp-pipe-4gpu-p2p      1   drain put pieces before res copies (4+ GPUs, P2P)
 ├── docs/branch-structure     1   this file
 │
 ├── feat/tp-sum-stride        7   = feat/tp-sums + 2 (the parts' distance)
 ├── feat/tp-sum-batch        12   = feat/mtp-split + feat/tp-sums + 4 (the inboxes)
 ├── feat/gemv-mt-xmx          2   the 16-lane XMX Q4_K GEMV for 2..8 tokens
 ├── feat/q4k-repack           6   = feat/gemv-mt-xmx + 4 (the 16-row Q4_K layout)
 │
 ├── test/b60-optimizations   50   = a merge of every branch above
 └── feat/vision-split        51   = test/b60-optimizations + 1 (images on a split model)
```

**Why some branches carry others.** `feat/tp-sum-stride` changes the line `feat/tp-sums` introduces, and
`feat/tp-sum-batch` adds to the MTP loop `feat/mtp-split` writes in `runz.cpp`. `feat/q4k-repack` changes the kernel
`feat/gemv-mt-xmx` adds. None of them compiles without its parent, so each is built on top of it. The others are
independent.

**`test/b60-optimizations` is the integration branch.** It is a merge of the feature branches, not a rebase of
them: its history keeps the merges, so a branch that is moved forward can be merged again without rewriting it.

## 2. Moving the structure forward

Do this when `origin/main` has moved and the branches should follow. **Never rebase the branches onto each other** —
that is what turns the structure into a stack.

### 2.1 Prepare

```bash
git fetch origin
git branch backup/pre-main-$(date +%Y%m%d) test/b60-optimizations   # the state before, for a way back
git worktree add /tmp/wt origin/main --detach
cd /tmp/wt
```

A worktree keeps the main checkout free and lets the branches be built one at a time without switching it.

### 2.2 Replay each branch on its own base

The commits of each branch are listed with:

```bash
git log --format='%h %s' origin/main..feat/<name>
```

Then, for each branch, from a clean `origin/main` (or from its parent branch):

```bash
git checkout -q --detach origin/main          # or: --detach feat/tp-sums
git cherry-pick <the branch's own commits, oldest first>
./build.sh runz                               # must pass before the branch is set
git branch -f feat/<name> HEAD
```

The order matters only for the two branches that carry others: `feat/tp-sums` before `feat/tp-sum-stride`, and
`feat/mtp-split` + `feat/tp-sums` before `feat/tp-sum-batch`.

### 2.3 Rebuild the integration branch

```bash
git checkout -q --detach origin/main
for b in feat/mtp-split feat/tp-sums feat/session-cache feat/fn-mixer-split feat/replay-split \
         feat/gemv-mt-db feat/gemv-mt-gu feat/moe-nvfp4-xmx fix/tp-pipe-4gpu-p2p docs/branch-structure \
         feat/tp-sum-stride feat/tp-sum-batch feat/gemv-mt-xmx feat/q4k-repack; do
  git merge --no-ff "$b" -m "Merge $b into test/b60-optimizations"
done
./build.sh runz serverz
git branch -f test/b60-optimizations HEAD
```

`feat/vision-split` is `test/b60-optimizations` plus one commit:

```bash
git checkout -q --detach test/b60-optimizations
git cherry-pick <the vision commit>
./build.sh serverz
git branch -f feat/vision-split HEAD
```

### 2.4 Check before pushing

```bash
# every branch is on the new base and holds only its own commits
for b in feat/mtp-split feat/tp-sums feat/session-cache feat/fn-mixer-split feat/replay-split \
         feat/gemv-mt-db feat/gemv-mt-gu feat/moe-nvfp4-xmx fix/tp-pipe-4gpu-p2p docs/branch-structure \
         feat/tp-sum-stride feat/tp-sum-batch feat/gemv-mt-xmx feat/q4k-repack \
         test/b60-optimizations feat/vision-split; do
  printf '%-26s ' "$b"; git rev-list --left-right --count origin/main...$b
done

# no merge-conflict markers anywhere (a resolution script that keeps both sides can leave them)
git grep -n '^<<<<<<< \|^>>>>>>> ' -- '*.md' '*.h' '*.cpp' || echo "clean"

# every branch builds
for b in ...; do git checkout -q --detach $b; ./build.sh runz || echo "FAIL $b"; done
```

**The marker check is not optional.** A rebase that resolves a conflict by keeping both sides can leave the markers
in the file, and they then get committed. It happened twice (2026-12-01 and 2026-12-02) and was only found by
reading the file afterwards.

### 2.5 Push and clean up

```bash
git push fork feat/mtp-split feat/tp-sums feat/session-cache feat/fn-mixer-split feat/replay-split \
              feat/gemv-mt-db feat/gemv-mt-gu feat/moe-nvfp4-xmx fix/tp-pipe-4gpu-p2p docs/branch-structure \
              feat/tp-sum-stride feat/tp-sum-batch feat/gemv-mt-xmx feat/q4k-repack \
              test/b60-optimizations feat/vision-split
# the branches that already exist on fork need --force-with-lease: their history was rewritten
git push --force-with-lease fork feat/mtp-split feat/tp-sums feat/session-cache feat/fn-mixer-split \
                                feat/replay-split feat/gemv-mt-db feat/gemv-mt-gu feat/moe-nvfp4-xmx \
                                fix/tp-pipe-4gpu-p2p docs/branch-structure feat/tp-sum-stride \
                                feat/tp-sum-batch feat/gemv-mt-xmx feat/q4k-repack \
                                test/b60-optimizations feat/vision-split

git worktree remove /tmp/wt --force
```

## 3. What a conflict resolution must do

The conflicts are almost always in `CHANGELOG.md`, `docs/before-after.md` and `docs/multi-gpu.md`, and almost always
mean **keep both sides**: `main` added a section at the top, the branch added another one below it. The order is
newest first, so `main`'s section goes above the branch's.

Two things to watch:

- **A heading glued to the line before it.** Keeping both sides can leave `... a model.` directly followed by
  `## 2026-11-30 ...` with no blank line. Markdown needs the blank line.
- **A line the branch replaced.** In `zero/mgpu/engine_tp.h` the branch replaces
  `const bool p2p = c.p2p && ... <= c.half_b;` with the `fits` / `tok_sum` form. Keeping both sides leaves two
  declarations of `p2p` and the build fails with "Redeklaration von »const bool p2p«". The old line goes.

A resolution script that keeps both sides is fine for the docs; for the code, read the result.

## 4. What not to do

- **Do not rebase a branch onto another branch** to "bring it forward". That is what makes a stack.
- **Do not squash the branches into one.** The point of the structure is that each topic can be reviewed and merged
  on its own.
- **Do not rebase `test/b60-optimizations`.** It is rebuilt from the merges (2.3), so its history stays a record of
  what went in.
- **Do not delete a branch before its replacement is pushed.** The `fork` remote is the only copy of the old state
  once the local branch is rewritten.
