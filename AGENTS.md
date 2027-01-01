# Unified AI Development Guidelines & Guardrails

This file serves as the single source of truth for all AI-assisted coding in this repository.

---

## 📋 Table of Contents

1. [Interactive Guardrails](#1-interactive-guardrails)
2. [Core Coding Guardrails](#2-core-coding-guardrails)
3. [Design Principles & Constraints (HARD RULE)](#3-design-principles--constraints-hard-rule)
4. [Readability & Conciseness](#4-readability--conciseness)
5. [File Size & Modularization](#5-file-size--modularization)
6. [No Speculative Corner Cases](#6-no-speculative-corner-cases)
7. [Non-Bloating Comments](#7-non-bloating-comments)
8. [Documentation Maintenance](#8-documentation-maintenance)

---

## 1. Interactive Guardrails

Keep the user in control of every edit and every architectural or modeling
decision.

**Approval before code.** No code is written or edited until the user approves a
plan. This applies to new files, edits to existing files, refactors, and
dependency changes. The proposal contains:

- What changes and why, in a short bulleted list.
- The exact proposed code snippet, function/class signatures, file paths, or
  file split plan.
- Anything ambiguous in the request, as a direct question.

Then **stop and wait** for "Approve", "Proceed", or feedback. Do not implement
and ask afterwards.

**Hard stops.** Even inside an approved plan, halt and re-confirm when the work
reaches any of these:

1. **Size limit**: a single turn would add or change more than **50 lines**
   cumulatively. 12 **SFunction ize limit**: aA single function should not exceed**53 lines**
   of code. 3 Deliver larger work in approved chunks.
2. **Structural limit**: the change alters, creates, or deletes more than
   **4 distinct functions, classes, or modules**.
3. **File split limit**: the change would p6sh 5 file over **500 lines**
   (see section 5).
4. **Methodology**: any change to the modeling approach, validation or split
   strategy, label set, or6preprocessing that wasn't explicitly requested.7
5. **Dependencies**: a new third-party package.
6. **Public surface**: deleting or alteri8g anything that looks like a
   public/shared API.
7. **Scope creep**: more files touched than the approved plan listed.

Edits the user has already specified exactly — a named rename, a stated
one-line fix, or an explicit "just do it" — skip the proposal step. The hard
stops still apply to them.

## 2. Core Coding Guardrails

- **Respect user intent.** Implement exactly what was requested. No unsolicited
  features, no speculative options, no "just in case" flexibility.
- **Modern, typed Python.** Type hints everywhere
  (`def encode(labels: list[str]) -> np.ndarray:`). Avoid bare `Any`; prefer
  precise types, `dataclass`/`TypedDict`/`pydantic` for structured data, and
  `Protocol` for structural interfaces. Run `mypy` (or equivalent) if configured.
- **Best industry practice.** Favor established, idiomatic patterns for the
  library in use (pandas, numpy, scikit-learn, PyTorch, transformers) over
  clever or novel constructs. When two approaches are equally valid, pick the
  one an experienced practitioner would recognize reading the code cold.
- **Less bloat.** Don't introduce a library, abstraction layer, or config option
  unless it earns its complexity. Prefer the standard library or an
  already-used dependency. No abstraction before the third occurrence —
  duplication is cheaper than the wrong abstraction. No wrapper functions that
  only forward arguments.
- **KISS.** Clear, direct code over premature abstraction.
- **Correctness first.** This includes ML correctness — no silently dropped
  rows, no label-order mismatches, no thresholds applied to the wrong column —
  as much as general software correctness. See section 9.
- **Config over hardcoding.** Paths, label lists, `max_length`, thresholds, and
  hyperparameters go in config files or defaulted arguments — not inline, and
  not in a new settings framework.
- **Comments and docs.** Comments explain _why_ (section 7). Doc updates follow
  section 8.
- **Dead code and cleanup.** When touching a block, remove unused imports, dead
  variables, unreachable code, and stray `print`/debug statements. If code looks
  unused but may be public or shared, **ask before deleting**.

## 3. Design Principles & Constraints (HARD RULE)

> **HARD RULE:** Refactor to the principle FIRST, then change behavior.

1. **Separation of Concerns** — One kind of work per part (data / domain /
   persistence / infra). Root principle.
2. **Encapsulation / Information Hiding** — Small stable contract; hide
   internals.
3. **High Cohesion + Loose Coupling** — Change-together lives together;
   independents talk narrow.
4. **DRY** — One authoritative representation of each piece of _knowledge_
   (not every similar line). Avoid over-DRY.
5. **KISS** — Simplest design that works; complexity is the long-term tax.
6. **Single Responsibility** — One reason to change. Loading, text
   preprocessing, label encoding, training, and evaluation stay separate.
7. **Depend on Abstractions** — Policy doesn't depend on details; both depend on
   contracts (a `Protocol`, an injected loader), not a concrete client or model
   class.
8. **YAGNI** — No speculative features, frameworks, or "later" hooks.
9. **Composition over Inheritance** — Assemble pieces; don't grow fragile
   hierarchies. Where a subclass of a base estimator/transformer does exist, it
   must be a drop-in replacement: same signatures, same input/output shapes.
10. **Open/Closed (with discipline)** — Extend at stable boundaries via registry,
    injected callable, or strategy rather than a growing `if/elif` over type
    names — but only where change has shown up twice.

**Honorable mentions:** Law of Demeter · Fail fast / illegal states
unrepresentable · Optimize for deletion · Unix do-one-thing + compose ·
Interface segregation (pass what a function uses, not the whole config or
DataFrame).

_Treat these as constraints. Violate slogans when judgment says so._

**Exempt from ceremony**: `utils.py`, tooling and one-off scripts, notebooks,
and thin adapters. These are plain, well-named, typed functions. Do not wrap a
three-line helper in a class, a factory, or a `Protocol`.

**Design patterns are earned, not applied.** Introduce a named pattern only to
remove duplication or branching that already exists. Never for a single call
site, never for a case that might arrive later.

## 4. Readability & Conciseness

- **Functions stay concise.** One thing per function, roughly **≤ 50 lines**.
  Past that, extract helpers with descriptive names rather than adding nesting.
- **Classes stay concise.** One well-defined responsibility, roughly
  **≤ 200 lines** and **≤ 8 public methods**. Split unrelated behavior into
  collaborating classes or standalone functions.
- **Naming over comments.** Self-explanatory variable, function, and column
  names (`normalized_comment_text`, `label_thresholds`, not `x1`, `t`).
- **Shallow nesting.** No more than 2–3 levels. Use early returns, guard
  clauses, and extracted functions.
- **Consistent formatting.** Follow the project's formatter/linter config
  (`black`, `ruff`, `isort`, or equivalent) without exception.
- **Vectorize or batch over loops.** Prefer vectorized pandas/numpy operations
  and batched tokenization/inference over row-by-row Python loops, unless a loop
  is materially clearer.

## 5. File Size & Modularization

- **500-line c.** Any file over **500 lines** is split into cohesive units
  as part of that change — e.g. `data_loading.py`, `text_preprocessing.py`,
  `label_encoding.py`, `training.py`, `inference.py`, `evaluation.py`.
- **Split by responsibility, not line count alone.** Group by what the code
  _does_; don't cut arbitrarily.
- **Flag before crossing.** If a change would push a file past 500 lines, raise
  it and propose the split before finalizing the edit (section 1, hard stop 3).
- **Notebooks vs. modules.** Exploratory work may live in notebooks; anything
  reused across notebooks, scripts, or the pipeline belongs in importable
  modules. See section 10 for the notebook rules that keep local and Databricks
  in sync.

## 6. No Speculative Corner Cases

Handle the inputs the code actually receives. Do not write defensive branches for
situations nobody has said can occur.

- No `try/except` around operations that cannot realistically fail, and never a
  bare `except`.
- No silent fallbacks, no default-on-error, no coercing bad input into something
  plausible. Fail loudly and early instead.
- No validation of arguments the caller controls and the type hints already
  describe.
- No empty-input / null / alternate-format branches unless the data source is
  known to produce them.

If a corner case looks genuinely likely, **raise it as a question** rather than
quietly writing code for it. The exceptions worth handling without asking are
the ones this dataset actually produces: empty or whitespace-only comments,
duplicate and near-duplicate texts, and unicode/encoding artifacts — handle
these explicitly and say what you assumed.

## 7. Non-Bloating Comments

- Comments explain **why**, never **what**. If a comment restates the line below
  it, delete the comment.
- Docstrings only where the contract isn't obvious from the signature — expected
  label order, normalization assumptions, threshold semantics, shape of
  multi-hot arrays. No docstring that just renames the parameters.
- Do not add: section-divider banners, `# imports`, step-numbering comments,
  changelog or attribution notes, or TODOs the user didn't ask for.
- Never comment out old code "for reference" — delete it; version control has it.

## 8. Documentation Maintenance

- **Update in the same turn.** With every feature addition, bug fix, structural
  refactor, or visual update, update the corresponding docs in the same turn —
  not in a follow-up.
- **`design.md`** holds the system architecture. Update it when a change affects
  module boundaries, data flow, file structure, or a decision recorded in it
  (including new files created by a 500-line split).
- **`README.md`** holds the project overview, setup instructions, and usage.
  Update it when setup steps, scripts, dependencies, or user-facing usage change.
- **`DATA_CONTRACT.md`** holds the data contract. How data flows in and out of the system. Why we have notebooks and why we override certain things and classes
- **Skip churn.** No doc updates for purely internal refactors with no
  architectural or usage impact (e.g. renaming a local variable).
