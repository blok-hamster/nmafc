# Why our numbers differ from published ones

*(Drafted as a section for a grant/application document; kept here as
reference. Relative claims only — no absolute percentages are compared
against competitor marketing numbers.)*

## The one-paragraph version

Memory-benchmark numbers are only comparable inside a single setup: the same
questions, the same answering model, the same judge, the same context.
Published LoCoMo numbers fail that test against each other — mem0's paper
(66.9% with GPT-4o-mini grading its own output), Zep's disputed 75–84%,
and vendor pages claiming 90%+ were each produced under different judges,
different question subsets, and different prompt budgets. We therefore do
not place our numbers next to any published number. Everything we claim is
relative and same-setup.

## What we ran

- **LoCoMo** (MemGPT/Mem0's benchmark), conversations ingested at full length.
- **Same brain for every system**: the identical OpenRouter model answers
  every question, whether the memory layer is ours, mem0's, or backboard's.
- **Same judge for every system**: GPT-4o-mini, the published-standard
  judge (Zep/LongMemEval protocol), fixed prompt, temperature 0.
- **Same questions, same order, same scoring code.** Only the memory layer
  differs — that is the thing being tested.

## Findings that survive any judge

1. **Accuracy parity at the top.** Under the independent judge, our system
   and backboard's are statistically indistinguishable, and both clearly
   ahead of mem0 on the head-to-head subset. No memory system we tested
   has a defensible accuracy monopoly on this benchmark.
2. **Temporal reasoning is our edge.** Across judges and brains, our system
   wins the temporal category decisively (e.g. 17/37 vs mem0's 6/37 under
   the shared judge). Temporal consistency is where memory systems fail in
   production, and it is where ours leads.
3. **The cost dimension is unclaimed territory.** Our memory layer runs
   locally (open weights, local embeddings); backboard bills per memory
   operation (published: $0.0039–$0.01 per op). At accuracy parity, the
   comparison that matters for agents at scale is accuracy per dollar, and
   we are orders of magnitude cheaper per retained fact.

## Why our absolute numbers look different from vendor pages

- **We include adversarial questions.** Most published headline numbers
  exclude them (they are unanswerable traps; "accuracy" there measures
  abstention, not memory). We report with and without.
- **We use one fixed independent judge.** Vendor numbers often use the
  answer model's family as judge or tune judge prompts toward their output
  format. We found this matters by double digits: re-judging the *same
  answers* under the standard judge moved every system, and erased a
  same-family-judge advantage of ours. We report the harsher number.
- **We truncate nothing and inflate nothing.** Full conversations, fixed
  prompts, seeded runs, raw logs retained for every question.
- **LoCoMo itself is noisy.** Independent audits found a wrong-answer rate
  in the gold key and high judge leniency. Everyone's numbers on this
  benchmark — including the 90% claims — live inside that noise band. This
  is why we stake our claim on same-setup relative results, category wins,
  and cost, not on an absolute percentage contest.

## What we are NOT claiming

- We do not claim to beat backboard on accuracy. Under the standard judge
  the two systems tie within noise.
- We do not compare against Zep numerically (their hosted API is no longer
  available to third-party benchmark runs).
- We do not quote our absolute percentage next to any vendor's absolute
  percentage, because the setups are not comparable and we can prove they
  are not: we re-judged identical answers under two judges and the ranking
  changed.
