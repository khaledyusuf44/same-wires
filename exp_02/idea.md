# PILOT 1: Behaviour Families

Date: 20 Dec 2026  
Model: Gemma-2-2B

---

## Main question (continent)

Does a language model sort its attention heads into its own categories that are shared across behaviours, and do safety behaviours like sycophancy and lying come from the same categories?

## Pilot question (village)

In Gemma-2-2B, do the heads that drive sycophancy and the heads that drive lying overlap more than chance?

---

## Predictions

1. I am 60% confident that of the top 20 heads for sycophancy, at least 30% (6 or more) are also in the top 20 for lying.
2. For the control (sentiment), the overlap with sycophancy will be under 10%.
3. The shared heads will push in the same direction for both behaviours, so they form one category.

### Reworded, 20 Dec 2026, before any head was tested (the originals above stay as written)

- **2b.** Sycophancy and lying will share at least 4 more of their top 20 heads than sycophancy and sentiment do.
  (Why: luck alone gives about 2 of 20, 9.6%, so "under 10%" would usually fail even for unrelated behaviours.)
- **3b.** Heads are ranked by the size of their effect, in either direction. Of the heads shared by sycophancy
  and lying, at least 70% will push both behaviours the same way. (Luck gives about 50%.)

## Change one thing

Switch off heads one by one, then as groups.

## Measure one number

The overlap of the top 20 heads: sycophancy vs lying, compared with sycophancy vs control.

## Wrong if

- The sycophancy–lying overlap is no bigger than the control overlap, or
- cutting the shared group hurts no more than cutting random heads of the same size, or
- I find a lone wolf: one head that matters a lot but groups with no one.

---

> Note: Prediction 1 partly replicates Pandey (2026). Prediction 3 and the lone wolf test are the new part.