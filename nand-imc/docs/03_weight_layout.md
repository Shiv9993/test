# 03 · Weight-to-cell layout

Implemented in `sim/nand_mvm.py` (simulator) and `host/nand_layer.py`
(real chip). Both use the same layout.

## Constraints that shape the layout

1. **Bitlines = outputs.** All blocks on a plane share the bitlines, so
   column *j* can only accumulate into output neuron *j*. One page is
   16,896 bitlines on a 2 KB-page SLC.
2. **One selected word line per string per read.** A string is a series
   circuit, so cells in the same string can't be separate inputs at the
   same time. Different inputs must come from **different blocks**.
3. **Inputs are binary selections.** You choose *which* block's string is
   connected (selected), not a voltage.
4. **The sense amp outputs 1 bit.**

## The XNOR complement scheme (binary weights, binary inputs)

```
            col 0   col 1   ...  col j  ...        (bitlines = output neurons)
slot 0  A0  [W00=+1][W01=-1]     [W0j=+1]   <- erased where W=+1
        B0  [  ¬   ][   ¬  ]     [   ¬   ]   <- complement
slot 1  A1  ...
        B1  ...
 ...
slot M-1
```

* Input slot *s* owns a block pair (A_s, B_s).
* Input *i* goes to **group** g = i // M and **slot** s = i mod M. It is
  stored on **word line g** of both blocks of pair *s*.
* A cell is erased (conducts) iff W[i,j] = +1. B holds the complement.
* At run time select A_s if x_i = +1, else B_s. The string conducts iff
  x_i = W[i,j], so **the bit read is XNOR(x_i, W[i,j])**.
* Popcount over inputs gives `dot = 2·popcount − n_in`.

The same 2M blocks hold up to 64 groups (one per word line), so **n_in ≤ 64·M**
before you need a second block set. Group partial sums are added by the
controller.

### Ternary weights {−1, 0, +1}

Store "+1" cells in A and "−1" cells in B, with zeros programmed in both.
Do two passes: select A_s where x_i=+1 / B_s where x_i=−1 to count positive
products, then the opposite selection to count negative products.
`dot = P(+) − P(−)`. This costs 2× the reads.

## Execution modes

| | exact | analog (test mode) | sign-only (test mode) |
|---|---|---|---|
| per read | 1 input, all n_out columns | M inputs summed on each bitline | M inputs, compare to one threshold |
| reads per layer | n_in | groups × levels (= n_in at full resolution) | groups |
| sum computed by | controller (popcount) | bitline current (Kirchhoff) | bitline current |
| result | bit-exact | count ± noise | sign(dot − θ) |
| available today | **yes** | needs multi-block sensing + sense trim | same |

**Sign-only neurons** suit hidden layers of a binary network. The threshold
θ_j differs per column, but the trip current is global. To fix that, fold
θ_j into **bias slots**: extra always-selected block pairs whose column *j*
holds b_j conducting cells, so that `popcount_j + b_j ≥ Θ` uses one common Θ
for all columns. That gives one read per group instead of M. It is exact
only when n_in + bias ≤ M (a single group).

## Packing rules and hygiene

* Program word lines **in ascending order** within a block (0 → 63). Many
  datasheets require it, and it keeps coupling consistent.
* Leave unused columns **erased** (exact mode) or **programmed** (analog
  mode, so they add no current). Padding slots are programmed on all used
  columns.
* Skip factory-bad blocks. Keep weights out of block 0 by convention.
* Raw reads have no ECC. SLC raw bit error rate is ~1e-8 to 1e-9, so
  `verify()` after programming should report 0 bad bits. If it doesn't,
  re-program the block.
* **Read disturb**: every read slightly stresses the unselected word lines
  of that block. For SLC budget about 100k reads per block between
  refreshes, then measure the real figure with exp04 on Level 1.
* Spread layers across block sets and rotate them if you run millions of
  inferences.

## Capacity

Each binary weight takes 2 cells. A 1 Gbit SLC holds about **500M binary
weights**. A 64 Gbit MLC used in SLC mode holds billions. Capacity is never
the limit. Reads and bus bandwidth are (see 05).

## Chaining layers

There is no on-chip routing from bitlines back to word lines. Each layer's
outputs go to the controller, which applies the threshold/sign and turns
them into the next layer's **block selections**. In `exp06` both layers
share the same 16 blocks: layer 1 on word lines 0-1, layer 2 on word line 2.
