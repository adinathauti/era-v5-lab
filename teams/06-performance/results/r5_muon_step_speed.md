# R5: Muon step speed before/after batched Newton-Schulz

**Owner:** @adinathauti  
**Source PRs:** class [#1217](https://github.com/theschoolofai/era-v5-lab/pull/1217) (shape-based rule, merge `4afee25e`), class [#1218](https://github.com/theschoolofai/era-v5-lab/pull/1218) (NS cost bench, merge `26a6675b`)

## What was changed

**Before (loop NS, name-based Muon rule):** one NS chain per matrix, 296 chains from `blocks.*.weight` only.

**After (batched NS, shape-based Muon rule):** same-shape matrices stacked, 299 chains (296 `blocks.*` + `tok.proj.weight`, `pos.weight`, `head.weight`) grouped into 7 shape classes.

The switch is `optim.muon_impl=batched` with no model or checkpoint change. The shape-based rule is `optim.muon_rule=shape` (class #1217).

## Bench method

`run_dryrun2_muon_ns.py` / `modal_muon_ns.py` (class #1218), `perfkit.bench --modes clean,layer --level 3`, 20 timed steps + 5 warmup, 2 seeds (1234, 4321), synthetic tokens. Numbers below are seed-averaged.

**Proxy config (dryrun2 T2):** 8 layers, d 512, 16+1 experts top-2, batch 8×2048, bf16, Muon + AdamW, WSD, one cloud GPU (40 GB).

The bench job is parameterized; production shape run is in the section below.

## Results

| impl | step ms | NS ms | NS %step | NS %Muon | NS calls |
|---|---:|---:|---:|---:|---:|
| loop (before, shape-based) | 599.6 | 185.1 | 30.2% | 94.3% | 299 |
| batched (after, shape-based) | 451.7 | 39.1 | 8.4% | 81.8% | 7 |

**Step speedup loop→batched: 1.328x**  
**NS time speedup loop→batched: 4.736x**

Spread: loop p10 592 ms · p90 607 ms, batched p10 450 ms · p90 455 ms.

GPU utilisation: loop 78–88% (clean), batched 100% (clean).

### Pre-/post-shape-rule comparison

| | loop step | loop NS | batched step | batched NS | step× | NS× |
|---|---:|---:|---:|---:|---:|---:|
| pre-#913 (name-based, 296 chains) | 584.1 ms | 162.8 ms | 439.2 ms | 19.3 ms | 1.330× | 8.44× |
| post-#913 (shape-based, 299 chains) | 599.6 ms | 185.1 ms | 451.7 ms | 39.1 ms | 1.328× | 4.74× |
| delta | +2.6% | +13.7% | +2.8% | +103% | ≈same | ↓ |

The 3 extra chains include `head.weight` (131072×512), which forms a singleton shape group in the batched impl and accounts for most of the extra 19.8 ms. The step speedup ratio is preserved.

## Production shape run (d=4096, Sat 5 Dec)

**Config:** d=4096, 8L, 12 experts (per-GPU share of 96 routed), top-2, ffn\_hidden=768, B=1×4096, bf16, 2 seeds (1234, 4321), one cloud GPU. Numbers are seed-averaged.

Note: `run_dryrun2_muon_ns.py` fixes `top_k=2` and `ffn_hidden=768`; the script does not reflect the production `top_k=8`. The dense bench head (131072×4096) is used; see KAS caveat below.

| impl | step ms | NS ms | NS %step | NS %Muon | NS calls |
|---|---:|---:|---:|---:|---:|
| loop (before) | 1105.9 | 628.5 | 56.0% | 94.3% | 235 |
| batched (after) | 1077.5 | 597.3 | 54.6% | 93.6% | 7 |

**Step speedup loop→batched: 1.026x**  
**NS time speedup loop→batched: 1.052x**

Spread: loop p10 1078 ms · p90 1116 ms, batched p10 1050 ms · p90 1089 ms. Peak memory 32 GB.

The step and NS speedup is much smaller at d=4096 (1.03x/1.05x) than at d=512 (1.33x/4.74x). The dense `head.weight` (131072×4096) is a singleton shape group and accounts for the majority of NS time in both loop and batched — it cannot be stacked, so batching the other chains delivers little gain. In the production harness, the head's 2D parameters (`W_out`, `tok_c`, `tok_u`) go to AdamW, not Muon; head NS cost is zero in production. See the AdamW-head re-time below for numbers with head excluded from Muon.

GPU was SwPowerCap-throttled throughout (20 of 22 clean steps). Absolute step times are elevated; loop/batched ratios are valid.

Modal run: https://modal.com/apps/adinathauti/main/ap-el5BMXsC6pBU9RILGgjdmO  
Result JSON: `results/result_muon_ns_d4096.json` sha256 `4d88faa802aaa62e01775e1a0cf4076da01fa7b09272d9b66fbd483b223f9004`

## Production shape re-time: head on AdamW (d=4096, Sun 6 Dec)

**Config:** same as above (d=4096, 8L, 12 experts per-GPU, top-2, ffn\_hidden=768, B=1×4096, bf16, 2 seeds), with `optim.muon_no_head=true` — `head.weight` routed to AdamW instead of Muon. In the production harness, the KAS head's 2D parameters (`W_out`, `tok_c`, `tok_u`) go to AdamW regardless of shape; head NS cost is zero in production. Numbers are seed-averaged.

| impl | step ms | NS ms | NS %step | NS %Muon | NS calls |
|---|---:|---:|---:|---:|---:|
| loop (before) | 809.1 | 340.8 | 42.1% | 93.5% | 234 |
| batched (after) | 779.6 | 308.1 | 39.8% | 91.8% | 6 |

**Step speedup loop→batched: 1.038x**  
**NS time speedup loop→batched: 1.107x**

Spread: loop p10 781 ms · p90 816 ms, batched p10 753 ms · p90 788 ms. Peak memory 34 GB.

Excluding `head.weight` from Muon removes ~288 ms of NS time (628 → 341 ms loop). The remaining 234 chains form 6 shape groups (attention projections, KV projections, expert gate/up, expert down, ke2 embeddings, router). These are large matrices at d=4096 and are compute-bound; batching still reduces launch overhead but the per-group NS compute dominates, giving a 1.107x NS speedup rather than the 4.74x seen at d=512 where matrices are smaller. The step speedup of 1.038x is consistent with NS being 42% of the step in this configuration.

The dense bench `head.weight` (131072×4096) used here does not exist in the production model. The KAS head's 2D parameters (`W_out`, `tok_c`, `tok_u`) go to AdamW in the production harness; production head NS cost is zero, not reduced by a fold ratio.

GPU was SwPowerCap-throttled throughout. Absolute times elevated; loop/batched ratios valid.

Modal run: https://modal.com/apps/adinathauti/main/ap-iEZgop9GEQTXa4S78q6V8f  
Result JSON: `results/result_muon_ns_d4096_adamw_head.json` sha256 `ff29ba7f772c6ac6c561c26ae77d7d8608942477109dabbb511f3d2b0697a703`

## Reproduce

```bash
# CPU smoke (exit 0, synthetic tokens, no GPU needed):
cd teams/06-performance
python -B jobs/run_dryrun2_muon_ns.py --smoke-cpu

# Dryrun2 T2 shape (d=512, matches #1218):
modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <type>

# Production shape (d=4096, 8L, 12 experts, B=1×4096, head in Muon):
modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <type> \
    --width 4096 --layers 8 --seq 4096 --n-batch 1 --experts 12

# Production shape re-time (head on AdamW, matches KAS fold production):
modal run teams/06-performance/jobs/modal_muon_ns.py --gpu <type> \
    --width 4096 --layers 8 --seq 4096 --n-batch 1 --experts 12 --no-head \
    --out result_muon_ns_d4096_adamw_head.json
```

Dryrun2 T2 result JSON: `results/result_muon_ns.json` sha256 `337ff67599ca31e3036beae41115ee18473b5e508b984ccf41530c7d6f5ee9cd` (at merge `26a6675b`).  
Production shape result JSON: `results/result_muon_ns_d4096.json` sha256 `4d88faa802aaa62e01775e1a0cf4076da01fa7b09272d9b66fbd483b223f9004`  
Production shape re-time JSON: `results/result_muon_ns_d4096_adamw_head.json` sha256 `ff29ba7f772c6ac6c561c26ae77d7d8608942477109dabbb511f3d2b0697a703`

## CPU smoke (needs perfkit and torch)

```
python -B jobs/run_dryrun2_muon_ns.py --smoke-cpu
```

Exits 0 on Linux with CPU, synthetic tokens, tiny smoke config.
