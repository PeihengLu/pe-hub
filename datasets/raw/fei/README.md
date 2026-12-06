# Fei et al. 2025 (mpegRNA PE2 verification)

Prime editing efficiencies for **paired standard vs mismatched pegRNAs (mpegRNA)**
from Fei et al., *Nature Communications* 2025
(doi:[10.1038/s41467-024-55578-z](https://doi.org/10.1038/s41467-024-55578-z)).

PE-DB ingests **Fig. 2b PE2 only** as a small endogenous verification set
(analogous to Anzalone 2019): ten genomic edits in HEK293T, each with a
standard (ST) pegRNA and N3–N11 mpegRNA variants that share the same PAM and
3′ extension. PE3 / PE4max / PE5max / epegRNA panels are not registered.

## Source files

| File | Upstream | Role |
|------|----------|------|
| `41467_2024_55578_MOESM3_ESM.xlsx` | Supplementary Data 1 | spacer / PAM / 3′ extension sequences |
| `41467_2024_55578_MOESM7_ESM.xlsx` | Source Data | Fig. 2b replicate efficiencies and indel rates |
| `fei_pe2_fig2b.csv` | built locally | tidy join used by PE-DB export |
| `fei_genomic_loci.json` | built locally | hg38 200 bp sense windows (spacer at offset 90) |

Rebuild the tidy table and loci cache (requires local `datasets/reference/hg38_chroms`):

```bash
conda run -n pe-hub python datasets/dataprep/build_fei_pe2_fig2b.py
```

## Join rules

- Efficiencies: mean of three biological replicates (percent).
- Sequences: Supp Data 1 sheet `Fig.2abc&Fig.4abc&Fig.S1&S3`; PAM and extension
  are forward-filled within each edit block; ST supplies `spacer_genomic`.
- `spacer_rna` is the deposited N20 (mpegRNA mismatches upper-cased for DNA
  alphabet). DeepPrime-wide export writes `spacer_rna` as the Guide column;
  the 74 bp wide target and PE-core `wt_sequence` keep **genomic** DNA so
  `group_id` / leakage hashing stay locus-correct across ST and mpegRNA.
- PBS/RTT: 3′ extension = RTT + PBS (5′→3′); PBS length maximizes identity of
  RC(PBS) to the target strand immediately 5′ of the SpCas9 nick.
- **UBE3A-3 +8 C to A:** Supp Data 1 extension is corrupted (FANCF sgRNA
  paste). Reconstructed as RTT (13 nt, +8 C→A) + the same PBS as UBE3A-3 +4
  (`TGAGATTCCACTGCTGAGTACTAACT`).

## Counts

97 designs (10 ST + 87 mpegRNA) across 10 loci. Three loci lack N3 in Fig. 2b
(HEK4 +2 G→T, DNMT1 +3 A→T, UBE3A-3 +8 C→A).
