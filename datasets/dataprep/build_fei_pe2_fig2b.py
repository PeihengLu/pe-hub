#!/usr/bin/env python3
"""Build Fei et al. 2025 Fig. 2b PE2 tidy table + hg38 loci cache.

One-off dataprep (not run at PE-DB startup). Reads Nature Supplementary Data 1
(sequences) and Source Data (Fig. 2b efficiencies), joins ST + N3–N11 designs,
infers PBS/RTT from the 3' extension, and caches 200 bp sense windows.

UBE3A-3 +8 C to A ships a corrupted extension in Supp Data 1; we reconstruct
RTT+PBS from the genomic nick geometry using the same PBS as the +4 edit and
an RTT length of 13 (matching +4).

Usage (from repo root, pe-hub env):

    python datasets/dataprep/build_fei_pe2_fig2b.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages" / "pe-common"))
from pe_common.sequence_utils import reverse_complement  # noqa: E402

RAW = ROOT / "datasets" / "raw" / "fei"
HG38 = ROOT / "datasets" / "reference" / "hg38_chroms"
SUPP1 = RAW / "41467_2024_55578_MOESM3_ESM.xlsx"
SOURCE = RAW / "41467_2024_55578_MOESM7_ESM.xlsx"
OUT_CSV = RAW / "fei_pe2_fig2b.csv"
OUT_LOCI = RAW / "fei_genomic_loci.json"

ENDO_CONTEXT_BP = 200
ENDO_SPACER_OFFSET = 90
WIDE_LEN = 74
SPACER_UPSTREAM = 4
NICK_IN_SPACER = 17  # first base 3' of nick on target = spacer index 17

# Source Data Fig. 2b panel titles → Supp Data 1 EDITING TYPE keys.
FIG2B_ALIAS = {
    "12A-RUNX1+ 1 C TO A": "RUNX1 +1 C to A",
    "12J-VISTA HS267 + 3 C TO T": "VISTA HS267 +3 C to T",
    "12B-VEGFA +1 T TO A": "VEGFA +1 T to A",
    "5A-HEK3 + 1 T TO A": "HEK3 +1 T to A",
    "12C-VEGFA +3 A TO C": "VEGFA +3 A to C",
    "5C-HEK4 + 2 G TO T": "HEK4 +2 G to T",
    "12E-DNMT1 + 3 A TO T": "DNMT1 +3 A to T",
    "12L-UBE3A + 8 C TO A": "UBE3A-3 +8 C to A",
    "12F-UBE3A + 4 T TO A": "UBE3A-3 +4 T to A",
    "12N-FANCF + 3 C TO G": "FANCF +3 C to G",
}

# Supp Data 1 extension for UBE3A-3 +8 is wrong (FANCF sgRNA paste). Rebuild.
UBE3A8_EXTENSION_OVERRIDE = "TGAGATTCCACTGCTGAGTACTAACT"  # RTT13 + PBS13


def _rc(seq: str) -> str:
    return reverse_complement(seq)


def _norm_key(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", text.upper())


def _load_chrom(chrom: str, cache: dict[str, str]) -> str:
    if chrom not in cache:
        path = HG38 / f"{chrom}.fa"
        cache[chrom] = "".join(path.read_text().splitlines()[1:]).upper()
    return cache[chrom]


def _parse_sequences() -> OrderedDict[str, OrderedDict[str, dict]]:
    wb = openpyxl.load_workbook(SUPP1, data_only=True)
    ws = wb["Fig.2abc&Fig.4abc&Fig.S1&S3"]
    blocks: OrderedDict[str, OrderedDict[str, dict]] = OrderedDict()
    cur = None
    pam = ext = sg = None
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if row[0]:
            cur = str(row[0]).strip()
            blocks.setdefault(cur, OrderedDict())
        if not cur or not row[1] or not row[2]:
            continue
        if row[3]:
            pam = str(row[3]).strip().upper()
        if row[4]:
            ext = str(row[4]).strip().upper().replace("U", "T")
        if row[5]:
            sg = str(row[5]).strip().upper().replace("U", "T")
        mm = str(row[1]).strip()
        mm = "ST" if mm.lower() == "standard" else mm.upper()
        n20 = str(row[2]).strip()
        blocks[cur][mm] = {
            "spacer_rna_marked": n20,
            "spacer_rna": n20.upper().replace("U", "T"),
            "pam": pam,
            "extension": ext,
            "sgrna": sg,
        }
    wb.close()

    for edit_type, mms in blocks.items():
        pam0 = next((d["pam"] for d in mms.values() if d.get("pam")), None)
        ext0 = next((d["extension"] for d in mms.values() if d.get("extension")), None)
        st_spacer = mms["ST"]["spacer_rna"] if "ST" in mms else None
        if edit_type == "UBE3A-3 +8 C to A":
            ext0 = UBE3A8_EXTENSION_OVERRIDE
        for data in mms.values():
            data["pam"] = pam0
            data["extension"] = ext0
            data["spacer_genomic"] = st_spacer or data["spacer_rna"]
    return blocks


def _parse_fig2b_efficiencies() -> list[tuple[str, dict]]:
    wb = openpyxl.load_workbook(SOURCE, data_only=True)
    rows = list(wb["Fig. 2b"].iter_rows(values_only=True))
    wb.close()
    title_pos: list[tuple[int, int, str]] = []
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            if not isinstance(cell, str):
                continue
            if "+" not in cell and "VISTA" not in cell.upper():
                continue
            low = cell.lower()
            if low.startswith("mismatch") or "editing" in low:
                continue
            title_pos.append((i, j, cell.strip()))

    blocks: list[tuple[str, dict]] = []
    for i, j, title in title_pos:
        sites: dict[str, dict] = {}
        for k in range(i + 1, min(i + 20, len(rows))):
            row = rows[k]
            if j >= len(row):
                break
            mm = row[j]
            if not isinstance(mm, str):
                if sites:
                    break
                continue
            lab = mm.strip().upper()
            if lab.startswith("MISMATCH"):
                continue
            if lab not in {f"N{n}" for n in range(1, 21)} | {"ST"}:
                if sites:
                    break
                continue
            eff = [v for v in row[j + 1 : j + 4] if isinstance(v, (int, float))]
            indel = [v for v in row[j + 4 : j + 7] if isinstance(v, (int, float))]
            sites[lab] = {
                "editing_efficiency": sum(eff) / len(eff) if eff else None,
                "indel_rate": sum(indel) / len(indel) if indel else None,
                "eff_reps": eff,
                "indel_reps": indel,
            }
        blocks.append((title, sites))
    return blocks


def _resolve_seq_key(title: str, seq_blocks: OrderedDict) -> str | None:
    alias_norm = {_norm_key(k): v for k, v in FIG2B_ALIAS.items()}
    seq_by_norm = {_norm_key(k): k for k in seq_blocks}
    nk = _norm_key(title)
    target = alias_norm.get(nk)
    if target is not None:
        tn = _norm_key(target)
        for sn, sk in seq_by_norm.items():
            if sn == tn or sn.endswith(tn) or tn.endswith(sn):
                return sk
        return target if target in seq_blocks else None
    for sn, sk in seq_by_norm.items():
        if sn in nk or nk in sn:
            return sk
    return None


def _find_spacer(spacer: str, chrom_cache: dict[str, str]) -> list[tuple[str, str, int]]:
    hits: list[tuple[str, str, int]] = []
    rc_sp = _rc(spacer)
    for fa in sorted(HG38.glob("chr*.fa")):
        chrom = fa.stem
        if chrom in {"chrM"}:
            continue
        seq = _load_chrom(chrom, chrom_cache)
        for query, strand in ((spacer, "+"), (rc_sp, "-")):
            start = 0
            while True:
                idx = seq.find(query, start)
                if idx < 0:
                    break
                hits.append((chrom, strand, idx))
                start = idx + 1
    return hits


def _genomic_window(spacer_start_0: int) -> tuple[int, int]:
    """0-based half-open genomic interval for the sense-oriented endo window."""
    start = int(spacer_start_0) - ENDO_SPACER_OFFSET
    end = int(spacer_start_0) + (ENDO_CONTEXT_BP - ENDO_SPACER_OFFSET)
    return start, end


def _sense_wide_and_window(
    chrom: str,
    strand: str,
    spacer_idx: int,
    spacer: str,
    chrom_cache: dict[str, str],
) -> tuple[str, str, int, str]:
    """Return (wide74, reference_window200, spacer_start_0, pam_obs)."""
    seq = _load_chrom(chrom, chrom_cache)
    spacer_start_0 = spacer_idx  # lowest genomic coordinate of the 20-mer
    win_start, win_end = _genomic_window(spacer_start_0)
    frag200 = seq[win_start:win_end]
    if strand == "+":
        wide = seq[spacer_idx - SPACER_UPSTREAM : spacer_idx - SPACER_UPSTREAM + WIDE_LEN]
        window = frag200
        pam_obs = seq[spacer_idx + 20 : spacer_idx + 23]
    else:
        # Sense window is the reverse complement of the genomic interval.
        window = _rc(frag200)
        # 74-mer: 4 bp 5' of spacer + spacer + PAM + 47 bp 3' in sense.
        # On the - strand, sense 5' of spacer is toward higher genomic coords.
        sense_5 = spacer_idx + 19 + SPACER_UPSTREAM
        sense_3 = spacer_idx - (WIDE_LEN - SPACER_UPSTREAM - 20)
        wide = _rc(seq[sense_3 : sense_5 + 1])
        pam_obs = wide[24:27]
    if len(wide) != WIDE_LEN or wide[4:24] != spacer:
        raise ValueError(
            f"Wide target mismatch on {chrom}:{strand}:{spacer_idx} "
            f"(len={len(wide)}, spacer_ok={wide[4:24] == spacer})"
        )
    if len(window) != ENDO_CONTEXT_BP or window[ENDO_SPACER_OFFSET : ENDO_SPACER_OFFSET + 20] != spacer:
        raise ValueError(
            f"Endo window mismatch on {chrom}:{strand}:{spacer_idx} "
            f"(len={len(window)}, spacer_ok="
            f"{window[ENDO_SPACER_OFFSET:ENDO_SPACER_OFFSET + 20] == spacer})"
        )
    return wide, window, spacer_start_0, pam_obs


def _infer_pbs_rtt(wide: str, extension: str) -> tuple[int, str, str, int]:
    nick = SPACER_UPSTREAM + NICK_IN_SPACER
    best: tuple[float, int, int, str, str] | None = None
    for pbs_len in range(5, min(18, len(extension))):
        pbs = extension[-pbs_len:]
        rtt = extension[:-pbs_len]
        if not rtt:
            continue
        expected = wide[nick - pbs_len : nick]
        score = sum(a == b for a, b in zip(_rc(pbs), expected))
        cand = (score / pbs_len, score, pbs_len, pbs, rtt)
        if best is None or cand > best:
            best = cand
    if best is None or best[0] < 0.999:
        raise ValueError(
            f"Could not infer PBS/RTT for extension={extension!r} "
            f"(best={None if best is None else (best[0], best[2], best[1])})"
        )
    _, score, pbs_len, pbs, rtt = best
    return pbs_len, pbs, rtt, score


def main() -> int:
    if not SUPP1.exists() or not SOURCE.exists():
        print(f"Missing Fei raw xlsx under {RAW}", file=sys.stderr)
        return 1
    if not HG38.exists():
        print(f"Missing hg38 reference at {HG38}", file=sys.stderr)
        return 1

    seq_blocks = _parse_sequences()
    eff_blocks = _parse_fig2b_efficiencies()
    chrom_cache: dict[str, str] = {}
    loci: dict[str, dict] = {}
    rows_out: list[dict] = []

    for title, sites in eff_blocks:
        edit_key = _resolve_seq_key(title, seq_blocks)
        if not edit_key or edit_key not in seq_blocks:
            raise RuntimeError(f"No Supp Data 1 sequences for Fig. 2b title {title!r}")
        st = seq_blocks[edit_key].get("ST")
        if not st:
            raise RuntimeError(f"Missing ST spacer for {edit_key}")
        spacer_g = st["spacer_genomic"]
        hits = _find_spacer(spacer_g, chrom_cache)
        if len(hits) != 1:
            raise RuntimeError(f"Expected 1 hg38 hit for {edit_key} spacer, got {hits}")
        chrom, strand, idx = hits[0]
        wide, window, spacer_start_0, pam_obs = _sense_wide_and_window(
            chrom, strand, idx, spacer_g, chrom_cache
        )
        pam = st["pam"]
        if pam and pam_obs != pam:
            raise RuntimeError(f"PAM mismatch for {edit_key}: ann={pam} obs={pam_obs}")
        extension = st["extension"]
        pbs_len, pbs, rtt, _score = _infer_pbs_rtt(wide, extension)

        locus_id = re.sub(r"[^A-Za-z0-9]+", "_", edit_key).strip("_")
        loci[locus_id] = {
            "reference_window": window,
            "spacer_offset": ENDO_SPACER_OFFSET,
            "context_bp": ENDO_CONTEXT_BP,
            "genome_build": "hg38",
            "chrom": chrom,
            "strand": strand,
            "spacer": spacer_g,
            "spacer_start_0": int(spacer_start_0),
            "pam": pam_obs,
            "edit_label": edit_key,
            "fig2b_title": title,
        }

        for mm, metrics in sites.items():
            if mm not in seq_blocks[edit_key]:
                raise RuntimeError(f"Missing sequence for {edit_key} {mm}")
            seq = seq_blocks[edit_key][mm]
            design_id = f"{locus_id}_{mm}"
            rows_out.append(
                {
                    "design_id": design_id,
                    "locus_id": locus_id,
                    "edit_label": edit_key,
                    "fig2b_title": title,
                    "mismatch": mm,
                    "spacer_rna": seq["spacer_rna"],
                    "spacer_rna_marked": seq["spacer_rna_marked"],
                    "spacer_genomic": spacer_g,
                    "pam": pam_obs,
                    "extension": extension,
                    "PBS_seq": pbs,
                    "RTS_seq": rtt,
                    "PBS_length": pbs_len,
                    "RTS_length": len(rtt),
                    "wide_target_74": wide,
                    "editing_efficiency": metrics["editing_efficiency"],
                    "indel_rate": metrics["indel_rate"],
                    "chrom": chrom,
                    "strand": strand,
                    "spacer_start_0": int(spacer_start_0),
                }
            )

    out_df = pd.DataFrame(rows_out).sort_values(["locus_id", "mismatch"]).reset_index(drop=True)
    out_df.to_csv(OUT_CSV, index=False)

    payload = {
        "description": (
            "Fei et al. Nat. Commun. 2025 Fig. 2b PE2 endogenous 200 bp sense windows "
            "(90+20+90) by exact genomic spacer match on local hg38."
        ),
        "genome_build": "hg38",
        "context_bp": ENDO_CONTEXT_BP,
        "spacer_offset": ENDO_SPACER_OFFSET,
        "loci": loci,
    }
    OUT_LOCI.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    n_st = int((out_df["mismatch"] == "ST").sum())
    n_mm = int((out_df["mismatch"] != "ST").sum())
    print(f"Wrote {OUT_CSV} ({len(out_df)} rows: {n_st} ST + {n_mm} mpegRNA)")
    print(f"Wrote {OUT_LOCI} ({len(loci)} loci)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
