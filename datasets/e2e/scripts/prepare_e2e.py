#!/usr/bin/env python3
"""Build Starcode/StarcodeV inputs from the E2E nanopore archive (Zenodo 10943282).

usage: prepare_e2e.py clustered_read_segments.tar.gz OUTDIR [--trim-bin ./trim_primers]

The archive comes from Zenodo record 10943282 (Sokolovskii and Welter, 2024,
CC BY 4.0). download_e2e.sh downloads and checks the archive and builds
the trimming tool; to build the tool by hand, run
    gcc -O2 -o trim_primers trim_primers.c

For each of the four conditions (basecaller x quality filter) the script reads
every file group (0, 1, 2) and both strands and writes, per subset size:

  e2e_<cond>_<pct>.in        reads as published, one sequence per line
  e2e_<cond>_<pct>_trim.in   the same reads in the same order, primers removed
  e2e_<cond>_<pct>.labels    one integer label per read (same order, shared)
  meta_<cond>.json           unit counts, empty units, strand and primer facts

A "unit" is the set of reads for one designed oligo on one strand. The backward
folder holds reads in reverse-complement orientation (its reference is the
reverse complement of the forward one), so each oligo gives two units that can
never merge. Reads are not re-oriented. Units are shuffled with
random.Random(2026) and the first pct per mille are taken, mirroring the
Microsoft subsets; empty units stay in the shuffle and simply contribute no
reads. Sizes: 0010, 0025, 0050, 0125, 0250, 0500, 0750, 1000 (per mille).

The thesis evaluates the hac_q8 and fast_q8 conditions on the untrimmed
reads (e2e_<cond>_<pct>.in). The qlow conditions and the *_trim.in files were
used only for the supplementary results in Appendix E.
"""
import io, json, os, random, re, subprocess, sys, tarfile

PCTS = ["0010", "0025", "0050", "0125", "0250", "0500", "0750", "1000"]
COND = {("false", "true"): "fast_q8", ("false", "false"): "fast_qlow",
        ("true", "true"): "hac_q8", ("true", "false"): "hac_qlow"}


def read_ref(text):
    return [l.strip() for l in text.replace("\r", "").split("\n")
            if l.strip() and not l.startswith(">")]


def read_blocks(text, n_refs):
    blocks = re.split(r"\n?=+\n", text.replace("\r", ""))
    if blocks and blocks[0].strip() == "" and len(blocks) == n_refs + 1:
        blocks = blocks[1:]
    if len(blocks) != n_refs:
        raise SystemExit(f"block count {len(blocks)} != reference count {n_refs}")
    return [[l.strip() for l in b.split("\n") if l.strip()] for b in blocks]


def load_conditions(archive):
    """Return {cond: {'units': [(file, strand, idx, p5, p3, reads)], ...}}."""
    out = {}
    with tarfile.open(archive, "r|*") as outer:
        for m in outer:
            if not m.isfile():
                continue
            mt = re.match(r"file-(\d)_acc-(true|false)_passQ-(true|false)\.tar\.gz$",
                          os.path.basename(m.name))
            if not mt:
                continue
            f, acc, q = int(mt.group(1)), mt.group(2), mt.group(3)
            cond = COND[(acc, q)]
            inner = tarfile.open(fileobj=io.BytesIO(outer.extractfile(m).read()), mode="r:*")
            data = {x.name: inner.extractfile(x).read().decode()
                    for x in inner.getmembers() if x.isfile()}
            for strand in ("forward", "backward"):
                rx = [n for n in data if "RX__" in n and n.endswith(f"{strand}_.txt")]
                if len(rx) != 1:
                    raise SystemExit(f"{m.name}: expected one RX file for {strand}")
                refs = read_ref(data[rx[0].replace("RX__", "TX__")])
                reads = read_blocks(data[rx[0]], len(refs))
                p5s, p3s = {r[:20] for r in refs}, {r[-20:] for r in refs}
                if len(p5s) != 1 or len(p3s) != 1:
                    raise SystemExit(f"{m.name} {strand}: primers are not unique")
                u = out.setdefault(cond, {"units": []})["units"]
                for i, rr in enumerate(reads):
                    u.append((f, strand[0].upper(), i, next(iter(p5s)), next(iter(p3s)), rr))
            print("loaded", m.name, flush=True)
    return out


def trim_group(trim_bin, p5, p3, reads):
    r = subprocess.run([trim_bin, p5, p3], input="\n".join(reads) + "\n",
                       capture_output=True, text=True, check=True)
    out = r.stdout.split("\n")[:-1]
    if len(out) != len(reads):
        raise SystemExit("trim_primers changed the number of reads")
    fb = int(re.search(r"fallback=(\d+)", r.stderr).group(1))
    return out, fb


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    archive, outdir = sys.argv[1], sys.argv[2]
    trim_bin = sys.argv[sys.argv.index("--trim-bin") + 1] if "--trim-bin" in sys.argv else "./trim_primers"
    os.makedirs(outdir, exist_ok=True)
    conds = load_conditions(archive)
    for cond, d in sorted(conds.items()):
        units = d["units"]
        order = list(range(len(units)))
        random.Random(2026).shuffle(order)
        meta = {"condition": cond, "units_total": len(units),
                "units_empty": sum(1 for u in units if not u[5]),
                "reads_total": sum(len(u[5]) for u in units), "subsets": {}}
        alpha_bad = 0
        for pct in PCTS:
            take = order[: round(len(order) * int(pct) / 1000)]
            lab, raw, trim, fallbacks, nonempty = [], [], [], 0, 0
            by_group = {}
            for rank, ui in enumerate(take):
                f, s, i, p5, p3, rr = units[ui]
                if rr:
                    nonempty += 1
                for r in rr:
                    lab.append(ui)
                    raw.append(r)
                    by_group.setdefault((p5, p3), []).append(len(raw) - 1)
            trim = [None] * len(raw)
            for (p5, p3), idx in by_group.items():
                tr, fb = trim_group(trim_bin, p5, p3, [raw[k] for k in idx])
                fallbacks += fb
                for k, t in zip(idx, tr):
                    trim[k] = t
            alpha_bad = sum(1 for r in raw if not re.fullmatch("[ACGT]+", r))
            base = os.path.join(outdir, f"e2e_{cond}_{pct}")
            open(base + ".in", "w").write("\n".join(raw) + "\n")
            open(base + "_trim.in", "w").write("\n".join(trim) + "\n")
            open(base + ".labels", "w").write("\n".join(map(str, lab)) + "\n")
            meta["subsets"][pct] = {"units": len(take), "units_nonempty": nonempty,
                                    "reads": len(raw), "trim_fallback": fallbacks,
                                    "reads_non_acgt": alpha_bad,
                                    "len_raw_min_max": [min(map(len, raw)), max(map(len, raw))],
                                    "len_trim_min_max": [min(map(len, trim)), max(map(len, trim))]}
            print(cond, pct, meta["subsets"][pct], flush=True)
        json.dump(meta, open(os.path.join(outdir, f"meta_{cond}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
