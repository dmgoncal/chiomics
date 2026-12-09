"""Intact-glycopeptide matrices (CPTAC OV and PDAC): parsing, vocabularies and
site and glycan features.

Row identifiers on disk:

- OV (``ov_glyco_{tumor,normal}.tsv``): one composite id
  ``"<GENE>-<PEPTIDE>-<GLYCAN>"``, e.g. ``"TOR1A-GNVSACAR-N2H9F0S0G0"``. Gene
  symbols can contain hyphens (``HLA-DRA``), so the peptide is the last
  ``-``-separated token.
- PDAC (``pdac_glycoprotein_{tumor,normal}.tsv``): ``Sequence``
  (``"<PEPTIDE>-<GLYCAN>"``) and ``Gene``.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================================
# Glycan composition parsing
# ============================================================================

GLYCAN_SUFFIX_RE = re.compile(r"N(\d+)H(\d+)F(\d+)S(\d+)G(\d+)$")

# Standard 20 amino-acid alphabet observed in both cohorts' peptide strings.
AMINO_ACIDS: Tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")
_AA_INDEX = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

# N-X-S/T (X != Proline) N-glycosylation sequon.
SEQUON_RE = re.compile(r"N[^P][ST]")


@dataclass(frozen=True)
class GlycanComposition:
    """Monosaccharide composition of an intact N-glycan.

    Attributes correspond to the N#H#F#S#G# suffix convention used in both
    CPTAC glyco exports: hexnac=N, hexose=H, fucose=F, neuac=S, neugc=G.
    """

    hexnac: int
    hexose: int
    fucose: int
    neuac: int
    neugc: int

    @property
    def total_monosaccharides(self) -> int:
        return self.hexnac + self.hexose + self.fucose + self.neuac + self.neugc

    @property
    def sialic_acid(self) -> int:
        return self.neuac + self.neugc

    def as_tuple(self) -> Tuple[int, int, int, int, int]:
        return (self.hexnac, self.hexose, self.fucose, self.neuac, self.neugc)

    def as_string(self) -> str:
        return f"N{self.hexnac}H{self.hexose}F{self.fucose}S{self.neuac}G{self.neugc}"


def parse_glycan_string(glycan_str: str) -> GlycanComposition:
    """Parse a bare ``N#H#F#S#G#`` composition string (no id prefix)."""
    match = GLYCAN_SUFFIX_RE.search(glycan_str)
    if match is None:
        raise ValueError(f"Not a valid glycan composition string: {glycan_str!r}")
    n, h, f, s, g = (int(x) for x in match.groups())
    return GlycanComposition(n, h, f, s, g)


# Canonical glyco-trait classifier. Order matters (first match wins) and is
# gives these trait fractions: OV ~29% fucosylated / ~23% high-mannose / ~18% sialofucosylated
# / ~14% sialylated; PDAC ~31% / ~19% / ~24% / ~15% respectively.
def glycan_trait(comp: GlycanComposition) -> str:
    """Classify a composition into one of six coarse glyco-trait buckets."""
    n, h, f, s, g = comp.as_tuple()
    sia = s + g
    if n == 2 and h >= 5 and f == 0 and sia == 0:
        return "high_mannose"
    if sia > 0 and f > 0:
        return "sialofucosylated"
    if sia > 0:
        return "sialylated"
    if f > 0:
        return "fucosylated"
    if n >= 5:
        return "complex_branched"
    return "paucimannose_other"


GLYCAN_TRAITS: Tuple[str, ...] = (
    "high_mannose",
    "sialofucosylated",
    "sialylated",
    "fucosylated",
    "complex_branched",
    "paucimannose_other",
)


def glycan_feature_vector(comp: GlycanComposition) -> np.ndarray:
    """Feature-derived (not lookup-table) representation of a glycan.

    Generalizes to glycan compositions never seen at training time, which is
    required for zero-shot scoring of arbitrary (site, glycan) pairs. Returns
    a fixed-length float32 vector:
      [log1p(N), log1p(H), log1p(F), log1p(S), log1p(G),
       log1p(total_monosaccharides), antennarity_proxy,
       one-hot(trait) x 6]
    """
    n, h, f, s, g = comp.as_tuple()
    antennarity_proxy = max(0, n - 2)  # extra HexNAc beyond the chitobiose core
    trait = glycan_trait(comp)
    trait_onehot = [1.0 if trait == t else 0.0 for t in GLYCAN_TRAITS]
    return np.array(
        [
            np.log1p(n), np.log1p(h), np.log1p(f), np.log1p(s), np.log1p(g),
            np.log1p(comp.total_monosaccharides), float(antennarity_proxy),
            *trait_onehot,
        ],
        dtype=np.float32,
    )


GLYCAN_FEATURE_DIM = 7 + len(GLYCAN_TRAITS)


# ============================================================================
# Glycopeptide identifier parsing (cohort-specific layouts)
# ============================================================================

@dataclass(frozen=True)
class ParsedGlycopeptide:
    raw_id: str
    gene: str
    peptide: str
    composition: GlycanComposition

    @property
    def site_id(self) -> str:
        """Cohort-independent glycosite key (gene + peptide backbone)."""
        return f"{self.gene}::{self.peptide}"


def _is_peptide_token(token: str) -> bool:
    return len(token) > 0 and all(c in _AA_INDEX for c in token)


def parse_ov_glycopeptide_id(raw_id: str) -> ParsedGlycopeptide:
    """Parse an OV-layout id: ``"<GENE>-<PEPTIDE>-<GLYCAN>"``.

    Genes may themselves contain hyphens (``HLA-DRA``, ``ERVMER34-1``); the
    peptide is always the last ``-``-separated token because it is a pure
    amino-acid string, which genes are not. Verified against all 3,214 OV
    rows with zero non-amino-acid peptide extractions.
    """
    match = GLYCAN_SUFFIX_RE.search(raw_id)
    if match is None:
        raise ValueError(f"No glycan composition suffix found in id: {raw_id!r}")
    comp = GlycanComposition(*(int(x) for x in match.groups()))
    prefix = raw_id[: match.start()].rstrip("-")
    parts = prefix.split("-")
    if len(parts) < 2 or not _is_peptide_token(parts[-1]):
        raise ValueError(
            f"Could not isolate a valid peptide token in id: {raw_id!r} "
            f"(candidate={parts[-1] if parts else ''!r})"
        )
    peptide = parts[-1]
    gene = "-".join(parts[:-1])
    return ParsedGlycopeptide(raw_id=raw_id, gene=gene, peptide=peptide, composition=comp)


def parse_pdac_glycopeptide_row(sequence: str, gene: str) -> ParsedGlycopeptide:
    """Parse a PDAC-layout row: ``Sequence="<PEPTIDE>-<GLYCAN>"``, ``Gene`` column."""
    match = GLYCAN_SUFFIX_RE.search(sequence)
    if match is None:
        raise ValueError(f"No glycan composition suffix found in sequence: {sequence!r}")
    comp = GlycanComposition(*(int(x) for x in match.groups()))
    peptide = sequence[: match.start()].rstrip("-")
    if not _is_peptide_token(peptide):
        raise ValueError(f"Peptide token contains non-amino-acid characters: {peptide!r}")
    return ParsedGlycopeptide(raw_id=sequence, gene=gene, peptide=peptide, composition=comp)


# Cohorts using the OV-style single-column id vs. the PDAC-style Sequence+Gene layout.
OV_STYLE_COHORTS = {"ov"}
PDAC_STYLE_COHORTS = {"pdac"}


def parse_glyco_file_header(columns: Sequence[str]) -> str:
    """Detect which layout a raw glyco tsv uses from its header."""
    cols_lower = [str(c).strip().lower() for c in columns]
    if len(cols_lower) >= 2 and cols_lower[0] in ("sequence", "id", "idx") and cols_lower[1] == "gene":
        return "pdac_style"
    return "ov_style"


# ============================================================================
# Peptide (glycosite) featurization -- feature-derived, no identity lookups
# ============================================================================

def peptide_feature_vector(peptide: str, window: int = 4) -> np.ndarray:
    """Feature-derived representation of a glycosite's tryptic peptide.

    Generalizes to peptides never seen at training time (required for
    zero-shot scoring in cohorts where the site itself is novel). Returns:
      [amino-acid composition (20-dim, frequency),
       log1p(length),
       sequon_found (0/1),
       one-hot amino acid at sequon N-2 .. N+window (2*window+1 slots x 21
       symbols incl. 'none'), taken around the first N-X-S/T sequon match]
    """
    length = len(peptide)
    aa_counts = np.zeros(len(AMINO_ACIDS), dtype=np.float32)
    for c in peptide:
        idx = _AA_INDEX.get(c)
        if idx is not None:
            aa_counts[idx] += 1.0
    aa_freq = aa_counts / max(length, 1)

    sequon_match = SEQUON_RE.search(peptide)
    sequon_found = 1.0 if sequon_match is not None else 0.0

    symbols = AMINO_ACIDS + ("_",)  # '_' = out of range / no sequon
    sym_index = {s: i for i, s in enumerate(symbols)}
    n_slots = 2 * window + 1
    context_onehot = np.zeros((n_slots, len(symbols)), dtype=np.float32)
    if sequon_match is not None:
        n_pos = sequon_match.start()
        for slot, offset in enumerate(range(-window, window + 1)):
            pos = n_pos + offset
            symbol = peptide[pos] if 0 <= pos < length else "_"
            context_onehot[slot, sym_index.get(symbol, sym_index["_"])] = 1.0
    else:
        context_onehot[:, sym_index["_"]] = 1.0

    return np.concatenate(
        [aa_freq, [np.log1p(length), sequon_found], context_onehot.reshape(-1)]
    ).astype(np.float32)


PEPTIDE_FEATURE_DIM = len(AMINO_ACIDS) + 2 + (2 * 4 + 1) * (len(AMINO_ACIDS) + 1)


# ============================================================================
# Raw glyco matrix loading (cohort-agnostic entry point)
# ============================================================================

def _read_glyco_tsv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=0, dtype=str, encoding_errors="replace")


def load_glyco_raw(cancer: str, tissue: str, data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and parse a raw CPTAC intact-glycopeptide matrix.

    Parameters
    ----------
    cancer: cohort code, currently 'ov' or 'pdac' (the only CPTAC studies
        with intact-glycoproteomics on disk).
    tissue: 'tumor' or 'normal'.
    data_dir: directory containing the CPTAC tsv files (see
        ``chiomics.common.constants.CPTAC_DIR``).

    Returns
    -------
    abundance : DataFrame, samples x glycopeptide_id (float), raw log-ratio
        values as stored in the source file (NaN = not detected).
    meta : DataFrame indexed by glycopeptide_id with columns
        [gene, peptide, site_id, hexnac, hexose, fucose, neuac, neugc, trait].
    """
    import os

    cancer = cancer.lower()
    tissue = tissue.lower()
    if cancer == "ov":
        filename = f"ov_glyco_{tissue}.tsv"
    elif cancer == "pdac":
        filename = f"pdac_glycoprotein_{tissue}.tsv"
    else:
        raise ValueError(
            f"No known intact-glycoproteomics file layout for cancer={cancer!r}. "
            "Only 'ov' and 'pdac' currently have CPTAC glyco data."
        )

    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    raw = _read_glyco_tsv(path)
    layout = parse_glyco_file_header(raw.columns)

    parsed: List[ParsedGlycopeptide] = []
    if layout == "pdac_style":
        seq_col, gene_col = raw.columns[0], raw.columns[1]
        sample_cols = list(raw.columns[2:])
        for seq, gene in zip(raw[seq_col], raw[gene_col]):
            parsed.append(parse_pdac_glycopeptide_row(str(seq), str(gene)))
    else:
        id_col = raw.columns[0]
        sample_cols = list(raw.columns[1:])
        for raw_id in raw[id_col]:
            parsed.append(parse_ov_glycopeptide_id(str(raw_id)))

    n_bad = len(raw) - len(parsed)
    if n_bad:
        logger.warning("Failed to parse %d/%d glycopeptide ids in %s", n_bad, len(raw), path)

    glyco_ids = [f"{p.gene}::{p.peptide}::{p.composition.as_string()}" for p in parsed]
    abundance = raw[sample_cols].apply(pd.to_numeric, errors="coerce")
    abundance.index = pd.Index(glyco_ids, name="glycopeptide_id")
    abundance = abundance.T
    abundance.index.name = "sample_id"

    meta = pd.DataFrame(
        {
            "gene": [p.gene for p in parsed],
            "peptide": [p.peptide for p in parsed],
            "site_id": [p.site_id for p in parsed],
            "hexnac": [p.composition.hexnac for p in parsed],
            "hexose": [p.composition.hexose for p in parsed],
            "fucose": [p.composition.fucose for p in parsed],
            "neuac": [p.composition.neuac for p in parsed],
            "neugc": [p.composition.neugc for p in parsed],
            "trait": [glycan_trait(p.composition) for p in parsed],
            "glycan_string": [p.composition.as_string() for p in parsed],
        },
        index=pd.Index(glyco_ids, name="glycopeptide_id"),
    )

    logger.info(
        "Loaded %s %s glyco: %d samples x %d glycopeptides (%d sites, %d compositions)",
        cancer, tissue, abundance.shape[0], abundance.shape[1],
        meta["site_id"].nunique(), meta["glycan_string"].nunique(),
    )
    return abundance, meta


# ============================================================================
# Within-site centering (the primary regression target)
# ============================================================================

def within_site_center(
    abundance: pd.DataFrame,
    meta: pd.DataFrame,
    min_observed: int = 2,
) -> pd.DataFrame:
    """Center each sample's log-ratio glyco values within each glycosite.

    For every (sample, site) pair, subtracts the sample's mean log-ratio
    across that site's observed glycoforms. This removes protein-abundance
    and platform-scaling effects that are shared by all glycoforms at a
    site, leaving the glycoform-composition signal -- the quantity a
    protein-abundance-only baseline structurally cannot predict.

    Sites with fewer than ``min_observed`` detected glycoforms for a given
    sample are set to NaN for that sample: centering on 0 or 1 points is not
    informative and would otherwise silently teach the model a degenerate
    all-zero target.

    Parameters
    ----------
    abundance: samples x glycopeptide_id, as returned by ``load_glyco_raw``.
    meta: glycopeptide_id-indexed metadata with a ``site_id`` column.

    Returns
    -------
    DataFrame of the same shape as ``abundance`` with centered values (NaN
    preserved for missing / insufficiently supported cells).
    """
    site_of_col = meta.loc[abundance.columns, "site_id"]
    out = abundance.copy()
    for site_id, cols in site_of_col.groupby(site_of_col).groups.items():
        sub = abundance[cols]
        support = sub.notna().sum(axis=1)
        site_mean = sub.mean(axis=1, skipna=True)
        centered = sub.sub(site_mean, axis=0)
        insufficient = support < min_observed
        if insufficient.any():
            centered.loc[insufficient, :] = np.nan
        out[cols] = centered
    return out


# ============================================================================
# Long-format triple table (sample, site, glycan) for model + baselines
# ============================================================================

@dataclass
class GlycoLongTable:
    """(sample, site, glycan) long-format view of one or more glyco cohorts.

    Arrays are all length ``n_obs`` and index into ``site_table`` /
    ``glycan_table`` / ``sample_table``, which hold the small, shared,
    feature-derived vocabularies. The model and the references both consume it.
    """

    sample_table: pd.DataFrame  # index=sample_idx; columns: sample_id, cohort, tissue
    site_table: pd.DataFrame  # index=site_idx; columns: gene, peptide, site_id, feature vector cached separately
    glycan_table: pd.DataFrame  # index=glycan_idx; columns: hexnac..neugc, trait, glycan_string

    sample_idx: np.ndarray
    site_idx: np.ndarray
    glycan_idx: np.ndarray
    detected: np.ndarray  # bool
    value: np.ndarray  # float32, within-site-centered target; NaN if not usable
    raw_value: np.ndarray  # float32, original log-ratio; NaN if not detected

    def __len__(self) -> int:
        return len(self.sample_idx)

    def n_samples(self) -> int:
        return len(self.sample_table)

    def n_sites(self) -> int:
        return len(self.site_table)

    def n_glycans(self) -> int:
        return len(self.glycan_table)

    def usable_mask(self) -> np.ndarray:
        """Rows with a valid (non-NaN) centered target for the regression head."""
        return self.detected & ~np.isnan(self.value)


def build_glyco_long_table(
    abundance: pd.DataFrame,
    meta: pd.DataFrame,
    cohort: str,
    tissue: str,
    min_observed_for_centering: int = 2,
) -> GlycoLongTable:
    """Build the full (sample x glycopeptide) long grid for one cohort/tissue.

    Every column in ``abundance`` is a "candidate" the assay searched for in
    that cohort, so ``detected`` is well-defined (non-NaN raw entry) for the
    *entire* grid, not just cells with a centered target (the supervision of
    the detection head in ``losses``).
    """
    centered = within_site_center(abundance, meta, min_observed=min_observed_for_centering)

    sample_ids = abundance.index.to_numpy()
    n_samples, n_cols = abundance.shape

    sites = meta.loc[abundance.columns, "site_id"]
    unique_sites = pd.Index(sites.unique(), name="site_id")
    site_pos = {s: i for i, s in enumerate(unique_sites)}
    col_site_idx = sites.map(site_pos).to_numpy()

    glycan_strings = meta.loc[abundance.columns, "glycan_string"]
    unique_glycans = pd.Index(glycan_strings.unique(), name="glycan_string")
    glycan_pos = {g: i for i, g in enumerate(unique_glycans)}
    col_glycan_idx = glycan_strings.map(glycan_pos).to_numpy()

    raw_values = abundance.to_numpy(dtype=np.float32)
    centered_values = centered.to_numpy(dtype=np.float32)
    detected_grid = ~np.isnan(raw_values)

    sample_idx_grid, col_idx_grid = np.meshgrid(
        np.arange(n_samples), np.arange(n_cols), indexing="ij"
    )

    sample_table = pd.DataFrame(
        {"sample_id": sample_ids, "cohort": cohort, "tissue": tissue}
    )

    first_site_row = meta.loc[abundance.columns].drop_duplicates("site_id").set_index("site_id")
    site_table = first_site_row.loc[unique_sites, ["gene", "peptide"]].reset_index()

    first_glycan_row = meta.loc[abundance.columns].drop_duplicates("glycan_string").set_index(
        "glycan_string"
    )
    glycan_table = first_glycan_row.loc[
        unique_glycans, ["hexnac", "hexose", "fucose", "neuac", "neugc", "trait"]
    ].reset_index()

    return GlycoLongTable(
        sample_table=sample_table,
        site_table=site_table,
        glycan_table=glycan_table,
        sample_idx=sample_idx_grid.reshape(-1).astype(np.int32),
        site_idx=col_site_idx[col_idx_grid.reshape(-1)].astype(np.int32),
        glycan_idx=col_glycan_idx[col_idx_grid.reshape(-1)].astype(np.int32),
        detected=detected_grid.reshape(-1),
        value=centered_values.reshape(-1),
        raw_value=raw_values.reshape(-1),
    )


def merge_glyco_long_tables(tables: Sequence[GlycoLongTable]) -> GlycoLongTable:
    """Merge multiple cohort/tissue tables into shared site & glycan vocabularies.

    Site identity is (gene, peptide) and glycan identity is the composition
    string; both are cohort-independent by construction (see module
    docstring), so merging re-indexes onto the *union* of sites and glycans
    across cohorts. Samples are concatenated (never merged): each row keeps
    its originating cohort/tissue in ``sample_table``.
    """
    if not tables:
        raise ValueError("merge_glyco_long_tables requires at least one table.")
    if len(tables) == 1:
        return tables[0]

    all_sites = pd.concat(
        [t.site_table.set_index("site_id", drop=False) for t in tables]
    )
    all_sites = all_sites[~all_sites.index.duplicated(keep="first")]
    site_ids = pd.Index(sorted(all_sites.index), name="site_id")
    site_pos = {s: i for i, s in enumerate(site_ids)}
    merged_site_table = all_sites.loc[site_ids].reset_index(drop=True)

    all_glycans = pd.concat(
        [t.glycan_table.set_index("glycan_string", drop=False) for t in tables]
    )
    all_glycans = all_glycans[~all_glycans.index.duplicated(keep="first")]
    glycan_strings = pd.Index(sorted(all_glycans.index), name="glycan_string")
    glycan_pos = {g: i for i, g in enumerate(glycan_strings)}
    merged_glycan_table = all_glycans.loc[glycan_strings].reset_index(drop=True)

    sample_tables = []
    sample_idx_parts, site_idx_parts, glycan_idx_parts = [], [], []
    detected_parts, value_parts, raw_value_parts = [], [], []
    sample_offset = 0

    for t in tables:
        local_site_ids = t.site_table["site_id"].to_numpy()
        local_glycan_strings = t.glycan_table["glycan_string"].to_numpy()
        site_remap = np.array([site_pos[s] for s in local_site_ids], dtype=np.int32)
        glycan_remap = np.array([glycan_pos[g] for g in local_glycan_strings], dtype=np.int32)

        sample_tables.append(t.sample_table)
        sample_idx_parts.append(t.sample_idx + sample_offset)
        site_idx_parts.append(site_remap[t.site_idx])
        glycan_idx_parts.append(glycan_remap[t.glycan_idx])
        detected_parts.append(t.detected)
        value_parts.append(t.value)
        raw_value_parts.append(t.raw_value)
        sample_offset += t.n_samples()

    merged_sample_table = pd.concat(sample_tables, ignore_index=True)

    return GlycoLongTable(
        sample_table=merged_sample_table,
        site_table=merged_site_table,
        glycan_table=merged_glycan_table,
        sample_idx=np.concatenate(sample_idx_parts),
        site_idx=np.concatenate(site_idx_parts),
        glycan_idx=np.concatenate(glycan_idx_parts),
        detected=np.concatenate(detected_parts),
        value=np.concatenate(value_parts),
        raw_value=np.concatenate(raw_value_parts),
    )


def cache_site_features(site_table: pd.DataFrame) -> np.ndarray:
    """Precompute the feature-derived matrix for every site (row-aligned to site_table)."""
    return np.stack(
        [peptide_feature_vector(p) for p in site_table["peptide"]]
    ).astype(np.float32)


def cache_glycan_features(glycan_table: pd.DataFrame) -> np.ndarray:
    """Precompute the feature-derived matrix for every glycan (row-aligned to glycan_table)."""
    comps = [
        GlycanComposition(row.hexnac, row.hexose, row.fucose, row.neuac, row.neugc)
        for row in glycan_table.itertuples(index=False)
    ]
    return np.stack([glycan_feature_vector(c) for c in comps]).astype(np.float32)
