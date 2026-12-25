#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace orthocrest {

inline constexpr uint8_t AA_ALPHABET = 21; // 0..19 standard AAs, 20 = X/unknown
inline constexpr uint8_t AA_UNKNOWN = 20;
inline constexpr int32_t GAP_OPEN = 11;    // gap of length k costs GAP_OPEN + k * GAP_EXT
inline constexpr int32_t GAP_EXT = 1;
inline constexpr uint32_t SEQ_PAD = 64;    // zero-padding after each sequence for safe SIMD loads

struct Protein {
    uint32_t id = 0;           // index in Dataset::proteins (sorted by species, then name)
    uint32_t rep_id = 0;       // canonical representative id within same species (== id if representative)
    uint16_t species = 0;      // index in Dataset::species_names (sorted .faa basename)
    uint16_t flags = 0;        // bit 0: has_duplicates
    uint32_t offset = 0;       // byte offset into seq_pool / mask_pool / comp_bias_pool
    uint32_t prefix_offset = 0;// offset into self_prefix_pool (length + 1 ints per protein)
    uint32_t length = 0;       // sequence length in residues
    uint32_t info_length = 0;  // number of unmasked informative residues
    int32_t self_score = 0;    // sum of BLOSUM62(a, a) across full sequence
    int32_t info_self_score = 0; // sum of BLOSUM62(a, a) across unmasked residues
    std::string name;          // globally unique protein identifier
};

struct Dataset {
    std::vector<std::string> species_names;
    std::vector<Protein> proteins;          // sorted by (species, name)
    std::vector<uint32_t> species_offsets;  // size = species_names.size() + 1
    std::vector<uint32_t> unique_reps;      // sorted protein ids where rep_id == id
    std::vector<uint32_t> rep_rank;         // size = proteins.size(); maps rep protein id -> index in unique_reps (UINT32_MAX if non-rep)
    std::vector<uint8_t> seq_pool;          // encoded 0..20 with SEQ_PAD bytes after each seq
    std::vector<uint8_t> mask_pool;         // 1 = low-complexity masked, 0 = informative
    std::vector<int8_t> comp_bias_pool;     // position-local composition correction * 2 (int8)
    std::vector<int32_t> self_prefix_pool;  // prefix sums of BLOSUM62(a, a)
    std::vector<uint64_t> species_residues; // sum of lengths of all proteins in each species
    uint64_t total_residues = 0;

    inline int32_t interval_self_score(uint32_t pid, uint32_t beg, uint32_t end) const {
        const auto& p = proteins[pid];
        if (beg >= end || beg >= p.length) return 0;
        if (end > p.length) end = p.length;
        return self_prefix_pool[p.prefix_offset + end] - self_prefix_pool[p.prefix_offset + beg];
    }
};

// Canonical undirected alignment record between two representative proteins (x < y).
struct Aln {
    uint32_t x = 0;
    uint32_t y = 0;
    int32_t score = 0;         // composition-corrected local affine-gap score S*
    int32_t raw_score = 0;     // uncorrected BLOSUM62 local affine-gap score S
    float evalue = 1e9f;       // conservative max(E_{x->sp(y)}, E_{y->sp(x)})
    float dist = 5.0f;         // evolutionary distance estimate from score vs self-score
    uint16_t xb = 0;           // 0-based inclusive start on x (clamped to 65535)
    uint16_t xe = 0;           // 0-based exclusive end on x (clamped to 65535)
    uint16_t yb = 0;           // 0-based inclusive start on y (clamped to 65535)
    uint16_t ye = 0;           // 0-based exclusive end on y (clamped to 65535)
    uint16_t aligned_len = 0;  // aligned residue pairs (non-gap columns)
    uint16_t identical = 0;    // exact amino-acid matches
    uint64_t mask_x = 0;       // 64-bit binned aligned-position footprint on x
    uint64_t mask_y = 0;       // 64-bit binned aligned-position footprint on y
};

struct SearchStats {
    bool exhaustive = false;
    uint64_t total_dp_cells = 0;
    uint64_t seed_pairs_checked = 0;
    uint64_t candidates_scored = 0;
    uint64_t alignments_kept = 0;
    double parse_s = 0.0;
    double index_s = 0.0;
    double filter_s = 0.0;
    double align_s = 0.0;
    double closure_s = 0.0;
};

struct AlignDetail {
    int32_t score = 0;
    int32_t raw_score = 0;
    uint32_t xb = 0, xe = 0, yb = 0, ye = 0;
    uint32_t aligned_len = 0;
    uint32_t identical = 0;
    uint64_t mask_x = 0;
    uint64_t mask_y = 0;
    // Matched residue coordinate pairs (pos_x, pos_y) in increasing order if requested
    std::vector<std::pair<uint32_t, uint32_t>> trace;
};

// Position-specific score matrix for Stage 4c profile realignment and Stage 5 rescue.
struct Profile {
    uint32_t length = 0;
    // Flattened [col * AA_ALPHABET + aa], integer BLOSUM62-scale scores
    std::vector<int16_t> scores;
    // Per-column self score (expected score of consensus/self match)
    std::vector<int32_t> col_self;
    int32_t total_self = 0;
};

struct ProfileHit {
    int32_t score = 0;
    float evalue = 1e9f;
    uint32_t seq_beg = 0, seq_end = 0;
    uint32_t prof_beg = 0, prof_end = 0;
    uint32_t aligned_len = 0;
    uint64_t seq_mask = 0;
    // For each profile column c in [0, prof.length), seq residue index mapped to c, or -1 if gap
    std::vector<int32_t> prof_to_seq;
};

// Substitution table (implemented in align.cpp)
extern const int8_t BLOSUM62[AA_ALPHABET][AA_ALPHABET];
extern const double AA_BG_FREQ[20];
uint8_t encode_aa(char c);
char decode_aa(uint8_t a);
uint64_t compute_footprint_mask(uint32_t beg, uint32_t end, uint32_t seq_len);
float compute_evalue(int32_t score, uint32_t qlen, uint64_t db_residues);
float compute_aln_distance(int32_t score, int32_t self_x, int32_t self_y, uint32_t aligned_len);

// Stage 1 API (implemented by Codex in io.cpp, align.cpp, search.cpp)
Dataset load_proteome_tar(const std::string& tar_path, int threads, double* parse_s = nullptr);
AlignDetail align_pair_exact(const Dataset& ds, uint32_t x, uint32_t y, bool use_comp_bias, bool need_trace);
ProfileHit align_seq_to_profile(const Dataset& ds, uint32_t pid, const Profile& prof, uint64_t db_residues, bool need_trace);
std::vector<Aln> run_stage1_search(const Dataset& ds, int threads, SearchStats* stats = nullptr);

// Stages 2-5 API (implemented by Claude in calibrate.cpp, graph.cpp, tree_dp.cpp, rescue.cpp)
// Returns group_id (0..G-1) for every protein in ds.proteins (including non-representative duplicates).
std::vector<uint32_t> infer_orthogroups(const Dataset& ds, const std::vector<Aln>& alignments, int threads);

} // namespace orthocrest
