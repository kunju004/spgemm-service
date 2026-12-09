#include "spgemm/kernel.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace spgemm {

const char* accumulator_name(Accumulator a) noexcept {
  switch (a) {
    case Accumulator::kDense: return "dense";
    case Accumulator::kHash: return "hash";
    case Accumulator::kSortedList: return "sorted_list";
  }
  return "?";
}

bool parse_accumulator(const std::string& s, Accumulator* out) noexcept {
  if (s == "dense") { *out = Accumulator::kDense; return true; }
  if (s == "hash") { *out = Accumulator::kHash; return true; }
  if (s == "sorted_list" || s == "sorted") { *out = Accumulator::kSortedList; return true; }
  return false;
}

offset_t count_products_fast(const CsrMatrix& A, const CsrMatrix& B) {
  offset_t total = 0;
  for (offset_t p = 0; p < A.nnz(); ++p) total += B.row_nnz(A.col_idx[static_cast<std::size_t>(p)]);
  return total;
}

offset_t row_work(const CsrMatrix& A, const CsrMatrix& B, index_t i) noexcept {
  offset_t w = 0;
  for (offset_t p = A.row_ptr[static_cast<std::size_t>(i)]; p < A.row_ptr[static_cast<std::size_t>(i) + 1]; ++p)
    w += B.row_nnz(A.col_idx[static_cast<std::size_t>(p)]);
  return w;
}

// ---------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------
namespace {
constexpr std::size_t kAlign = 64;  // one cache line

// 64-byte-aligned buffer.  Alignment matters for the dense accumulator: an
// unaligned array makes a hot slot straddle two cache lines, so one store
// touches two lines.  Stage 7 measures whether it is worth the extra code.
template <class T>
struct AlignedBuf {
  T* data = nullptr;
  std::size_t n = 0;
  std::uint64_t allocs = 0;

  void ensure(std::size_t want, bool zero) {
    if (n >= want) return;
    std::free(data);
    const std::size_t bytes = ((want * sizeof(T) + kAlign - 1) / kAlign) * kAlign;
    data = static_cast<T*>(std::aligned_alloc(kAlign, bytes));
    if (!data) throw std::bad_alloc();
    n = bytes / sizeof(T);
    ++allocs;
    if (zero) std::memset(data, 0, bytes);
  }
  ~AlignedBuf() { std::free(data); }
  AlignedBuf() = default;
  AlignedBuf(const AlignedBuf&) = delete;
  AlignedBuf& operator=(const AlignedBuf&) = delete;
};

struct HashSlot {
  index_t col;
  value_t val;
};

}  // namespace

struct Workspace::Impl {
  // dense
  AlignedBuf<value_t> acc;
  AlignedBuf<unsigned char> occupied;
  std::vector<index_t> touched;
  // hash
  AlignedBuf<HashSlot> table;
  std::size_t table_mask = 0;
  // sorted-list merge (ping-pong buffers)
  std::vector<index_t> cur_c, nxt_c;
  std::vector<value_t> cur_v, nxt_v;
  // blocking cursors
  std::vector<offset_t> cursor;
  // arena for the output (Stage 7)
  std::vector<index_t> arena_c;
  std::vector<value_t> arena_v;
  std::uint64_t extra_allocs = 0;
};

Workspace::Workspace() : p_(new Impl) {}
Workspace::~Workspace() = default;
Workspace::Workspace(Workspace&&) noexcept = default;
Workspace& Workspace::operator=(Workspace&&) noexcept = default;

std::size_t Workspace::bytes() const noexcept {
  const Impl& i = *p_;
  return i.acc.n * sizeof(value_t) + i.occupied.n + i.touched.capacity() * sizeof(index_t) +
         i.table.n * sizeof(HashSlot) + (i.cur_c.capacity() + i.nxt_c.capacity()) * sizeof(index_t) +
         (i.cur_v.capacity() + i.nxt_v.capacity()) * sizeof(value_t) + i.cursor.capacity() * sizeof(offset_t) +
         i.arena_c.capacity() * sizeof(index_t) + i.arena_v.capacity() * sizeof(value_t);
}

std::uint64_t Workspace::allocations() const noexcept {
  const Impl& i = *p_;
  return i.acc.allocs + i.occupied.allocs + i.table.allocs + i.extra_allocs;
}

struct WorkspaceAccess {
  static Workspace::Impl& of(Workspace& w) { return *w.p_; }
};

// ---------------------------------------------------------------------------
// Output builder: either plain vectors, or a reused arena (Stage 7)
// ---------------------------------------------------------------------------
namespace {

struct Out {
  std::vector<index_t>* c;
  std::vector<value_t>* v;
  inline void push(index_t col, value_t val) { c->push_back(col); v->push_back(val); }
  inline offset_t size() const { return static_cast<offset_t>(c->size()); }
};

inline void prefetch_row(const index_t* col, const value_t* val, offset_t p) {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(col + p, 0, 1);
  __builtin_prefetch(val + p, 0, 1);
#else
  (void)col; (void)val; (void)p;
#endif
}

// --- dense accumulator, one output row -------------------------------------
inline void row_dense(const CsrMatrix& A, const CsrMatrix& B, index_t i, Workspace::Impl& w, Out& out,
                      index_t lo, index_t hi, bool prefetch) {
  const offset_t* a_ptr = A.row_ptr.data();
  const index_t* a_col = A.col_idx.data();
  const value_t* a_val = A.vals.data();
  const offset_t* b_ptr = B.row_ptr.data();
  const index_t* b_col = B.col_idx.data();
  const value_t* b_val = B.vals.data();
  value_t* acc = w.acc.data;
  unsigned char* occ = w.occupied.data;
  w.touched.clear();
  const bool blocked = hi - lo < B.cols;
  const index_t base = blocked ? lo : 0;

  std::size_t t = 0;
  for (offset_t p = a_ptr[i]; p < a_ptr[i + 1]; ++p, ++t) {
    const index_t k = a_col[p];
    const value_t a = a_val[p];
    offset_t q = blocked ? w.cursor[t] : b_ptr[k];
    const offset_t qe = b_ptr[k + 1];
    if (prefetch && p + 1 < a_ptr[i + 1]) prefetch_row(b_col, b_val, b_ptr[a_col[p + 1]]);
    for (; q < qe; ++q) {
      const index_t j = b_col[q];
      if (blocked && j >= hi) break;
      const index_t s = j - base;
      if (!occ[s]) { occ[s] = 1; w.touched.push_back(s); }
      acc[s] += a * b_val[q];
    }
    if (blocked) w.cursor[t] = q;
  }
  std::sort(w.touched.begin(), w.touched.end());
  for (const index_t s : w.touched) {
    if (acc[s] != 0.0) out.push(s + base, acc[s]);  // scipy drops exact zero sums
    acc[s] = 0.0;
    occ[s] = 0;
  }
}

// --- hash accumulator, one output row ---------------------------------------
inline void row_hash(const CsrMatrix& A, const CsrMatrix& B, index_t i, Workspace::Impl& w, Out& out,
                     index_t lo, index_t hi, bool prefetch) {
  const offset_t* a_ptr = A.row_ptr.data();
  const index_t* a_col = A.col_idx.data();
  const value_t* a_val = A.vals.data();
  const offset_t* b_ptr = B.row_ptr.data();
  const index_t* b_col = B.col_idx.data();
  const value_t* b_val = B.vals.data();
  const bool blocked = hi - lo < B.cols;

  // Size the table at >= 2x the row's work, rounded up to a power of two, so the
  // load factor stays below 0.5 and linear probing stays short.
  offset_t work = 0;
  std::size_t t = 0;
  for (offset_t p = a_ptr[i]; p < a_ptr[i + 1]; ++p) work += b_ptr[a_col[p] + 1] - b_ptr[a_col[p]];
  if (work == 0) return;
  std::size_t cap = 4;
  while (cap < static_cast<std::size_t>(work) * 2) cap <<= 1;
  if (w.table.n < cap) { w.table.ensure(cap, false); }
  const std::size_t mask = cap - 1;
  HashSlot* tab = w.table.data;
  for (std::size_t s = 0; s <= mask; ++s) tab[s].col = -1;
  w.touched.clear();

  for (offset_t p = a_ptr[i]; p < a_ptr[i + 1]; ++p, ++t) {
    const index_t k = a_col[p];
    const value_t a = a_val[p];
    offset_t q = blocked ? w.cursor[t] : b_ptr[k];
    const offset_t qe = b_ptr[k + 1];
    if (prefetch && p + 1 < a_ptr[i + 1]) prefetch_row(b_col, b_val, b_ptr[a_col[p + 1]]);
    for (; q < qe; ++q) {
      const index_t j = b_col[q];
      if (blocked && j >= hi) break;
      // Fibonacci hashing: multiply by 2^32/phi and keep the high bits.  Cheap,
      // and it spreads the sequential column indices that SpGEMM produces.
      std::size_t h = (static_cast<std::uint32_t>(j) * 2654435761u) & mask;
      for (;;) {
        if (tab[h].col == j) { tab[h].val += a * b_val[q]; break; }
        if (tab[h].col < 0) { tab[h].col = j; tab[h].val = a * b_val[q]; w.touched.push_back(static_cast<index_t>(h)); break; }
        h = (h + 1) & mask;
      }
    }
    if (blocked) w.cursor[t] = q;
  }
  // Collect, then sort by column to restore canonical order.
  std::vector<index_t>& idx = w.touched;
  std::sort(idx.begin(), idx.end(), [tab](index_t x, index_t y) { return tab[x].col < tab[y].col; });
  for (const index_t s : idx)
    if (tab[s].val != 0.0) out.push(tab[s].col, tab[s].val);
}

// --- sorted-list accumulator, one output row --------------------------------
inline void row_sorted(const CsrMatrix& A, const CsrMatrix& B, index_t i, Workspace::Impl& w, Out& out,
                       index_t lo, index_t hi, bool prefetch) {
  const offset_t* a_ptr = A.row_ptr.data();
  const index_t* a_col = A.col_idx.data();
  const value_t* a_val = A.vals.data();
  const offset_t* b_ptr = B.row_ptr.data();
  const index_t* b_col = B.col_idx.data();
  const value_t* b_val = B.vals.data();
  const bool blocked = hi - lo < B.cols;
  (void)prefetch;

  w.cur_c.clear(); w.cur_v.clear();
  std::size_t t = 0;
  for (offset_t p = a_ptr[i]; p < a_ptr[i + 1]; ++p, ++t) {
    const index_t k = a_col[p];
    const value_t a = a_val[p];
    offset_t q = blocked ? w.cursor[t] : b_ptr[k];
    const offset_t qe = b_ptr[k + 1];
    offset_t qstart = q;
    while (q < qe && !(blocked && b_col[q] >= hi)) ++q;
    const offset_t qend = q;
    if (blocked) w.cursor[t] = q;
    if (qend == qstart) continue;
    // Merge the sorted slice [qstart,qend) of row k into the sorted running row.
    w.nxt_c.clear(); w.nxt_v.clear();
    std::size_t x = 0;
    offset_t y = qstart;
    while (x < w.cur_c.size() && y < qend) {
      if (w.cur_c[x] < b_col[y]) { w.nxt_c.push_back(w.cur_c[x]); w.nxt_v.push_back(w.cur_v[x]); ++x; }
      else if (b_col[y] < w.cur_c[x]) { w.nxt_c.push_back(b_col[y]); w.nxt_v.push_back(a * b_val[y]); ++y; }
      else { w.nxt_c.push_back(w.cur_c[x]); w.nxt_v.push_back(w.cur_v[x] + a * b_val[y]); ++x; ++y; }
    }
    for (; x < w.cur_c.size(); ++x) { w.nxt_c.push_back(w.cur_c[x]); w.nxt_v.push_back(w.cur_v[x]); }
    for (; y < qend; ++y) { w.nxt_c.push_back(b_col[y]); w.nxt_v.push_back(a * b_val[y]); }
    w.cur_c.swap(w.nxt_c);
    w.cur_v.swap(w.nxt_v);
  }
  for (std::size_t s = 0; s < w.cur_c.size(); ++s)
    if (w.cur_v[s] != 0.0) out.push(w.cur_c[s], w.cur_v[s]);
}

}  // namespace

CsrMatrix multiply(const CsrMatrix& A, const CsrMatrix& B, Workspace& ws, const KernelConfig& cfg) {
  if (A.cols != B.rows) throw std::invalid_argument("multiply: A.cols != B.rows");
  Workspace::Impl& w = WorkspaceAccess::of(ws);

  const index_t width = cfg.block_cols > 0 ? std::min(cfg.block_cols, B.cols) : B.cols;
  if (cfg.acc == Accumulator::kDense && B.cols > 0) {
    w.acc.ensure(static_cast<std::size_t>(width), true);
    w.occupied.ensure(static_cast<std::size_t>(width), true);
  }
  index_t max_row = 0;
  for (index_t i = 0; i < A.rows; ++i) max_row = std::max(max_row, A.row_nnz(i));
  if (w.cursor.size() < static_cast<std::size_t>(max_row)) {
    w.cursor.resize(static_cast<std::size_t>(max_row));
    ++w.extra_allocs;
  }

  CsrMatrix C(A.rows, B.cols);
  std::vector<index_t>* cbuf = &C.col_idx;
  std::vector<value_t>* vbuf = &C.vals;
  if (cfg.arena) {  // Stage 7: reuse one buffer across requests instead of growing a fresh vector
    w.arena_c.clear();
    w.arena_v.clear();
    cbuf = &w.arena_c;
    vbuf = &w.arena_v;
  } else {
    const offset_t products = count_products_fast(A, B);
    const offset_t cap = std::min<offset_t>(products, offset_t{1} << 25);
    C.col_idx.reserve(static_cast<std::size_t>(cap));
    C.vals.reserve(static_cast<std::size_t>(cap));
  }
  Out out{cbuf, vbuf};

  const index_t panels = cfg.block_cols > 0 ? (B.cols + width - 1) / std::max<index_t>(width, 1) : 1;
  for (index_t i = 0; i < A.rows; ++i) {
    if (cfg.block_cols > 0) {
      // Reset each A-nonzero's cursor to the start of its B row; the cursors then
      // advance monotonically across panels, so every B entry is still visited once.
      std::size_t t = 0;
      for (offset_t p = A.row_ptr[static_cast<std::size_t>(i)]; p < A.row_ptr[static_cast<std::size_t>(i) + 1]; ++p, ++t)
        w.cursor[t] = B.row_ptr[static_cast<std::size_t>(A.col_idx[static_cast<std::size_t>(p)])];
    }
    for (index_t pan = 0; pan < panels; ++pan) {
      const index_t lo = cfg.block_cols > 0 ? pan * width : 0;
      const index_t hi = cfg.block_cols > 0 ? std::min<index_t>(lo + width, B.cols) : B.cols;
      switch (cfg.acc) {
        case Accumulator::kDense: row_dense(A, B, i, w, out, lo, hi, cfg.prefetch); break;
        case Accumulator::kHash: row_hash(A, B, i, w, out, lo, hi, cfg.prefetch); break;
        case Accumulator::kSortedList: row_sorted(A, B, i, w, out, lo, hi, cfg.prefetch); break;
      }
    }
    C.row_ptr[static_cast<std::size_t>(i) + 1] = out.size();
  }
  if (cfg.arena) {  // one bulk copy out of the arena; the arena keeps its capacity
    C.col_idx.assign(w.arena_c.begin(), w.arena_c.end());
    C.vals.assign(w.arena_v.begin(), w.arena_v.end());
  }
  return C;
}

CsrMatrix multiply(const CsrMatrix& A, const CsrMatrix& B, const KernelConfig& cfg) {
  Workspace ws;
  return multiply(A, B, ws, cfg);
}

}  // namespace spgemm
