#include "support/check.hpp"
#include "backends/cuda/access.hpp"
#include "backends/cuda/render.hpp"
#include "backends/cuda/source_text.hpp"
#include <bit>
#include <climits>
#include <iostream>
#include <limits>
#include <set>
#include <string_view>
#include <vector>

// Tuning must keep whatever reduction schedule the plan holds: every listed
// layout, and the scalar path with the stage's `outputs` in one block.
static std::vector<StageSchedule> reduction_layouts(int outputs) {
  std::vector<StageSchedule> layouts;
  for (const auto &l : cuda_reduction_layouts)
    layouts.push_back({ScheduleKind::CudaReduction,0,0,0,l.output_block,l.reduction_chunk});
  layouts.push_back({ScheduleKind::Scalar,0,0,0,0,0,{{TransformKind::Local,0,outputs}}});
  return layouts;
}

using namespace cuda_detail;
static std::shared_ptr<Tensor> input(std::vector<int> shape) {
  auto n = checked_numel(shape);
  return std::make_shared<Tensor>(std::move(shape), std::vector<float>(n, 1.0f));
}
static GeneratedKernel kernel(const std::shared_ptr<Tensor> &v, bool fuse = false) {
  GenerateOptions o{genType::CUDA}; o.optimize = false;
  o.schedule = fuse ? ScheduleMode::Default : ScheduleMode::Baseline;
  return generate(v, o);
}
static void render(GeneratedKernel &g) {
  auto code = generate_cuda(g.plan, g.kernel_name);
  g.source = std::move(code.source); g.launches = std::move(code.launches);
}
static bool same_schedule(const StageSchedule &a, const StageSchedule &b) {
  return a.kind == b.kind && a.tile_m == b.tile_m && a.tile_n == b.tile_n &&
         a.tile_k == b.tile_k && a.output_block == b.output_block &&
         a.reduction_chunk == b.reduction_chunk;
}
static bool same_launch(const KernelLaunch &a, const KernelLaunch &b) {
  return a.entry_name == b.entry_name && a.grid_x == b.grid_x && a.block_x == b.block_x &&
         a.output_numel == b.output_numel && a.destination_buffer == b.destination_buffer &&
         a.read_buffers == b.read_buffers && same_schedule(a.schedule, b.schedule) &&
         a.lhs_buffer == b.lhs_buffer && a.rhs_buffer == b.rhs_buffer &&
         a.shared_bytes == b.shared_bytes;
}
static CudaTuneIdentity identity() {
  return {{1,1,1,1,1,1,1,"source-test"},12,8,13040,86,8,6,
          INT_MAX,1024,1024,49152,{}, {"--fmad=false","--ftz=false"},false};
}
static void paired(const CudaCandidateCode &c) {
  validate_plan(c.generated.plan, genType::CUDA);
  auto code = generate_cuda(c.generated.plan, c.generated.kernel_name);
  check(code.source == c.generated.source && code.launches.size() == c.generated.launches.size(),
        "candidate source is freshly paired with presentation plan");
  for (size_t i = 0; i < code.launches.size(); ++i)
    check(same_launch(code.launches[i], c.generated.launches[i]), "candidate launch pairing");
  check(c.access->verified_access(), "candidate access has independent verified values");
  check(c.generated.bindings.size() == c.generated.plan.buffer_specs.size(), "candidate binding count");
  for (size_t i = 0; i < c.generated.bindings.size(); ++i) {
    const auto &b = c.generated.bindings[i];
    const auto &p = c.generated.plan.buffer_specs[i];
    check(b.argument_index == i && b.shape == p.shape && b.role == p.role &&
          (b.role != BufferRole::Input || b.input == p.source->tensor), "candidate binding order and owners");
  }
}
static GeneratedKernel chain() {
  auto v = matmul(input({2,3}), input({3,4}));
  for (int i = 0; i < 4; ++i) v = sum(v,{1},true);
  return kernel(v);
}
static void verification() {
  auto g = chain();
  auto p = prepare_cuda_access(g, CudaAccessRequest{false,true});
  auto shared = prepare_cuda_access(g, CudaAccessRequest{true,true});
  check(p->verified_access() && p->tuning_eligible(), "tuning verifies independently of scratch sharing");
  check(p->allocation().slot_bytes.size() == 4 && p->physical_bytes() == p->logical_bytes(),
        "verified no-sharing request remains injective");
  check(shared->verified_access() && shared->physical_bytes() < p->physical_bytes(), "explicit sharing still works");
  check(!prepare_cuda_access(g,false)->verified_access() && !prepare_cuda_access(g,true)->tuning_eligible(),
        "bool factory compatibility and no optional retained semantics");
  auto s = p->candidate(CudaTuneCandidate::Scalar,"renamed",false);
  auto t = p->candidate(CudaTuneCandidate::Tile16,"other",false);
  check(s.matches_requested && !t.matches_requested, "scalar requested identity ignores kernel names");
  check(t.access->physical_bytes() == t.access->logical_bytes(), "candidate no-sharing remains injective");
  paired(s); paired(t);
  auto i = identity();
  auto key = p->tuning_key(i); i.reuse_scratch = true;
  check(key && shared->tuning_key(i) && key->bytes != shared->tuning_key(i)->bytes, "sharing mode affects private key");
  i.versions.host_build.assign(65536,'x');
  check(!p->tuning_key(i), "oversized actual identity declines optional key");
  auto fused = kernel(sum(matmul(input({3,17}),input({17,5})) + input({3,5}),{1},true),true);
  check(fused.plan.stages.size() == 2 && fused.plan.stages[0].schedule.kind == ScheduleKind::Scalar &&
        fused.plan.stages[0].reason.ends_with("; fused matmul epilogue"), "fused scalar diagnostic fixture");
  const auto original = fused.plan.stages;
  auto q = prepare_cuda_access(fused, CudaAccessRequest{false,true});
  auto frozen_key = q->tuning_key(identity());
  auto tile = q->candidate(CudaTuneCandidate::Tile16,"tile",false);
  auto scalar = q->candidate(CudaTuneCandidate::Scalar,"scalar",false);
  check(tile.generated.plan.stages[0].reason == "tuning candidate tile16; fused matmul epilogue",
        "selected tile candidate states its tuning reason");
  check(scalar.matches_requested && scalar.generated.plan.stages[0].reason == original[0].reason,
        "requested fallback keeps its schedule-policy reason");
  for (const auto *c : {&tile, &scalar})
    check(c->generated.plan.stages[1].reason == original[1].reason, "untouched stage reason preserved");
  // A candidate is planned under the requested kernel's mode: a search of it
  // must know whether its sums may be reordered.
  for (auto mode : {ScheduleMode::Baseline, ScheduleMode::Default}) {
    auto requested = fused;
    requested.schedule = mode;
    auto access = prepare_cuda_access(requested, CudaAccessRequest{false,true});
    for (auto choice : {CudaTuneCandidate::Scalar, CudaTuneCandidate::Tile16})
      check(access->candidate(choice,"moded",false).generated.schedule == mode,
            "a tuning candidate keeps the requested kernel's schedule mode");
  }
  check(q->tuning_key(identity())->bytes == frozen_key->bytes, "candidate diagnostics leave frozen key unchanged");
  auto gathered = kernel(matmul(gather(input({3,4}),input({4}),1),input({4,2})));
  auto gp = prepare_cuda_access(gathered, CudaAccessRequest{false,true});
  check(gp->tuning_eligible(), "gather graph with a matmul admits tuning");
  auto gs = gp->candidate(CudaTuneCandidate::Scalar,"gathered",false);
  check(gs.matches_requested, "scalar candidate keeps the gather axis and source");
  paired(gs);
  auto tiled = kernel(matmul(input({3,17}),input({17,5})));
  tiled.plan.stages[0].schedule = {ScheduleKind::CudaMatmul,16,16,16,0,0}; render(tiled);
  auto back = prepare_cuda_access(tiled, CudaAccessRequest{false,true})->candidate(CudaTuneCandidate::Scalar,"s",false);
  check(back.generated.plan.stages[0].reason == "tuning candidate scalar", "unfused scalar candidate reason");
  // A tile requested as transformations is the tiled candidate as it is; the scalar one drops it.
  auto recipe = kernel(matmul(input({64,40}),input({40,64})));
  recipe.plan.stages[0].schedule = shared_tile(recipe.plan.stages[0],4); render(recipe);
  auto rp = prepare_cuda_access(recipe, CudaAccessRequest{false,true});
  auto kept = rp->candidate(CudaTuneCandidate::Tile16,"kept",false);
  auto dropped = rp->candidate(CudaTuneCandidate::Scalar,"dropped",false);
  check(kept.matches_requested && kept.generated.plan.stages[0].schedule == recipe.plan.stages[0].schedule &&
        kept.generated.launches.at(0).shared_bytes == 2 * 1024 * sizeof(float),
        "the tiled candidate keeps a tile of transformations");
  check(!dropped.matches_requested && dropped.generated.plan.stages[0].schedule == StageSchedule{} &&
        dropped.generated.plan.stages[0].reason == "tuning candidate scalar",
        "the scalar candidate replaces a tile of transformations");
  paired(kept); paired(dropped);
}
static void frozen() {
  std::weak_ptr<const Tensor> owner;
  std::weak_ptr<IOp> public_node;
  std::shared_ptr<const CudaAccessPlan> p;
  std::string expected;
  std::vector<uint8_t> key;
  {
    auto a = input({2,1,3,5}), b = input({1,4,5,7}), bias = input({1,4,1,7});
    auto g = kernel(bias + matmul(a,b),true);
    owner = a; public_node = g.plan.root;
    p = prepare_cuda_access(g,CudaAccessRequest{false,true});
    key = p->tuning_key(identity())->bytes;
    auto c = p->candidate(CudaTuneCandidate::Tile16,"frozen",false);
    expected = c.generated.source;
    auto alloc = p->allocation().binding_slots;
    g.plan.root->shape = {-1}; g.plan.root->src.clear();
    g.plan.stages[0].schedule.kind = ScheduleKind::CpuScatter;
    g.plan.stages.clear(); g.plan.buffer_specs.clear(); g.bindings.clear(); g.launches.clear();
    a->values()[0] = -123.0f;
    a->shape = {-9}; a->op = Op::STORE;
    b->shape = {0}; bias->op = Op::CONST;
    c.generated.plan.root->shape = {-2}; c.generated.plan.root->src.clear();
    c.generated.plan.stages.clear(); c.generated.plan.buffer_specs.clear();
    c.generated.bindings.clear(); c.generated.launches.clear();
    check(p->tuning_key(identity())->bytes == key && p->allocation().binding_slots == alloc,
          "original and presentation mutation cannot affect frozen key or accesses");
    auto again = p->candidate(CudaTuneCandidate::Tile16,"frozen",false);
    check(again.generated.source == expected, "regeneration never reads mutable Tensor metadata or public nodes");
    paired(again);
  }
  check(public_node.expired(), "retained snapshot never aliases the original public graph");
  check(!owner.expired(), "private semantics retains original binding owners");
  {
    auto c = p->candidate(CudaTuneCandidate::Scalar,"lifetime",false);
    check(!owner.expired(), "presentation retains original input owners");
    p.reset();
    check(!owner.expired(), "candidate owners survive frozen access destruction");
  }
  check(owner.expired(), "graph and binding owners release after the last candidate");
  auto g = kernel(matmul(input({2,2}),input({2,2})));
  auto unrelated = input({1});
  owner = unrelated;
  g.plan.root->tensor = unrelated;
  p = prepare_cuda_access(g,CudaAccessRequest{false,true});
  unrelated.reset(); g = {};
  check(owner.expired() && p->tuning_eligible(), "only binding Tensor owners are retained");
}
static void legality() {
  struct Shapes { std::vector<int> a,b; bool eligible; };
  for (const auto &v : {Shapes{{1,1},{1,1},true}, {{3,5},{5,7},true},
       {{2,3,5},{5,7},true}, {{3,5},{4,5,7},true},
       {{2,1,3,5},{1,4,5,7},true}, {{5},{5,7},false},
       {{3,5},{5},false}, {{5},{5},false}, {{3,0},{0,7},false},
       {{0,5},{5,7},false}, {{3,5},{5,0},false}, {{0,3,5},{5,7},false}}) {
    auto g = kernel(matmul(input(v.a),input(v.b)));
    auto p = prepare_cuda_access(g,CudaAccessRequest{false,true});
    check(p->tuning_eligible() == v.eligible && p->verified_access(), "explicit tile legality including small/batched/vector/empty/K0");
    if (!v.eligible) {
      check(!p->tuning_key(identity()), "unsupported graph has no key");
      rejects<std::invalid_argument>([&] { p->candidate(CudaTuneCandidate::Tile16,"no",false); }, "unsupported candidate");
      continue;
    }
    auto t = p->candidate(CudaTuneCandidate::Tile16,"legal",true); paired(t);
    check(t.generated.launches[0].schedule.kind == ScheduleKind::CudaMatmul, "all explicit legal tiles qualify");
  }
  for (bool left : {false,true}) for (bool constant : {false,true}) {
    auto mm = matmul(input({2,1,3,5}),input({1,4,5,7}));
    auto bias = constant ? tensor(std::bit_cast<float>(0x80000000u)) : input({1,4,1,7});
    auto g = kernel(left ? bias + mm : mm + bias,true);
    auto p = prepare_cuda_access(g,CudaAccessRequest{false,true});
    auto t = p->candidate(CudaTuneCandidate::Tile16,"fusion",true);
    auto s = p->candidate(CudaTuneCandidate::Scalar,"fusion",true);
    check(s.matches_requested && !t.matches_requested && t.generated.plan.stages.size() == 1 &&
          t.generated.plan.stages[0].value != t.generated.plan.stages[0].compute,
          "fixed fused partition in either bias operand order");
    check(t.generated.source.find("__fadd_rn(") != std::string::npos &&
          (!constant || t.generated.source.find("0x80000000u") != std::string::npos), "fused bias and exact constant bits");
    paired(t); paired(s);
  }
  for (const auto &layout : reduction_layouts(2)) {
    auto g = kernel(sum(matmul(input({2,3}),input({3,5})),{1},true));
    g.plan.stages.back().schedule = layout; render(g);
    auto p = prepare_cuda_access(g,CudaAccessRequest{true,true});
    for (auto choice : {CudaTuneCandidate::Scalar,CudaTuneCandidate::Tile16}) {
      auto c = p->candidate(choice,"fixed",true);
      check(same_schedule(c.generated.plan.stages.back().schedule,g.plan.stages.back().schedule),
            "reduction schedule " + schedule_text(layout) + " fixed byte-for-byte");
      paired(c);
    }
  }
  auto a = input({2,2}), b = input({2,2}), c = input({2,2});
  auto g = kernel(matmul(matmul(a,b),c));
  g.plan.stages[0].schedule = {ScheduleKind::CudaMatmul,16,16,16,0,0}; render(g);
  auto p = prepare_cuda_access(g,CudaAccessRequest{true,true});
  check(!p->candidate(CudaTuneCandidate::Scalar,"mixed",true).matches_requested &&
        !p->candidate(CudaTuneCandidate::Tile16,"mixed",true).matches_requested, "mixed requested fallback is neither candidate");
  g.plan.stages[1].schedule = {ScheduleKind::CudaMatmul,16,16,16,0,0}; render(g);
  p = prepare_cuda_access(g,CudaAccessRequest{true,true});
  check(p->candidate(CudaTuneCandidate::Tile16,"tile_request",false).matches_requested &&
        !p->candidate(CudaTuneCandidate::Scalar,"tile_request",false).matches_requested,
        "requested tile matches by actual schedule/source metadata");
  rejects<std::invalid_argument>([&] { p->candidate(static_cast<CudaTuneCandidate>(99),"no",false); }, "unknown candidate");
}
#ifdef INTELLECT_TEST_LEGACY_CUDA
CudaCode generate_cuda_before(const KernelPlan &, const std::string &);
#endif
static void capped(const GeneratedKernel &g) {
  auto unlimited = generate_cuda(g.plan,"cap");
#ifdef INTELLECT_TEST_LEGACY_CUDA
  auto legacy = generate_cuda_before(g.plan,"cap");
  check(legacy.source == unlimited.source && legacy.launches.size() == unlimited.launches.size(), "exact pre-change source regression");
  for (size_t i = 0; i < legacy.launches.size(); ++i)
    check(same_launch(legacy.launches[i],unlimited.launches[i]), "exact pre-change launch regression");
#endif
  const auto n = unlimited.source.size();
  for (size_t cap : {n, n + 1, std::numeric_limits<size_t>::max()}) {
    auto code = generate_cuda(g.plan,"cap",cap);
    check(code.source == unlimited.source && code.launches.size() == unlimited.launches.size(), "capped/unlimited exact output");
  }
  if (!n) return;
  std::set<size_t> cuts{0,1,27,n/2,n-1};
  for (std::string_view marker : {"  float", "  for", " = (", "a_base = ", "b_base = ", "__fadd_rn(", "((index / ", "((batch / ", "__fdiv_rn("}) {
    auto at = unlimited.source.find(marker);
    if (at != std::string::npos) cuts.insert(at + marker.size());
  }
  for (auto cut : cuts) if (cut < n)
    rejects<CudaSourceLimit>([&] { generate_cuda(g.plan,"cap",cut); }, "bound before stage/helper/expression growth");
}
static void source_regression() {
  auto a = input({2,3}), b = input({3,4});
  const std::string expected[] = {
R"CUDA(extern "C" __global__ void golden_stage_0(const float *__restrict__ buf0, float *output) {
  unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= 6ull) return;
  int i3 = (int)tid;
  float v4 = buf0[i3];
  float v6 = __fadd_rn(v4, __uint_as_float(0x80000000u));
  output[i3] = v6;
}
)CUDA",
R"CUDA(extern "C" __global__ void golden_stage_0(const float *__restrict__ buf0, const float *__restrict__ buf1, float *output) {
  extern __shared__ float tile[];
  float *a_tile = tile, *b_tile = tile + 256;
  const unsigned tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const unsigned long long block = (unsigned long long)blockIdx.x;
  const unsigned long long batch = block / 1ull;
  const unsigned long long row0 = (block / 1ull % 1ull) * 16ull;
  const unsigned long long col0 = (block % 1ull) * 16ull;
  const unsigned long long a_base = 0ull;
  const unsigned long long b_base = 0ull;
  float acc[1][1];
#pragma unroll
  for (int i = 0; i < 1; i++)
#pragma unroll
    for (int j = 0; j < 1; j++)
      acc[i][j] = __uint_as_float(0u);
  for (unsigned long long base = 0; base < 3ull; base += 16ull) {
#pragma unroll
    for (int i = 0; i < 1; i++) {
      const unsigned long long row = row0 + 16 * i + ty;
      a_tile[(16 * i + ty) * 16 + tx] = (row < 2ull && base + tx < 3ull) ? buf0[a_base + row * 3ull + base + tx] : __uint_as_float(0u);
      const unsigned long long col = col0 + 16 * i + tx;
      b_tile[ty * 16 + 16 * i + tx] = (col < 4ull && base + ty < 3ull) ? buf1[b_base + (base + ty) * 4ull + col] : __uint_as_float(0u);
    }
    __syncthreads();
    const int valid = (3ull - base < 16ull) ? (int)(3ull - base) : 16;
    for (int p = 0; p < valid; p++) {
      float a[1], b[1];
#pragma unroll
      for (int i = 0; i < 1; i++) {
        a[i] = a_tile[(16 * i + ty) * 16 + p];
        b[i] = b_tile[p * 16 + 16 * i + tx];
      }
#pragma unroll
      for (int i = 0; i < 1; i++)
#pragma unroll
        for (int j = 0; j < 1; j++)
          acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn(a[i], b[j]));
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 1; i++)
#pragma unroll
    for (int j = 0; j < 1; j++) {
      const unsigned long long row = row0 + 16 * i + ty, col = col0 + 16 * j + tx;
      if (row >= 2ull || col >= 4ull) continue;
      const int o = (int)((batch * 2ull + row) * 4ull + col);
      output[o] = acc[i][j];
    }
}
)CUDA"};
  for (int i = 0; i < 2; ++i) {
    auto g = kernel(i == 0 ? a + tensor(-0.0f) : matmul(a,b));
    if (i) g.plan.stages[0].schedule = {ScheduleKind::CudaMatmul,16,16,16,0,0};
    auto code = generate_cuda(g.plan,"golden");
    check(code.source == expected[i], "exact uncapped source");
    check(generate_cuda(g.plan,"golden",expected[i].size()).source == expected[i],
          "exact capped source");
  }
}
static void limits() {
  source_regression();
  CudaText text(7); text << "123"; text.spaces(4);
  check(text.take() == "123    ", "exact text/indentation boundary");
  for (size_t cap : {size_t(0),size_t(1),size_t(4096)}) {
    CudaText out(cap);
    rejects<CudaSourceLimit>([&] { out.spaces(std::numeric_limits<size_t>::max()); }, "indentation bounded before construction");
    std::string large(65536,'x');
    rejects<CudaSourceLimit>([&] { out << large; }, "helper append bounded before construction");
  }
  CudaText numbers(64); numbers << std::numeric_limits<uint64_t>::max() << "," << INT_MIN;
  check(numbers.take() == "18446744073709551615,-2147483648", "integer emission unchanged");
  capped(kernel(input({2,3}) + tensor(-0.0f)));
  capped(chain());
  capped(kernel(input({0})));
  for (ReduceKind kind : {ReduceKind::Sum,ReduceKind::Mean,ReduceKind::Min,ReduceKind::Max}) {
    auto g = kernel(reduce(input({3,37}),kind,std::vector<int>{1},true));
    capped(g);
    for (const auto &layout : reduction_layouts(3)) {
      g.plan.stages.back().schedule = layout; render(g); capped(g);
    }
  }
  auto g = kernel(input({2,1}) / input({1,3}) - input({2,3}) * tensor(0.5f)); capped(g);
  for (bool left : {false,true}) for (bool constant : {false,true}) {
    auto mm = matmul(input({2,1,3,5}),input({1,4,5,7}));
    auto bias = constant ? tensor(-0.0f) : input({1,4,1,7});
    auto g = kernel(left ? bias + mm : mm + bias,true);
    auto p = prepare_cuda_access(g,CudaAccessRequest{false,true});
    capped(p->candidate(CudaTuneCandidate::Tile16,"tile",false).generated);
    rejects<CudaSourceLimit>([&] { p->candidate(CudaTuneCandidate::Tile16,std::string(2*1024*1024,'x'),false); }, "candidate source cap");
  }
  g = chain();
  auto bad = g; bad.plan.stages[0].schedule.tile_m = 7;
  rejects<std::invalid_argument>([&] { generate_cuda(bad.plan,"bad",0); }, "invalid metadata is not a source limit skip");
  rejects<std::runtime_error>([&] { generate_cuda(g.plan,"bad name",0); }, "bad name is not a source limit skip");
  rejects<CudaSourceLimit>([&] { generate_cuda(g.plan,std::string(65536,'x'),10); }, "entry helper bounded before growth");
}
static GeneratedKernel matmul_chain(int count) {
  auto v = input({2,2});
  for (int i = 0; i < count; ++i) v = matmul(v,input({2,2}));
  return kernel(v);
}
static void admission() {
  for (int count : {64,65}) {
    auto g = matmul_chain(count);
    auto p = prepare_cuda_access(g,CudaAccessRequest{true,true});
    check(p->tuning_eligible() == (count == 64) && p->verified_access(), "launch cap admission preserves independent verification");
    if (count == 64) check(p->candidate(CudaTuneCandidate::Tile16,"sixtyfour",true).generated.launches.size() == 64,
                            "exact candidate launch boundary");
  }
  auto g = kernel(matmul(input({2,2}),input({2,2})));
  auto exact = g;
  exact.kernel_name.assign(2*1024*1024 - g.source.size() + g.kernel_name.size(),'x'); render(exact);
  check(exact.source.size() == 2*1024*1024 &&
        prepare_cuda_access(exact,CudaAccessRequest{false,true})->tuning_eligible(), "exact source admission boundary");
  auto oversized = g;
  oversized.kernel_name.assign(2*1024*1024,'x'); render(oversized);
  auto p = prepare_cuda_access(oversized,CudaAccessRequest{true,true});
  check(p->verified_access() && !p->tuning_eligible(), "oversized ordinary source still verifies without tuning");
  auto diagnostic = g;
  diagnostic.plan.stages[0].reason.assign(65537,'x');
  p = prepare_cuda_access(diagnostic,CudaAccessRequest{true,true});
  check(p->verified_access() && !p->tuning_eligible(), "oversized diagnostic cannot cause optional snapshot growth");
  auto argument = kernel(matmul(input({2,2}),input({2,2})));
  argument.plan.root->arg = std::string(65537,'x');
  p = prepare_cuda_access(argument,CudaAccessRequest{true,true});
  check(p->verified_access() && !p->tuning_eligible(), "unused oversized Args cannot cause optional snapshot growth");
  auto v = matmul(input({1,1}),input({1,1}));
  for (int i = 0; i < 3000; ++i) v = v + tensor(float(i));
  auto key_large = kernel(v);
  p = prepare_cuda_access(key_large,CudaAccessRequest{true,true});
  check(p->verified_access() && !p->tuning_eligible(), "key admission precedes frozen retention and preserves scratch verification");
  // Source-only metadata permits this large shape without a large host allocation.
  for (auto &b : g.bindings) { b.shape = {4096,4096}; b.numel = 4096*4096; b.byte_size = b.numel*4; }
  for (auto &spec : g.plan.buffer_specs) { spec.shape = {4096,4096}; spec.source->shape = spec.shape; }
  render(g);
  p = prepare_cuda_access(g,CudaAccessRequest{true,true});
  check(p->verified_access() && !p->tuning_eligible(), "workspace admission cannot reject ordinary metadata compilation");
}
static void compatibility() {
  auto g = chain();
  for (bool share : {false,true}) {
    auto manual = g; manual.source += "\n// manual\n";
    auto p = prepare_cuda_access(manual,CudaAccessRequest{share,true});
    check(!p->verified_access() && !p->tuning_eligible() && p->physical_bytes() == p->logical_bytes(),
          "edited source compiles unchanged without sharing or tuning");
    manual.plan = {};
    p = prepare_cuda_access(manual,CudaAccessRequest{share,true});
    check(!p->verified_access() && !p->tuning_eligible(), "planless scalar remains supported");
  }
  auto tile = kernel(matmul(input({2,3}),input({3,4})));
  tile.plan.stages[0].schedule = {ScheduleKind::CudaMatmul,16,16,16,0,0}; render(tile);
  tile.plan = {};
  check(!prepare_cuda_access(tile,CudaAccessRequest{true,true})->tuning_eligible(), "planless tiled compatibility");
  auto reduction = kernel(sum(input({2,37}),{1},true));
  reduction.plan.stages[0].schedule = {ScheduleKind::CudaReduction,0,0,0,32,32}; render(reduction);
  reduction.plan = {};
  rejects<std::invalid_argument>([&] { prepare_cuda_access(reduction,CudaAccessRequest{true,true}); }, "planless CudaReduction rejection");
  for (int n = 0; n < 5; ++n) {
    auto bad = chain();
    if (n == 0) ++bad.launches[0].grid_x;
    if (n == 1) ++bad.bindings[0].byte_size;
    if (n == 2) bad.plan.stages[0].read_buffers.clear();
    if (n == 3) bad.launches[0].schedule.kind = ScheduleKind::CpuScatter;
    if (n == 4) bad.plan.root.reset();
    rejects<std::invalid_argument>([&] { prepare_cuda_access(bad,CudaAccessRequest{false,true}); }, "malformed metadata remains an error");
  }
  auto simple = kernel(input({2}) + tensor(1.0f));
  auto nonmatmul = prepare_cuda_access(simple,CudaAccessRequest{false,true});
  check(nonmatmul->verified_access() && !nonmatmul->tuning_eligible(), "nonmatmul-only plan cannot tune");
  auto empty = kernel(input({0}));
  auto p = prepare_cuda_access(empty,CudaAccessRequest{false,true});
  check(p->verified_access() && !p->tuning_eligible() && p->allocation().slot_bytes.empty(), "verified empty plan never tunes");
  check(generate_cuda(empty.plan,"empty",0).source.empty(), "zero cap accepts empty output");
}
int main(int argc, char **argv) {
  try {
    std::string group = argc == 2 ? argv[1] : "all";
    if (group == "all" || group == "verification") verification();
    if (group == "all" || group == "frozen") frozen();
    if (group == "all" || group == "legality") legality();
    if (group == "all" || group == "limits") limits();
    if (group == "all" || group == "admission") admission();
    if (group == "all" || group == "compatibility") compatibility();
    check(checks != 0,"test group exists");
    std::cout << "CUDA tuning source: " << checks << " checks passed\n"; return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA tuning source failure after " << checks << " checks: " << e.what() << '\n'; return 1;
  }
}
