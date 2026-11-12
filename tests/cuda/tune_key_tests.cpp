#include "support/check.hpp"
#include "backends/cuda/tune_cache.hpp"
#include "frontend/autograd.hpp"
#include <atomic>
#include <bit>
#include <climits>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <functional>
#include <iostream>
#include <limits>
#include <thread>
#include <type_traits>

namespace {
thread_local bool charge_cache = false, pause_lease_free = false;
std::atomic<size_t> cache_owned{0};
std::atomic<bool> lease_free_paused{false}, resume_lease_free{false};
struct alignas(std::max_align_t) AllocationHeader { size_t bytes; bool charged; };
}
void *operator new(size_t n) {
  if (n > std::numeric_limits<size_t>::max() - sizeof(AllocationHeader)) throw std::bad_alloc();
  auto *h = static_cast<AllocationHeader *>(std::malloc(sizeof(AllocationHeader) + (n ? n : 1)));
  if (!h) throw std::bad_alloc();
  h->bytes = n; h->charged = charge_cache;
  if (charge_cache) cache_owned.fetch_add(n);
  return h + 1;
}
void *operator new[](size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept {
  if (!p) return;
  auto *h = static_cast<AllocationHeader *>(p) - 1;
  if (h->charged && h->bytes < 64 && pause_lease_free) {
    lease_free_paused = true;
    while (!resume_lease_free.load()) std::this_thread::yield();
  }
  if (h->charged) cache_owned.fetch_sub(h->bytes);
  std::free(h);
}
void operator delete[](void *p) noexcept { ::operator delete(p); }
void operator delete(void *p, size_t) noexcept { ::operator delete(p); }
void operator delete[](void *p, size_t) noexcept { ::operator delete(p); }

using namespace cuda_detail;
// Key and cache validation report invalid_argument or overflow_error.
template<class F> static void rejects_invalid(F f, const std::string &what) {
  try { f(); } catch (const std::invalid_argument &e) {
    check(*e.what() != '\0', what); return;
  } catch (const std::overflow_error &e) {
    check(*e.what() != '\0', what); return;
  }
  throw std::runtime_error("accepted " + what);
}
static CudaTuneIdentity identity() {
  return {{1,1,1,1,1,1,1,"dirty-content-and-compiler-fingerprint"},
      12,8,13040,86,8,6,INT_MAX,1024,1024,49152,{},
      {"--gpu-architecture=compute_86","--fmad=false","--ftz=false",
       "--prec-div=true","--std=c++11"},false};
}
struct Fixture {
  KernelPlan plan;
  std::vector<BufferBinding> bindings;
};
static Fixture fixture(IOpPtr root, ScheduleMode mode = ScheduleMode::Baseline) {
  Fixture f{plan_stages(root,genType::CUDA,mode),{}};
  for (const auto &s : f.plan.buffer_specs) {
    size_t n = static_cast<size_t>(checked_numel(s.shape));
    f.bindings.push_back({f.bindings.size(),s.role,Dtype::FLOAT,s.shape,n,n*4,
                         s.role == BufferRole::Input ? s.source->tensor : nullptr});
  }
  return f;
}
static Fixture fixture(const std::shared_ptr<Tensor> &v,
                       ScheduleMode mode = ScheduleMode::Baseline) {
  ComputationGraph graph;
  return fixture(graph.lower(v),mode);
}
static IOpPtr array(const std::vector<int> &shape = {2}) {
  auto n = std::make_shared<IOp>(); n->op = Op::ARRAY; n->dtype = Dtype::FLOAT;
  n->shape = shape;
  n->tensor = std::make_shared<Tensor>(shape,std::vector<float>(checked_numel(shape),1));
  return n;
}
static IOpPtr constant(uint32_t bits) {
  auto n = std::make_shared<IOp>(); n->op = Op::CONST; n->dtype = Dtype::FLOAT;
  n->arg = std::bit_cast<float>(bits); return n;
}
static IOpPtr binary(Op op, IOpPtr a, IOpPtr b) {
  auto n = std::make_shared<IOp>(); n->op = op; n->dtype = Dtype::FLOAT;
  n->shape = op == Op::MATMUL ? matmul_shape(a->shape,b->shape) :
                              broadcast_shape(a->shape,b->shape);
  n->src = {std::move(a),std::move(b)}; return n;
}
static CudaSemanticKey key(const Fixture &f, CudaTuneIdentity i = identity()) {
  auto k = make_cuda_semantic_key(f.plan,f.bindings,i);
  check(k.has_value(),"admitted key fixture"); return std::move(*k);
}
static void semantics() {
  auto fresh = [](float value) {
    auto a = tensor({2},{value,value+1});
    auto b = tensor({2},{3,4});
    return fixture((a+b)*(a-b));
  };
  auto a = fresh(1), b = fresh(100);
  check(key(a).bytes == key(b).bytes,"fresh identities and runtime values excluded");
  auto k = key(a);
  a.plan.root->id = -555; a.plan.root->arg = std::string(200000,'x');
  a.plan.stages[0].reason = "different diagnostic and source name";
  a.plan.root->reduction.axes.assign(100000,99);
  check(k.bytes == key(a).bytes,"transient ids and unused Args/reasons excluded");
  auto mutable_input = std::const_pointer_cast<Tensor>(a.bindings[0].input);
  auto input_shape = mutable_input->shape;
  mutable_input->shape = {-1};
  check(k.bytes == key(a).bytes,"frozen semantics never inspect mutable Tensor storage or shape");
  mutable_input->shape = std::move(input_shape);
  auto x = array(), y = array();
  auto ordered = fixture(binary(Op::MUL,binary(Op::ADD,x,y),binary(Op::SUB,x,y)));
  auto reversed = fixture(binary(Op::MUL,binary(Op::ADD,x,y),binary(Op::SUB,y,x)));
  check(key(ordered).bytes != key(reversed).bytes,"ordered operand identities");
  auto repeated = fixture(binary(Op::ADD,x,x));
  auto distinct = fixture(binary(Op::ADD,x,y));
  check(key(repeated).bytes != key(distinct).bytes,"distinct ARRAY identities not merged");
  auto mul = fixture(binary(Op::MUL,x,y));
  check(key(distinct).bytes != key(mul).bytes,"operation semantics");
  auto shaped = fixture(binary(Op::ADD,array({1,2}),array({1,2})));
  check(key(distinct).bytes != key(shaped).bytes,"rank and dimensions");
  std::vector<uint32_t> bits{0,0x80000000U,0x3f800000U,0x3f800001U,
                              0x7fc00001U,0x7fc00002U,1,0x7f800000U};
  std::vector<CudaSemanticKey> constants;
  for (auto v : bits) constants.push_back(key(fixture(binary(Op::ADD,x,constant(v)))));
  for (size_t i = 0; i < constants.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      check(constants[i].bytes != constants[j].bytes,"constant exact float bits");
  auto shared = binary(Op::ADD,x,constant(0x3f800000U));
  auto sharing = fixture(binary(Op::MUL,shared,shared));
  auto copies = fixture(binary(Op::MUL,binary(Op::ADD,x,constant(0x3f800000U)),
                                  binary(Op::ADD,x,constant(0x3f800000U))));
  check(key(sharing).bytes == key(copies).bytes,"pure sharing canonicalized within same partition");
  auto lhs = array({2,3}), rhs = array({3,2}), bias = array({2});
  auto mm = binary(Op::MATMUL,lhs,rhs);
  auto root = binary(Op::ADD,mm,bias);
  auto mmshared = fixture(binary(Op::ADD,mm,mm));
  auto mmcopies = fixture(binary(Op::ADD,binary(Op::MATMUL,lhs,rhs),
                                        binary(Op::MATMUL,lhs,rhs)));
  check(key(mmshared).bytes != key(mmcopies).bytes,
        "pure sharing differs when materialized partition differs");
  auto baseline = fixture(root), fused = fixture(root,ScheduleMode::Default);
  check(key(baseline).bytes != key(fused).bytes,"fixed fusion and stage partition");
  auto tiled = fused;
  tiled.plan.stages[0].schedule = {ScheduleKind::CudaMatmul,16,16,16};
  check(key(fused).bytes != key(tiled).bytes,"complete original fallback schedule");
  auto data = std::make_shared<Tensor>(std::vector<int>{2,3,4},std::vector<float>(24,1));
  auto neg = fixture(sum(data,{-1,1},true));
  auto normal = fixture(sum(data,{1,2},true));
  check(key(neg).bytes == key(normal).bytes,"normalized reduction axes");
  auto meanf = fixture(mean(data,{1,2},true));
  check(key(neg).bytes != key(meanf).bytes,"reduction kind");
  auto nodims = fixture(sum(data,{1,2},false));
  check(key(neg).bytes != key(nodims).bytes,"reduction keepdims");
  auto axis = fixture(sum(data,{1},true));
  check(key(neg).bytes != key(axis).bytes,"reduction axes");
  auto table = std::make_shared<Tensor>(std::vector<int>{3,3},std::vector<float>(9,1));
  auto ids = std::make_shared<Tensor>(std::vector<int>{3},std::vector<float>{0,2,1});
  auto rows = fixture(gather(table,ids,0)), columns = fixture(gather(table,ids,1));
  check(rows.plan.root->shape == columns.plan.root->shape &&
        rows.plan.stages.size() == columns.plan.stages.size(), "gather axis fixture");
  check(key(rows).bytes != key(columns).bytes,"gather axis");
  check(key(rows).bytes == key(fixture(gather(table,ids,-2))).bytes,"normalized gather axis");
  auto table_grad = [&](int a) { return fixture(gradients(sum(gather(table,ids,a)),{table})[0]); };
  check(key(table_grad(0)).bytes != key(table_grad(1)).bytes,"scatter-add axis");
  auto values = std::make_shared<Tensor>(std::vector<int>{3,3},std::vector<float>(9,2));
  auto copied = [&](int a) { return fixture(scatter(table,ids,values,a)); };
  auto added = [&](int a) { return fixture(scatter_add(table,ids,values,a)); };
  check(key(copied(0)).bytes != key(copied(1)).bytes && key(added(0)).bytes != key(added(1)).bytes,
        "scatter axis");
  check(key(copied(0)).bytes == key(copied(-2)).bytes,"normalized scatter axis");
  check(key(copied(0)).bytes != key(added(0)).bytes,"scatter and scatter_add");
  auto grid = std::make_shared<Tensor>(std::vector<int>{4,6},std::vector<float>(24,1));
  auto window = [&](int start, int step) { return key(fixture(slice(grid,1,start,6,step))); };
  check(window(0,2).bytes != window(1,2).bytes,"slice start");
  check(window(0,2).bytes != key(fixture(slice(grid,1,0,5,3))).bytes,"slice step");
  check(window(0,2).bytes == key(fixture(slice(grid,-1,-6,100,2))).bytes,"normalized slice bounds");
  auto filled = [&](float fill, int before) { return key(fixture(pad(grid,{{before,1-before},{0,0}},fill))); };
  check(filled(0.0f,0).bytes != filled(-0.0f,0).bytes,"pad fill bits");
  check(filled(0.0f,0).bytes != filled(0.0f,1).bytes,"pad starts");
  auto seed = std::make_shared<Tensor>(std::vector<int>{},std::vector<float>{1});
  auto stream = [&](uint32_t s) { return key(fixture(stateless_uniform(seed,{4},s))).bytes; };
  check(stream(1) != stream(2) && stream(0x80000000U) != stream(0),"random stream");
  auto scalar256 = neg, chunk0 = neg, chunk32 = neg, staged = neg;
  scalar256.plan.stages[0].schedule = {};
  chunk0.plan.stages[0].schedule = {ScheduleKind::CudaReduction,0,0,0,32,0};
  chunk32.plan.stages[0].schedule = {ScheduleKind::CudaReduction,0,0,0,32,32};
  staged.plan.stages[0].schedule = {ScheduleKind::CudaReduction,0,0,0,1,4096};
  check(key(scalar256).bytes != key(chunk0).bytes,"scalar256 and scalar32 reduction launch keys differ");
  check(key(chunk0).bytes != key(chunk32).bytes,"fixed reduction chunk schedule");
  check(key(staged).bytes != key(chunk0).bytes && key(staged).bytes != key(chunk32).bytes &&
        key(staged).bytes != key(scalar256).bytes,"staged reduction key differs from the other layouts");
  // A schedule's transformations are part of the key, in order.
  const auto eight = fixture(sum(tensor({8,3},std::vector<float>(24,1.0f)),{1}));
  auto lanes2 = eight, lanes4 = eight, split = eight, split_lanes = eight;
  lanes2.plan.stages[0].schedule.transforms = {{TransformKind::Unroll,0,2}};
  lanes4.plan.stages[0].schedule.transforms = {{TransformKind::Unroll,0,4}};
  split.plan.stages[0].schedule.transforms = {{TransformKind::Split,0,2}};
  split_lanes.plan.stages[0].schedule.transforms = {{TransformKind::Split,0,2},{TransformKind::Unroll,0,2}};
  check(key(lanes2).bytes != key(eight).bytes && key(lanes2).bytes != key(lanes4).bytes &&
        key(lanes2).bytes != key(split).bytes && key(split).bytes != key(split_lanes).bytes,
        "a schedule's transformations change the key");
  auto empty = fixture(tensor({0},{}));
  check(!key(empty).bytes.empty(),"zero output semantics");
  auto ka = key(baseline);
  check(ka.bytes.size() <= 65536 && ka.bytes[0] == 'I' && ka.bytes[4] == 1 &&
        ka.bytes[5] == 0 && ka.bytes[6] == 0 && ka.bytes[7] == 0,
        "stable magic and little endian record version");
  std::weak_ptr<const Tensor> owner;
  CudaSemanticKey detached;
  {
    auto f = fixture(binary(Op::ADD,array(),constant(0)));
    owner = f.bindings[0].input; detached = key(f);
  }
  check(owner.expired() && !detached.bytes.empty(),"key retains no graph or Tensor owners");
}
static void identities() {
  auto f = fixture(binary(Op::ADD,array(),constant(0)));
  auto original = key(f);
  using Mutation = std::function<void(CudaTuneIdentity &)>;
  const std::vector<Mutation> mutations = {
    [](auto &v){++v.versions.serializer;}, [](auto &v){++v.versions.numerical;},
    [](auto &v){++v.versions.planner;}, [](auto &v){++v.versions.passes;},
    [](auto &v){++v.versions.codegen;}, [](auto &v){++v.versions.candidates;},
    [](auto &v){++v.versions.allocator;}, [](auto &v){v.versions.host_build += "dirty";},
    [](auto &v){++v.nvrtc_major;}, [](auto &v){++v.nvrtc_minor;},
    [](auto &v){++v.driver_version;}, [](auto &v){++v.compute_target;},
    [](auto &v){++v.compute_major;}, [](auto &v){++v.compute_minor;},
    [](auto &v){--v.max_grid_x;}, [](auto &v){--v.max_block_x;},
    [](auto &v){--v.max_threads_per_block;}, [](auto &v){--v.max_shared_bytes_per_block;},
    [](auto &v){v.nvrtc_options[1] += "x";},
    [](auto &v){std::swap(v.nvrtc_options[1],v.nvrtc_options[2]);},
    [](auto &v){v.nvrtc_options.push_back("--extra");},
    [](auto &v){v.reuse_scratch = true;}
  };
  for (size_t n = 0; n < mutations.size(); ++n) {
    auto v = identity(); mutations[n](v);
    check(original.bytes != key(f,v).bytes,"identity field " + std::to_string(n));
  }
  for (size_t n = 0; n < 16; ++n) {
    auto v = identity(); v.device_uuid[n] = 1;
    check(original.bytes != key(f,v).bytes,"every UUID byte");
  }
  auto v = identity(); v.versions.host_build = "a"; v.nvrtc_options = {"bc","d"};
  auto w = v; w.versions.host_build = "ab"; w.nvrtc_options = {"c","d"};
  check(key(f,v).bytes != key(f,w).bytes,"string length delimiters");
  v.nvrtc_options = {"ab","c"}; w = v; w.nvrtc_options = {"a","bc"};
  check(key(f,v).bytes != key(f,w).bytes,"option vector delimiters");
}
static void invalid_and_limits() {
  auto f = fixture(binary(Op::ADD,array(),constant(0)));
  auto bad = [&](const std::function<void(Fixture &)> &mutate, const std::string &name) {
    auto q = fixture(binary(Op::ADD,array(),constant(0))); mutate(q);
    rejects_invalid([&]{make_cuda_semantic_key(q.plan,q.bindings,identity());},name);
  };
  bad([](auto &q){q.plan.root.reset();},"null root");
  bad([](auto &q){q.plan.root->dtype = Dtype::INT;},"dtype");
  bad([](auto &q){q.plan.root->op = Op::LOAD;},"unsupported op");
  bad([](auto &q){q.plan.root->src.pop_back();},"arity");
  bad([](auto &q){q.plan.root->src[0].reset();},"null child");
  bad([](auto &q){q.plan.root->shape = {-1};},"negative shape");
  bad([](auto &q){q.plan.root->shape = {INT_MAX,2};},"shape overflow");
  bad([](auto &q){q.plan.root->shape = {3};},"wrong result shape");
  bad([](auto &q){q.plan.root->src[1]->arg = 1;},"nonfloat constant");
  bad([](auto &q){q.plan.stages[0].destination_buffer++;},"stage destination");
  bad([](auto &q){q.plan.stages[0].read_buffers.clear();},"stage reads");
  bad([](auto &q){q.plan.stages[0].compute = q.plan.root;},"compute identity");
  bad([](auto &q){q.plan.stages[0].schedule.tile_k = 1;},"noncanonical schedule");
  bad([](auto &q){q.plan.buffer_specs[0].role = BufferRole::Scratch;},"buffer role");
  bad([](auto &q){q.bindings[0].argument_index++;},"argument index");
  bad([](auto &q){q.bindings[0].numel++;},"binding numel");
  bad([](auto &q){q.bindings[0].byte_size++;},"binding byte size");
  bad([](auto &q){q.bindings[0].shape = {1,2};},"binding shape");
  bad([](auto &q){q.bindings[0].input.reset();},"input owner missing");
  bad([](auto &q){q.bindings.back().input = q.bindings[0].input;},"output owner");
  bad([](auto &q){q.bindings.pop_back();},"binding coverage");
  auto cyclic = f.plan.root; auto saved = cyclic->src[0]; cyclic->src[0] = cyclic;
  rejects_invalid([&]{make_cuda_semantic_key(f.plan,f.bindings,identity());},"cycle");
  cyclic->src[0] = saved;
  auto i = identity(); i.max_block_x = -1;
  rejects_invalid([&]{make_cuda_semantic_key(f.plan,f.bindings,i);},"negative device field");
  i = identity(); i.versions.numerical = 0;
  rejects_invalid([&]{make_cuda_semantic_key(f.plan,f.bindings,i);},"zero version");
  i = identity(); i.versions.host_build.clear();
  rejects_invalid([&]{make_cuda_semantic_key(f.plan,f.bindings,i);},"missing build fingerprint");
  i = identity(); i.nvrtc_options[0] = std::string("a\0b",3);
  rejects_invalid([&]{make_cuda_semantic_key(f.plan,f.bindings,i);},"embedded option nul");
  auto exact_identity = identity();
  auto base_size = key(f,exact_identity).bytes.size();
  exact_identity.versions.host_build.append(65536-base_size,'x');
  auto exact = make_cuda_semantic_key(f.plan,f.bindings,exact_identity);
  check(exact && exact->bytes.size() == 65536,"writer admits exact 64KiB boundary");
  exact_identity.versions.host_build += "x";
  check(!make_cuda_semantic_key(f.plan,f.bindings,exact_identity),"writer declines boundary plus one");
  auto reduction = fixture(sum(tensor({2,3},{1,2,3,4,5,6}),{1},true));
  for (int mutation = 0; mutation < 4; ++mutation) {
    auto r = reduction.plan.root->reduction;
    if (mutation == 0) r.axes = {-1};
    if (mutation == 1) r.axes = {1,1};
    if (mutation == 2) r.axes = {2};
    if (mutation == 3) r.kind = static_cast<ReduceKind>(99);
    auto saved = reduction.plan.root->reduction; reduction.plan.root->reduction = r;
    rejects_invalid([&]{make_cuda_semantic_key(reduction.plan,reduction.bindings,identity());},
            "malformed normalized reduction");
    reduction.plan.root->reduction = saved;
  }
  i = identity(); i.versions.host_build.assign(65536,'x');
  check(!make_cuda_semantic_key(f.plan,f.bindings,i),"bounded identity writer");
  i = identity(); i.nvrtc_options.resize(65537,"x");
  check(!make_cuda_semantic_key(f.plan,f.bindings,i),"bounded option list");
  auto n = array({1});
  for (int depth = 0; depth < 1600; ++depth) n = binary(Op::ADD,n,n);
  auto deep = fixture(n);
  check(key(deep).bytes.size() > 30000,"deep graph admitted without recursion");
  for (int depth = 1600; depth < 50000; ++depth) n = binary(Op::ADD,n,n);
  auto enormous = fixture(n);
  check(!make_cuda_semantic_key(enormous.plan,enormous.bindings,identity()),
        "bounded iterative traversal declines 50000 nodes");
  auto large_rank = array(std::vector<int>(17000,1));
  auto rank = fixture(large_rank);
  check(!make_cuda_semantic_key(rank.plan,rank.bindings,identity()),"bounded shape records");
  auto many = array({1});
  for (int s = 0; s < 257; ++s) {
    auto r = std::make_shared<IOp>(); r->op = Op::REDUCE; r->dtype = Dtype::FLOAT;
    r->shape = {1}; r->src = {many}; r->reduction = {ReduceKind::Sum,{0},true};
    many = r;
  }
  auto many_stages = fixture(many);
  check(!make_cuda_semantic_key(many_stages.plan,many_stages.bindings,identity()),
        "bounded stage and buffer metadata");
  auto middle = array({1});
  for (int depth = 0; depth < 3000; ++depth) middle = binary(Op::ADD,middle,middle);
  auto output_limit = fixture(middle);
  check(!make_cuda_semantic_key(output_limit.plan,output_limit.bindings,identity()),
        "bounded serialized records");
}
static CudaSemanticKey cache_key(uint32_t id, size_t n = 8) {
  CudaSemanticKey k{std::vector<uint8_t>(n,0)};
  for (int i = 0; i < 4; ++i) k.bytes[i] = uint8_t(id >> (8*i));
  return k;
}
static CudaDeviceIdentity device(uint32_t id) {
  CudaDeviceIdentity d{};
  for (int i = 0; i < 4; ++i) d[i] = uint8_t(id >> (8*i));
  return d;
}
static CudaTuneDecision decision(bool tile = false) {
  return {tile ? CudaTuneCandidate::Tile16 : CudaTuneCandidate::Scalar,
      tile ? StageSchedule{ScheduleKind::CudaMatmul,16,16,16} : StageSchedule{},1,2,1};
}
static void put(CudaTuneCache &c, const CudaSemanticKey &k,
                const CudaTuneDecision &d = decision()) {
  auto l = c.try_begin(k,device(0)); check(l.has_value(),"cache reserve");
  c.publish(*l,d);
}
static void cache_basics() {
  CudaTuneCache c(true), other(true);
  auto k1 = cache_key(1), k2 = cache_key(2);
  put(c,k1); put(c,k2,decision(true));
  check(c.find(k1)->candidate == CudaTuneCandidate::Scalar &&
        c.find(k2)->candidate == CudaTuneCandidate::Tile16,"full byte hash collision lookup");
  check(!c.find(cache_key(3)),"collision miss");
  c.erase(cache_key(3)); check(c.find(k1).has_value(),"collision erase miss");
  auto copy = c.find(k2); copy->scalar_ms = 999;
  check(c.find(k2)->scalar_ms == 2,"lookup returns an independent value copy");
  c.erase(k1); check(!c.find(k1) && c.find(k2),"collision erase exact key");
  check(!c.try_begin(k2,device(3)),"completed decision blocks duplicate reserve");
  auto l = c.try_begin(k1,device(1));
  check(l.has_value(),"lease admission");
  c.erase(k1);
  check(!c.find(k1),"reservation is not a decision");
  check(!c.try_begin(k1,device(2)),"duplicate key across device UUIDs");
  check(!c.try_begin(cache_key(4),device(1)),"same device nonblocking exclusion");
  auto distinct = c.try_begin(cache_key(4),device(2));
  check(distinct.has_value(),"distinct device/key collision reservation");
  rejects_invalid([&]{other.publish(*l,decision());},"wrong cache publish");
  check(!c.try_begin(k1,device(3)),"wrong cache cannot release reservation");
  CudaTuneLease moved(std::move(*l));
  rejects_invalid([&]{c.publish(*l,decision());},"moved-from lease publish");
  auto *self = &moved;
  moved = std::move(*self);
  check(!c.try_begin(k1,device(3)),"lease self-move preserves reservation");
  moved = std::move(*distinct);
  check(c.try_begin(k1,device(1)).has_value(),"move assignment releases previous lease");
  c.publish(moved,decision(true));
  rejects_invalid([&]{c.publish(moved,decision());},"inactive lease publish");
  check(c.find(cache_key(4))->candidate == CudaTuneCandidate::Tile16,"moved lease publishes");
  {
    auto release = c.try_begin(cache_key(5),device(5));
    check(release.has_value(),"lease release fixture");
  }
  check(c.try_begin(cache_key(5),device(5)).has_value(),"destruction releases reservation");
  try {
    auto failed = c.try_begin(cache_key(6),device(6));
    check(failed.has_value(),"exception release fixture");
    throw std::runtime_error("simulated compile failure");
  } catch (const std::runtime_error &) {}
  check(c.try_begin(cache_key(6),device(6)).has_value(),"exception unwinding releases reservation");
  std::vector<std::function<void(CudaTuneDecision &)>> bad = {
    [](auto &d){d.candidate = static_cast<CudaTuneCandidate>(99);},
    [](auto &d){d.eligible_schedule.tile_m = 16;},
    [](auto &d){d.eligible_schedule.tile_n = 16;},
    [](auto &d){d.eligible_schedule.tile_k = 16;},
    [](auto &d){d.eligible_schedule.kind = ScheduleKind::CudaMatmul;},
    [](auto &d){d.eligible_schedule.output_block = 32;},
    [](auto &d){d.eligible_schedule.reduction_chunk = 32;},
    [](auto &d){d.numerical_version++;},
    [](auto &d){d.scalar_ms = -1;}, [](auto &d){d.tile16_ms = -1;},
    [](auto &d){d.scalar_ms = std::numeric_limits<double>::infinity();},
    [](auto &d){d.tile16_ms = std::numeric_limits<double>::quiet_NaN();},
    [](auto &d){d.scalar_ms = std::numeric_limits<double>::quiet_NaN();},
    [](auto &d){d.tile16_ms = std::numeric_limits<double>::infinity();}
  };
  for (const auto &mutate : bad) {
    auto lease = c.try_begin(cache_key(10),device(10));
    check(lease.has_value(),"invalid decision fixture");
    auto d = decision(); mutate(d);
    rejects_invalid([&]{c.publish(*lease,d);},"malformed decision");
    check(!c.find(cache_key(10)) && c.try_begin(cache_key(10),device(10)),
          "failed publication releases reservation without decision");
  }
  CudaTuneDecision zero = decision(); zero.scalar_ms = zero.tile16_ms = 0;
  put(c,cache_key(11),zero);
  check(c.find(cache_key(11))->scalar_ms == 0,"finite zero medians");
  check(!c.try_begin(CudaSemanticKey{},device(0)) &&
        !c.try_begin(cache_key(100,65537),device(0)),"empty and oversized keys decline");
  check(!c.find(cache_key(100,65537)),"oversized lookup miss");
  check(&cuda_tune_cache() == &cuda_tune_cache(),"process-local accessor");
  auto f = fixture(binary(Op::ADD,array(),constant(0)));
  std::weak_ptr<const Tensor> owner = f.bindings[0].input;
  auto semantic = key(f); put(other,semantic); f = {};
  check(owner.expired() && other.find(semantic),"cache retains only key and decision values");
}
static void cache_limits() {
  CudaTuneCache c(true);
  for (uint32_t i = 0; i < 64; ++i) put(c,cache_key(i));
  check(c.find(cache_key(0)).has_value(),"refresh LRU first entry");
  put(c,cache_key(64));
  check(c.find(cache_key(0)) && !c.find(cache_key(1)) && c.find(cache_key(64)),
        "65th entry evicts least recent not oldest insertion");
  CudaTuneCache bytes;
  for (uint32_t i = 0; i < 20; ++i) put(bytes,cache_key(i,65536));
  size_t hits = 0;
  for (uint32_t i = 0; i < 20; ++i) hits += bytes.find(cache_key(i,65536)).has_value();
  check(hits == 15,"1MiB includes full keys and fixed bookkeeping");
  CudaTuneCache reservations;
  std::vector<CudaTuneLease> leases;
  for (uint32_t i = 0; i < 64; ++i) {
    auto l = reservations.try_begin(cache_key(i),device(i));
    check(l.has_value(),"bounded reservation fixture"); leases.push_back(std::move(*l));
  }
  check(!reservations.try_begin(cache_key(65),device(65)),"65th reservation declines");
  leases.clear();
  check(reservations.try_begin(cache_key(65),device(65)).has_value(),"reservation slots released");
  CudaTuneCache reserved_bytes;
  std::vector<CudaTuneLease> byte_leases;
  for (uint32_t i = 0; i < 15; ++i) {
    auto l = reserved_bytes.try_begin(cache_key(i,65536),device(i));
    check(l.has_value(),"large reservation fixture"); byte_leases.push_back(std::move(*l));
  }
  check(!reserved_bytes.try_begin(cache_key(15,65536),device(15)),
        "in-flight full keys and lease allocation count toward byte cap");
  byte_leases.clear();
  check(reserved_bytes.try_begin(cache_key(15,65536),device(15)).has_value(),
        "byte capacity released after lease destruction");
  CudaTuneCache combined;
  for (uint32_t i = 0; i < 14; ++i) put(combined,cache_key(i,65536));
  auto pending = combined.try_begin(cache_key(20,65536),device(20));
  auto next = combined.try_begin(cache_key(21,65536),device(21));
  check(pending && next && !combined.find(cache_key(0,65536)),
        "reservations and decisions share one byte budget with LRU eviction");
  combined.publish(*pending,decision());
  check(combined.find(cache_key(20,65536)).has_value(),"publication transfers reservation key ownership");
  // Capacity on caller-owned vectors must not be retained by the cache.
  CudaTuneCache excess;
  for (uint32_t i = 0; i < 64; ++i) {
    auto k = cache_key(i); k.bytes.reserve(2*1024*1024); put(excess,k);
  }
  check(excess.find(cache_key(0)).has_value(),"cache copies size not caller key capacity");
}
static void publication_accounting() {
  constexpr size_t limit = 1024 * 1024;
  charge_cache = true; CudaTuneCache cache; charge_cache = false;
  for (uint32_t i = 0; i < 15; ++i) {
    auto k = cache_key(i,65536);
    charge_cache = true; auto lease = cache.try_begin(k,device(0)); charge_cache = false;
    check(lease.has_value(),"publication accounting fixture"); cache.publish(*lease,decision());
  }
  CudaSemanticKey probe{{80}};
  size_t before = cache_owned.load();
  charge_cache = true; auto measure = cache.try_begin(probe,device(0)); charge_cache = false;
  check(measure.has_value(),"lease allocation accounting probe");
  size_t lease_bytes = cache_owned.load() - before - probe.bytes.size();
  measure.reset();
  size_t remaining = limit - cache_owned.load() - sizeof(CudaTuneCache) - lease_bytes - 1;
  auto pending_key = cache_key(81,remaining);
  charge_cache = true; auto pending = cache.try_begin(pending_key,device(0)); charge_cache = false;
  check(pending.has_value(),"publication accounting near-cap reservation");
  check(cache_owned.load() + sizeof(CudaTuneCache) == limit - 1,"one-byte remaining accounted capacity");
  lease_free_paused = resume_lease_free = false;
  std::atomic<bool> entered{false}, finished{false};
  std::optional<CudaTuneLease> next;
  std::thread publisher([&] { pause_lease_free = true; cache.publish(*pending,decision()); });
  while (!lease_free_paused.load()) std::this_thread::yield();
  std::thread contender([&] {
    entered = true; charge_cache = true;
    next = cache.try_begin(probe,device(0));
    charge_cache = false; finished = true;
  });
  while (!entered.load()) std::this_thread::yield();
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  while (!finished.load() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
  const size_t overlapping = cache_owned.load() + sizeof(CudaTuneCache);
  resume_lease_free = true;
  publisher.join(); contender.join();
  check(overlapping <= limit,"lease allocation stays charged until deletion during publication");
  check(next.has_value() && cache_owned.load() + sizeof(CudaTuneCache) <= limit,
        "post-publication reservation obeys complete owned-byte bound");
}
static void cache_concurrency() {
  CudaTuneCache cache(true);
  constexpr int count = 12;
  std::atomic<int> ready{0}, winners{0};
  std::atomic<bool> start{false}, release{false};
  std::vector<std::thread> threads;
  for (int i = 0; i < count; ++i) threads.emplace_back([&,i] {
    ++ready; while (!start.load()) std::this_thread::yield();
    auto l = cache.try_begin(cache_key(100+i),device(0));
    if (l) ++winners;
    ++ready;
    while (!release.load()) std::this_thread::yield();
  });
  while (ready.load() != count) std::this_thread::yield();
  start = true;
  while (ready.load() != 2*count) std::this_thread::yield();
  release = true;
  for (auto &t : threads) t.join();
  check(winners == 1,"concurrent per-device lease exclusion");
  threads.clear(); ready = 0; winners = 0; start = false; release = false;
  for (int i = 0; i < count; ++i) threads.emplace_back([&,i] {
    ++ready; while (!start.load()) std::this_thread::yield();
    auto l = cache.try_begin(cache_key(200),device(i));
    if (l) ++winners;
    ++ready; while (!release.load()) std::this_thread::yield();
  });
  while (ready.load() != count) std::this_thread::yield();
  start = true;
  while (ready.load() != 2*count) std::this_thread::yield();
  release = true;
  for (auto &t : threads) t.join();
  check(winners == 1,"concurrent duplicate-key exclusion across devices");
  threads.clear(); std::atomic<int> failures{0};
  for (int i = 0; i < 8; ++i) threads.emplace_back([&,i] {
    try {
      for (int j = 0; j < 200; ++j) {
        auto k = cache_key(1000+i*1000+j);
        if (auto l = cache.try_begin(k,device(i))) cache.publish(*l,decision(j%2));
        auto d = cache.find(k);
        if (d && d->candidate != (j%2 ? CudaTuneCandidate::Tile16 : CudaTuneCandidate::Scalar))
          ++failures;
        cache.find(cache_key(1000+((i+1)%8)*1000+j));
        if (j%3 == 0) cache.erase(k);
      }
    } catch (...) { ++failures; }
  });
  for (auto &t : threads) t.join();
  check(failures == 0,"concurrent colliding lookup/reserve/publish/erase/eviction");
}
int main(int argc, char **argv) {
  static_assert(!std::is_copy_constructible_v<CudaTuneLease>);
  static_assert(std::is_nothrow_move_constructible_v<CudaTuneLease>);
  static_assert(std::is_nothrow_move_assignable_v<CudaTuneLease>);
  try {
    std::string group = argc > 1 ? argv[1] : "all";
    if (group == "all" || group == "key") { semantics(); identities(); invalid_and_limits(); }
    if (group == "all" || group == "cache") { cache_basics(); cache_limits(); cache_concurrency(); publication_accounting(); }
    check(group == "all" || group == "key" || group == "cache","known test group");
    std::cout << "CUDA tune key/cache: " << checks << " checks passed\n"; return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA tune key/cache failure after " << checks << " checks: " << e.what() << '\n';
    return 1;
  }
}
