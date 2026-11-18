#include "backends/cuda/access.hpp"
#include "backends/cuda/device.hpp"
#include "backends/cuda/jit.hpp"
#include "backends/cuda/runtime_internal.hpp"
#include "frontend/autograd.hpp"
#include "support/check.hpp"
#include "support/schedule_cases.hpp"
#include <climits>
#include <iostream>
#include <numeric>
#include <tuple>
#include <type_traits>

using namespace cuda_detail;
static BufferBinding binding(size_t i, BufferRole role, int n) {
  return {i, role, Dtype::FLOAT, {n}, static_cast<size_t>(n),
          static_cast<size_t>(n) * sizeof(float), {}};
}
static ScratchAccesses proof(const std::vector<ScratchAccess> &a) {
  return std::span<const ScratchAccess>(a);
}
static void allocations() {
  const std::vector<BufferBinding> b = {
    binding(0, BufferRole::Input, 8), binding(1, BufferRole::Scratch, 4),
    binding(2, BufferRole::Scratch, 8), binding(3, BufferRole::Scratch, 16),
    binding(4, BufferRole::Scratch, 0), binding(5, BufferRole::Output, 16)};
  const std::vector<ScratchAccess> a = {{1,4,{0}}, {2,8,{1}}, {3,16,{2}}, {5,16,{3}}};
  auto p = plan_scratch(b, proof(a));
  check(p.slot_bytes == std::vector<size_t>({64,32}), "first-fit slot growth");
  check(p.binding_slots == std::vector<std::optional<size_t>>({{},0,1,0,{},{}}),
        "strictly separated lifetimes and same-launch exclusion");
  validate_scratch_plan(b, proof(a), p);
  auto again = plan_scratch(b, proof(a));
  check(again.slot_bytes == p.slot_bytes && again.binding_slots == p.binding_slots,
        "deterministic slots");
  auto distinct = plan_scratch(b, std::nullopt);
  check(distinct.slot_bytes == std::vector<size_t>({16,32,64}) &&
        distinct.binding_slots == std::vector<std::optional<size_t>>({{},0,1,2,{},{}}),
        "absent proof requires distinct allocations");
  validate_scratch_plan(b, std::nullopt, distinct);
  rejects([&] { validate_scratch_plan(b, std::nullopt, p); }, "sharing without proof");
  auto alternate = p;
  std::swap(alternate.slot_bytes[0], alternate.slot_bytes[1]);
  for (auto &s : alternate.binding_slots) if (s) *s = 1 - *s;
  validate_scratch_plan(b, proof(a), alternate);
  check(true, "validator accepts an independently legal mapping");
  using Mutation = std::function<void(ScratchAllocationPlan &)>;
  const std::vector<std::pair<std::string, Mutation>> mutations = {
    {"missing mapping", [](auto &q) { q.binding_slots.pop_back(); }},
    {"extra mapping", [](auto &q) { q.binding_slots.push_back({}); }},
    {"uncovered scratch", [](auto &q) { q.binding_slots[2].reset(); }},
    {"input assigned", [](auto &q) { q.binding_slots[0] = 0; }},
    {"output assigned", [](auto &q) { q.binding_slots.back() = 0; }},
    {"zero scratch assigned", [](auto &q) { q.binding_slots[4] = 0; }},
    {"slot out of range", [](auto &q) { q.binding_slots[1] = q.slot_bytes.size(); }},
    {"undersized slot", [](auto &q) { q.slot_bytes[0] = 63; }},
    {"zero capacity slot", [](auto &q) { q.slot_bytes[0] = 0; }},
    {"unused slot", [](auto &q) { q.slot_bytes.push_back(4); }},
    {"overlapping closed intervals", [](auto &q) { q.slot_bytes = {64}; q.binding_slots[2] = 0; }}
  };
  for (const auto &[name, mutate] : mutations) {
    auto q = p; mutate(q);
    rejects([&] { validate_scratch_plan(b, proof(a), q); }, name);
  }
  auto bad_access = [&](std::vector<ScratchAccess> bad, const std::string &name) {
    rejects([&] { plan_scratch(b, proof(bad)); }, name + " planner");
    rejects([&] { validate_scratch_plan(b, proof(bad), p); }, name + " validator");
  };
  auto bad = a; bad[0].read_buffers = {2}; bad_access(bad, "forward read");
  bad = a; bad[0].read_buffers = {1}; bad_access(bad, "read own destination");
  bad = a; bad[0].read_buffers = {0,0}; bad_access(bad, "duplicate read");
  bad = a; bad[1].read_buffers = {1,0}; bad_access(bad, "unordered reads");
  bad = a; bad[0].read_buffers = {b.size()}; bad_access(bad, "read outside bindings");
  bad = a; bad[0].read_buffers = {5}; bad_access(bad, "read output");
  bad = a; bad[1].destination_buffer = 1; bad_access(bad, "duplicate producer");
  bad = a; bad[0].destination_buffer = 0; bad_access(bad, "write input");
  bad = a; ++bad[0].output_numel; bad_access(bad, "incomplete producer capacity");
  bad = a; bad.erase(bad.begin()+2); bad_access(bad, "missing scratch producer");
  bad_access({}, "empty proof is not absent proof");
  for (int mutation = 0; mutation < 7; ++mutation) {
    auto invalid = b;
    if (mutation == 0) invalid[1].argument_index++;
    if (mutation == 1) invalid[1].dtype = Dtype::INT;
    if (mutation == 2) invalid[1].shape = {-1};
    if (mutation == 3) invalid[1].shape = {INT_MAX,2};
    if (mutation == 4) invalid[1].byte_size++;
    if (mutation == 5) invalid[1].numel++;
    if (mutation == 6) invalid[1].role = static_cast<BufferRole>(99);
    rejects([&] { plan_scratch(invalid, proof(a)); }, "binding size/role planner " + std::to_string(mutation));
    rejects([&] { validate_scratch_plan(invalid, proof(a), p); }, "binding size/role validator " + std::to_string(mutation));
  }
  auto overflow = distinct;
  overflow.slot_bytes[0] = std::numeric_limits<size_t>::max();
  overflow.slot_bytes[1] = std::numeric_limits<size_t>::max();
  rejects([&] { validate_scratch_plan(b, std::nullopt, overflow); }, "physical total overflow");

  std::vector<BufferBinding> zero = {binding(0,BufferRole::Input,0), binding(1,BufferRole::Scratch,0),
                                     binding(2,BufferRole::Output,0)};
  std::vector<ScratchAccess> empty;
  auto z = plan_scratch(zero, proof(empty));
  check(z.slot_bytes.empty() && z.binding_slots.size() == 3 &&
        std::none_of(z.binding_slots.begin(),z.binding_slots.end(),[](auto s) { return s.has_value(); }),
        "verified empty mapping retains all null arguments");
  validate_scratch_plan(zero, proof(empty), z);
  auto dead = a; dead[1].read_buffers = {0}; dead[2].read_buffers = {0};
  auto d = plan_scratch(b, proof(dead));
  check(d.slot_bytes == std::vector<size_t>({64}) && d.binding_slots[1] == 0 &&
        d.binding_slots[2] == 0 && d.binding_slots[3] == 0, "dead-result lifetime and growth");
  validate_scratch_plan(b, proof(dead), d);
  const std::vector<ScratchAccess> reordered = {{2,8,{0}}, {1,4,{0}}, {3,16,{1}}, {5,16,{3}}};
  auto r = plan_scratch(b,proof(reordered));
  check(r.slot_bytes == std::vector<size_t>({32,64}) && r.binding_slots[2] == 0 &&
        r.binding_slots[1] == 0 && r.binding_slots[3] == 1,"allocation follows producer order, not binding order");
  validate_scratch_plan(b,proof(reordered),r);
}
static void descriptors() {
  int owner = 0, allocation = 0, foreign = 0;
  auto b = binding(0,BufferRole::Input,3);
  DeviceBufferDescriptor d{{3},Dtype::FLOAT,3,12,&owner,&allocation,128,true};
  validate_device_buffer(b,d,&owner,true);
  using Mutation = std::function<void(DeviceBufferDescriptor &)>;
  const std::vector<std::pair<std::string, Mutation>> mutations = {
    {"dtype", [](auto &v) { v.dtype = Dtype::INT; }},
    {"same-numel shape", [](auto &v) { v.shape = {1,3}; }},
    {"numel", [](auto &v) { ++v.numel; }},
    {"capacity", [](auto &v) { ++v.byte_size; }},
    {"null allocation owner", [](auto &v) { v.allocation_owner = nullptr; }},
    {"null address", [](auto &v) { v.address = 0; }},
    {"overflow range", [](auto &v) { v.address = std::numeric_limits<uint64_t>::max()-4; }},
    {"uninitialized input", [](auto &v) { v.initialized = false; }}
  };
  for (const auto &[name,mutate] : mutations) {
    auto bad = d; mutate(bad);
    rejects([&] { validate_device_buffer(b,bad,&owner,true); },"value descriptor " + name);
  }
  rejects([&] { validate_device_buffer(b,d,&foreign,true); },"value descriptor context identity");
  rejects([&] { validate_device_buffer(b,d,nullptr,true); },"null expected context");
  d.initialized = false; validate_device_buffer(b,d,&owner,false);
  check(true,"output need not be initialized");
  check(device_ranges_overlap(128,12,132,12) && device_ranges_overlap(132,12,128,12) &&
        !device_ranges_overlap(128,12,140,12) && !device_ranges_overlap(128,0,128,12),
        "device range overlap boundaries");
  rejects([] { device_ranges_overlap(std::numeric_limits<uint64_t>::max()-1,4,8,4); },
          "device overlap overflow");
}
static GeneratedKernel chain() {
  auto x = std::make_shared<Tensor>(std::vector<int>{4,37},std::vector<float>(148,1.0f));
  auto v = sum(x,{1},true);
  for (int i = 0; i < 3; ++i) v = sum(v,{1},true);
  GenerateOptions o{genType::CUDA}; o.optimize = false; o.schedule = ScheduleMode::Baseline;
  return generate(v,o);
}
static void verification() {
  auto g = chain();
  check(g.launches.size() == 4, "sharing fixture stages");
  auto shared = prepare_cuda_access(g,{.reuse_scratch = true}), distinct = prepare_cuda_access(g,{});
  check(shared->verified_access() && !distinct->verified_access(), "verification is opt-in");
  check(shared->logical_bytes() == 48 && shared->physical_bytes() == 32 &&
        shared->allocation().slot_bytes.size() == 2 && distinct->physical_bytes() == 48,
        "verified launch lifetimes");
  auto manual = g; manual.source += "\n// manual source\n";
  auto fallback = prepare_cuda_access(manual,{.reuse_scratch = true});
  check(!fallback->verified_access() && fallback->physical_bytes() == 48,
        "raw altered source remains supported without sharing");
  manual = g; manual.plan = {};
  fallback = prepare_cuda_access(manual,{.reuse_scratch = true});
  check(!fallback->verified_access() && fallback->physical_bytes() == 48,
        "planless scalar remains supported without sharing");
  for (int amount : {4, 0, -4}) {
    manual.launches[0].schedule.transforms.assign(32, {TransformKind::Unroll, 0, amount});
    rejects([&] { prepare_cuda_access(manual,{.reuse_scratch = true}); }, "planless lanes of " + std::to_string(amount));
  }
  {
    GenerateOptions o{genType::CUDA}; o.schedule = ScheduleMode::Baseline;
    auto tree = generate(sum(tensor({8,100},std::vector<float>(800,1.0f)),{1}),o), split = tree;
    tree.plan.stages.at(0).schedule = tree_reduction_schedule(32);
    split.plan.stages.at(0).schedule.transforms = {{TransformKind::Split,0,4},{TransformKind::Group,2,32}};
    render_test_plan(tree); render_test_plan(split);
    check(split.source == tree.source && split.launches.at(0).grid_x == 1 && split.launches[0].block_x == 256 &&
          prepare_cuda_access(tree,{.reuse_scratch = true})->verified_access() && prepare_cuda_access(split,{.reuse_scratch = true})->verified_access(),
          "a split beside a tree's groups");
    auto bad = split; bad.plan = {};
    rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); }, "a planless tree");
    for (const auto &transforms : std::vector<std::vector<Transform>>{
           {{TransformKind::Group,1,16}}, {{TransformKind::Group,1,32},{TransformKind::Group,1,64}},
           {{TransformKind::Split,0,4},{TransformKind::Group,2,32},{TransformKind::Group,2,2},
            {TransformKind::Group,2,2},{TransformKind::Group,2,2}}}) {
      bad = split;
      bad.plan.stages[0].schedule.transforms = bad.launches[0].schedule.transforms = transforms;
      rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); }, "launch with " + transforms_text(transforms));
    }
  }
  {
    GenerateOptions o{genType::CUDA}; o.schedule = ScheduleMode::Baseline;
    auto tile = generate(matmul(tensor({64,40},std::vector<float>(2560,1.0f)),
                                tensor({40,128},std::vector<float>(5120,1.0f))),o);
    tile.plan.stages.at(0).schedule = shared_tile(tile.plan.stages[0],4);
    render_test_plan(tile);
    check(tile.launches.at(0).grid_x == 2 && tile.launches[0].block_x == 256 &&
          tile.launches[0].shared_bytes == 8192 && prepare_cuda_access(tile,{.reuse_scratch = true})->verified_access(),
          "a shared tile launch");
    using Mutation = std::function<void(GeneratedKernel &)>;
    const std::pair<const char *, Mutation> tampers[] = {
      {"no plan", [](auto &g) { g.plan = {}; }},
      {"128 threads", [](auto &g) { g.launches[0].block_x = 128; }},
      {"a block more", [](auto &g) { ++g.launches[0].grid_x; }},
      {"shared bytes off a float", [](auto &g) { g.launches[0].shared_bytes += 2; }},
      {"shared bytes above 48 KiB", [](auto &g) { g.launches[0].shared_bytes = 64 * 1024; }},
    };
    for (const auto &[name, mutate] : tampers) {
      auto bad = tile; mutate(bad);
      rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); }, std::string("shared tile launch with ") + name);
    }
    auto local = tile;
    local.plan.stages[0].schedule.transforms = {{TransformKind::Local,0,256}};
    render_test_plan(local);
    check(local.launches.at(0).shared_bytes == 0 && prepare_cuda_access(local,{.reuse_scratch = true})->verified_access(),
          "a block-local launch without shared tiles");
    local.launches[0].shared_bytes = 4;
    rejects([&] { prepare_cuda_access(local,{.reuse_scratch = true}); }, "shared bytes without a shared chunk");
  }
  auto zero = generate(tensor({0},{}),{genType::CUDA});
  auto z = prepare_cuda_access(zero,{.reuse_scratch = true});
  check(z->verified_access() && z->logical_bytes() == 0 && z->physical_bytes() == 0 &&
        z->allocation().slot_bytes.empty(), "verified empty program");
  check(!prepare_cuda_access(zero,{})->verified_access(), "unrequested empty verification");
  zero.plan = {};
  check(!prepare_cuda_access(zero,{.reuse_scratch = true})->verified_access(), "absent empty proof");

  using Mutation = std::function<void(GeneratedKernel &)>;
  const std::vector<std::pair<std::string, Mutation>> mutations = {
    {"entry_name", [](auto &k) { k.launches[0].entry_name += "x"; }},
    {"grid_x", [](auto &k) { ++k.launches[0].grid_x; }},
    {"block_x", [](auto &k) { k.launches[0].block_x = 32; }},
    {"output_numel", [](auto &k) { ++k.launches[0].output_numel; }},
    {"destination_buffer", [](auto &k) { k.launches[0].destination_buffer = 0; }},
    {"read_buffers", [](auto &k) { k.launches[0].read_buffers.clear(); }},
    {"shared_bytes", [](auto &k) { ++k.launches[0].shared_bytes; }},
    {"schedule kind", [](auto &k) { k.launches[0].schedule.kind = ScheduleKind::CpuScatter; }},
    {"row_threads", [](auto &k) { k.launches[0].schedule.row_threads = 32; }},
    {"missing launch", [](auto &k) { k.launches.pop_back(); }},
    {"missing plan stage", [](auto &k) { k.plan.stages.pop_back(); }},
    {"incomplete plan", [](auto &k) { k.plan.root.reset(); }},
    {"binding argument", [](auto &k) { ++k.bindings[0].argument_index; }},
    {"binding identity", [](auto &k) { k.bindings[0].input = std::make_shared<Tensor>(std::vector<int>{4,37},std::vector<float>(148)); }},
    {"non-input owner", [](auto &k) { k.bindings.back().input = k.bindings.front().input; }},
    {"binding dtype", [](auto &k) { k.bindings[0].dtype = Dtype::INT; }},
    {"binding bytes", [](auto &k) { ++k.bindings[0].byte_size; }},
    {"binding count", [](auto &k) { ++k.bindings[0].numel; }}
  };
  for (const auto &[name, mutate] : mutations) for (bool reuse : {false,true}) {
    auto bad = chain(); mutate(bad);
    rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = reuse}); }, "launch/binding agreement " + name);
  }
  {
    auto reduction = chain();
    using T = TransformKind;
    check(force_test_schedule(reduction,cuda_reduction_tile()) == 4 && reduction.launches[1].grid_x == 1 &&
          reduction.launches[0].schedule.transforms ==
              std::vector<Transform>{{T::Pad,0,64},{T::Local,0,64},{T::Share,1,32}} &&
          reduction.launches[0].block_x == 64 && reduction.launches[0].shared_bytes == 64 * 32 * sizeof(float),
          "tiled reduction fixture");
    check(prepare_cuda_access(reduction,{.reuse_scratch = true})->verified_access(), "verified tiled reduction");
    const std::vector<std::pair<std::string, Mutation>> reduction_mutations = {
      {"planless", [](auto &k) { k.plan = {}; }},
      {"block 32", [](auto &k) { k.launches[0].block_x = 32; }},
      {"block 256", [](auto &k) { k.launches[0].block_x = 256; }},
      {"shared bytes", [](auto &k) { k.launches[0].shared_bytes -= 4; }},
      {"no shared bytes", [](auto &k) { k.launches[0].shared_bytes = 0; }},
      {"grid", [](auto &k) { ++k.launches[1].grid_x; }},
      {"grid of one-output blocks", [](auto &k) { k.launches[1].grid_x = 4; }},
      {"row threads", [](auto &k) { k.launches[0].schedule.row_threads = 32; }},
      {"chunks of 16 beside the plan's 32", [](auto &k) { k.launches[0].schedule.transforms[2].amount = 16; }},
      {"32 threads beside the plan's 64", [](auto &k) {
         k.launches[0].schedule.transforms[0].amount = k.launches[0].schedule.transforms[1].amount = 32;
         k.launches[0].block_x = 32; }},
      {"no shared chunk beside the plan's", [](auto &k) {
         k.launches[0].schedule.transforms.pop_back(); k.launches[0].shared_bytes = 0; }},
    };
    for (const auto &[name, mutate] : reduction_mutations) {
      auto bad = reduction; mutate(bad);
      rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); }, "tiled reduction launch " + name);
    }
  }
  {
    auto x = std::make_shared<Tensor>(std::vector<int>{64,16},std::vector<float>(1024,1));
    auto blocks = generate(sum(x,{1}), {genType::CUDA});
    check(blocks.launches.size() == 1 && blocks.launches[0].schedule == cuda_thread_blocks() &&
          blocks.launches[0].grid_x == 2 && blocks.launches[0].block_x == 32 && !blocks.launches[0].shared_bytes,
          "32-thread block reduction fixture");
    check(prepare_cuda_access(blocks,{.reuse_scratch = true})->verified_access(), "verified 32-thread block reduction");
    const std::vector<std::pair<std::string, Mutation>> block_mutations = {
      {"planless", [](auto &k) { k.plan = {}; }},
      {"block 256", [](auto &k) { k.launches[0].block_x = 256; }},
      {"grid of 256-thread blocks", [](auto &k) { k.launches[0].grid_x = 1; }},
      {"a block more", [](auto &k) { ++k.launches[0].grid_x; }},
      {"shared bytes", [](auto &k) { k.launches[0].shared_bytes = 4; }},
      {"64 threads beside the plan's 32", [](auto &k) {
         k.launches[0].schedule.transforms[0].amount = 64; k.launches[0].block_x = 64; k.launches[0].grid_x = 1; }},
      {"no transformation beside the plan's", [](auto &k) {
         k.launches[0].schedule = {}; k.launches[0].block_x = 256; k.launches[0].grid_x = 1; }},
    };
    for (const auto &[name, mutate] : block_mutations) {
      auto bad = blocks; mutate(bad);
      rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); }, "32-thread block launch " + name);
    }
  }
  {
    auto x = std::make_shared<Tensor>(std::vector<int>{5,40},std::vector<float>(200,1));
    auto rows = generate(x - mean(x,{1},true), {genType::CUDA});
    check(rows.launches.size() == 1 && rows.launches[0].schedule.kind == ScheduleKind::CudaTreeRow &&
          rows.launches[0].grid_x == 5 && rows.launches[0].block_x == 64, "row fixture");
    check(prepare_cuda_access(rows,{.reuse_scratch = true})->verified_access(), "verified row source");
    const std::vector<std::pair<std::string, Mutation>> row_mutations = {
      {"planless", [](auto &k) { k.plan = {}; }},
      {"grid", [](auto &k) { ++k.launches[0].grid_x; }},
      {"block", [](auto &k) { k.launches[0].block_x = 32; }},
      {"shared bytes", [](auto &k) { k.launches[0].shared_bytes = 4; }},
      {"threads", [](auto &k) { k.launches[0].schedule.row_threads = 32; k.launches[0].block_x = 32; }},
      {"kind", [](auto &k) { k.launches[0].schedule.kind = ScheduleKind::CudaScatter; }},
    };
    for (const auto &[name, mutate] : row_mutations) {
      auto bad = rows; mutate(bad);
      rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); }, "row launch " + name);
    }
  }
  auto a = std::make_shared<Tensor>(std::vector<int>{17,17},std::vector<float>(289,1));
  auto b = std::make_shared<Tensor>(std::vector<int>{17,17},std::vector<float>(289,2));
  auto tile = force_test_tiles(generate(matmul(a,b),{genType::CUDA}));
  check(tile.launches.size() == 1 && tile.launches[0].grid_x == 4 && tile.launches[0].block_x == 256 &&
        tile.launches[0].shared_bytes == 2048 && tile.launches[0].output_numel == 289 &&
        prepare_cuda_access(tile,{.reuse_scratch = true})->verified_access(), "verified padded tile source");
  for (int mutation = 0; mutation < 5; ++mutation) {
    auto bad = tile;
    if (mutation == 0) bad.launches[0].grid_x = 2;
    if (mutation == 1) bad.launches[0].grid_x = 5;
    if (mutation == 2) bad.launches[0].block_x = 289;
    if (mutation == 3) ++bad.launches[0].shared_bytes;
    if (mutation == 4) bad.plan = {};
    rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); },"tiled launch agreement " + std::to_string(mutation));
  }
  {
    GenerateOptions o{genType::CUDA}; o.schedule = ScheduleMode::Baseline;
    auto lanes = generate(matmul(tensor({5,7},std::vector<float>(35,1.0f)),tensor({7,6},std::vector<float>(42,1.0f))),o);
    lanes.plan.stages.at(0).schedule.transforms = {{TransformKind::Split,0,6},{TransformKind::Pad,1,4},
                                                   {TransformKind::Unroll,1,4}};
    render_test_plan(lanes);
    check(lanes.launches.at(0).grid_x == 1 && lanes.launches[0].block_x == 256 &&
          prepare_cuda_access(lanes,{.reuse_scratch = true})->verified_access(), "a padded launch without blocks");
    auto more = lanes; more.launches[0].grid_x = 2;
    rejects([&] { prepare_cuda_access(more,{.reuse_scratch = true}); }, "a padded launch with a block too many");
    auto planless = lanes; planless.plan = {};
    rejects([&] { prepare_cuda_access(planless,{.reuse_scratch = true}); }, "a padded launch without its plan");
  }

  auto table = std::make_shared<Tensor>(std::vector<int>{300,8},std::vector<float>(2400,1));
  auto ids = std::make_shared<Tensor>(std::vector<int>{7},std::vector<float>{0,299,5,5,-1,2.5f,1});
  auto upstream = std::make_shared<Tensor>(std::vector<int>{7,8},std::vector<float>(56,1));
  for (const auto &lookup : {gather(table,ids), gradients(sum(gather(table,ids)*upstream),{table})[0],
                             scatter(table,ids,upstream), scatter_add(table,ids,upstream)}) {
    auto k = generate(lookup,{genType::CUDA});
    const auto &last = k.launches.back();
    const bool rows = last.schedule.kind == ScheduleKind::CudaScatter;
    check(rows == (lookup->op != Op::GATHER), "scatters take one warp per table row");
    check(last.output_numel == static_cast<size_t>(lookup->numel()) &&
          last.grid_x == (rows ? (300 + 7) / 8 : (lookup->numel() + 255) / 256) &&
          last.block_x == 256,
          "gather and scatter launch geometry");
    check(prepare_cuda_access(k,{.reuse_scratch = true})->verified_access(), "verified gather and scatter source");
    for (int mutation = 0; mutation < 3; ++mutation) {
      auto bad = k;
      if (mutation == 0) ++bad.launches.back().grid_x;
      if (mutation == 1) bad.launches.back().block_x = 128;
      if (mutation == 2) {
        if (!rows) continue;
        bad.plan = {};
      }
      rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); },"gather and scatter launch geometry " +
              std::to_string(mutation));
    }
  }

  auto image = std::make_shared<Tensor>(std::vector<int>{5,7},std::vector<float>(35,1));
  for (const auto &view : {slice(image,1,1,7,2), pad(image,{{1,2},{0,3}},-1.0f),
                           concat({image,slice(image,0,0,2)},0)}) {
    auto k = generate(view,{genType::CUDA});
    const auto &last = k.launches.back();
    check(last.output_numel == static_cast<size_t>(view->numel()) &&
          last.grid_x == (view->numel() + 255) / 256 && last.block_x == 256,
          "slice, pad and concat launch one thread per element");
    check(prepare_cuda_access(k,{.reuse_scratch = true})->verified_access(), "verified slice, pad and concat source");
  }

  auto x = std::make_shared<Tensor>(std::vector<int>{500,520},std::vector<float>(500*520,1));
  auto y = std::make_shared<Tensor>(std::vector<int>{517,500},std::vector<float>(517*500,2));
  GenerateOptions tiled_default{genType::CUDA}; tiled_default.schedule = ScheduleMode::Default;
  auto view = generate(matmul(transpose(x),transpose(y)),tiled_default);
  check(view.launches.size() == 1 && tiled_schedule(view.launches[0].schedule) && view.launches[0].grid_x == 81 &&
        view.launches[0].read_buffers == std::vector<size_t>{0,1}, "tiled view reads its operands in place");
  check(prepare_cuda_access(view,{.reuse_scratch = true})->verified_access(), "verified tiled view");
  for (int mutation = 0; mutation < 3; ++mutation) {
    auto bad = view;
    if (mutation == 0) bad.launches[0].grid_x = 64;
    if (mutation == 1) bad.launches[0].read_buffers = {0};
    if (mutation == 2) bad.plan = {};
    rejects([&] { prepare_cuda_access(bad,{.reuse_scratch = true}); }, "tiled view launch " + std::to_string(mutation));
  }

  auto slots = shared->allocation().binding_slots;
  auto bytes = shared->allocation().slot_bytes;
  g.plan.root->shape = {-1}; g.plan.root->src.clear();
  g.plan.stages.clear(); g.plan.buffer_specs.clear(); g.launches.clear(); g.bindings.clear();
  check(shared->verified_access() && shared->allocation().binding_slots == slots &&
        shared->allocation().slot_bytes == bytes && shared->physical_bytes() == 32,
        "prepared access owns immutable values after public DAG mutation");
  auto stale = generate(tensor({1},{3}) + tensor(1.0f),{genType::CUDA});
  std::vector<IOpPtr> pending{stale.plan.root};
  bool changed = false;
  while (!pending.empty()) {
    auto n = pending.back(); pending.pop_back();
    if (n->op == Op::CONST && n->dtype == Dtype::FLOAT) { n->arg = -0.0f; changed = true; break; }
    pending.insert(pending.end(),n->src.begin(),n->src.end());
  }
  check(changed, "stale constant fixture");
  check(!prepare_cuda_access(stale,{.reuse_scratch = true})->verified_access(), "mutation before preparation cannot reuse stale source proof");
}
static void source_kernels() {
  const CudaSourceKernel axpy{
      "extern \"C\" __global__ void axpy(const float *x, const float *y, float *out) {\n"
      "  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n"
      "  if (i < 6) out[i] = 2.0f * x[i] + y[i];\n}\n",
      "axpy", {{2,3},{6}}, {6}, 3, 2, 0};
  auto k = source_kernel(axpy);
  check(k.kernel_name == "axpy" && k.backend == genType::CUDA && k.source == axpy.source &&
        k.bindings.size() == 3 && k.launches.size() == 1, "source kernel has one launch over three buffers");
  for (size_t i = 0; i < 2; ++i) {
    const auto &b = k.bindings[i];
    check(b.argument_index == i && b.role == BufferRole::Input && b.shape == axpy.inputs[i] && b.numel == 6 &&
          b.byte_size == 24 && !b.input && b.storage == StorageType::F32,
          "binding " + std::to_string(i) + " is input " + std::to_string(i));
  }
  check(k.bindings[2].role == BufferRole::Output && k.bindings[2].shape == axpy.output, "output binding last");
  const auto &l = k.launches[0];
  check(l.entry_name == "axpy" && l.grid_x == 3 && l.block_x == 2 && l.shared_bytes == 0 &&
        l.output_numel == 6 && l.destination_buffer == 2 && l.read_buffers == std::vector<size_t>{0,1} &&
        l.schedule == StageSchedule{}, "launch keeps the caller's geometry");
  for (bool reuse : {false,true}) for (bool tuning : {false,true}) {
    auto access = prepare_cuda_access(k,{.reuse_scratch = reuse, .tuning = tuning});
    check(!access->verified_access() && !access->tuning_eligible() && access->physical_bytes() == 0,
          "source kernel accepted unverified and never tuned");
  }
  auto fill = source_kernel({"extern \"C\" __global__ void fill(float *out) { out[threadIdx.x] = 1.0f; }",
                             "fill", {}, {4}, 1, 4, 16});
  check(fill.bindings.size() == 1 && fill.launches[0].read_buffers.empty() &&
        !prepare_cuda_access(fill,{})->verified_access(), "zero-input source kernel accepted");
  using Mutation = std::function<void(GeneratedKernel &)>;
  const std::vector<std::pair<std::string, Mutation>> mutations = {
    {"zero grid", [](auto &g) { g.launches[0].grid_x = 0; }},
    {"zero block", [](auto &g) { g.launches[0].block_x = 0; }},
    {"invalid entry", [](auto &g) { g.launches[0].entry_name = "1axpy"; }},
    {"loop transformations", [](auto &g) { g.launches[0].schedule.transforms = {{TransformKind::Unroll,0,2}}; }},
    {"row schedule", [](auto &g) { g.launches[0].schedule = {ScheduleKind::CudaTreeRow, 64, {}}; }},
  };
  for (const auto &[name, mutate] : mutations) {
    auto bad = k; mutate(bad);
    rejects<std::invalid_argument>([&] { prepare_cuda_access(bad,{}); }, "plan-less launch with " + name);
  }
  const std::string ptx =
      ".visible .entry axpy(\n\t.param .u64 axpy_param_0,\n\t.param .u64 axpy_param_1,\n\t.param .u64 axpy_param_2\n)\n"
      ".visible .entry axpy2(\n\t.param .u64 axpy2_param_0\n)\n"
      ".visible .entry st(\n\t.param .align 4 .b8 st_param_0[12],\n\t.param .u64 st_param_1\n)\n"
      ".visible .entry lb(\n\t.param .u32 lb_param_0,\n\t.param .u64 lb_param_1\n)\n.maxntid 64, 1, 1\n"
      ".visible .entry none()\n";
  check_entry_parameters(ptx, "axpy", 3); check_entry_parameters(ptx, "axpy2", 1);
  check_entry_parameters(ptx, "none", 0); check_entry_parameters(ptx, "absent", 2);
  check(true, "entries with one 64-bit parameter per binding, and absent entries, pass");
  for (const std::string comment : {"\t// .entry axpy()\n", "/* .entry axpy() */\n", "/*\n.entry axpy()\n*/",
                                    ".file 1 \"a\\\"/*\"\n"}) {
    const auto shadowed = comment + ".visible .entry axpy(\n\t.param .u64 axpy_param_0, // .param .u32 x\n"
                          "\t.param .u64 axpy_param_1\n)\n";
    check_entry_parameters(shadowed, "axpy", 2);
    rejects<std::invalid_argument>([&] { check_entry_parameters(shadowed, "axpy", 1); },
                                   "an entry behind the PTX comment " + comment);
  }
  const std::vector<std::tuple<std::string, size_t, std::string>> mismatched = {
    {"axpy", 2, "entry axpy takes 3 parameters, expected 2 pointers"},
    {"axpy2", 3, "entry axpy2 takes 1 parameters, expected 3 pointers"},
    {"none", 1, "entry none takes 0 parameters"},
    {"st", 2, "entry st parameter 0 is not a 64-bit integer"},
    {"lb", 2, "entry lb parameter 0 is not a 64-bit integer"},
  };
  for (const auto &[entry, pointers, expected] : mismatched) {
    auto message = rejects<std::invalid_argument>([&] { check_entry_parameters(ptx, entry, pointers); },
                                                  "PTX parameters of " + entry);
    check(message.find(expected) != std::string::npos, entry + ": expected '" + expected + "', got: " + message);
  }
  auto planned = chain(); planned.bindings[0].input.reset();
  rejects<std::invalid_argument>([&] { prepare_cuda_access(planned,{}); }, "planned input without its Tensor");
}
static void deep_snapshot() {
  auto v = tensor({1},{1});
  for (int i = 0; i < 20000; ++i) v = v + v;
  GenerateOptions options{genType::CUDA}; options.optimize = false;
  auto g = generate(v,options);
  auto access = prepare_cuda_access(g,{.reuse_scratch = true});
  check(access->verified_access(), "iterative deep shared DAG snapshot preserves sharing");
}
int main() {
  static_assert(std::is_nothrow_copy_constructible_v<CudaContext>);
  static_assert(std::is_nothrow_move_constructible_v<CudaContext>);
  static_assert(!std::is_copy_constructible_v<CudaDeviceBuffer>);
  static_assert(std::is_nothrow_move_constructible_v<CudaDeviceBuffer>);
  static_assert(std::is_nothrow_move_assignable_v<CudaDeviceBuffer>);
  try {
    allocations(); descriptors(); verification(); source_kernels(); deep_snapshot();
#if !INTELLECT_ENABLE_CUDA
    rejects([] { CudaContext::create(); }, "disabled context API");
#endif
    std::cout << "CUDA access: " << checks << " checks passed\n"; return 0;
  } catch (const std::exception &e) {
    std::cerr << "CUDA access failure after " << checks << " checks: " << e.what() << '\n'; return 1;
  }
}
